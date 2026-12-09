"""Compare two native split-GGUF layouts on the real CPU quant scorer.

One layout writes a contiguous candidate core; the other hardlinks the chosen
immutable expert tensors. Both evaluate the whole model, including the same PLE.
Run on the VPS on a filesystem with space for the one-time bank and two reference cores.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "colab"))
import gguf_stitch as gs


def timed(call, *args, **kwargs):
    start = time.perf_counter()
    value = call(*args, **kwargs)
    return value, time.perf_counter() - start


def split_path(directory, slot, count):
    return directory / f"model-{slot + 1:05}-of-{count:05}.gguf"


class TensorBank:
    """Use the same split index for all representations of a named expert tensor."""

    def __init__(self, directory, core, ple, alternate):
        directory.mkdir()
        experts = sorted((t for t in core.tensors if gs.is_expert(t.name)), key=lambda t: t.name)
        fixed = [t for t in core.tensors if not gs.is_expert(t.name)]
        fixed.append(ple)
        self.count = len(experts) + 1
        self.base = []
        self.alternate = {}
        for slot, tensors in enumerate([fixed] + [[t] for t in experts]):
            path = split_path(directory, slot, self.count)
            gs._write(path, core, tensors, slot, copy_kv=(slot == 0),
                      split_count=self.count, total_tensors=len(core.tensors) + 1)
            self.base.append(path)
            name = tensors[0].name
            if slot and name in alternate:
                alt = directory / f"alternate-{slot}.gguf"
                gs._write(alt, core, [alternate[name]], slot, copy_kv=False, split_count=self.count)
                self.alternate[name] = (slot, alt)

    def link(self, destination, changes):
        destination.mkdir()
        sources = self.base.copy()
        for name in changes:
            slot, path = self.alternate[name]
            sources[slot] = path
        for slot, path in enumerate(sources):
            os.link(path, split_path(destination, slot, self.count))
        return split_path(destination, 0, self.count)


def raw_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def score(args, model, label, work):
    logits = work / f"{label}.logits"
    log = args.out.parent / f"{args.out.stem}-{label}.log"
    cmd = [str(args.perplexity), "-m", str(model), "-f", str(args.corpus), "-ngl", "0",
           "--no-warmup", "--no-repack", "-c", str(args.context), "-b", str(args.context), "-ub", str(args.context),
           "-t", str(args.threads), "-tb", str(args.threads), "--chunks", "1",
           "--kl-divergence-base", str(logits)]
    with log.open("wb") as f:
        _, wall = timed(subprocess.run, cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    # A complete _logits_ file holds the token IDs and a row of compressed logits for
    # each scored position. A zero exit alone is insufficient for this scorer.
    with logits.open("rb") as f:
        magic, ctx, vocab, chunks = struct.unpack("<8sIII", f.read(20))
    expected = 20 + ctx * 4 + (ctx - 1 - ctx // 2) * (2 * ((vocab + 1) // 2) + 4) * 2
    if magic != b"_logits_" or chunks != 1 or ctx != args.context or logits.stat().st_size != expected:
        raise ValueError(f"incomplete scorer output: {label}, {logits.stat().st_size} bytes")
    return dict(wall_s=wall, compressed_logits_sha256=raw_digest(logits), bytes=expected,
                scored_positions=ctx - 1 - ctx // 2, vocab=vocab)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("base", "donor", "ple", "perplexity", "corpus", "work", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--tensor", help="expert projection to replace (default: first different target down type)")
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    core, donor, ple_reader = [gs.gguf.GGUFReader(str(p)) for p in (args.base, args.donor, args.ple)]
    ple, = ple_reader.tensors
    if ple.name != gs.PLE_TENSOR or any(t.name == ple.name for t in core.tensors):
        raise ValueError("expected a core shard and its separate PLE shard")
    if len({r.endianess for r in (core, donor, ple_reader)}) != 1:
        raise ValueError("source GGUF byte orders differ")
    choices = {t.name: t for t in donor.tensors if gs.is_expert(t.name)}
    if args.tensor:
        name = args.tensor
    else:
        name = next(t.name for t in core.tensors if t.name.endswith(".ffn_down_exps.weight")
                    and t.name in choices and t.tensor_type != choices[t.name].tensor_type)
    source = next(t for t in core.tensors if t.name == name)
    alt = choices[name]
    if tuple(source.shape) != tuple(alt.shape):
        raise ValueError(f"shape mismatch for {name}")
    output = dict(base=str(args.base), donor=str(args.donor), ple=str(args.ple), changed=name,
                  base_type=gs.level_name(source), donor_type=gs.level_name(alt),
                  corpus_sha256=raw_digest(args.corpus), scorer_sha256=raw_digest(args.perplexity),
                  results={})
    # The TemporaryDirectory owns every generated artifact. Source files are immutable.
    with tempfile.TemporaryDirectory(dir=args.work, prefix="expert-bank-") as tmp:
        root = Path(tmp)
        bank, output["bank_setup_s"] = timed(TensorBank, root / "bank", core, ple, {name: alt})
        output["bank_setup_bytes"] = sum(p.stat().st_size for p in (root / "bank").iterdir())
        output["shards_per_candidate"] = bank.count
        print(f'bank ready: {bank.count} shards in {output["bank_setup_s"]:.2f}s', flush=True)
        pairs = {}
        for label, changes in (("original", []), ("changed", [name])):
            path = root / f"reference-{label}"
            path.mkdir()
            ref = split_path(path, 0, 2)
            # Rebuild both controls as native scorer splits. The deployment core
            # can omit split.tensors.count to pair with more than one PLE header.
            tensors = [alt if changes and t.name == name else t for t in core.tensors]
            _, write_s = timed(gs._write, ref, core, tensors, 0)
            output.setdefault("contiguous_candidate_s", {})[label] = write_s
            output.setdefault("contiguous_candidate_bytes", {})[label] = ref.stat().st_size
            os.link(args.ple, split_path(path, 1, 2))
            linked, elapsed = timed(bank.link, root / f"links-{label}", changes)
            output.setdefault("linked_candidate_s", {})[label] = elapsed
            pairs[label] = {"reference": ref, "linked": linked}
        output["linked_new_payload_bytes"] = 0
        for label, layouts in pairs.items():
            results = output["results"][label] = {}
            for layout, path in layouts.items():
                results[layout] = score(args, path, f"{label}-{layout}", root)
                print(f'{label} {layout}: {results[layout]}', flush=True)
            if results["reference"]["compressed_logits_sha256"] != results["linked"]["compressed_logits_sha256"]:
                raise ValueError(f"mismatched scorer outputs for {label}")
        if output["results"]["original"]["linked"]["compressed_logits_sha256"] == output["results"]["changed"]["linked"]["compressed_logits_sha256"]:
            raise ValueError("the changed expert did not affect the scorer output")
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

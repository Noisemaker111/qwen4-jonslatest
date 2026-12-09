"""Replay Q8 headers, routing and PLE addressing on CPU. --proof opts into a guarded GPU measurement."""

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from multichat_model import EPROF, cache_set, expected_union, load_profile, pick_probs


def proof(args, model):
    from ab_unified_poly import LOGS, POLY_EXE, build_arm_command, make_run_id, run_arm
    from decode_probe import LATEST_ENV
    from telemetry import push_run

    arm, profile = args.proof, args.profile
    binary = str(args.binary.resolve()) if args.binary else POLY_EXE
    drafter = ROOT / "models/dflash2-obl"
    fixture = LOGS / "obl-iq4-prefill-request.json"
    inputs = [model, profile, fixture, Path(binary)]
    if arm.startswith("df2"):
        inputs += [drafter / "config.json", drafter / "model.safetensors"]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    label = f"q8-{arm}"
    run_id = make_run_id()
    out_dir = LOGS / "q8_residency"
    isolated_profile = out_dir / f"{run_id}.eprof"
    mib = 0 if arm.endswith("zero") else args.ram_mib
    extra = ["--ram-experts-mib", str(mib)]
    env = dict(LATEST_ENV, STRATA_LOAD_PROFILE="1")
    if arm.startswith("df2"):
        extra.extend(["--dflash2", str(drafter), "--window", "8"])
        env.update(STRATA_POLY_DF2_QUANT="q4_0", STRATA_POLY_DF2_CB_Q4="1")
    if arm.endswith("locked"):
        extra.append("--lock-experts")
    if args.plan_only:
        print(json.dumps(dict(command=build_arm_command(2048, model, str(isolated_profile), binary, extra),
                              environment=env, profile_seed=str(profile), fixture=str(fixture)), indent=2))
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(profile, isolated_profile)
    seed_sha = hashlib.sha256(isolated_profile.read_bytes()).hexdigest()
    result = run_arm(label, 2048, env, model, str(isolated_profile), binary=binary, run_id=run_id,
                     batch_id=args.batch_id, log_dir=out_dir, extra_args=tuple(extra),
                     control_arm="q8-mtp-zero", capture_traffic=True)
    good = result.get("correct") and not result.get("error") and not result.get("guard_abort")
    artifact = out_dir / result["record_file"]
    result["profile_seed_sha256"] = seed_sha
    artifact.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(artifact=str(artifact), decode_tps=result.get("decode_tps"),
                          min_free_ram_gib=result.get("min_free_ram_gib"), correct=result.get("correct"),
                          error=result.get("error") or result.get("guard_abort"))), flush=True)
    push_run(dict(run_id=run_id, ts_ms=int(time.time()*1000), host="pc", kind="bench",
                  model_id="OBLITERATED-Q8_0-Q8PLE", stage=label, status="completed" if good else "failed",
                  decode_tps=result.get("decode_tps"), prefill_tps=result.get("prefill_tps"),
                  artifact_path=str(artifact), payload_json=json.dumps(result)))
    if not good:
        raise SystemExit(1)


def ple_footprint(tokens, fields, table):
    """Reproduce Qwen4::prepare_ple text hashing, including the EOS history boundary."""
    def meta(name):
        return fields[f"qwen4exp.ple.{name}"].contents()

    eos = meta("eos_token_id")
    grams = meta("ngram_size")
    heads = meta("heads_per_ngram")
    offsets = meta("head_offsets")
    sizes = meta("head_vocab_sizes")
    multipliers = np.asarray(meta("layer_multipliers"), dtype=np.uint64)
    ids = np.asarray(tokens, dtype=np.uint64)
    history = np.pad(ids, (grams - 1, 0), constant_values=eos)
    cut = np.zeros(ids.size, dtype=bool)
    mixed = ids * multipliers[0]
    row_bytes = int(table.n_bytes) // int(table.shape[1])
    page_size = 4096
    page_origin = int(table.data_offset) % page_size
    total_pages = math.ceil((page_origin + int(table.n_bytes)) / page_size)
    pages = np.zeros(total_pages, dtype=bool)
    distinct_rows = 0
    for lag in range(1, grams):
        start = grams - 1 - lag
        prev = history[start:start + len(ids)]
        cut |= prev == eos
        mixed ^= np.where(cut, np.uint64(eos), prev) * multipliers[lag]
        for h in range((lag - 1) * heads, lag * heads):
            rows = np.unique(mixed % np.uint64(sizes[h])) + np.uint64(offsets[h])
            distinct_rows += len(rows)  # GGUF head ranges are disjoint
            addr = rows * row_bytes + page_origin
            pages[addr // page_size] = True
            pages[(addr + row_bytes - 1) // page_size] = True
    # A storage read can bring in multiple mapped pages. Count distinct aligned
    # fetches at several sizes, clipping the last fetch to the file's page span.
    touched = np.flatnonzero(pages)
    page_base = int(table.data_offset) // page_size
    end = page_base + total_pages
    reads = {}
    for width in (1, 4, 16, 256):
        starts = np.unique((touched + page_base) // width) * width
        fetched = np.minimum(starts + width, end) - np.maximum(starts, page_base)
        reads[f"{width * page_size // 1024}KiB"] = dict(requests=len(starts), bytes=int(fetched.sum()) * page_size)
    return dict(tokens=len(ids), distinct_rows=distinct_rows, row_bytes=row_bytes,
                row_payload_bytes=distinct_rows * row_bytes, touched_pages=int(pages.sum()),
                page_bytes=int(pages.sum()) * page_size, table_pages=total_pages,
                table_bytes=int(table.n_bytes), aligned_fetches=reads)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", type=Path, default=EPROF)
    ap.add_argument("--proof", choices=["mtp-zero", "df2-zero", "df2-mapped", "df2-locked"],
                    help="Run one process-cold Q8 arm on the 3070 with the existing lock, guard and telemetry")
    ap.add_argument("--plan-only", action="store_true", help="Show the selected proof command without running it")
    ap.add_argument("--binary", type=Path, help="PolyStrata executable for a proof (defaults to the unified engine)")
    ap.add_argument("--batch-id", help="Give related arms the same ID for same-batch token comparisons")
    ap.add_argument("--ram-mib", type=int, default=-1,
                    help="Expert RAM request for mapped/locked proofs (-1 for all, capped by engine and guard)")
    ap.add_argument("--vram-experts", type=int, nargs="+", default=[432, 681])
    ap.add_argument("--ddr-gb-s", type=float, default=45.0,
                    help="Effective decimal GB/s for the host-read scenarios")
    ap.add_argument("--prompt", type=Path, nargs="+", default=[
        ROOT / "bench/logs" / f"obl-iq4-{size}-request.json" for size in ("prefill", "64k", "256k")])
    args = ap.parse_args()
    if not math.isfinite(args.ddr_gb_s) or args.ddr_gb_s <= 0:
        ap.error("--ddr-gb-s must be finite and positive")
    if args.ram_mib < -1 or (args.ram_mib != -1 and args.proof not in ("df2-mapped", "df2-locked")):
        ap.error("--ram-mib requires a mapped or locked proof and a value of -1 or greater")
    model = ROOT / "models/qwen4-obliterated/Q8_0-Q8PLE"
    first, second = sorted(model.glob("*.gguf"))
    if args.proof:
        return proof(args, first)
    if args.plan_only:
        ap.error("--plan-only requires --proof")
    core, ple = gguf.GGUFReader(str(first)), gguf.GGUFReader(str(second))
    fields = core.fields
    blocks = int(fields["qwen4exp.block_count"].contents()) - 1  # DFlash2 replaces the embedded head
    experts = int(fields["qwen4exp.expert_count"].contents())
    used = int(fields["qwen4exp.expert_used_count"].contents())
    target = [t for t in core.tensors if not t.name.startswith(f"blk.{blocks}.")]
    routed_bytes = sum(t.n_bytes for t in target if "_exps." in t.name)
    expert_bytes = routed_bytes // (experts * blocks)
    dense_bytes = sum(t.n_bytes for t in target if "_exps." not in t.name and t.name != "token_embd.weight")
    # Mandatory linear projections in the 40 target blocks. Omit the PLE, convolutions,
    # attention score products, output head and the non-matrix work for this compute floor.
    dense_macs = sum(math.prod(map(int, t.shape)) for t in target
                     if t.name.startswith("blk.") and len(t.shape) == 2
                     and ".ple_" not in t.name and "conv1d" not in t.name)
    expert_macs = sum(math.prod(map(int, t.shape[:2])) * used for t in target if "_exps." in t.name)
    table, = [t for t in ple.tensors if t.name == "per_layer_token_embd.weight"]
    counts = load_profile(args.profile, blocks, experts)
    probs = pick_probs(counts, used)
    if any(not math.isclose(sum(row), used) for row in probs):
        raise ValueError("routing profile does not represent a full top-k probability mass in every layer")
    al = json.loads((ROOT / "models/dflash2-obl/results.json").read_text())["best_metrics"]["mean_al"]
    out = dict(profile=args.profile.name, profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
               layers=blocks, experts_per_layer=experts, picks_per_layer=used,
               expert_bytes=expert_bytes, routed_bytes=routed_bytes, target_dense_bytes=dense_bytes,
               recalled_tokens_per_block_offline=al,
               prefill_projection_macs_per_token=dense_macs + expert_macs,
               gguf_context=int(fields["qwen4exp.context_length"].contents()),
               ddr_gb_s_assumed=args.ddr_gb_s, routing=[], prompts={})
    for k in args.vram_experts:
        if not 0 <= k <= experts * blocks:
            ap.error("--vram-experts must be between zero and the target's expert count")
        hot = cache_set(probs, k)
        _, one, _, _ = expected_union(probs, 1, hot)
        _, eight, _, _ = expected_union(probs, 8, hot)
        out["routing"].append(dict(vram_experts=k, host_weight_gib=(routed_bytes-k*expert_bytes)/2**30,
            static_hot_pick_pct=100*(1-one/(used*blocks)),
            host_gb_one_row=one*expert_bytes/1e9, host_gb_eight_independent=eight*expert_bytes/1e9,
            ddr_only_tok_s_identical_routes=args.ddr_gb_s*1e9*al/(one*expert_bytes) if one else None,
            ddr_only_tok_s_independent_routes=args.ddr_gb_s*1e9*al/(eight*expert_bytes) if eight else None))
    for path in args.prompt:
        out["prompts"][str(path.name)] = ple_footprint(json.loads(path.read_text())["tokens"], fields, table)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

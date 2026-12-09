"""Long-context DECODE quality gate: prefills a long prompt (>4K tokens), then evaluates the tail
one token at a time (`--chunk-size 1`, the real decode path) through `poly_logits_dump` under
different KV / attention modes (exact dense FP16, native QSA FP16/Q8_0, BasinKV 4K/8K/16K).

Reports true-next-token NLL, perplexity, top-1 accuracy, and full-vocabulary KLD vs the first arm
(exact dense FP16 by default) plus vs native QSA. On the 3070 it runs inside `compute run --need rtx3070` (bench/engine_proc.py).
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "tools")]
from engine_proc import Peaks, require_rtx3070, rtx3070_lease, stop_server  # noqa: E402
import latest_engine  # noqa: E402

VOCAB = 248320
CUDA_BIN = os.path.join(os.environ.get("LOCALAPPDATA", ""), "q4cuda", "Library", "bin")

def default_arms() -> list[tuple[str, list[str]]]:
    return [
        ("dense_fp16", latest_engine.basinkv_flags(16384)),
        ("qsa_fp16",   ["--kv", "fp16"]),
        ("qsa_q8",     ["--kv", "q8_0"]),
        ("basin_4k",   latest_engine.basinkv_flags(4096)),
        ("basin_8k",   latest_engine.basinkv_flags(8192)),
    ]


def logp(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def load_ids(source: str, max_tokens: int) -> list[int]:
    if source == "fixture":
        ids = json.loads((ROOT / "bench/logs/obl-iq4-prefill-request.json").read_text(encoding="utf-8"))["tokens"]
    elif source == "kld_corpus":
        with open(ROOT / "bench/logs/q8_base_local.kld", "rb") as f:
            f.read(8)
            n_ctx, _, n_chunk = struct.unpack("<3i", f.read(12))
            ids = list(np.frombuffer(f.read(4 * n_ctx * n_chunk), np.int32).tolist())
    else:
        ids = json.loads(Path(source).read_text(encoding="utf-8"))["tokens"]
    return ids[:max_tokens] if max_tokens > 0 else ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", default=str(ROOT / "research/external/PolyStrata/engine/build/poly_logits_dump.exe"))
    ap.add_argument("--source", default="fixture", help="fixture | kld_corpus | path/to/tokens.json")
    ap.add_argument("--max-tokens", type=int, default=0, help="truncate input to N tokens (0 = all)")
    ap.add_argument("--decode-rows", type=int, default=512, help="number of tail tokens evaluated one-by-one")
    ap.add_argument("--gpu-experts", type=int, default=800, help="frozen VRAM expert count across all arms")
    ap.add_argument("--arm", action="append", help="override arms: NAME=flag1 flag2 ...")
    a = ap.parse_args()

    dump = os.path.abspath(a.dump)
    ids = load_ids(a.source, a.max_tokens)
    n_tot = len(ids)
    if n_tot <= a.decode_rows + 1:
        raise SystemExit(f"input too short ({n_tot}) for --decode-rows {a.decode_rows}")
    eval_from = n_tot - a.decode_rows
    max_ctx = max(16384, ((n_tot + 255) // 256) * 256 + 256)
    model = latest_engine.flag_value(latest_engine.args(), "--model")

    arms = [(s.split("=", 1)[0], s.split("=", 1)[1].split()) for s in a.arm] if a.arm else default_arms()
    work = ROOT / "bench/logs/long_decode_kld" / f"{a.source}-{time.strftime('%Y%m%d-%H%M%S')}"
    work.mkdir(parents=True)
    np.asarray(ids, np.int32).tofile(work / "tokens.bin")

    print(f"source={a.source} total_tokens={n_tot} prefill={eval_from} decode_1by1={a.decode_rows} max_ctx={max_ctx}", flush=True)
    ref_lps: dict[str, np.ndarray] = {}
    out: dict[str, dict] = {}
    nxt = np.asarray(ids[eval_from + 1:])  # row j predicts ids[eval_from + j + 1]

    for name, flags in arms:
        d = work / name
        d.mkdir()
        env = os.environ.copy()
        env["PATH"] = f"{os.path.dirname(dump)}{os.pathsep}{CUDA_BIN}{os.pathsep}{env['PATH']}"
        cmd = [
            dump, model,
            "--tokens-bin", str(work / "tokens.bin"),
            "--eval-from", str(eval_from),
            "--eval-count", str(a.decode_rows),
            "--chunk-size", "1",
            "--prompt-batch", "2048",
            "--max-context", str(max_ctx),
            "--format", "raw",
            "--vocab", str(VOCAB),
            "--freeze-experts",
            "--gpu-experts", str(a.gpu_experts),
            "--threads", "12",
            "--ram-experts-mib", "16384",
            "--out", str(d),
            *flags,
        ]
        require_rtx3070("long_decode_kld")
        t0 = time.perf_counter()
        with (d / "log.txt").open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            wd = Peaks(proc)
            try:
                proc.wait()
            finally:
                wd.stop()
                stop_server(proc)
        wall_s = round(time.perf_counter() - t0, 2)
        if proc.returncode != 0 or wd.reason:
            tail = (d / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            raise SystemExit(f"{name}: rc={proc.returncode} guard={wd.reason}\n" + "\n".join(tail))

        raw_path = d / "prompt_logits.f32"
        lp = logp(np.fromfile(raw_path, np.float32).reshape(-1, VOCAB)[-a.decode_rows:])
        raw_path.unlink()

        nll = float(-lp[np.arange(len(nxt)), nxt].mean())
        r = {
            "nll": round(nll, 5),
            "ppl": round(float(np.exp(nll)), 4),
            "top1_next_pct": round(float(100.0 * (lp[:len(nxt)].argmax(1) == nxt).mean()), 2),
            "wall_s": wall_s,
            "peak_vram_mib": wd.peak_vram_mib,
        }
        for ref_name, ref_lp in ref_lps.items():
            kl = (np.exp(ref_lp) * (ref_lp - lp)).sum(axis=1)
            r[f"kld_vs_{ref_name}"] = round(float(kl.mean()), 5)
            r[f"kld_p95_vs_{ref_name}"] = round(float(np.percentile(kl, 95)), 5)
            r[f"same_top1_vs_{ref_name}_pct"] = round(float(100.0 * (ref_lp.argmax(1) == lp.argmax(1)).mean()), 2)
        if name in ("dense_fp16", "qsa_fp16") or not ref_lps:
            ref_lps[name] = lp
        out[name] = r
        print(f"  {name:<12} {json.dumps(r)}", flush=True)

    summary = {"source": a.source, "total_tokens": n_tot, "eval_from": eval_from, "decode_rows": a.decode_rows, "result": out}
    (work / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {work / 'result.json'}", flush=True)
    return 0


if __name__ == "__main__":
    with rtx3070_lease(os.environ.get("GPU_LOCK_OWNER", "long_decode_kld")):
        sys.exit(main())

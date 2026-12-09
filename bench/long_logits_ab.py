"""How far an engine switch moves the model's next-token distribution deep in a long prompt, where the 32 x 512 KLD
corpus never reaches (BasinKV pieces, staged attention past 4K): poly_logits_dump reads the 14.8K fixture once per
arm and the last --rows positions' full-vocabulary logits are compared with the first arm's.

  python bench/long_logits_ab.py --dump <poly_logits_dump.exe> --arm base= --arm pieces=STRATA_FATTN_PIECES=1 [--rows 512]

Prints KLD(first || arm), same top-1 % and max |dlogp| per arm.  The first arm is listed twice (`base`, `base2`) to
show the run-to-run floor.  On the 3070 it runs inside `compute run --need rtx3070` (bench/engine_proc.py).
"""
import argparse
import json
import os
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


def logp(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--arm", action="append", required=True, help="NAME=K=V,K=V (empty after = for none)")
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--kld-base", help="read the tokens of this llama.cpp KLD base file's chunks, back to back, "
                    "instead of the 14.8K fixture (plain text: the fixture's code and JSON are hard to predict)")
    ap.add_argument("--prompt-tokens", type=int, default=0, help="only the fixture's first N tokens (default all)")
    ap.add_argument("--extra", default="--kv q8_0 --prompt-batch 2048 --chunk-size 512")
    a = ap.parse_args()
    a.dump = os.path.abspath(a.dump)
    ids = json.loads((ROOT / "bench/logs/obl-iq4-prefill-request.json").read_text(encoding="utf-8"))["tokens"]
    if a.kld_base:
        import struct
        with open(a.kld_base, "rb") as f:
            f.read(8)
            n_ctx, _, n_chunk = struct.unpack("<3i", f.read(12))
            ids = list(np.frombuffer(f.read(4 * n_ctx * n_chunk), np.int32).tolist())
    ids = ids[:a.prompt_tokens] if a.prompt_tokens else ids
    model = latest_engine.flag_value(latest_engine.args(), "--model")
    work = ROOT / "bench/logs/long_logits_ab" / time.strftime("%Y%m%d-%H%M%S")
    work.mkdir(parents=True)
    np.asarray(ids, np.int32).tofile(work / "tokens.bin")
    arms = [x.split("=", 1) for x in a.arm]
    arms.insert(1, [arms[0][0] + "2", arms[0][1]])
    ref, out = None, {}
    for name, envs in arms:
        d = work / name
        d.mkdir()
        env = os.environ.copy()
        env["PATH"] = f"{os.path.dirname(os.path.abspath(a.dump))}{os.pathsep}{CUDA_BIN}{os.pathsep}{env['PATH']}"
        env.update(kv.split("=", 1) for kv in envs.split(",") if kv)
        cmd = [a.dump, model, "--tokens-bin", str(work / "tokens.bin"), "--eval-from", str(len(ids) - a.rows),
               "--eval-count", str(a.rows), "--format", "raw", "--vocab", str(VOCAB), "--max-context", str(max(16384, len(ids) + 256)),
               "--out", str(d), *a.extra.split()]
        require_rtx3070("long_logits_ab")
        with (d / "log.txt").open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            wd = Peaks(proc)
            try:
                proc.wait()
            finally:
                wd.stop()
                stop_server(proc)
        if proc.returncode != 0 or wd.reason:
            raise SystemExit(f"{name}: rc {proc.returncode} guard {wd.reason}, see {d / 'log.txt'}")
        lp = logp(np.fromfile(d / "prompt_logits.f32", np.float32).reshape(-1, VOCAB)[-a.rows:])
        (d / "prompt_logits.f32").unlink()   # 0.5 GB an arm
        nxt = np.asarray(ids[len(ids) - a.rows + 1:])   # row j predicts the token after position eval_from + j
        r = {"nll": float(-lp[np.arange(len(nxt)), nxt].mean()),
             "top1_hits_pct": float(100 * (lp[:len(nxt)].argmax(1) == nxt).mean())}
        if ref is None:
            ref = lp
            out[name] = r
            print(name, json.dumps(r), flush=True)
            continue
        kl = (np.exp(ref) * (ref - lp)).sum(axis=1)
        r |= {"kld": float(kl.mean()), "kld_max": float(kl.max()),
             "same_top1_pct": float(100 * (ref.argmax(1) == lp.argmax(1)).mean()),
             "max_abs_dlogp_top": float(np.abs(ref - lp)[np.arange(len(ref)), ref.argmax(1)].max())}
        out[name] = r
        print(name, json.dumps(r), flush=True)
    (work / "result.json").write_text(json.dumps({"arms": a.arm, "rows": a.rows, "result": out}, indent=1))
    print(f"wrote {work / 'result.json'}")
    return 0


if __name__ == "__main__":
    with rtx3070_lease(os.environ.get("GPU_LOCK_OWNER", "long_logits_ab")):
        sys.exit(main())

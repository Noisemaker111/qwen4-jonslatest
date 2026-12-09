"""
Tests E5 (Looped Qwen4 + LoopCD-Hidden) and E7 (Prefill-Only Looping) directly on our
custom-built PolyStrata engine (research/external/PolyStrata/engine/build/strata-poly.exe)
with 4-bit OBLITERATUS on latest's args and env (tools/latest_engine.py), inside `compute run --need rtx3070` (bench/engine_proc.py).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools/venv/Lib/site-packages"))

from compare_prefill import poly_chat, LOGS
from engine_proc import Peaks, require_rtx3070, stop_server
from scratch_profile import with_scratch_eprof
sys.path.insert(0, str(ROOT / "tools"))
import latest_engine  # noqa: E402

POLY_EXE = str(ROOT / "research/external/PolyStrata/engine/build/strata-poly.exe")
CUDA_BIN = os.path.join(os.environ.get("LOCALAPPDATA", ""), "q4cuda", "Library", "bin")
MODEL = ROOT / "models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
LOOP_BIN = str(ROOT / "models/looped-qwen4/loop_t2_prefolded.bin")


def run_15k(name: str, env_extra: dict, prompt_batch: int = 1024):
    fixture = LOGS / "obl-iq4-prefill-request.json"
    prompt = json.loads(fixture.read_text(encoding="utf-8"))
    body, tokens = prompt["body"], prompt["tokens"]
    # latest's exact launch (tools/latest_engine.py), one request at a time, this arm's --prompt-batch
    cmd = latest_engine.command(POLY_EXE, model=MODEL, solo=True, extra=["--prompt-batch", str(prompt_batch)])
    cmd = [cmd[0]] + with_scratch_eprof(cmd[1:])
    env = os.environ.copy()
    env["PATH"] = f"{os.path.dirname(POLY_EXE)}{os.pathsep}{CUDA_BIN}{os.pathsep}{env.get('PATH', '')}"
    env.update({**latest_engine.env(), **env_extra})
    require_rtx3070("test_poly_loop")
    start = perf_counter()
    log_dir = LOGS / "frontier"
    log_dir.mkdir(parents=True, exist_ok=True)
    logp = log_dir / f"poly-e5-{name}.log"
    with logp.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
            text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW,
        )
        wd = Peaks(proc)
        try:
            res = poly_chat(proc, tokens, MODEL, body["chat_template_kwargs"]["enable_thinking"])
            res["ready_s"] = round(perf_counter() - start - res["wall_s"], 3)
        except Exception as e:
            res = {"error": wd.reason or str(e), "correct": False}
        finally:
            wd.stop()
            stop_server(proc)
    out = {"name": name, "env": env_extra, **{k: v for k, v in res.items() if k != "answer"}}
    (log_dir / f"poly-e5-{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["base_t1", "loop_t2", "loop_t2_cd015", "loop_prefill_only"])
    ap.add_argument("--prompt-batch", type=int, default=1024)
    args = ap.parse_args()

    arm_envs = {
        "base_t1": {},
        "loop_t2": {"STRATA_Q4_LOOP_BIN": LOOP_BIN, "STRATA_Q4_LOOP_PASSES": "2"},
        "loop_t2_cd015": {"STRATA_Q4_LOOP_BIN": LOOP_BIN, "STRATA_Q4_LOOP_PASSES": "2", "STRATA_Q4_LOOP_CD_W": "0.15"},
        "loop_t2_cd020": {"STRATA_Q4_LOOP_BIN": LOOP_BIN, "STRATA_Q4_LOOP_PASSES": "2", "STRATA_Q4_LOOP_CD_W": "0.20"},
        "loop_prefill_only": {"STRATA_Q4_LOOP_BIN": LOOP_BIN, "STRATA_Q4_LOOP_PASSES": "2", "STRATA_Q4_LOOP_PREFILL_ONLY": "1"},
    }
    for arm in args.arms:
        run_15k(arm, arm_envs[arm], prompt_batch=args.prompt_batch)


if __name__ == "__main__":
    main()

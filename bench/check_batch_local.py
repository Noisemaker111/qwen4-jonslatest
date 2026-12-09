"""strata-poly --check-batch on the 3070: K prompts answered alone, then together in Engine::step(), and the
engine's own count of how many tokens of each match its solo greedy answer.  Runs latest's model and flags (gateway
config), pinned so two runs agree (--expert-swaps 0 --cpu-share 0, STRATA_SPEC_FIXED), inside `compute run --need rtx3070`
(each engine under bench/engine_proc.py).

  python bench/check_batch_local.py --bin <strata-poly.exe> --k 2,3,4 [--batch-mtp] [--max-new 64] [--stagger] [--live]

--live drops the pinning: the gateway's own placement (expert swaps, CPU share), for speed, where text may differ.

Prints one JSON line a K: all_match, guesses right/offered, tok/s together, the steps' VRAM share.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools"))
from scratch_profile import scratch_eprof  # noqa: E402
import latest_engine  # noqa: E402

PINNED_ARGS = ["--expert-swaps", "0", "--cpu-share", "0"]
PINNED_ENV = {"STRATA_SPEC_FIXED": "1", "STRATA_SPEC_FIXED_TABLE": "14,16,18,20,22,24,26,28"}
SEQ = re.compile(r"check-batch: sequence (\d+): the first (\d+) of (\d+) tokens as on its own")
TPS = re.compile(r"check-batch: .*?\(([\d.]+) tok/s together\)")
MTP = re.compile(r"check-batch: --batch-mtp: (\d+) steps, (\d+) of (\d+) guesses right")
VRAM = re.compile(r"check-batch: steps: experts from VRAM ([\d.]+)%.*CPU experts ([\d.]+) ms/step")


def engine_args(k: int, eprof: Path, live: bool, without: tuple[str, ...] = ()) -> list[str]:
    """Latest's args (tools/latest_engine.py) as one --check-batch run: no --serve, a short context per sequence (as
    the cloud check), k slots, a scratch profile, and unless `live` a placement that repeats."""
    return latest_engine.command(
        "", expert_profile=eprof, without=("--serve", *without),
        extra=["--max-context", "8192", "--batch", str(max(k, 3))] + ([] if live else PINNED_ARGS))[1:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--k", default="2,3")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--prompt-tokens", type=int, default=600)
    ap.add_argument("--batch-mtp", action="store_true")
    ap.add_argument("--stagger", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--extra", default="", help="more engine args, space separated")
    ap.add_argument("--without", action="append", default=[], help="drop one of latest's flags, e.g. --without=--basinkv (repeatable)")
    ap.add_argument("--log-dir", default=str(ROOT / "bench/logs/check_batch"))
    a = ap.parse_args()
    from poly_bench import check_gateway_idle, make_prompt_tokens   # poly_bench --chats' chat 0: a question with a long answer
    cfg_args = latest_engine.args()
    ids = make_prompt_tokens(Path(cfg_args[cfg_args.index("--model") + 1]), a.prompt_tokens, variant=0)
    logs = Path(a.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    tok_file = logs / "prompt_tokens.txt"   # strata-poly --tokens @FILE: a long prompt outgrows Windows' 32K command line
    tok_file.write_text(",".join(map(str, ids)), encoding="utf-8")
    rc_all = 0
    for k in [int(x) for x in a.k.split(",")]:
        eprof = scratch_eprof(cfg_args[cfg_args.index("--expert-profile") + 1], f"cb{k}")
        cmd = [a.bin] + engine_args(k, eprof, a.live, tuple(a.without)) + (["--batch-mtp"] if a.batch_mtp else []) + a.extra.split() + [
            "--tokens", f"@{tok_file}", "--check-batch", str(k), "--max-new", str(a.max_new)]
        if a.stagger:
            cmd.append("--check-stagger")
        tag = f"{Path(a.bin).parent.parent.parent.name}_k{k}{'_mtp' if a.batch_mtp else ''}{'_live' if a.live else ''}"
        log = logs / f"{tag}.log"
        check_gateway_idle()   # an idle gateway unloads its engine; a live chat stops the check
        with log.open("w") as lf:
            rc = subprocess.run([sys.executable, str(ROOT / "bench/engine_proc.py"), "--"]
                                + cmd, stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, **latest_engine.env(), **({} if a.live else PINNED_ENV)}).returncode
        text = log.read_text(errors="replace")
        seqs = [{"seq": int(s), "same": int(m), "of": int(n)} for s, m, n in SEQ.findall(text)]
        mtp, tps, vr = MTP.search(text), TPS.search(text), VRAM.search(text)
        r = {"k": k, "batch_mtp": a.batch_mtp, "rc": rc, "seqs": seqs,
             "all_match": bool(seqs) and all(s["same"] == s["of"] for s in seqs),
             "tok_s_together": float(tps.group(1)) if tps else None,
             "mtp_steps": int(mtp.group(1)) if mtp else None,
             "guesses_right": f"{mtp.group(2)}/{mtp.group(3)}" if mtp else None,
             "vram_pct": float(vr.group(1)) if vr else None, "cpu_ms_step": float(vr.group(2)) if vr else None,
             "log": str(log)}
        print(json.dumps(r), flush=True)
        rc_all |= 0 if r["all_match"] and rc == 0 else 1
    return rc_all


if __name__ == "__main__":
    sys.exit(main())

"""Decode speed of strata-poly binaries on the same answer: each arm reads the same prompt and is made to write the
same tokens (--follow), so their speeds compare even when float order (the card/CPU expert split) would change the
greedy text.  Arms run one after another, each cold, each from the same copy of the expert profile.

  python bench/follow_ab.py --from bench/logs/decode_probe/ab2-base-....json --arm base=<exe> --arm new=<exe>
         [--turn 2] [--repeat 2] [--extra "--window 4"] [--arm-extra "new=--ram-experts-mib -1"]
         [--arm-without new=--basinkv ...]   (drops one of latest's flags and its value for that arm)
         [--model <other.gguf> --extra "--dflash2 <dir> --window 8"]

--model runs another GGUF of the same tokenizer in latest's place, without latest's expert profile; --profile P gives
it (or latest) that expert profile instead (a copy per run, as latest's).  With STRATA_DECODE_PROFILE=1 in --env, each
run also records the engine's DPROF / DPROF_CPU lines (where the answer's time went).

The prompt is the probe's turn (the fixture, plus for turn 2 the first answer and decode_probe.TURN2_TEXT) and the
answer is that turn's tokens.  Writes bench/logs/follow_ab/<time>.json.  On the 3070 it runs inside `compute run --need rtx3070` (bench/engine_proc.py).
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools/venv/Lib/site-packages"))
from engine_proc import Peaks, require_rtx3070, rtx3070_lease, stop_server  # noqa: E402
from decode_probe import CUDA_BIN, LATEST_ENV, LOGS, TURN2_TEXT  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import latest_engine  # noqa: E402

OUT = LOGS / "follow_ab"
STATS = re.compile(r"prompt (\d+) tokens ([\d.]+) tok/s, generated (\d+) tokens ([\d.]+) tok/s \((\w+)\); experts from "
                   r"VRAM ([\d.]+)%, CPU experts ([\d.]+) ms/token, router wait ([\d.]+) ms/token.*?(\d+) of (\d+) "
                   r"guessed tokens right")


def once_cmd(binary, profile, model=None, model_profile=False):
    """Latest's launch (tools/latest_engine.py) as one request: no serve slots, so `--extra "--batch 3"` adds the
    slot count back when an arm should decode the way latest serves a lone chat."""
    if model and model_profile:
        return latest_engine.command(binary, model=model, expert_profile=profile, solo=True, without=("--serve",))
    if model:
        return latest_engine.command(binary, model=model, solo=True, without=("--serve", "--expert-profile"))
    return latest_engine.command(binary, expert_profile=profile, solo=True, without=("--serve",))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", type=Path, required=True)
    ap.add_argument("--arm", action="append", required=True, help="NAME=strata-poly.exe")
    ap.add_argument("--turn", type=int, default=2)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--extra", default="")
    ap.add_argument("--as-served", action="store_true",
                    help="decode with latest's own slot count (its --batch, from checkpoints.json), as the gateway serves a lone chat")
    ap.add_argument("--arm-extra", action="append", default=[], help="NAME=ARGS: flags for that arm alone, after --extra")
    ap.add_argument("--arm-env", action="append", default=[], help="NAME=K=V: environment for that arm alone")
    ap.add_argument("--arm-without", action="append", default=[],
                    help="NAME=--flag: drop one of latest's flags (and its value) for that arm, e.g. new=--basinkv")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--model", default=None, help="another GGUF of the same tokenizer, run without the expert profile")
    ap.add_argument("--profile", default=None, help="the expert profile every arm starts from (default: latest's)")
    a = ap.parse_args()
    if a.as_served:
        a.extra = f"--batch {latest_engine.flag_value(latest_engine.args(), '--batch')} {a.extra}".strip()

    probe = json.loads(a.src.read_text(encoding="utf-8"))
    fixture = json.loads((LOGS / "obl-iq4-prefill-request.json").read_text(encoding="utf-8"))
    ids = list(fixture["tokens"])
    model = latest_engine.flag_value(latest_engine.args(), "--model")
    for t in range(1, a.turn):
        sys.path.insert(0, str(ROOT / "research/external/PolyStrata/terminal/tools"))
        from strata_tokenizer import Tokenizer
        ids = ids + probe["turns"][t - 1]["tokens"] + Tokenizer.from_gguf(model).encode(TURN2_TEXT)
    answer = probe["turns"][a.turn - 1]["tokens"]
    OUT.mkdir(parents=True, exist_ok=True)
    stem = time.strftime("%Y%m%d-%H%M%S")
    work = OUT / stem
    work.mkdir()
    (work / "prompt.ids").write_text(",".join(map(str, ids)), encoding="utf-8")
    (work / "answer.ids").write_text(",".join(map(str, answer)), encoding="utf-8")
    profile0 = work / "profile.eprof"
    shutil.copyfile(a.profile or latest_engine.flag_value(latest_engine.args(), "--expert-profile"), profile0)
    rec = {"from": str(a.src), "turn": a.turn, "prompt_tokens": len(ids), "answer_tokens": len(answer),
           "model": a.model, "profile": a.profile, "extra": a.extra, "arm_extra": a.arm_extra, "arm_without": a.arm_without, "arm_env": a.arm_env, "env": a.env,
           "latest_env": LATEST_ENV, "runs": []}
    arm_extra = dict(kv.split("=", 1) for kv in a.arm_extra)
    arm_without: dict[str, list[str]] = {}
    for kv in a.arm_without:
        n, f = kv.split("=", 1)
        arm_without.setdefault(n, []).append(f)
    for rep in range(a.repeat):
        for arm in a.arm:
            name, binary = arm.split("=", 1)
            binary = str(Path(binary).resolve())   # Popen runs from ROOT and does not search the PATH it is given
            prof = work / f"{name}-{rep}.eprof"
            shutil.copyfile(profile0, prof)   # the engine writes its uses back: every arm starts from the same counts
            cmd = latest_engine.drop(once_cmd(binary, str(prof), a.model, bool(a.profile)), *arm_without.get(name, ())) + ["--tokens", f"@{work / 'prompt.ids'}",
                                                 "--follow", f"@{work / 'answer.ids'}",
                                                 "--max-new", str(len(answer))] + shlex.split(a.extra) \
                + shlex.split(arm_extra.get(name, ""))
            env = os.environ.copy()
            env["PATH"] = f"{os.path.dirname(binary)}{os.pathsep}{CUDA_BIN}{os.pathsep}{env.get('PATH', '')}"
            env.update(LATEST_ENV)
            env.update(kv.split("=", 1) for kv in a.env)
            env.update(kv.split("=", 2)[1:] for kv in a.arm_env if kv.split("=", 1)[0] == name)
            require_rtx3070("follow_ab")
            logp = work / f"{name}-{rep}.log"
            t0 = perf_counter()
            with logp.open("w", encoding="utf-8") as lf:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=lf, text=True,
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                wd = Peaks(proc)
                try:
                    out, _ = proc.communicate()
                finally:
                    wd.stop()
                    stop_server(proc)
            log = logp.read_text(encoding="utf-8", errors="replace")
            m = STATS.search(log)
            got = [int(x) for x in out.strip().split(",") if x.strip()]
            r = {"arm": name, "rep": rep, "binary": binary, "wall_s": round(perf_counter() - t0, 2),
                 "rc": proc.returncode, "same_text": got == answer, "guard": wd.reason, "peak_temp_c": wd.peak_temp}
            if m:
                r.update(prompt_tok_s=float(m[2]), generated=int(m[3]), decode_tok_s=float(m[4]),
                         vram_hit_pct=float(m[6]), cpu_expert_ms_tok=float(m[7]), router_wait_ms_tok=float(m[8]),
                         guessed_right=int(m[9]), guessed=int(m[10]),
                         accept_pct=round(100 * int(m[9]) / int(m[10]), 1) if int(m[10]) else None)
            for tag in ("DPROF", "DPROF_CPU"):
                pm = re.search(rf"^{tag} (\{{.*\}})$", log, re.M)
                if pm:
                    r[tag.lower()] = json.loads(pm[1])
            caches = re.findall(r"expert cache (\d+) -> (\d+) experts", log)
            r["cache_resizes"] = len(caches)
            r["cache_last"] = int(caches[-1][1]) if caches else None
            r["loaded_experts"] = int(re.search(r"(\d+) of \d+ routed experts in VRAM", log)[1]) \
                if re.search(r"(\d+) of \d+ routed experts in VRAM", log) else None
            rec["runs"].append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "binary"}), flush=True)
    (OUT / f"{stem}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"wrote {OUT / (stem + '.json')}")


if __name__ == "__main__":
    with rtx3070_lease(os.environ.get("GPU_LOCK_OWNER", "follow_ab")):
        main()

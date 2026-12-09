"""A/B two strata-poly builds (or env arms) on the 14.8K first read and a --follow turn, arms interleaved.

Each run is engine/bench/prefill_profile.py under bench/engine_proc.py, the whole A/B inside `compute run --need
rtx3070` (one job on the card, yields to a game), the gateway unloaded first. Prints per run: first token, read ms (the engine's own `read N tokens in T ms` line), follow first token, and
whether the greedy tokens match the first arm's.

usage: python bench/prefill_ab.py --arm base=<exe> --arm new=<exe> [--arm-env new=K=V] [--env K=V] [--repeat 2] [--follow 3300]
       [--model <gguf>] [--profile-script <worktree>/engine/bench/prefill_profile.py]
--env applies to every arm (e.g. latest's env from tools/latest_engine.py that prefill_profile.py lacks). Each read row
also gives the host's routing wait, table and launch ms from the read line.
"""
import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "research/external/PolyStrata/engine/bench/prefill_profile.py"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=exe")
    ap.add_argument("--arm-env", action="append", default=[], help="name=K=V")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--follow", type=int, default=3300)
    ap.add_argument("--out", type=Path, default=ROOT / "bench/logs/prefill_ab")
    ap.add_argument("--env", action="append", default=[], help="K=V for every arm")
    ap.add_argument("--model", default="", help="another GGUF (prefill_profile.py --model)")
    ap.add_argument("--profile-script", type=Path, default=PROFILE)
    a = ap.parse_args()
    arms = [x.split("=", 1) for x in a.arm]
    envs: dict[str, list[str]] = {}
    for x in a.arm_env:
        n, kv = x.split("=", 1)
        envs.setdefault(n, []).append(kv)
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11435/v1/unload", method="POST"), timeout=30)
    except Exception:  # noqa: BLE001
        pass
    ref = {}
    rows = []
    for i in range(a.repeat):
        for name, exe in arms:
            out = a.out / f"{name}_{i}.json"
            cmd = [sys.executable, str(ROOT / "bench/engine_proc.py"), "--",
                   sys.executable, str(a.profile_script), "--exe", str(Path(exe).resolve()), "--follow", str(a.follow), "--out", str(out)]
            if a.model:
                cmd[-2:-2] = ["--model", a.model]
            for kv in a.env + envs.get(name, []):
                cmd[-2:-2] = ["--env", kv]
            subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not out.exists():
                print(f"{name} #{i}: no result (refused or crashed)")
                continue
            r = json.loads(out.read_text(encoding="utf-8"))
            log = out.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
            reads = [int(m) for m in re.findall(r"read \d+ tokens in (\d+) ms", log)]
            route = [[float(x) for x in m] for m in re.findall(
                r"waited (\d+) ms for routing, then took (\d+) ms for the experts' tables and (\d+) ms to launch", log)]
            f, g = r.get("first", {}), r.get("follow", {})
            toks = (f.get("tokens", []), g.get("tokens", []))
            ref.setdefault("t", toks)
            same = [sum(x == y for x, y in zip(ref["t"][k], toks[k])) for k in (0, 1)]
            row = {"arm": name, "i": i, "first_s": f.get("first_token_s"), "follow_s": g.get("first_token_s"),
                   "reads_ms": reads, "route_wait_tables_launch_ms": route, "same_tokens": same, "error": r.get("error")}
            rows.append(row)
            print(json.dumps(row))
    (a.out / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# bench/logs/trackf/prof.py - Track F: one guarded 15K decode profile (poly_bench + STRATA_DECODE_PROFILE=1) and a
# one-line summary of where the answer's time went: tok/s, CPU-expert ms and MB a token, live GB/s (whole and inside
# the round of products), workers that joined each round, tokens a round.
#   python bench/logs/trackf/prof.py <label> [--bin EXE] [--dp29g] [--eprof P | --no-eprof] [poly_bench args...]
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
WT_BIN = os.path.join(ROOT, "research/external/PolyStrata/.worktrees/q6-decode-speed/engine/build/strata-poly.exe")
DP = os.path.join(ROOT, "models/qwen4-obliterated/DP-Q6Q8-29G/Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00001-of-00002.gguf")


def main():
    label = sys.argv[1]
    rest = sys.argv[2:]
    args = ["--mode", "full", "--prompt-tokens", "14800", "--max-tokens", "128", "--env", "STRATA_DECODE_PROFILE=1",
            "--keep-log", "--owner", "trackf"]
    if "--bin" not in rest:
        args += ["--bin", WT_BIN]
    if "--dp29g" in rest:
        rest.remove("--dp29g")
        args += ["--model", DP, "--without=--ram-experts-mib", "--extra-arg=--ram-experts-mib", "--extra-arg=30720"]
    out = os.path.join(ROOT, "bench/logs/trackf", label)
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tools/poly_bench.py")] + args + rest,
                       capture_output=True, text=True, cwd=ROOT)
    open(out + ".err", "w").write(p.stderr)
    open(out + ".json", "w").write(p.stdout)
    try:
        j = json.loads(p.stdout)
    except Exception:
        print(label, "FAILED", p.stderr[-2000:])
        return 1
    log = open(j["log_path"], encoding="utf-8", errors="replace").read()
    open(out + ".engine.log", "w", encoding="utf-8").write(log)
    d = json.loads(re.search(r"^DPROF (\{.*\})$", log, re.M).group(1))
    c = re.search(r"^DPROF_CPU (\{.*\})$", log, re.M)
    c = json.loads(c.group(1)) if c else {}
    n = d["produced"]
    s = {
        "label": label,
        "tok_s": round(1000 * n / d["decode_ms"], 1),
        "ms_tok": round(d["decode_ms"] / n, 2),
        "cpu_ms_tok": round(d["cpu_ms"] / n, 2),
        "mb_tok": round(d["cpu_mb"] / n, 1),
        "gbs": round(d["cpu_mb"] / d["cpu_ms"], 1),
        "tok_round": round(n / d["rounds"], 2),
        "win_t": d["win_t"][1:5],
        "eval1_ms": d["eval1_ms"],
        "route_wait_ms_tok": round(d["route_wait_ms"] / n, 2),
        "sha": j.get("token_ids_sha12"),
        "ttft_s": j.get("ttft_s"),
    }
    if c:
        s.update({
            "round_gbs": round(d["cpu_mb"] / c["round_ms"], 1),
            "in_call_ms_tok": round(c["total_ms"] / n, 2),
            "joined": round(c["joined"] / max(c["batches"], 1), 2),
            "sleep_batches": round(c["sleep_batches"] / max(c["batches"], 1), 2),
            "threads": c["threads"],
            "ahead_sent_tok": round(c.get("ahead_sent", 0) / n, 1),
            "swapped_tok": round(c.get("swapped", 0) / n, 1),
            "faults_tok": round(c.get("page_faults", 0) / n, 1),
        })
    m = re.search(r"experts=(\d+) \(", log)
    if m:
        s["vram_experts"] = int(m.group(1))
    print(json.dumps(s))
    with open(os.path.join(ROOT, "bench/logs/trackf/summary.jsonl"), "a") as f:
        f.write(json.dumps(s) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

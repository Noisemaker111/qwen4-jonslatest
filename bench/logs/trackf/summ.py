# bench/logs/trackf/summ.py - Track F: per-arm medians of a follow_ab output (stdout lines or the written json) with
# the DPROF numbers: tok/s, tokens a round, CPU-expert ms and MB a token, live GB/s (whole and in the round), swaps,
# page faults, draft acceptance.   python bench/logs/trackf/summ.py <follow_ab .out or .json>...
import json
import statistics
import sys
from collections import defaultdict


def rows(path):
    txt = open(path, encoding="utf-8").read()
    if txt.lstrip().startswith("{\n") or txt.lstrip().startswith('{"from"'):
        try:
            return json.loads(txt)["runs"]
        except Exception:
            pass
    return [json.loads(l) for l in txt.splitlines() if l.startswith("{")]


def main():
    by = defaultdict(list)
    for p in sys.argv[1:]:
        for r in rows(p):
            d, c = r.get("dprof") or {}, r.get("dprof_cpu") or {}
            n = d.get("produced") or r.get("generated") or 1
            by[r["arm"]].append({
                "tok_s": r.get("decode_tok_s"), "same": r.get("same_text"),
                "tok_round": n / d["rounds"] if d else None,
                "cpu_ms_tok": d["cpu_ms"] / n if d else None,
                "mb_tok": d["cpu_mb"] / n if d else None,
                "gbs": d["cpu_mb"] / d["cpu_ms"] if d else None,
                "round_gbs": d["cpu_mb"] / c["round_ms"] if c.get("round_ms") else None,
                "swaps_tok": c.get("swapped", 0) / n if c else None,
                "faults_tok": c.get("page_faults", 0) / n if c else None,
                "accept": r.get("accept_pct"), "hit": r.get("vram_hit_pct"),
            })
    keys = ["tok_s", "tok_round", "cpu_ms_tok", "mb_tok", "gbs", "round_gbs", "swaps_tok", "faults_tok", "accept", "hit"]
    print("arm    n same " + " ".join(f"{k:>10}" for k in keys))
    for arm, rs in by.items():
        med = []
        for k in keys:
            v = [x[k] for x in rs if x[k] is not None]
            med.append(f"{statistics.median(v):10.2f}" if v else f"{'-':>10}")
        print(f"{arm:6} {len(rs):1d} {all(x['same'] for x in rs)!s:5}" + " ".join(med))
        print("       tok/s each: " + " / ".join(str(x["tok_s"]) for x in rs))


if __name__ == "__main__":
    main()

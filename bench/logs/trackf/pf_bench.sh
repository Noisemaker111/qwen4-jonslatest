#!/bin/bash
# Track F: STRATA_CPU_PREFETCH on the CPU-expert micro-bench (Qwen4 shape, 7 experts a call), interleaved, run under the
# GPU lock so no other job streams experts from RAM meanwhile.  Prints one line per run: mix pf uses us/call GB/s.
B=research/external/PolyStrata/.worktrees/q6-decode-speed/engine/build/moe_uses_bench.exe
# latest's own engine env (STRATA_CPU_NO_X4 among it), from the one source
eval "$(python -c 'import sys; sys.path.insert(0, "tools"); import latest_engine as l; print("\n".join(f"export {k}={v}" for k, v in l.env().items()))')"
for round in 1 2 3 4; do
  for mix in "Q6_K Q8_0" "IQ4_XS Q4_K"; do
    set -- $mix
    for pf in 0 1024 2048; do
      STRATA_CPU_PREFETCH=$pf $B --gu $1 --down $2 --experts 7 --uses 1,2 --pool-mb 2048 --reps 9 | awk -v m="$1/$2" -v pf=$pf '/^ +[0-9]+ \|/ {print m, "pf", pf, "uses", $1, "us", $3, "GBs", $5; fflush()}'
    done
  done
done

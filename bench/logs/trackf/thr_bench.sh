#!/bin/bash
# Track F: CPU-expert micro-bench (7 experts a call) by thread count and four-row kernels on/off, interleaved, under the GPU lock.
B=research/external/PolyStrata/.worktrees/q6-decode-speed/engine/build/moe_uses_bench.exe
for round in 1 2 3; do
  for mix in "Q6_K Q8_0" "IQ4_XS Q4_K"; do
    set -- $mix
    for th in 8 10 12; do
      for x4 in 1 0; do
        if [ $x4 = 1 ]; then export STRATA_CPU_NO_X4=$x4; else export STRATA_CPU_NO_X4=nothing; fi
        $B --gu $1 --down $2 --experts 7 --uses 1,2 --pool-mb 2048 --reps 9 --threads $th | awk -v m="$1/$2" -v th=$th -v nx=$x4 '/^ +[0-9]+ \|/ {print m, "threads", th, "no_x4", nx, "uses", $1, "GBs", $5; fflush()}'
      done
    done
  done
done

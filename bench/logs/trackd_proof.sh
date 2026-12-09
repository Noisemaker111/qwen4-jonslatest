#!/usr/bin/env bash
# Track D paired proof on the RTX 3070 (each step takes the GPU lock and the guard itself):
#   base = the previous latest binary (8b0ed98, saved to bench/logs/trackd/base_8b0ed98/) with latest's settings
#   A    = merged jonslatest binary with latest's settings (BasinKV 4K)
#   B    = merged jonslatest binary, BasinKV off, Native QSA --kv q8_0 --kv-vram-rows 32768, STRATA_QSA_TC=1
# Cold xhigh first_tool_probe x2 interleaved, follow_ab x3 (identical forced tokens, --batch 3), poly_bench --chats 1,2,3,4.
set -uf   # -f: --basinkv* reaches the tools as written
cd "$(dirname "$0")/../.."
NEW=research/external/PolyStrata/engine/build/strata-poly.exe
BASE=bench/logs/trackd/base_8b0ed98/strata-poly.exe
export GPU_LOCK_OWNER="trackd-proof"
QSA_EXTRA="--kv q8_0 --kv-vram-rows 32768"
NOB="--without=--basinkv*"   # BasinKV off (every --basinkv* flag of latest dropped)
STEP=${1:-all}

if [ "$STEP" = all ] || [ "$STEP" = probe ]; then
  for rep in 1 2; do
    echo "=== first_tool_probe rep $rep: base 8b0ed98"
    python bench/first_tool_probe.py --binary $BASE --tag trackd-base-r$rep --turns 2 --parallel 3
    echo "=== first_tool_probe rep $rep: A (merged, BasinKV 4K)"
    python bench/first_tool_probe.py --binary $NEW --tag trackd-A-r$rep --turns 2 --parallel 3
    echo "=== first_tool_probe rep $rep: B (merged, Native QSA + TC)"
    python bench/first_tool_probe.py --binary $NEW --tag trackd-B-r$rep --turns 2 --parallel 3 \
      --set basinkv=false --extra "$QSA_EXTRA" --env STRATA_QSA_TC=1
  done
fi

if [ "$STEP" = all ] || [ "$STEP" = follow ]; then
  echo "=== follow_ab x3: base / A / B on identical forced tokens, --batch 3"
  python bench/follow_ab.py --from bench/logs/decode_probe/sd-base3-20261206-202209.json --turn 2 --repeat 3 \
    --extra "--batch 3" --arm base=$BASE --arm A=$NEW --arm B=$NEW \
    --arm-without "B=--basinkv*" \
    --arm-extra "B=$QSA_EXTRA" --arm-env B=STRATA_QSA_TC=1
fi

if [ "$STEP" = all ] || [ "$STEP" = chats ]; then
  PB="python tools/poly_bench.py --bin $NEW --owner $GPU_LOCK_OWNER --mode full --prompt-tokens 14800 --max-tokens 256 --chats 1,2,3,4 --push"
  echo "=== poly_bench chats 1-4: A"
  $PB --label trackd-A
  echo "=== poly_bench chats 1-4: B"
  $PB --label trackd-B $NOB --extra-arg=--kv --extra-arg=q8_0 --extra-arg=--kv-vram-rows --extra-arg=32768 --env STRATA_QSA_TC=1
fi

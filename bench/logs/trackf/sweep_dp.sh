#!/bin/bash
# Track F: DP-Q6Q8-29G window / threads sweep on identical forced tokens (512, sd-base3 turn 2), --batch 3, latest's profile.
cd "$(dirname "$0")/../../.."
export GPU_LOCK_OWNER=trackf
BASE=research/external/PolyStrata/engine/build/strata-poly.exe
NEW=research/external/PolyStrata/.worktrees/q6-decode-speed/engine/build/strata-poly.exe
DP=models/qwen4-obliterated/DP-Q6Q8-29G/Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00001-of-00002.gguf
python bench/follow_ab.py --from bench/logs/decode_probe/sd-base3-20261206-202209.json --turn 2 --repeat ${REPEAT:-3} \
  --model $DP --profile tools/qwen4-gateway/obl-iq4.eprof --env STRATA_DECODE_PROFILE=1 \
  --extra "--batch 3 --ram-experts-mib 30720" \
  --arm base=$BASE --arm new=$NEW --arm w2=$NEW --arm w4=$NEW --arm w5=$NEW --arm t16=$NEW \
  --arm-extra "w2=--window 2" --arm-extra "w4=--window 4" --arm-extra "w5=--window 5" --arm-extra "t16=--threads 16" "$@"

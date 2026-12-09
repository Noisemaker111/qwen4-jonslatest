#!/bin/bash
# Track F: DP-Q6Q8-29G expert-swap policy A/B on identical forced tokens (512, sd-base3 turn 2), --batch 3, latest's profile.
cd "$(dirname "$0")/../../.."
export GPU_LOCK_OWNER=trackf
NEW=research/external/PolyStrata/.worktrees/q6-decode-speed/engine/build/strata-poly.exe
DP=models/qwen4-obliterated/DP-Q6Q8-29G/Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00001-of-00002.gguf
python bench/follow_ab.py --from bench/logs/decode_probe/sd-base3-20261206-202209.json --turn 2 --repeat ${REPEAT:-5} \
  --model ${MODEL:-$DP} --profile tools/qwen4-gateway/obl-iq4.eprof --env STRATA_DECODE_PROFILE=1 \
  --extra "--batch 3 ${RAMX:---ram-experts-mib 30720}" \
  --arm def=$NEW --arm min4=$NEW --arm min8=$NEW --arm r4=$NEW --arm noswap=$NEW \
  --arm-env min4=STRATA_SWAP_MIN=4 --arm-env min8=STRATA_SWAP_MIN=8 --arm-env r4=STRATA_SWAP_RATIO=4 \
  --arm-extra "noswap=--expert-swaps 0" "$@"

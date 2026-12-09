#!/bin/bash
# Track F: pinned copy of the experts outside VRAM (--ram-experts-mib -1 + STRATA_POLY_MIRROR=1), which next-layer uploads
# ahead and direct swaps need, vs latest's mapped experts.  Identical forced tokens, --batch 3.  MODEL=iq4|dp.
cd "$(dirname "$0")/../../.."
export GPU_LOCK_OWNER=trackf
NEW=research/external/PolyStrata/.worktrees/q6-decode-speed/engine/build/strata-poly.exe
DP=models/qwen4-obliterated/DP-Q6Q8-29G/Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00001-of-00002.gguf
if [ "${MODEL:-dp}" = dp ]; then M=(--model $DP --profile tools/qwen4-gateway/obl-iq4.eprof); X="--batch 3 --ram-experts-mib 30720"; else M=(); X="--batch 3"; fi
python bench/follow_ab.py --from bench/logs/decode_probe/sd-base3-20261206-202209.json --turn 2 --repeat ${REPEAT:-3} \
  "${M[@]}" --env STRATA_DECODE_PROFILE=1 --extra "$X" \
  --arm mapped=$NEW --arm mirror=$NEW --arm-extra "mirror=--ram-experts-mib -1" --arm-env mirror=STRATA_POLY_MIRROR=1 "$@"

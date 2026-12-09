#!/bin/bash
# Track F: window halves (STRATA_POLY_HALVES_AHEAD, in latest's env) on vs off, identical forced tokens, --batch 3.
# MODEL=dp (DP-Q6Q8-29G, latest's profile, --ram-experts-mib 30720) or iq4 (latest itself).
cd "$(dirname "$0")/../../.."
export GPU_LOCK_OWNER=trackf
NEW=research/external/PolyStrata/.worktrees/q6-decode-speed/engine/build/strata-poly.exe
DP=models/qwen4-obliterated/DP-Q6Q8-29G/Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00001-of-00002.gguf
if [ "${MODEL:-dp}" = dp ]; then M=(--model $DP --profile tools/qwen4-gateway/obl-iq4.eprof); X="--batch 3 --ram-experts-mib 30720"; else M=(); X="--batch 3"; fi
python bench/follow_ab.py --from bench/logs/decode_probe/sd-base3-20261206-202209.json --turn 2 --repeat ${REPEAT:-5} \
  "${M[@]}" --env STRATA_DECODE_PROFILE=1 --extra "$X" \
  --arm halves=$NEW --arm whole=$NEW --arm-env whole=STRATA_POLY_HALVES_AHEAD=0 "$@"

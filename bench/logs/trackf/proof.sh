#!/bin/bash
# Track F proof on the RTX 3070: check_batch_local K=2,3,4 on the branch build, then follow_ab base (jonslatest 34a6698
# build) vs new (feat/q6-decode-speed) x3 on latest (IQ4) and on DP-Q6Q8-29G, identical forced tokens, --batch 3.
cd "$(dirname "$0")/../../.."
export GPU_LOCK_OWNER=trackf
BASE=research/external/PolyStrata/engine/build/strata-poly.exe
NEW=research/external/PolyStrata/.worktrees/q6-decode-speed/engine/build/strata-poly.exe
DP=models/qwen4-obliterated/DP-Q6Q8-29G/Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00001-of-00002.gguf
echo "=== check_batch_local new"
python bench/check_batch_local.py --bin $NEW --k 2,3,4 --log-dir bench/logs/trackf/check_batch
echo "=== follow_ab iq4"
python bench/follow_ab.py --from bench/logs/decode_probe/sd-base3-20261206-202209.json --turn 2 --repeat 3 \
  --env STRATA_DECODE_PROFILE=1 --extra "--batch 3" --arm base=$BASE --arm new=$NEW
echo "=== follow_ab dp"
python bench/follow_ab.py --from bench/logs/decode_probe/sd-base3-20261206-202209.json --turn 2 --repeat 3 \
  --model $DP --profile tools/qwen4-gateway/obl-iq4.eprof --env STRATA_DECODE_PROFILE=1 \
  --extra "--batch 3 --ram-experts-mib 30720" --arm base=$BASE --arm new=$NEW

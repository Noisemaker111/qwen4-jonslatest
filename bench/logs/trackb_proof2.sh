#!/usr/bin/env bash
# Track B proof 2 (run the whole script as `compute run --need rtx3070 -- bash <this>`): unit tests; quality of the exact-scale
# tensor-core prompt attention and of the host tier with the prompt's card copy (16.4K corpus); 14.8K speed;
# 64K prompt at --max-context 266240 with and without --kv-vram-rows 32768 (peak VRAM); 3 chats at once over the tier.
set -uf   # -f: --basinkv* reaches the tools as written
cd "$(dirname "$0")/../.."
WT=research/external/PolyStrata/.worktrees/qsa-uva-longctx/engine/build
NOB="--without=--basinkv*"   # BasinKV off (every --basinkv* flag of latest dropped)
export GPU_LOCK_OWNER="Track B kv-vram-rows proof 2"
PB="python tools/poly_bench.py --bin $WT/strata-poly.exe"
echo "=== unit tests"
python bench/engine_proc.py -- $WT/poly_qwen4_test.exe 2>&1 | grep -E "qsa|FAIL|ALL"
echo "=== KLD (kld_corpus, last 512 decoded one by one)"
python bench/long_decode_kld.py --dump $WT/poly_logits_dump.exe --source kld_corpus \
  --arm "qsa_q8=--kv q8_0" \
  --arm "qsa_q8_tc=--kv q8_0 --env STRATA_QSA_TC=1" \
  --arm "qsa_q8_host8k=--kv q8_0 --kv-vram-rows 8192" \
  --arm "qsa_q8_tc_host8k=--kv q8_0 --kv-vram-rows 8192 --env STRATA_QSA_TC=1"
for rep in 1 2; do
  echo "=== speed rep $rep: latest BasinKV (same binary)"
  $PB --owner "$GPU_LOCK_OWNER" --mode full --prompt-tokens 14800 --max-tokens 256
  echo "=== speed rep $rep: Native QSA q8 + TC"
  $PB --owner "$GPU_LOCK_OWNER" --mode full --prompt-tokens 14800 --max-tokens 256 $NOB --extra-arg=--kv --extra-arg=q8_0 --env STRATA_QSA_TC=1
  echo "=== speed rep $rep: Native QSA q8 + TC + --kv-vram-rows 8192"
  $PB --owner "$GPU_LOCK_OWNER" --mode full --prompt-tokens 14800 --max-tokens 256 $NOB --extra-arg=--kv --extra-arg=q8_0 --extra-arg=--kv-vram-rows --extra-arg=8192 --env STRATA_QSA_TC=1
done
echo "=== 64K prompt, max-context 266240: Native QSA q8 + TC, all rows in VRAM"
$PB --owner "$GPU_LOCK_OWNER" --mode full --prompt-tokens 65536 --max-tokens 128 $NOB --extra-arg=--kv --extra-arg=q8_0 --extra-arg=--max-context --extra-arg=266240 --env STRATA_QSA_TC=1
echo "=== 64K prompt, max-context 266240: Native QSA q8 + TC + --kv-vram-rows 32768"
$PB --owner "$GPU_LOCK_OWNER" --mode full --prompt-tokens 65536 --max-tokens 128 $NOB --extra-arg=--kv --extra-arg=q8_0 --extra-arg=--max-context --extra-arg=266240 --extra-arg=--kv-vram-rows --extra-arg=32768 --env STRATA_QSA_TC=1
echo "=== 3 chats at once over the tier (12K prompts, rows past 8192 in pinned RAM), parity vs alone"
$PB --owner "$GPU_LOCK_OWNER" --mode full --prompt-tokens 12000 --max-tokens 128 --chats 1,3 --chat-prompt-tokens 12000 --parity $NOB --extra-arg=--kv --extra-arg=q8_0 --extra-arg=--kv-vram-rows --extra-arg=8192 --env STRATA_QSA_TC=1

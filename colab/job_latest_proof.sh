#!/bin/bash
# Colab GPU job (L4): latest's 256K/512K context proofs under a 3070-sized VRAM cap and the frontier evals
# (GPQA Diamond, AIME 2025/2026, LiveCodeBench v6) through PolyStrata's own server, all with colab/latest_proof.py.
#   PHASE=smoke  build + model, 3 GPQA questions through the server (smallest run first)
#   PHASE=ctx    CASES (default all four: recall256k,recall512k,multihop256k,multihop512k)
#   PHASE=eval   BENCHES (default gpqa,aime25,aime26,lcb), PARALLEL (3), BATCH (engine slots, default latest's 3; max 16),
#                RESERVE (--vram-reserve-mib, default latest's 640 = the whole card),
#                MAX_TOKENS (32768), LIMIT, LCB_SINCE
#   PHASE=all    ctx then eval
# Stage the inputs on the PC with:  python colab/latest_proof_prep.py   (prints the pack-run command)
# Results: /content/lp/ctx_results.json; evals straight on Drive, MyDrive/qwen4_ckpt/evals/<EVAL_TAG>/<bench>.jsonl, one line
# per answer as it lands, so a VM Colab drops loses nothing and the next VM resumes (EVAL_TAG default latest-<commit>).
set -euo pipefail
source /content/lib_job.sh
PHASE="${PHASE:-smoke}"
LP=/content/lp; export LP
mkdir -p $LP/bin $LP/src $LP/model $LP/logs $LP/evals $LP/data
cp -f /content/obl-iq4.eprof /content/latest_launch.json /content/latest_engine.py /content/frontier_eval.py /content/latest_proof.py $LP/
cp -f /content/obl-iq4-*-request.json $LP/
rm -rf $LP/tokenizer && cp -r /content/tokenizer $LP/tokenizer
export CCACHE_DIR=/content/ccache CCACHE_BASEDIR=$LP/src CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE=20G CCACHE_SLOPPINESS=pch_defines,time_macros
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true; nproc; free -g | head -2
echo "docker: $(command -v docker || echo none)"   # Terminal-Bench needs a Docker daemon
# Upfront preflight check + overlap model shard fetch with pip_ensure
command -v python3 cmake ninja >/dev/null || { echo "FATAL: missing required build/runtime tool in preflight"; exit 1; }
SHARD1=$LP/model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf
SHARD2=$LP/model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00002-of-00002.gguf
download() { fetch_pinned obl_iq4_shard1 $SHARD1; fetch_pinned q8_ple_shard2 $SHARD2; touch $LP/model/verified; }
DL_PID=
[ -f $LP/model/verified ] || { download > $LP/logs/download.log 2>&1 & DL_PID=$!; }
pip_ensure "huggingface_hub[hf_xet]" pyarrow > $LP/logs/pip.log 2>&1 || cat $LP/logs/pip.log
python3 -c "import huggingface_hub, pyarrow" || { echo "FATAL: preflight python deps missing"; exit 1; }

# PolyStrata jonslatest (poly_src.tar.gz = `git archive <commit> engine terminal`, LF): restore or build strata-poly
# Build one universal binary for A100 (80), 3070/A10 (86), L4 (89), and H100 (90) so every Colab GPU hits the same Drive cache
ARCHS="80;86;89;90"
KEY=$( (echo latest-proof-v1; cat /content/poly_src.tar.gz) | sha256sum | cut -c1-16)
rm -rf $LP/src && mkdir -p $LP/src && tar -xzf /content/poly_src.tar.gz -C $LP/src
if poly_cached_get $LP/bin "$KEY" "$ARCHS" strata-poly; then
    echo "strata-poly $(cat /content/poly_commit.txt) restored from the prebuilt cache"
else
    publish_stage build running "$(cat /content/poly_commit.txt) $KEY"
    poly_ccache_restore; touch $LP/logs/.compiled
    t0=$SECONDS
    cmake -S $LP/src/engine -B $LP/src/engine/build -G Ninja $POLY_CMAKE_FLAGS "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS" \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
        > $LP/logs/cmake.log 2>&1 || { tail -30 $LP/logs/cmake.log; exit 1; }
    cmake --build $LP/src/engine/build -j "$(nproc)" --target strata-poly > $LP/logs/build.log 2>&1 \
        || { grep -m20 -B2 -A8 "error" $LP/logs/build.log; exit 1; }
    mkdir -p $LP/bin && cp -f $LP/src/engine/build/strata-poly $LP/bin/
    echo "strata-poly built in $((SECONDS - t0)) s"
    poly_cached_put $LP/bin "$KEY" "$ARCHS" strata-poly
fi

publish_stage download running "latest shards"
if [ -n "$DL_PID" ]; then wait $DL_PID || { cat $LP/logs/download.log; exit 1; }; fi
[ -f $LP/model/verified ] || { cat $LP/logs/download.log; exit 1; }

save() { milestone "$1" "$(date +%s)" "${@:2}" || true; }   # results to Drive as they land
if [ -d /content/drive/MyDrive ]; then
    EVAL_OUT=/content/drive/MyDrive/qwen4_ckpt/evals/${EVAL_TAG:-latest-$(cat /content/poly_commit.txt)}
else
    EVAL_OUT=$LP/evals; echo "WARNING: Drive not mounted, eval answers stay on this VM only"
fi
mkdir -p "$EVAL_OUT"; export EVAL_OUT; echo "eval answers -> $EVAL_OUT"
EVAL_ARGS=(--parallel "${PARALLEL:-3}" --max-tokens "${MAX_TOKENS:-32768}")
[ -n "${BATCH:-}" ] && EVAL_ARGS+=(--batch "$BATCH")
[ -n "${RESERVE:-}" ] && EVAL_ARGS+=(--reserve "$RESERVE")
[ -n "${LIMIT:-}" ] && EVAL_ARGS+=(--limit "$LIMIT")
[ -n "${LCB_SINCE:-}" ] && EVAL_ARGS+=(--lcb-since "$LCB_SINCE")
if [ "$PHASE" = smoke ]; then
    publish_stage smoke running "3 GPQA through the server"
    python3 $LP/latest_proof.py eval --benches gpqa --limit 3 --parallel 3 --max-tokens "${MAX_TOKENS:-32768}"
    mv $EVAL_OUT/gpqa.jsonl $EVAL_OUT/smoke_gpqa.jsonl 2>/dev/null || true
fi
if [ "$PHASE" = ctx ] || [ "$PHASE" = all ]; then
    publish_stage ctx running "${CASES:-all four}"
    python3 $LP/latest_proof.py ctx ${CASES:+--cases $CASES}
    save ctx_results $LP/ctx_results.json
fi
if [ "$PHASE" = eval ] || [ "$PHASE" = all ]; then
    publish_stage eval running "${BENCHES:-gpqa,aime25,aime26,lcb}"
    python3 $LP/latest_proof.py eval ${BENCHES:+--benches $BENCHES} "${EVAL_ARGS[@]}"
fi
if [ -f $LP/logs/.compiled ]; then rm -f $LP/logs/.compiled; poly_ccache_save; fi
publish_stage drive_sync running "waiting for prebuilt saves"
prebuilt_wait
milestone_wait || true
publish_stage done succeeded "$PHASE"

#!/bin/bash
# Fill the Drive prebuilt cache (colab/prebuilt.py) so every later job on a fresh VM restores instead of rebuilding.
#   PHASE=models   MODELS="obl_iq4_shard1 obl_q8 ..." (default: every fetch_pinned name with an HF source): fetch each
#                  pinned file and save it to Drive (sha256 + per-chunk hashes), then drop the local copy (KEEP=1 keeps)
#   PHASE=measure  MODELS=...: time a Drive read and an HF download of each file (both sha-verified), so fetch_blob
#                  reads each file from the faster source (speeds.jsonl)
#   PHASE=llama    the all-GPU llama.cpp build (sm 75/80/86/89/90, q4_hdump.patch), once; runs on a GPU-less
#                  High-RAM CPU runtime too (cuda_toolkit_ensure installs the GPU image's CUDA packages)
#   PHASE=pip      the wheelhouses of the jobs' pinned Python deps
# Launch: python colab/job.py pack-run <session> colab/job_prebuilt_warm.sh [colab/q4_hdump.patch] --env PHASE=models
set -euo pipefail
source /content/lib_job.sh
PHASE="${PHASE:-models}"
MODELS="${MODELS:-obl_iq4_shard1 q8_ple_shard2 obl_q8 unsloth_iq4_shard1 dflash2_radix obl_tokenizer}"
W=/content/warm
mkdir -p "$W"
# preflight: Drive mounted and the cache tool bundled, before any download or build
[ -d /content/drive/MyDrive ] || { log "FATAL: Drive not mounted" >&2; exit 1; }
[ -s /content/prebuilt.py ] || { log "FATAL: prebuilt.py not bundled" >&2; exit 1; }
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo "no GPU"; nproc; df -h /content | tail -n 1

case "$PHASE" in
models)
    for m in $MODELS; do
        publish_stage "model_$m" running "fetch + save to Drive"
        fetch_pinned "$m" "$W/$m"
        prebuilt_wait
        [ "${KEEP:-0}" = 1 ] || rm -f "$W/$m" "$W/$m.sha256"
        df -h /content | tail -n 1
    done ;;
measure)
    for m in $MODELS; do
        for src in drive hf; do
            publish_stage "measure_${m}_${src}" running "timed fetch"
            rm -f "$W/$m" "$W/$m.sha256"
            t0=$SECONDS
            PREBUILT_FORCE_SOURCE=$src fetch_pinned "$m" "$W/$m"
            log "MEASURE $m $src $((SECONDS - t0)) s (fetch incl. sha256 check)"
        done
        rm -f "$W/$m" "$W/$m.sha256"
    done ;;
llama)
    publish_stage llama running "all-GPU llama.cpp build"
    cuda_toolkit_ensure
    LLAMA_CPP_BUILD_ARCHS="$LLAMA_CPP_FAT_ARCHS" llama_cpp_ensure /content/q4_hdump.patch ;;
pip)
    publish_stage pip running "wheelhouses"
    pip_ensure "huggingface_hub==2.6.0" "datasets==5.2.0" "gguf==0.19.0" ;;
esac
publish_stage drive_sync running "waiting for Drive saves"
prebuilt_wait
prebuilt ls | tail -n 40
publish_stage done succeeded "$PHASE"

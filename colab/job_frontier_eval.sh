#!/bin/bash
# Pool GPU job: one build's frontier exams (GPQA Diamond, AIME 2025/2026, LiveCodeBench v6) on PolyStrata with
# latest's exact launch, only the model swapped, through PolyStrata's own server and bench/frontier_eval.py.
# Staged by colab/frontier_eval_prep.py (prints the `compute run --need gpu` line); run by its run.sh.
#   BUILD      fast  = UD-IQ4_XS + Q8_0 PLE (jonmodel-fast; public pins)
#              smart = DP-Q6Q8-29G + Q8_0 PLE (jonmodel-smart; private HF repo, needs the staged hf_token)
#              q8    = the Q8_0 yardstick (Q8_0-Q8PLE shard 1, sha 692cf05d): rebuilt here from the pinned public
#                      Q8_0 (d3ca8df1) + Unsloth's blk.40 MTP with tools/strip_ple_shard.py, as on the VPS 2026-12-07
#   BENCHES (gpqa,aime25,aime26,lcb)  LIMIT (smoke: N items each)  PARALLEL (8)  BATCH (8 engine slots)
#   RESERVE (4096 MiB of VRAM kept free for the slots' KV)  CARD_FREE_MIB (soak: ballast leaves the engine this much)
#   SHARD (i/n: this card's items, frontier_eval.py --shard)
#   MAX_TOKENS (262144: the card's reasoning length; the server fits it to the slot)  EVAL_EXTRA (more frontier_eval args)
# Answers: /content/pb/logs/evals/<bench>.jsonl (brought back in ./out/logs/evals) and every line also streamed as
# `@@REC <json>` the moment it lands (no Drive on a pool VM: `frontier_eval.py recover <job.log>` rebuilds the files).
# A staged prior/<bench>.jsonl is copied in first, so a rerun resumes where a dropped VM stopped.
set -euo pipefail
source /content/lib_job.sh
BUILD="${BUILD:?BUILD=fast|smart|q8}"
LP=/content/lp; export LP
M=$LP/model
mkdir -p $LP/bin $LP/src $M $LP/logs $LP/data
cp -f /content/obl-iq4.eprof /content/latest_launch.json /content/latest_engine.py /content/frontier_eval.py /content/latest_proof.py $LP/
rm -rf $LP/tokenizer && mkdir -p $LP/tokenizer && tar -xzf /content/tokenizer.tar.gz -C $LP/tokenizer
export CCACHE_DIR=/content/ccache CCACHE_BASEDIR=$LP/src CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE=20G CCACHE_SLOPPINESS=pch_defines,time_macros
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader || true
echo "cpus $(nproc)"; free -g | head -2; df -h /content | tail -1
if [ -f /content/hf_token ]; then export HF_TOKEN; HF_TOKEN=$(cat /content/hf_token); rm -f /content/hf_token; fi

# preflight before any multi-GB download: tools, and disk for this build's peak (q8 holds the 59 GB source, the
# 38 GB shard it cuts and the 22 GB PLE shard at once)
command -v python3 nvidia-smi tar sha256sum >/dev/null || { echo "FATAL: preflight: missing python3/nvidia-smi/tar/sha256sum"; exit 1; }
NEED_GB=$(case "$BUILD" in fast) echo 45 ;; smart) echo 56 ;; *) echo 125 ;; esac)
FREE_GB=$(df -BG --output=avail /content | tail -1 | tr -dc 0-9)
[ -f $M/verified ] || [ "$FREE_GB" -ge "$NEED_GB" ] || { echo "FATAL: preflight: $FREE_GB GB free, $BUILD needs $NEED_GB GB"; exit 1; }
PLE=Qwen4-35B-A3B-OBLITERATED
case "$BUILD" in
    fast)  S1=$M/$PLE-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf ;;
    smart) S1=$M/$PLE-DP-Q6Q8-29G-00001-of-00002.gguf ;;
    q8)    S1=$M/$PLE-Q8_0-Q8PLE-00001-of-00002.gguf ;;
    *) echo "FATAL: BUILD=$BUILD"; exit 2 ;;
esac
S2=${S1/00001-of-00002/00002-of-00002}
export LP_MODEL=$S1
download() {
    fetch_pinned q8_ple_shard2 "$S2"    # every build's shard 2 is Unsloth's Q8_0 shard 2 (the PLE), sha 537fac73
    case "$BUILD" in
        fast)  fetch_pinned obl_iq4_shard1 "$S1" ;;
        smart) [ -n "${HF_TOKEN:-}" ] || { echo "FATAL: smart needs the staged hf_token"; return 1; }
               fetch_blob "$S1" 116ed2253f63429b1758ad4461dd21ca7268d181b39771dc759fad4ce1c518b6 31534440608 \
                   Noisemaker11/Qwen4-35B-A3B-OBLITERATED-PolyStrata-GGUF "DP-Q6Q8-29G/$(basename "$S1")" \
                   a8dee7d77f9218988fb35a871039ffdf19d9acf7 ;;
        q8)    local full=$M/full-q8.gguf donor=$M/mtp-donor-blk40.gguf gpy=$LP/gguf-py
               rm -rf $gpy && mkdir -p $gpy && tar -xzf /content/gguf-py.tar.gz -C $gpy
               fetch_pinned obl_q8 "$full"
               python3 /content/fetch_gguf_tensors.py \
                   "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" \
                   "$donor" --prefix blk.40. --expect-manifest /content/q8_shard1.package.json --gguf-py $gpy
               python3 /content/strip_ple_shard.py "$full" "$S1" --splice-donor "$donor" --gguf-py $gpy \
                   --expected-splice-count 30 --manifest $M/q8_shard1.package.json
               local got; got=$(sha256sum "$S1" | cut -c1-64)
               [ "$got" = 692cf05d8864284e27a2aad8c64a294c4c6b535058011457c7fff69bc7c98342 ] \
                   || { echo "FATAL: rebuilt Q8_0 shard 1 sha $got != 692cf05d (the PC's yardstick)"; return 1; }
               echo "yardstick shard 1 rebuilt: sha $got = the PC's"
               rm -f "$full" "$donor" ;;
    esac
    touch $M/verified
}
DL_PID=
[ -f $M/verified ] || { download > $LP/logs/download.log 2>&1 & DL_PID=$!; }
{ command -v ninja && command -v ccache; } >/dev/null || { apt-get -qq update && apt-get -qq install -y ccache ninja-build >/dev/null; }
pip_ensure "huggingface_hub[hf_xet]" pyarrow numpy > $LP/logs/pip.log 2>&1 || cat $LP/logs/pip.log
python3 -c "import huggingface_hub, pyarrow" || { echo "FATAL: python deps missing"; exit 1; }

# PolyStrata (poly_src.tar.gz = `git archive 34a6698 engine terminal`), built for this GPU only (no Drive cache here)
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
rm -rf $LP/src && mkdir -p $LP/src && tar -xzf /content/poly_src.tar.gz -C $LP/src
publish_stage build running "$(cat /content/poly_commit.txt) sm_$ARCH"
t0=$SECONDS
cmake -S $LP/src/engine -B $LP/src/engine/build -G Ninja $POLY_CMAKE_FLAGS "-DCMAKE_CUDA_ARCHITECTURES=$ARCH" \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
    > $LP/logs/cmake.log 2>&1 || { tail -30 $LP/logs/cmake.log; exit 1; }
grep -q -- "-O[23]" $LP/src/engine/build/CMakeCache.txt || { echo "FATAL: Release flags missing from the CMake cache"; exit 1; }
cmake --build $LP/src/engine/build -j "$(nproc)" --target strata-poly > $LP/logs/build.log 2>&1 \
    || { grep -m20 -B2 -A8 "error" $LP/logs/build.log; exit 1; }
cp -f $LP/src/engine/build/strata-poly $LP/bin/
echo "strata-poly $(cat /content/poly_commit.txt) built for sm_$ARCH in $((SECONDS - t0)) s"

publish_stage download running "$BUILD shards"
if [ -n "$DL_PID" ]; then wait $DL_PID || { tail -40 $LP/logs/download.log; exit 1; }; fi
[ -f $M/verified ] || { tail -40 $LP/logs/download.log; exit 1; }
tail -5 $LP/logs/download.log; ls -la $M

EVAL_OUT=/content/pb/logs/evals; export EVAL_OUT
mkdir -p $EVAL_OUT
for f in /content/prior_*.jsonl; do [ -e "$f" ] && cp -f "$f" "$EVAL_OUT/${f#/content/prior_}"; done
ls -la $EVAL_OUT
TAG="$BUILD-$(cat /content/poly_commit.txt)"
export EVAL_EXTRA="--echo --tag $TAG ${SHARD:+--shard $SHARD} ${EVAL_EXTRA:-}"
ARGS=(--benches "${BENCHES:-gpqa,aime25,aime26,lcb}" --parallel "${PARALLEL:-8}" --batch "${BATCH:-8}"
      --max-tokens "${MAX_TOKENS:-262144}")
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
# VRAM left free for the slots' BasinKV hot rows (placement only, never the answer): latest's 640 MiB ran out at 8 slots
# with long thinking ("BasinKV: hot_v: out of memory", 2026-12-09 02:13 on an L4)
ARGS+=(--reserve "${RESERVE:-4096}")
# CARD_FREE_MIB (soak, e.g. 7087 = the 3070's DXGI budget): a ballast process holds the rest of the card first, so the
# engine meets an 8 GB card's free VRAM with its own reserve (a big --reserve instead would leave cudaMalloc room the
# 3070 never has)
if [ -n "${CARD_FREE_MIB:-}" ]; then
    FREE_NOW=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -dc 0-9)
    BALLAST=$((FREE_NOW - CARD_FREE_MIB))
    [ "$BALLAST" -gt 0 ] || { echo "FATAL: card has $FREE_NOW MiB free, CARD_FREE_MIB=$CARD_FREE_MIB"; exit 1; }
    python3 -c "import sys,time,torch; x=torch.empty($BALLAST<<20,dtype=torch.uint8,device='cuda'); print('ballast holds $BALLAST MiB',flush=True); time.sleep(10**9)" &
    BALLAST_PID=$!
    trap 'kill $BALLAST_PID 2>/dev/null || true' EXIT
    until nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk -v c="$CARD_FREE_MIB" '{exit !($1 <= c + 600)}'; do
        kill -0 $BALLAST_PID 2>/dev/null || { echo "FATAL: ballast process died"; exit 1; }
        sleep 1
    done
    echo "card free for the engine: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB (asked $CARD_FREE_MIB + torch context)"
fi
publish_stage eval running "$TAG ${BENCHES:-all}"
python3 $LP/latest_proof.py eval "${ARGS[@]}"
cp -f $LP/logs/server.log $LP/logs/engine.log /content/pb/logs/ 2>/dev/null || true
python3 $LP/frontier_eval.py report $EVAL_OUT || true
publish_stage done succeeded "$TAG"

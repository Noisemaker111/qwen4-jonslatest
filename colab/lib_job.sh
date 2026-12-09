#!/bin/bash
# Shared helpers for Colab job scripts: `source /content/lib_job.sh` after setting RUN_ID/JOB_NAME (pack-run sets
# them). Stage bookkeeping lives in stage_util.py and milestone checkpoints in milestone.py, so a job script holds
# only its own steps. colab/job.py pack-run bundles this file, stage_util.py and milestone.py into every job.

RUN_ID="${RUN_ID:-manual_$(date -u +%Y%m%dT%H%M%SZ)}"
JOB_NAME="${JOB_NAME:-manual}"
RUN_STATE_PATH="${RUN_STATE_PATH:-/content/logs/${RUN_ID}.state.json}"
RUN_EVENTS_PATH="${RUN_EVENTS_PATH:-/content/logs/${RUN_ID}.events.jsonl}"
STAGE_DIR="${STAGE_DIR:-/content/state/stages}"
LIB_DIR="${LIB_DIR:-/content}"
export RUN_ID JOB_NAME
mkdir -p /content/logs "$STAGE_DIR"

CURRENT_STAGE="init"
CURRENT_ARTIFACT=""

log() { echo "[$(date +%T)] $*"; }

publish_stage() {
    local stage="$1" status="$2" progress="${3:-}" artifact="${4:-}" exit_code="${5:-}"
    CURRENT_STAGE="$stage"
    [ -n "$artifact" ] && CURRENT_ARTIFACT="$artifact"
    python3 "$LIB_DIR/stage_util.py" publish "$RUN_STATE_PATH" "$RUN_EVENTS_PATH" "$RUN_ID" "$JOB_NAME" \
        "$stage" "$status" "$progress" "$CURRENT_ARTIFACT" "$exit_code"
}

_lib_on_exit() {
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        publish_stage "$CURRENT_STAGE" "failed" "exited rc=$rc" "$CURRENT_ARTIFACT" "$rc" || true
        echo "[$(date +%T)] FATAL: job failed at stage=${CURRENT_STAGE} rc=${rc}" >&2
    fi
}
trap _lib_on_exit EXIT

# Colab reclaims a VM whose kernels have been quiet for ~15-20 min, even with this job running, and a ping from the PC
# (`colab/job.py wait`) only lasts as long as the agent that runs it (four VMs lost that way on 2026-12-06). So the job
# keeps its own VM: every 4 min it runs `pass` on each local kernel, which moves the Jupyter server's last_activity,
# and it stops with the job so an idle VM is still reclaimed.
vm_keepalive() {
    local job_pid="$1"
    while kill -0 "$job_pid" 2>/dev/null; do
        python3 - <<'PY' || true
import glob, time, jupyter_client
for cf in glob.glob('/root/.local/share/jupyter/runtime/kernel-*.json'):
    kc = jupyter_client.BlockingKernelClient(connection_file=cf)
    kc.load_connection_file()
    kc.start_channels()
    kc.execute('pass', silent=True, store_history=False)
    time.sleep(1)
    kc.stop_channels()
PY
        sleep 240
    done
}
[ -d /root/.local/share/jupyter/runtime ] && { vm_keepalive $$ </dev/null >/dev/null 2>&1 & disown; }

stage_key_hash() { printf '%s' "$1" | sha256sum | awk '{print substr($1,1,16)}'; }
cached_sha256() { python3 "$LIB_DIR/stage_util.py" sha256 "$1"; }
stage_is_valid() { local s="$1" k="$2"; shift 2; python3 "$LIB_DIR/stage_util.py" valid "${STAGE_DIR}/${s}.done.json" "$k" "$@"; }
stage_mark_done() {
    local s="$1" k="$2"; shift 2
    python3 "$LIB_DIR/stage_util.py" done "${STAGE_DIR}/${s}.done.json" "$RUN_ID" "$s" "$k" "${1:-}" "$@"
}

# milestone NAME KEY PATH... : get a finished artifact off the ephemeral VM disk (background copy to Drive).
milestone() { local n="$1" k="$2"; shift 2; python3 "$LIB_DIR/milestone.py" record "$n" "$@" --key "$k"; }
# milestone_local: same, and `colab/job.py wait` also downloads it to the PC (small results only).
milestone_local() { local n="$1" k="$2"; shift 2; python3 "$LIB_DIR/milestone.py" record "$n" "$@" --key "$k" --local; }
# milestone_restore NAME KEY : on a fresh VM, copy a matching milestone back from Drive (0 = restored/present).
milestone_restore() { python3 "$LIB_DIR/milestone.py" restore "$1" --key "$2"; }
milestone_wait() { python3 "$LIB_DIR/milestone.py" wait; }

# Run a command while sampling nvidia-smi peak VRAM into /content/logs/vram_peak_<label>.txt
run_with_vram_probe() {
    local label="$1"; shift
    local peak_file="/content/logs/vram_peak_${label}.txt"
    : > "$peak_file"
    ( peak=0; while true; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 0)
        if [[ "$used" =~ ^[0-9]+$ ]] && [ "$used" -gt "$peak" ]; then peak="$used"; echo "$peak" > "$peak_file"; fi
        sleep 2
      done ) &
    local mon=$! rc=0
    "$@" || rc=$?
    kill "$mon" 2>/dev/null || true
    wait "$mon" 2>/dev/null || true
    log "[${label}] peak VRAM=$(tail -n 1 "$peak_file" 2>/dev/null || echo 0) MiB"
    return "$rc"
}

# verify_kld_corpus: the pinned 68,010-byte corpus pack-run bundles; never fall back to generated text.
verify_kld_corpus() {
    local f="${1:-/content/kld_corpus.txt}"
    [ -f "$f" ] || { log "FATAL: pinned KLD corpus missing at $f" >&2; return 1; }
    [ "$(wc -c < "$f" | tr -d '[:space:]')" = "68010" ] && \
    [ "$(sha256sum "$f" | awk '{print $1}')" = "57bd512a0efeb29f65499a0a9f16e8edcc365058a9ea515af9f30217336c4f63" ] || {
        log "FATAL: pinned KLD corpus mismatch at $f" >&2; return 1; }
}

# kld_line LOG : "Mean KLD | Same top-p" from a llama-perplexity --kl-divergence log, or fail.
kld_line() {
    local m s
    m=$(grep -m1 '^Mean    KLD' "$1" | awk '{print $3, $4, $5}')
    s=$(grep -m1 '^Same top p' "$1" | awk '{print $4, $5, $6}')
    [ -n "$m" ] && [ -n "$s" ] || { log "FATAL: $1 has no Mean KLD / Same top p" >&2; return 1; }
    echo "Mean KLD: ${m} | Same top-p: ${s}"
}

# ---- Prebuilt artifacts on Drive (colab/prebuilt.py): a fresh VM restores builds, wheels and models instead of
# rebuilding. Every key hashes the whole recipe plus this VM's toolchain; every restore is sha256-verified. ----
prebuilt() { python3 "$LIB_DIR/prebuilt.py" "$@"; }
recipe_key() { printf '%s' "$1" | sha256sum | cut -c1-16; }
toolchain_id() {
    { nvcc --version 2>/dev/null | tail -n 1; gcc -dumpfullversion 2>/dev/null; . /etc/os-release; echo "$VERSION_ID"; } \
        | tr -s ' \n' ' '
}

# fetch_blob DEST SHA256 BYTES [HF_REPO HF_FILE HF_REV]... : a pinned file, from this VM, Drive or HF (fastest
# measured source first). An HF download is hashed while it is saved to Drive; a mismatch stops this job.
fetch_blob() {
    local dst="$1" sha="$2" bytes="$3"; shift 3
    local hf=()
    while [ $# -ge 3 ]; do hf+=(--hf "$1" "$2" "$3"); shift 3; done
    prebuilt fetch "$dst" --sha "$sha" --bytes "$bytes" "${hf[@]}" --guard-pid $$
}

# fetch_pinned NAME DEST : one of the project's pinned files (the one home for these pins), via fetch_blob.
#   obl_q8          OBLITERATED Q8_0, the quality yardstick (59.1 GB)
#   obl_iq4_shard1  latest OBLITERATED UD-IQ4_XS shard 1 (OBLITERATUS deleted it 2026-12-05; PersonneAdmin's
#                   mirror is byte-identical to the PC latest: 17/17 sampled ranges incl. the 16 MiB header)
#   q8_ple_shard2   latest shard 2 = Unsloth's Q8_0 shard 2 (the Q8_0 PLE), same size as the PC's hardlink
#   unsloth_iq4_shard1  Unsloth base UD-IQ4_XS shard 1 (not abliterated)
#   dflash2_radix   RadixArk DFlash2 drafter weights;  dflash2_obl  our OBLITERATUS-recalibrated DFlash2 (Drive only)
#   obl_tokenizer   OBLITERATED tokenizer.json
fetch_pinned() {
    local name="$1" dst="$2"
    case "$name" in
        obl_q8) fetch_blob "$dst" d3ca8df19aa68a98fc632e9772c27b6ce109ba3615a4fe859d4075e507f628d9 59078061088 \
            dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf 6a04ed5bc9d472aec0bd130ad5d40d6bc7143d66 \
            SudoLLMaster/Qwen4-35B-A3B-OBLITERATED-GGUF Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf d018c410acd8f5dabec6e1e833c4a3430549d59c ;;
        obl_iq4_shard1) fetch_blob "$dst" eb26c602aeb8bc88f0092f5409366cf023492c4c7db3ed98fcd81e1ad8ce26d4 20516283072 \
            PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF UD-IQ4_XS/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00001-of-00002.gguf acde1b84d9f59c85ab58fb7b6413633a23a6b685 ;;
        q8_ple_shard2) fetch_blob "$dst" 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e 21760487616 \
            unsloth/Qwen4-35B-A3B-GGUF Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf 85a51187d937d87d799be9a10fa30732ee31432c ;;
        unsloth_iq4_shard1) fetch_blob "$dst" 513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c 20516282464 \
            unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 85a51187d937d87d799be9a10fa30732ee31432c ;;
        dflash2_radix) fetch_blob "$dst" 50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d 790326352 \
            RadixArk/Qwen4-35B-A3B-Dflash2 model.safetensors cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 ;;
        dflash2_obl) fetch_blob "$dst" 3149a123d9a20a0fc91a4d351e120fc8ccf74c452d7a7df35404b361d4eda64d 790326328 ;;
        obl_tokenizer) fetch_blob "$dst" acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e 13305274 \
            OBLITERATUS/Qwen4-35B-A3B-OBLITERATED tokenizer-compat/tokenizer.json f0e908ccd78b6138c1282bf95c45c3750c72a148 ;;
        *) log "FATAL: fetch_pinned: unknown file $name" >&2; return 2 ;;
    esac
}

# pip_ensure SPEC... : install requirements from a Drive wheelhouse holding exactly what pip added to this Colab image
# (keyed by the specs, Python and `pip freeze` of the image), else install from PyPI, then save those wheels.
pip_ensure() {
    local key wh done
    done=/content/wheelhouse/.done-$(recipe_key "$*")   # this VM already ran this exact pip_ensure
    [ -f "$done" ] && return 0
    key=$(recipe_key "pip_v2|$(printf '%s\n' "$@" | sort | tr '\n' ' ')|$(python3 -V 2>&1)|$(uname -m)|$(pip freeze 2>/dev/null | sha256sum | cut -c1-16)")
    wh=/content/wheelhouse/$key
    if [ -f "$wh/.prebuilt.json" ] || prebuilt get wheelhouse "$key" "$wh"; then
        if [ ! -s "$wh/lock.txt" ] || pip install -q --no-index --no-deps --find-links "$wh" -r "$wh/lock.txt"; then
            log "pip: $(wc -l < "$wh/lock.txt" 2>/dev/null || echo 0) wheels from the prebuilt wheelhouse"; touch "$done"; return 0; fi
        log "wheelhouse $key did not install; rebuilding it"
    fi
    rm -rf "$wh"; mkdir -p "$wh"
    pip install -q --report "$wh/report.json" "$@" || return 1
    python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print('\n'.join(i['metadata']['name']+'=='+i['metadata']['version'] for i in r.get('install', [])))" \
        "$wh/report.json" > "$wh/lock.txt"
    [ ! -s "$wh/lock.txt" ] || pip download -q --no-deps -d "$wh" -r "$wh/lock.txt" || return 1
    touch "$done"
    prebuilt put wheelhouse "$key" "$wh" --recipe "{\"specs\": \"$*\"}"
}

# llama_cpp_ensure [PATCH] : pinned llama.cpp (+ PATCH, default /content/q4_hdump.patch when present) with every tool
# the jobs use, in /content/llama.cpp (gguf-py included). Restores the all-GPU build (sm 75/80/86/89/90) or this
# GPU's own build from Drive; on a miss builds for this GPU and saves it.
LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-59b716523f1ba73be12a9f0f51eb4c072b7fa523}"
LLAMA_CPP_DIR=/content/llama.cpp
LLAMA_CPP_TARGETS="llama-imatrix llama-quantize llama-perplexity llama-server llama-cli"
LLAMA_CPP_FAT_ARCHS="75-real;80-real;86-real;89-real;90-real"
llama_cpp_key() {  # llama_cpp_key ARCHS PATCH_SHA
    recipe_key "llama_v1|${LLAMA_CPP_COMMIT}|$2|$1|${LLAMA_CPP_TARGETS}|FA_ALL_QUANTS=OFF CURL=OFF|$(toolchain_id)"
}
llama_cpp_ensure() {
    local patch="${1:-/content/q4_hdump.patch}" psha=none cc key archs t0=$SECONDS have
    [ -f "$patch" ] && psha=$(sha256sum "$patch" | cut -c1-64)
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '. ' || true)
    have=$(cat $LLAMA_CPP_DIR/.prebuilt_key 2>/dev/null || true)
    for archs in "$LLAMA_CPP_FAT_ARCHS" "${cc}-real"; do
        [ "$have" = "$(llama_cpp_key "$archs" "$psha")" ] && return 0
    done
    for archs in "$LLAMA_CPP_FAT_ARCHS" "${cc}-real"; do
        key=$(llama_cpp_key "$archs" "$psha")
        rm -rf "$LLAMA_CPP_DIR"
        if prebuilt get llama.cpp "$key" "$LLAMA_CPP_DIR"; then
            echo "$key" > $LLAMA_CPP_DIR/.prebuilt_key
            log "llama.cpp ${LLAMA_CPP_COMMIT:0:12} (${archs}) restored in $((SECONDS - t0)) s"
            return 0
        fi
    done
    archs="${LLAMA_CPP_BUILD_ARCHS:-${cc}-real}"
    key=$(llama_cpp_key "$archs" "$psha")
    rm -rf "$LLAMA_CPP_DIR"
    git init -q "$LLAMA_CPP_DIR"
    git -C "$LLAMA_CPP_DIR" remote add origin https://github.com/ggml-org/llama.cpp
    git -C "$LLAMA_CPP_DIR" fetch -q --depth 1 origin "$LLAMA_CPP_COMMIT"
    git -C "$LLAMA_CPP_DIR" checkout -q --detach FETCH_HEAD
    [ "$(git -C "$LLAMA_CPP_DIR" rev-parse HEAD)" = "$LLAMA_CPP_COMMIT" ] || { log "FATAL: llama.cpp checkout mismatch" >&2; return 1; }
    [ "$psha" = none ] || git -C "$LLAMA_CPP_DIR" apply "$patch"
    cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${archs}" \
        -DGGML_CUDA_FA_ALL_QUANTS=OFF -DLLAMA_CURL=OFF > /content/logs/llama_cmake.log 2>&1 \
        || { tail -n 30 /content/logs/llama_cmake.log >&2; return 1; }
    # shellcheck disable=SC2086
    cmake --build "$LLAMA_CPP_DIR/build" --target $LLAMA_CPP_TARGETS -j "$(nproc)" > /content/logs/llama_build.log 2>&1 \
        || { grep -m 20 -B 2 -A 8 error /content/logs/llama_build.log >&2; return 1; }
    echo "$key" > $LLAMA_CPP_DIR/.prebuilt_key
    log "llama.cpp ${LLAMA_CPP_COMMIT:0:12} (${archs}) built in $((SECONDS - t0)) s"
    prebuilt put llama.cpp "$key" "$LLAMA_CPP_DIR" --exclude .git --exclude CMakeFiles --exclude '*.o' \
        --recipe "{\"commit\": \"${LLAMA_CPP_COMMIT}\", \"patch_sha256\": \"${psha}\", \"archs\": \"${archs}\", \"targets\": \"${LLAMA_CPP_TARGETS}\", \"toolchain\": \"$(toolchain_id)\"}"
}

# cuda_toolkit_ensure: on a GPU-less Colab VM (8-core High-RAM CPU runtime, used to prebuild when GPUs are scarce),
# install the CUDA packages the GPU image ships, at the GPU image's versions, so toolchain_id and every build key match.
cuda_toolkit_ensure() {
    command -v nvidia-smi >/dev/null && command -v nvcc >/dev/null && return 0   # a GPU image already has them
    local pkgs="cuda-nvcc-13-0=13.0.88-1 cuda-crt-13-0=13.0.88-1 cuda-cccl-13-0=13.0.85-1 cuda-cudart-dev-13-0=13.0.96-1
        cuda-driver-dev-13-0=13.0.96-1 cuda-nvrtc-dev-13-0=13.0.88-1 libcublas-dev-13-0=13.1.1.3-1
        cuda-nvml-dev-13-0=13.0.87-1 cuda-culibos-dev-13-0=13.0.85-1 cuda-cupti-dev-13-0=13.0.85-1
        libnvjitlink-dev-13-0=13.0.88-1" p missing=0
    for p in $pkgs; do dpkg -s "${p%%=*}" >/dev/null 2>&1 || missing=1; done
    if [ "$missing" = 1 ]; then
        [ -f /etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list ] || {
            wget -q -O /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
            dpkg -i /tmp/cuda-keyring.deb >/dev/null; }
        apt-get -qq update && apt-get -qq install -y --no-install-recommends $pkgs >/dev/null
        ln -sfn /usr/local/cuda-13.0 /usr/local/cuda
    fi
    export PATH=/usr/local/cuda/bin:$PATH
    nvcc --version | tail -n 1
}

# PolyStrata Linux + CUDA builds. poly_cached_get OUT TREE_KEY ARCHS TARGETS... restores OUT (a bin dir) for that
# tree (TREE_KEY = hash of the source archive + diff) when someone built it before; poly_cached_put saves it after a
# build. poly_ccache_restore brings back the shared ccache so a new branch compiles in ~1.5 min.
POLY_CMAKE_FLAGS="-DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_Q6K_EXPERTS=ON"
poly_key() { local tk="$1" archs="$2"; shift 2; recipe_key "poly_v1|${tk}|${archs}|$*|${POLY_CMAKE_FLAGS}|$(toolchain_id)"; }
poly_cached_get() {
    local out="$1" tk="$2" archs="$3"; shift 3
    local key; key=$(poly_key "$tk" "$archs" "$@")
    [ "$(cat "$out/.prebuilt_key" 2>/dev/null)" = "$key" ] && return 0
    rm -rf "$out"
    prebuilt get polystrata "$key" "$out" || return 1
    echo "$key" > "$out/.prebuilt_key"
}
poly_cached_put() {
    local out="$1" tk="$2" archs="$3"; shift 3
    local key; key=$(poly_key "$tk" "$archs" "$@")
    echo "$key" > "$out/.prebuilt_key"
    prebuilt put polystrata "$key" "$out" --exclude .prebuilt_key \
        --recipe "{\"tree_key\": \"${tk}\", \"archs\": \"${archs}\", \"targets\": \"$*\", \"toolchain\": \"$(toolchain_id)\"}"
}
poly_ccache_restore() {  # once per VM, only when something must compile: build tools + the shared ccache
    [ -n "${CCACHE_DIR:-}" ] || return 0
    mkdir -p "$CCACHE_DIR"
    (
        flock 9
        command -v ccache >/dev/null && command -v ninja >/dev/null \
            || { apt-get -qq update && apt-get -qq install -y ccache ninja-build >/dev/null; }
        [ -f "$CCACHE_DIR/.prebuilt.json" ] || [ -f "$CCACHE_DIR/.prebuilt_miss" ] && exit 0
        prebuilt get ccache "$(recipe_key "ccache_v1|$(toolchain_id)")" "$CCACHE_DIR" || touch "$CCACHE_DIR/.prebuilt_miss"
    ) 9> /content/.ccache_restore.lock
}

# poly_ccache_save: once at the end of a job that compiled PolyStrata (ccache checks its own hits, so an older
# ccache can only cost a miss, never a wrong object).
poly_ccache_save() {
    [ -d "${CCACHE_DIR:-}" ] || return 0
    prebuilt put ccache "$(recipe_key "ccache_v1|$(toolchain_id)")" "$CCACHE_DIR" --exclude .prebuilt.json \
        --exclude .prebuilt_miss
}

# prebuilt_wait: hold the job's exit until background Drive saves land; fails if a download failed verification.
prebuilt_wait() { prebuilt wait; }

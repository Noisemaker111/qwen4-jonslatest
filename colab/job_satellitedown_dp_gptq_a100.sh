#!/bin/bash
# Colab A100-SXM4-40GB (SM80, ~83 GB RAM, ~236 GB disk) satellitedown v2 Exact-DP GPTQ job:
# 1. Verify pinned KLD corpus (SHA-256 57bd512a..., 68,010 bytes) — fail fast, never generate WikiText-2
# 2. Build pinned llama.cpp (-DCMAKE_CUDA_ARCHITECTURES=80 -DGGML_CUDA_FA_ALL_QUANTS=OFF) + q4_hdump.patch
#    IN PARALLEL with downloading pinned satellitedown/Qwen4-35B-A3B-Abliterated-GGUF Q8_0 (HF_HUB_DISABLE_XET=1)
#    (uses Google Drive cache at /content/drive/MyDrive/qwen4_cache if mounted)
# 3. Dump per-expert Hessians + satellitedown-native imatrix (tokens=65536) using -ncmoe 8 -c 512 -ngl 99 -fa on
#    (verify peak VRAM <= 36 GiB and 40/40 layers SHA-256 complete)
# 4. Compute 32-chunk Q8_0 KLD baseline on pinned kld_corpus.txt
# 5. Build + GPU-GPTQ (damp=1.0, chunk=128) + 32-chunk KLD verify + PLE-strip BOTH exact-DP recipes:
#    - dp_q6q8_29g: satellitedown-v2-DP-Q6Q8-29G-GPTQd1 (budget_c_isobyte_q6_97plus: 43 Q8_0 / 38 Q6_K / 42 Q5_K)
#    - dp_4bit_20g: satellitedown-v2-DP-4bit-20G-GPTQd1 (budget_a_20_5gib: 93 IQ4_XS / 28 Q5_K / 2 Q6_K)
set -euo pipefail
cd /content
mkdir -p /content/out /content/hdump_satv2 /content/kld_satv2 /content/logs /content/state/stages /content/models/SATV2_Q8

if [ -f /content/drive_cache.sh ]; then
    # shellcheck disable=SC1091
    source /content/drive_cache.sh
fi

EXPECTED_KLD_SHA256="57bd512a0efeb29f65499a0a9f16e8edcc365058a9ea515af9f30217336c4f63"
EXPECTED_KLD_BYTES=68010
KLD_CORPUS="/content/kld_corpus.txt"

RUN_ID="${RUN_ID:-a100_satv2_dp_gptq_$(date -u +%Y%m%dT%H%M%SZ)}"
JOB_NAME="${JOB_NAME:-job_satv2_dp_a100}"
RUN_STATE_PATH="${RUN_STATE_PATH:-/content/logs/${RUN_ID}.state.json}"
RUN_EVENTS_PATH="${RUN_EVENTS_PATH:-/content/logs/${RUN_ID}.events.jsonl}"
STAGE_DIR="/content/state/stages"

Q8="/content/models/SATV2_Q8/Qwen4-35B-A3B-Abliterated-Q8_0.gguf"
DP29_IMAT="/content/out/Qwen4-35B-A3B-satellitedown-v2-DP-Q6Q8-29G-imat.gguf"
DP29_GPTQ="/content/out/Qwen4-35B-A3B-satellitedown-v2-DP-Q6Q8-29G-GPTQd1.gguf"
DP20_IMAT="/content/out/Qwen4-35B-A3B-satellitedown-v2-DP-4bit-20G-imat.gguf"
DP20_GPTQ="/content/out/Qwen4-35B-A3B-satellitedown-v2-DP-4bit-20G-GPTQd1.gguf"

TOKENS="${TOKENS:-65536}"
DAMP="${DAMP:-1.0}"
PRIOR="${PRIOR:-256}"
HELD="${HELD:-random}"
# Order dp_q6q8_29g first so peak disk stays well below 235 GiB (>=40 GiB headroom at every step)
CANDIDATES="${CANDIDATES:-dp_q6q8_29g,dp_4bit_20g}"
MOE_FLAGS="${MOE_FLAGS:--ncmoe 8}"
THREADS="${THREADS:-$(nproc)}"
GPTQ_CHUNK="${GPTQ_CHUNK:-128}"
STRIP_PLE="${STRIP_PLE:-1}"
MAX_VRAM_MIB="${MAX_VRAM_MIB:-36864}"

# Pinned build, package, and weight revisions (never floating HEAD/latest)
LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-59b716523f1ba73be12a9f0f51eb4c072b7fa523}"
PIP_HUGGINGFACE_HUB_VERSION="${PIP_HUGGINGFACE_HUB_VERSION:-2.6.0}"
PIP_DATASETS_VERSION="${PIP_DATASETS_VERSION:-5.2.0}"
PIP_GGUF_VERSION="${PIP_GGUF_VERSION:-0.19.0}"
HF_Q8_REPO="${HF_Q8_REPO:-satellitedown/Qwen4-35B-A3B-Abliterated-GGUF}"
HF_Q8_FILE="${HF_Q8_FILE:-Qwen4-35B-A3B-Abliterated-Q8_0.gguf}"
HF_Q8_REVISION="${HF_Q8_REVISION:-be19ebfc6fc2407b873fad6b17ef47d65d04e00a}"
EXPECTED_Q8_SHA256="${EXPECTED_Q8_SHA256:-8f28cb2bd8e8d1f20207ad7ca90250b7aac5a272a2e0b1ef1874e929fecafd3b}"
CALIB_WIKITEXT_REVISION="${CALIB_WIKITEXT_REVISION:-b08601e04326c79dfdd32d625aee71d232d685c3}"
CALIB_CODEPARROT_REVISION="${CALIB_CODEPARROT_REVISION:-4db92d2ec0c1b4c41eeb439cfae16854511d9dcd}"
CALIB_GSM8K_REVISION="${CALIB_GSM8K_REVISION:-740312add88f781978c0658806c59bc2815b9866}"
CACHED_SHA256_MIN_BYTES="${CACHED_SHA256_MIN_BYTES:-67108864}"

CURRENT_STAGE="init"
CURRENT_ARTIFACT=""

publish_stage() {
    local stage="$1" status="$2" progress="${3:-}" artifact="${4:-}" exit_code="${5:-}"
    CURRENT_STAGE="$stage"
    if [ -n "$artifact" ]; then
        CURRENT_ARTIFACT="$artifact"
    fi
    python3 - "$RUN_STATE_PATH" "$RUN_EVENTS_PATH" "$RUN_ID" "$JOB_NAME" "$stage" "$status" "$progress" "$CURRENT_ARTIFACT" "$exit_code" <<'PY'
import json, os, sys, time
from pathlib import Path

state_path, events_path, run_id, job_name, stage, status, progress, artifact, exit_code_s = sys.argv[1:10]
now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
exit_code = int(exit_code_s) if exit_code_s and exit_code_s.lstrip('-').isdigit() else None

def update_json(p: Path, check_run_id: bool):
    cur = {}
    if p.is_file():
        try:
            cur = json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            cur = {}
    if check_run_id and cur.get('run_id') and cur.get('run_id') != run_id:
        return
    cur.setdefault('host', 'colab')
    cur.setdefault('run_id', run_id)
    cur.setdefault('job_name', job_name)
    cur['stage'] = stage
    cur['status'] = status
    if progress:
        cur['progress'] = progress
    if artifact:
        cur['artifact'] = artifact
    if exit_code is not None:
        cur['exit_code'] = exit_code
    cur['updated_at'] = now
    tmp = p.with_suffix(p.suffix + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(cur, indent=2), encoding='utf-8')
    os.replace(tmp, p)

update_json(Path(state_path), False)
update_json(Path('/content/active_job.json'), True)
with open(events_path, 'a', encoding='utf-8') as ef:
    ef.write(json.dumps({
        'timestamp_utc': now,
        'run_id': run_id,
        'host': 'colab',
        'stage': stage,
        'status': status,
        'progress': progress or None,
        'artifact': artifact or None,
        'exit_code': exit_code,
    }) + '\n')
PY
}

on_exit() {
    local rc=$?
    if [ "$rc" -ne 0 ]; then
        publish_stage "$CURRENT_STAGE" "failed" "exited rc=$rc" "$CURRENT_ARTIFACT" "$rc" || true
        echo "[$(date +%T)] FATAL: job failed at stage=${CURRENT_STAGE} rc=${rc}" >&2
    fi
}
trap on_exit EXIT

stage_key_hash() {
    printf '%s' "$1" | sha256sum | awk '{print substr($1,1,16)}'
}

cached_sha256() {
    local exact=0
    if [ "${1:-}" = "--exact" ]; then
        exact=1
        shift
    fi
    local target="$1"
    [ -f "$target" ] || { echo "FATAL: cached_sha256 target missing: $target" >&2; return 1; }
    python3 - "$target" "$exact" "$CACHED_SHA256_MIN_BYTES" <<'PY'
import hashlib, os, sys

target = sys.argv[1]
force_exact = sys.argv[2] == '1'
min_cache_bytes = int(sys.argv[3])
st = os.stat(target)
size = int(st.st_size)
mtime_ns = int(getattr(st, 'st_mtime_ns', int(st.st_mtime * 1e9)))
ino = int(getattr(st, 'st_ino', 0))
sidecar = target + '.sha256'

if (not force_exact) and size >= min_cache_bytes and os.path.isfile(sidecar):
    try:
        parts = open(sidecar, encoding='utf-8').read().strip().split()
        if len(parts) >= 3 and len(parts[0]) == 64 and int(parts[1]) == size and int(parts[2]) == mtime_ns:
            if len(parts) < 4 or int(parts[3]) == ino:
                print(parts[0])
                raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        pass

h = hashlib.sha256()
with open(target, 'rb') as f:
    while True:
        chunk = f.read(8 * 1024 * 1024)
        if not chunk:
            break
        h.update(chunk)
digest = h.hexdigest()
tmp = f'{sidecar}.tmp.{os.getpid()}'
try:
    with open(tmp, 'w', encoding='utf-8') as sf:
        sf.write(f'{digest} {size} {mtime_ns} {ino}\n')
    os.replace(tmp, sidecar)
except OSError:
    try:
        if os.path.exists(tmp):
            os.unlink(tmp)
    except OSError:
        pass
print(digest)
PY
}

stage_is_valid() {
    local stage="$1" expected_key="$2"
    shift 2
    local marker="${STAGE_DIR}/${stage}.done.json"
    [ -f "$marker" ] || return 1
    python3 - "$marker" "$expected_key" "$CACHED_SHA256_MIN_BYTES" "$@" <<'PY'
import hashlib, json, os, sys

marker, expected_key, min_cache_s, *paths = sys.argv[1:]
min_cache_bytes = int(min_cache_s)
try:
    data = json.loads(open(marker, encoding='utf-8').read())
except Exception:
    raise SystemExit(1)
if not data.get('ok') or data.get('stage_key') != expected_key:
    raise SystemExit(1)
recorded = data.get('artifacts')
if not isinstance(recorded, dict) or not paths:
    raise SystemExit(1)

def file_sha256(path: str) -> str:
    st = os.stat(path)
    size = int(st.st_size)
    mtime_ns = int(getattr(st, 'st_mtime_ns', int(st.st_mtime * 1e9)))
    ino = int(getattr(st, 'st_ino', 0))
    sidecar = path + '.sha256'
    if size >= min_cache_bytes and os.path.isfile(sidecar):
        try:
            parts = open(sidecar, encoding='utf-8').read().strip().split()
            if len(parts) >= 3 and len(parts[0]) == 64 and int(parts[1]) == size and int(parts[2]) == mtime_ns:
                if len(parts) < 4 or int(parts[3]) == ino:
                    return parts[0]
        except Exception:
            pass
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    tmp = f'{sidecar}.tmp.{os.getpid()}'
    try:
        with open(tmp, 'w', encoding='utf-8') as sf:
            sf.write(f'{digest} {size} {mtime_ns} {ino}\n')
        os.replace(tmp, sidecar)
    except OSError:
        pass
    return digest

for p in paths:
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        raise SystemExit(1)
    rec = recorded.get(p)
    if not isinstance(rec, dict):
        raise SystemExit(1)
    if os.path.getsize(p) != int(rec.get('bytes', -1)):
        raise SystemExit(1)
    exp_sha = rec.get('sha256')
    if not exp_sha or file_sha256(p) != exp_sha:
        raise SystemExit(1)
raise SystemExit(0)
PY
}

stage_mark_done() {
    local stage="$1" stage_key="$2"
    shift 2
    local marker="${STAGE_DIR}/${stage}.done.json"
    local primary="${1:-}"
    python3 - "$marker" "$RUN_ID" "$stage" "$stage_key" "$primary" "$CACHED_SHA256_MIN_BYTES" "$@" <<'PY'
import hashlib, json, os, sys, time

marker, run_id, stage, stage_key, primary, min_cache_s, *paths = sys.argv[1:]
min_cache_bytes = int(min_cache_s)

def file_sha256(path: str) -> str:
    st = os.stat(path)
    size = int(st.st_size)
    mtime_ns = int(getattr(st, 'st_mtime_ns', int(st.st_mtime * 1e9)))
    ino = int(getattr(st, 'st_ino', 0))
    sidecar = path + '.sha256'
    if size >= min_cache_bytes and os.path.isfile(sidecar):
        try:
            parts = open(sidecar, encoding='utf-8').read().strip().split()
            if len(parts) >= 3 and len(parts[0]) == 64 and int(parts[1]) == size and int(parts[2]) == mtime_ns:
                if len(parts) < 4 or int(parts[3]) == ino:
                    return parts[0]
        except Exception:
            pass
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    tmp = f'{sidecar}.tmp.{os.getpid()}'
    try:
        with open(tmp, 'w', encoding='utf-8') as sf:
            sf.write(f'{digest} {size} {mtime_ns} {ino}\n')
        os.replace(tmp, sidecar)
    except OSError:
        pass
    return digest

artifacts = {}
for p in paths:
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        raise SystemExit(f"stage_mark_done: artifact missing or empty: {p}")
    artifacts[p] = {
        'bytes': int(os.path.getsize(p)),
        'sha256': file_sha256(p),
    }

primary_info = artifacts.get(primary, {})
payload = {
    'ok': True,
    'run_id': run_id,
    'stage': stage,
    'stage_key': stage_key,
    'artifact': primary or None,
    'artifact_bytes': primary_info.get('bytes'),
    'artifact_sha256': primary_info.get('sha256'),
    'artifacts': artifacts,
    'completed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
}
tmp = f'{marker}.tmp.{os.getpid()}'
with open(tmp, 'w', encoding='utf-8') as f:
    json.dump(payload, f, indent=2)
os.replace(tmp, marker)
PY
}

# Run a command while sampling nvidia-smi peak VRAM (verifies A100 <= 36 GiB budget)
run_with_vram_probe() {
    local label="$1"
    shift
    local peak_file="/content/logs/vram_peak_${label}.txt"
    : > "$peak_file"
    (
      peak=0
      while true; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 0)
        if [[ "$used" =~ ^[0-9]+$ ]] && [ "$used" -gt "$peak" ]; then
          peak="$used"
          echo "$peak" > "$peak_file"
        fi
        sleep 2
      done
    ) &
    local mon_pid=$!
    local rc=0
    "$@" || rc=$?
    kill "$mon_pid" 2>/dev/null || true
    wait "$mon_pid" 2>/dev/null || true
    local peak_mib
    peak_mib=$(cat "$peak_file" 2>/dev/null | tail -n 1 || echo 0)
    echo "[$(date +%T)] [${label}] peak VRAM=${peak_mib:-0} MiB (limit=${MAX_VRAM_MIB} MiB)"
    if [ "${peak_mib:-0}" -gt "$MAX_VRAM_MIB" ]; then
        echo "[$(date +%T)] WARNING: [${label}] peak VRAM ${peak_mib} MiB exceeded limit ${MAX_VRAM_MIB} MiB" >&2
    fi
    return "$rc"
}

# 0. Preflight hardware check + verify pinned KLD corpus + required bundled files
publish_stage "verify_inputs" "running" "preflight hardware & pinned KLD corpus"
echo "[$(date +%T)] === Qwen4 satellitedown v2 Exact-DP GPTQ on Colab A100-40GB ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap --format=csv,noheader
free -h | head -n 2
df -h /content | tail -n 1
echo "[$(date +%T)] Config: MOE_FLAGS='${MOE_FLAGS}' THREADS=${THREADS} GPTQ_CHUNK=${GPTQ_CHUNK} CANDIDATES=${CANDIDATES} STRIP_PLE=${STRIP_PLE}"

if [ ! -f "$KLD_CORPUS" ]; then
    echo "[$(date +%T)] FATAL: Pinned KLD corpus missing at ${KLD_CORPUS}. Never silently generate WikiText-2!" >&2
    exit 1
fi
ACTUAL_KLD_BYTES=$(wc -c < "$KLD_CORPUS" | tr -d '[:space:]')
ACTUAL_KLD_SHA256=$(sha256sum "$KLD_CORPUS" | awk '{print $1}')
if [ "$ACTUAL_KLD_BYTES" != "$EXPECTED_KLD_BYTES" ] || [ "$ACTUAL_KLD_SHA256" != "$EXPECTED_KLD_SHA256" ]; then
    echo "[$(date +%T)] FATAL: Pinned KLD corpus mismatch: got ${ACTUAL_KLD_BYTES} bytes sha256=${ACTUAL_KLD_SHA256}, expected ${EXPECTED_KLD_BYTES} bytes sha256=${EXPECTED_KLD_SHA256}" >&2
    exit 1
fi
for req_file in /content/q4_hdump.patch /content/gptq_quant.py /content/strip_ple_shard.py /content/obliterated_dp_quant_plan.json; do
    if [ ! -f "$req_file" ]; then
        echo "[$(date +%T)] FATAL: Required bundled file missing: ${req_file}" >&2
        exit 1
    fi
done
PATCH_SHA256=$(sha256sum /content/q4_hdump.patch | awk '{print $1}')
GPTQ_PY_SHA256=$(sha256sum /content/gptq_quant.py | awk '{print $1}')
echo "[$(date +%T)] Verified pinned KLD corpus (${ACTUAL_KLD_BYTES} B, sha256=${ACTUAL_KLD_SHA256})"

# 1. Parallel pinned llama.cpp build (SM80 on A100, FA_ALL_QUANTS=OFF) + pinned satellitedown-Q8_0 download
publish_stage "setup_build_and_download" "running" "pinned pip + parallel llama.cpp SM80 build & satellitedown Q8 download"
echo "[$(date +%T)] Starting parallel pinned setup (llama.cpp=${LLAMA_CPP_COMMIT:0:12}, hf_repo=${HF_Q8_REPO}, hf_rev=${HF_Q8_REVISION:0:12})..."
pip install -q \
  "huggingface_hub==${PIP_HUGGINGFACE_HUB_VERSION}" \
  "hf_xet" \
  "datasets==${PIP_DATASETS_VERSION}" \
  "gguf==${PIP_GGUF_VERSION}" > /content/logs/pip.log 2>&1

(
  set -euo pipefail
  need_build=1
  if [ -d /content/llama.cpp/.git ] \
     && [ "$(git -C /content/llama.cpp rev-parse HEAD 2>/dev/null || true)" = "$LLAMA_CPP_COMMIT" ] \
     && grep -q "q4_hdump" /content/llama.cpp/tools/imatrix/imatrix.cpp 2>/dev/null \
     && [ -x /content/llama.cpp/build/bin/llama-imatrix ] \
     && [ -x /content/llama.cpp/build/bin/llama-quantize ] \
     && [ -x /content/llama.cpp/build/bin/llama-perplexity ]; then
    need_build=0
  fi
  if [ "$need_build" -eq 1 ]; then
    rm -rf /content/llama.cpp
    git init /content/llama.cpp > /content/logs/git.log 2>&1
    git -C /content/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp >> /content/logs/git.log 2>&1
    git -C /content/llama.cpp fetch --depth 1 origin "$LLAMA_CPP_COMMIT" >> /content/logs/git.log 2>&1
    git -C /content/llama.cpp checkout --detach FETCH_HEAD >> /content/logs/git.log 2>&1
    ACTUAL_COMMIT=$(git -C /content/llama.cpp rev-parse HEAD)
    if [ "$ACTUAL_COMMIT" != "$LLAMA_CPP_COMMIT" ]; then
      echo "FATAL: llama.cpp checkout mismatch: got ${ACTUAL_COMMIT}, expected ${LLAMA_CPP_COMMIT}" >&2
      exit 1
    fi
    cd /content/llama.cpp
    git apply /content/q4_hdump.patch
    # Try pulling prebuilt SM80 binaries from Google Drive cache if mounted
    CACHE_BIN_REL="llama_cpp_sm80_${LLAMA_CPP_COMMIT:0:12}_${PATCH_SHA256:0:8}"
    if declare -F drive_cache_available >/dev/null 2>&1 && drive_cache_available \
       && drive_cache_pull /content/llama.cpp/build/bin "${CACHE_BIN_REL}/bin" \
       && [ -x /content/llama.cpp/build/bin/llama-imatrix ] \
       && [ -x /content/llama.cpp/build/bin/llama-quantize ] \
       && [ -x /content/llama.cpp/build/bin/llama-perplexity ]; then
      echo "[$(date +%T)] Restored cached SM80 llama.cpp binaries from Drive (${CACHE_BIN_REL})!"
    else
      cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DGGML_CUDA_FA_ALL_QUANTS=OFF -DLLAMA_CURL=OFF > /content/logs/cmake.log 2>&1
      cmake --build build --target llama-imatrix llama-quantize llama-perplexity -j "$(nproc)" > /content/logs/build.log 2>&1
      if declare -F drive_cache_available >/dev/null 2>&1 && drive_cache_available; then
        drive_cache_push /content/llama.cpp/build/bin "${CACHE_BIN_REL}/bin" || true
      fi
    fi
  fi
  echo "[$(date +%T)] llama.cpp SM80 ready at pinned commit ${LLAMA_CPP_COMMIT}!"
) &
PID_BUILD=$!

(
  set -euo pipefail
  # Files >50 GiB on HF Hub require hf_xet (HF_HUB_DISABLE_XET=1 is rejected by Hub API)
  unset HF_HUB_DISABLE_XET || true
  export HF_XET_HIGH_PERFORMANCE=1
  need_dl=1
  if [ -f "$Q8" ]; then
    if [ -n "$EXPECTED_Q8_SHA256" ]; then
      cur_sha=$(cached_sha256 "$Q8")
      if [ "$cur_sha" = "$EXPECTED_Q8_SHA256" ]; then
        need_dl=0
      else
        echo "[$(date +%T)] Existing Q8 SHA-256 mismatch (${cur_sha} != ${EXPECTED_Q8_SHA256}); re-downloading pinned revision ${HF_Q8_REVISION}" >&2
        rm -f "$Q8" "${Q8}.sha256"
      fi
    elif [ -s "$Q8" ]; then
      need_dl=0
    fi
  fi
  if [ "$need_dl" -eq 1 ]; then
    hf download "$HF_Q8_REPO" "$HF_Q8_FILE" \
      --revision "$HF_Q8_REVISION" \
      --local-dir /content/models/SATV2_Q8 > /content/logs/dl_satv2_q8.log 2>&1
    rm -rf /content/models/SATV2_Q8/.cache /root/.cache/huggingface/xet || true
  fi
  [ -s "$Q8" ] || { echo "Q8 model missing or empty after download: $Q8" >&2; exit 1; }
  dl_sha=$(cached_sha256 "$Q8")
  if [ -n "$EXPECTED_Q8_SHA256" ] && [ "$dl_sha" != "$EXPECTED_Q8_SHA256" ]; then
    echo "FATAL: Q8 SHA-256 mismatch after download: got ${dl_sha}, expected ${EXPECTED_Q8_SHA256}" >&2
    exit 1
  fi
  echo "[$(date +%T)] satellitedown-v2 Q8_0 verified (rev=${HF_Q8_REVISION:0:12}, sha256=${dl_sha:0:12})!"
) &
PID_Q8=$!

RC_BUILD=0
wait "$PID_BUILD" || RC_BUILD=$?
RC_Q8=0
wait "$PID_Q8" || RC_Q8=$?
if [ "$RC_BUILD" -ne 0 ] || [ "$RC_Q8" -ne 0 ]; then
    echo "[$(date +%T)] FATAL: Parallel setup failed (build_rc=${RC_BUILD}, q8_rc=${RC_Q8})" >&2
    exit 1
fi

B=/content/llama.cpp/build/bin
export LD_LIBRARY_PATH="${B}:${LD_LIBRARY_PATH:-}"
ACTUAL_LLAMA_CPP_COMMIT=$(git -C /content/llama.cpp rev-parse HEAD)
if [ "$ACTUAL_LLAMA_CPP_COMMIT" != "$LLAMA_CPP_COMMIT" ]; then
    echo "[$(date +%T)] FATAL: llama.cpp HEAD ${ACTUAL_LLAMA_CPP_COMMIT} != pinned ${LLAMA_CPP_COMMIT}" >&2
    exit 1
fi
Q8_SHA256=$(cached_sha256 "$Q8")

# Inspect source Q8_0 tensor counts (blk.40.* MTP presence & PLE presence)
Q8_BLK40_COUNT=$(python3 - "$Q8" <<'PY'
import sys
sys.path.insert(0, '/content/llama.cpp/gguf-py')
import gguf
r = gguf.GGUFReader(sys.argv[1])
b40 = [t.name for t in r.tensors if t.name.startswith('blk.40.')]
ple = [t.name for t in r.tensors if t.name == 'per_layer_token_embd.weight']
print(f"{len(b40)} {len(r.tensors)} {len(ple)}")
PY
)
read -r BLK40_CNT Q8_TOTAL_TENSORS PLE_CNT <<< "$Q8_BLK40_COUNT"
echo "[$(date +%T)] Build + downloads complete! llama.cpp=${LLAMA_CPP_COMMIT:0:12} q8_sha256=${Q8_SHA256:0:12} tensors=${Q8_TOTAL_TENSORS} blk40=${BLK40_CNT} ple=${PLE_CNT}"
df -h /content | tail -n 1

# 2. Calibration corpus (prose 30%, code 40%, math 30%) keyed by TOKENS + pinned dataset revisions
CALIB_KEY=$(stage_key_hash "calib_v2|tokens=${TOKENS}|wikitext103=${CALIB_WIKITEXT_REVISION}:0.3|codeparrot=${CALIB_CODEPARROT_REVISION}:0.4|gsm8k_half=${CALIB_GSM8K_REVISION}:0.3")
publish_stage "calib_corpus" "running" "tokens=${TOKENS}"
if ! stage_is_valid "calib_corpus" "$CALIB_KEY" /content/calib_satv2.txt; then
    rm -f "${STAGE_DIR}/calib_corpus.done.json" /content/calib_satv2.txt /content/calib_satv2.txt.sha256
    python3 - "$TOKENS" "$CALIB_WIKITEXT_REVISION" "$CALIB_CODEPARROT_REVISION" "$CALIB_GSM8K_REVISION" <<'EOF'
import sys
from datasets import load_dataset
tokens = int(sys.argv[1])
wiki_rev, code_rev, gsm_rev = sys.argv[2:5]
budget = tokens * 4
parts = []
def take(ds, field, n, fmt=lambda r, f: r[f]):
    s = ''
    for r in ds:
        s += fmt(r, field) + '\n\n'
        if len(s) > n:
            break
    parts.append(s)
take(load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='train', streaming=True, revision=wiki_rev), 'text', budget * 0.3)
take(load_dataset('codeparrot/codeparrot-clean-valid', split='train', streaming=True, revision=code_rev), 'content', budget * 0.4)
g = load_dataset('openai/gsm8k', 'main', split='train', revision=gsm_rev)
take(g.select(range(len(g) // 2, len(g))), None, budget * 0.3, lambda r, f: f"Question: {r['question']}\nAnswer: {r['answer']}")
with open('/content/calib_satv2.txt', 'w', encoding='utf-8') as f:
    f.write('\n\n'.join(parts))
EOF
    CALIB_SHA256=$(cached_sha256 --exact /content/calib_satv2.txt)
    stage_mark_done "calib_corpus" "$CALIB_KEY" /content/calib_satv2.txt
else
    echo "[$(date +%T)] Resuming verified calib_corpus (key=${CALIB_KEY})"
    CALIB_SHA256=$(cached_sha256 --exact /content/calib_satv2.txt)
fi
echo "$CALIB_SHA256" > /content/hdump_satv2/calib.sha256

# 3. A100 Hessian dump + satellitedown-native imatrix (-ncmoe 8 -c 512 -ngl 99 -fa on)
COMMON="${MOE_FLAGS} -c 512 -ngl 99 -fa on -t ${THREADS}"
HDUMP_KEY=$(stage_key_hash "hdump_satv2_a100_v1|q8=${Q8_SHA256}|calib=${CALIB_SHA256}|patch=${PATCH_SHA256}|llama=${LLAMA_CPP_COMMIT}|common=${COMMON}")
HDUMP_MANIFEST="/content/hdump_satv2/hdump_manifest.json"
publish_stage "hessian_dump" "running" "key=${HDUMP_KEY}"

write_hdump_manifest() {
    python3 - "$HDUMP_MANIFEST" "$HDUMP_KEY" "$CACHED_SHA256_MIN_BYTES" <<'PY'
import hashlib, json, os, sys

manifest_path, hdump_key, min_cache_s = sys.argv[1:4]
min_cache_bytes = int(min_cache_s)

def file_sha256(path: str) -> str:
    st = os.stat(path)
    size = int(st.st_size)
    mtime_ns = int(getattr(st, 'st_mtime_ns', int(st.st_mtime * 1e9)))
    ino = int(getattr(st, 'st_ino', 0))
    sidecar = path + '.sha256'
    if size >= min_cache_bytes and os.path.isfile(sidecar):
        try:
            parts = open(sidecar, encoding='utf-8').read().strip().split()
            if len(parts) >= 3 and len(parts[0]) == 64 and int(parts[1]) == size and int(parts[2]) == mtime_ns:
                if len(parts) < 4 or int(parts[3]) == ino:
                    return parts[0]
        except Exception:
            pass
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    tmp = f'{sidecar}.tmp.{os.getpid()}'
    try:
        with open(tmp, 'w', encoding='utf-8') as sf:
            sf.write(f'{digest} {size} {mtime_ns} {ino}\n')
        os.replace(tmp, sidecar)
    except OSError:
        pass
    return digest

files = {}
required = ['/content/hdump_satv2/imatrix.gguf']
for l in range(40):
    required.append(f'/content/hdump_satv2/L{l}_in.bin')
    required.append(f'/content/hdump_satv2/L{l}_down.bin')
for p in required:
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        raise SystemExit(f"FATAL: missing or empty Hessian dump file: {p}")
    files[p] = {'bytes': int(os.path.getsize(p)), 'sha256': file_sha256(p)}
payload = {'hdump_key': hdump_key, 'files': files}
tmp = f'{manifest_path}.tmp.{os.getpid()}'
with open(tmp, 'w', encoding='utf-8') as f:
    json.dump(payload, f, indent=2, sort_keys=True)
os.replace(tmp, manifest_path)
PY
}

verify_hdump_complete() {
    [ -f "$HDUMP_MANIFEST" ] || return 1
    python3 - "$HDUMP_MANIFEST" "$HDUMP_KEY" "$CACHED_SHA256_MIN_BYTES" <<'PY'
import hashlib, json, os, sys

manifest_path, hdump_key, min_cache_s = sys.argv[1:4]
min_cache_bytes = int(min_cache_s)
try:
    m = json.loads(open(manifest_path, encoding='utf-8').read())
except Exception:
    raise SystemExit(1)
if m.get('hdump_key') != hdump_key:
    raise SystemExit(1)
files = m.get('files')
if not isinstance(files, dict):
    raise SystemExit(1)

def file_sha256(path: str) -> str:
    st = os.stat(path)
    size = int(st.st_size)
    mtime_ns = int(getattr(st, 'st_mtime_ns', int(st.st_mtime * 1e9)))
    ino = int(getattr(st, 'st_ino', 0))
    sidecar = path + '.sha256'
    if size >= min_cache_bytes and os.path.isfile(sidecar):
        try:
            parts = open(sidecar, encoding='utf-8').read().strip().split()
            if len(parts) >= 3 and len(parts[0]) == 64 and int(parts[1]) == size and int(parts[2]) == mtime_ns:
                if len(parts) < 4 or int(parts[3]) == ino:
                    return parts[0]
        except Exception:
            pass
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    tmp = f'{sidecar}.tmp.{os.getpid()}'
    try:
        with open(tmp, 'w', encoding='utf-8') as sf:
            sf.write(f'{digest} {size} {mtime_ns} {ino}\n')
        os.replace(tmp, sidecar)
    except OSError:
        pass
    return digest

required = ['/content/hdump_satv2/imatrix.gguf']
for l in range(40):
    required.append(f'/content/hdump_satv2/L{l}_in.bin')
    required.append(f'/content/hdump_satv2/L{l}_down.bin')
for p in required:
    rec = files.get(p)
    if not isinstance(rec, dict) or not os.path.isfile(p) or os.path.getsize(p) == 0:
        raise SystemExit(1)
    if os.path.getsize(p) != int(rec.get('bytes', -1)):
        raise SystemExit(1)
    if file_sha256(p) != rec.get('sha256'):
        raise SystemExit(1)
raise SystemExit(0)
PY
}

if ! stage_is_valid "hessian_dump" "$HDUMP_KEY" /content/hdump_satv2/imatrix.gguf "$HDUMP_MANIFEST" || ! verify_hdump_complete; then
    echo "[$(date +%T)] Dumping per-expert Hessians + imatrix on A100 (${COMMON}, key=${HDUMP_KEY})..."
    rm -f /content/hdump_satv2/L*.bin /content/hdump_satv2/L*.bin.sha256 /content/hdump_satv2/imatrix.gguf /content/hdump_satv2/imatrix.gguf.sha256 "$HDUMP_MANIFEST" /content/hdump_satv2/done
    run_with_vram_probe "imatrix_satv2" env Q4_HDUMP=/content/hdump_satv2 "$B/llama-imatrix" -m "$Q8" -f /content/calib_satv2.txt $COMMON -o /content/hdump_satv2/imatrix.gguf > /content/logs/imatrix_satv2.log 2>&1
    echo "$CALIB_SHA256" > /content/hdump_satv2/calib.sha256
    write_hdump_manifest
    verify_hdump_complete || { echo "[$(date +%T)] FATAL: Incomplete Hessian dump after llama-imatrix!" >&2; exit 1; }
    touch /content/hdump_satv2/done
    stage_mark_done "hessian_dump" "$HDUMP_KEY" "/content/hdump_satv2/imatrix.gguf" "$HDUMP_MANIFEST"
    echo "[$(date +%T)] Hessian dump complete (40/40 layers SHA-256 verified)!"
    if declare -F drive_cache_available >/dev/null 2>&1 && drive_cache_available; then
        echo "[$(date +%T)] Caching satellitedown-v2 Hessians + imatrix to Drive..."
        drive_cache_push /content/hdump_satv2 "hdump_satv2_${HDUMP_KEY}" || true
    fi
else
    echo "[$(date +%T)] Resuming verified hessian_dump (key=${HDUMP_KEY})"
fi
IMAT_SHA256=$(cached_sha256 /content/hdump_satv2/imatrix.gguf)
df -h /content | tail -n 1

# 4. Compute Q8_0 KLD baseline (-ncmoe 8 -c 512 -ngl 99 -fa on --chunks 32)
KCOMMON="-f ${KLD_CORPUS} --chunks 32 ${COMMON}"
KLD_BASE_KEY=$(stage_key_hash "kld_base_satv2_a100_v1|q8=${Q8_SHA256}|kld=${EXPECTED_KLD_SHA256}|llama=${LLAMA_CPP_COMMIT}|kcommon=${KCOMMON}")
publish_stage "kld_base" "running" "key=${KLD_BASE_KEY}"
if ! stage_is_valid "kld_base" "$KLD_BASE_KEY" /content/kld_satv2/q8_base.kld; then
    echo "[$(date +%T)] Computing satellitedown-v2 Q8_0 KLD baseline (${KCOMMON})..."
    run_with_vram_probe "kld_base" "$B/llama-perplexity" -m "$Q8" $KCOMMON --kl-divergence-base /content/kld_satv2/q8_base.kld > /content/logs/kld_satv2_base.log 2>&1
    stage_mark_done "kld_base" "$KLD_BASE_KEY" "/content/kld_satv2/q8_base.kld"
else
    echo "[$(date +%T)] Resuming verified kld_base (key=${KLD_BASE_KEY})"
fi
BASE_PPL=$(grep -m1 'Final estimate: PPL' /content/logs/kld_satv2_base.log 2>/dev/null || echo "unknown")
echo "[$(date +%T)] satellitedown-v2 Q8_0 baseline: ${BASE_PPL}"

RESULTS_TXT="/content/results_a100_satv2_dp_gptq_${RUN_ID}.txt"
: > "$RESULTS_TXT"

kld_eval() {
    local stage_id="$1" label="$2" model="$3" recipe_key="$4"
    local log_file="/content/logs/kld_${label}_${RUN_ID}.log"
    local model_sha stage_key
    model_sha=$(cached_sha256 "$model")
    stage_key=$(stage_key_hash "kld_eval_satv2_a100_v1|${label}|${recipe_key}|model=${model_sha}|${KLD_BASE_KEY}")
    publish_stage "$stage_id" "running" "KLD ${label}" "$model"
    echo "[$(date +%T)] KLD ${label}..."
    run_with_vram_probe "kld_${label}" "$B/llama-perplexity" -m "$model" $KCOMMON --kl-divergence-base /content/kld_satv2/q8_base.kld --kl-divergence > "$log_file" 2>&1
    local mean_kld same_top_p ppl_line dppl_line
    mean_kld=$(grep -m1 '^Mean    KLD' "$log_file" | awk '{print $3, $4, $5}')
    same_top_p=$(grep -m1 '^Same top p' "$log_file" | awk '{print $4, $5, $6}')
    ppl_line=$(grep -m1 '^Base  model' "$log_file" || true)
    dppl_line=$(grep -m1 '^Final estimate: PPL' "$log_file" || true)
    if [ -z "$mean_kld" ] || [ -z "$same_top_p" ]; then
        echo "[$(date +%T)] FATAL: KLD log ${log_file} missing Mean KLD or Same top p!" >&2
        exit 1
    fi
    # Extract full summary block via Python for clean KLD / Same top-p / dPPL reporting
    local summary_line
    summary_line=$(python3 - "$log_file" "$label" "$EXPECTED_KLD_SHA256" <<'PY'
import re, sys
txt = open(sys.argv[1], encoding='utf-8', errors='replace').read()
label, kld_sha = sys.argv[2], sys.argv[3]
def find(pat):
    m = re.search(pat, txt, re.M)
    return m.group(1).strip() if m else None
mean_kld = find(r'^Mean\s+KLD\s*[:=]?\s+(.+)$')
same_top_p = find(r'^Same top p\s*[:=]?\s+(.+)$')
mean_dppl = find(r'^Mean\s+dPPL\s*[:=]?\s+(.+)$') or find(r'^dPPL\s*[:=]?\s+(.+)$')
base_ppl = find(r'^Mean\s+PPL\(base\)\s*[:=]?\s+(.+)$') or find(r'^Base\s+PPL\s*[:=]?\s+(.+)$')
model_ppl = find(r'^Mean\s+PPL\(Q\)\s*[:=]?\s+(.+)$') or find(r'^Final estimate:\s*PPL\s*=\s*(.+)$')
ppl_ratio = find(r'^Mean\s+PPL\(Q\)/PPL\(base\)\s*[:=]?\s+(.+)$')
parts = [f"{label}", f"Mean KLD: {mean_kld}", f"Same top-p: {same_top_p}"]
if mean_dppl:
    parts.append(f"dPPL: {mean_dppl}")
if ppl_ratio:
    parts.append(f"PPL(Q)/PPL(base): {ppl_ratio}")
if base_ppl:
    parts.append(f"PPL(base): {base_ppl}")
if model_ppl:
    parts.append(f"PPL(Q): {model_ppl}")
parts.append(f"kld_sha256: {kld_sha}")
print(" | ".join(parts))
PY
)
    echo "$summary_line" | tee -a "$RESULTS_TXT" | tee -a /content/results_a100_satv2_dp_gptq.txt
    stage_mark_done "$stage_id" "$stage_key" "$log_file"
}

verify_gptq_manifest() {
    local manifest="$1"
    python3 - "$manifest" <<'PY'
import json, sys
m = json.loads(open(sys.argv[1], encoding='utf-8').read())
if not m.get('complete'):
    raise SystemExit(f"GPTQ manifest not complete: {m}")
if m.get('missing_tensors'):
    raise SystemExit(f"GPTQ manifest has missing_tensors: {m['missing_tensors']}")
if m.get('skipped_missing_dump_tensors'):
    raise SystemExit(f"GPTQ manifest skipped dumps: {m['skipped_missing_dump_tensors']}")
ct = m.get('completed_tensors')
exp_cnt = int(m.get('expected_quant_count', 0))
if not isinstance(ct, dict) or len(ct) != exp_cnt or exp_cnt <= 0:
    raise SystemExit(f"GPTQ manifest completed_tensors count mismatch: got {len(ct) if isinstance(ct, dict) else None}, expected {exp_cnt}")
print(f"[verify_gptq] OK recipe_key={m.get('recipe_key')} covered={m.get('quantized_count',0)+m.get('resumed_count',0)}/{exp_cnt}")
PY
}

purge_rejected_gptq_output() {
    local stage="$1" gptq_out="$2"
    local marker="${STAGE_DIR}/${stage}.done.json"
    local manifest="${gptq_out}.gptq.json"
    local should_purge=0
    local reason=""

    if [ -f "$marker" ]; then
        should_purge=1
        reason="rejected_done_marker"
    elif [ -f "$manifest" ]; then
        if python3 - "$manifest" <<'PY'
import json, sys
try:
    m = json.loads(open(sys.argv[1], encoding='utf-8').read())
except Exception:
    raise SystemExit(0)
if not isinstance(m, dict) or m.get('complete') is True or m.get('status') != 'running':
    raise SystemExit(0)
raise SystemExit(1)
PY
        then
            should_purge=1
            reason="rejected_completed_or_corrupt_manifest"
        fi
    elif [ -f "$gptq_out" ] || [ -f "${gptq_out}.log" ] || [ -f "${gptq_out}.sha256" ]; then
        should_purge=1
        reason="orphan_output_without_running_manifest"
    fi

    if [ "$should_purge" -eq 1 ]; then
        echo "[$(date +%T)] Purging rejected GPTQ state for ${stage} (${reason})" >&2
        rm -f "$marker" "$gptq_out" "${gptq_out}.sha256" "$manifest" "${gptq_out}.log"
    fi
}

run_candidate() {
    local cand="$1" label_base="$2" imat_out="$3" gptq_out="$4" recipe_spec="$5"
    shift 5
    local quant_args=("$@")

    local base_key gptq_key shard1_out
    shard1_out="${gptq_out%.gguf}-00001-of-00002.gguf"
    base_key=$(stage_key_hash "quant_satv2_dp_v1|${cand}|${recipe_spec}|q8=${Q8_SHA256}|imat=${IMAT_SHA256}|llama=${LLAMA_CPP_COMMIT}")
    gptq_key=$(stage_key_hash "gptq_satv2_dp_v1|${base_key}|calib=${CALIB_SHA256}|gptq_py=${GPTQ_PY_SHA256}|damp=${DAMP}|prior=${PRIOR}|held=${HELD}")

    local already_stripped=0
    if [ "$STRIP_PLE" = "1" ] && stage_is_valid "strip_${cand}" "$gptq_key" "$shard1_out" "${shard1_out}.package.json" "${gptq_out}.gptq.json"; then
        echo "[$(date +%T)] Resuming verified stripped ${cand} (${shard1_out})"
        verify_gptq_manifest "${gptq_out}.gptq.json"
        already_stripped=1
    elif ! stage_is_valid "gptq_${cand}" "$gptq_key" "$gptq_out" "${gptq_out}.gptq.json"; then
        purge_rejected_gptq_output "gptq_${cand}" "$gptq_out"

        if ! stage_is_valid "quant_${cand}_imat" "$base_key" "$imat_out"; then
            rm -f "${STAGE_DIR}/quant_${cand}_imat.done.json" "$imat_out" "${imat_out}.sha256"
            publish_stage "quant_${cand}_imat" "running" "llama-quantize ${cand}" "$imat_out"
            echo "[$(date +%T)] Quantizing ${label_base}-imat (${recipe_spec})..."
            "$B/llama-quantize" --allow-requantize --imatrix /content/hdump_satv2/imatrix.gguf \
              "${quant_args[@]}" \
              "$Q8" "$imat_out" Q8_0 "$(nproc)" > "/content/logs/quant_${cand}_imat.log" 2>&1
            stage_mark_done "quant_${cand}_imat" "$base_key" "$imat_out"
        else
            echo "[$(date +%T)] Resuming verified quant_${cand}_imat (key=${base_key})"
        fi

        kld_eval "kld_${cand}_imat" "${label_base}_imat" "$imat_out" "$base_key"

        local gptq_resume_args=()
        if [ -f "$gptq_out" ] && [ -f "${gptq_out}.gptq.json" ]; then
            gptq_resume_args=(--resume)
        fi
        publish_stage "gptq_${cand}" "running" "gptq_quant ${cand} damp=${DAMP} chunk=${GPTQ_CHUNK}" "$gptq_out"
        echo "[$(date +%T)] Running GPTQ on A100 GPU (damp=${DAMP}, prior=${PRIOR}, held=${HELD}, chunk=${GPTQ_CHUNK}) on ${label_base}..."
        python3 /content/gptq_quant.py \
          --q8 "$Q8" --ud "$imat_out" --hdump /content/hdump_satv2 --out "$gptq_out" \
          --damp "$DAMP" --prior "$PRIOR" --held "$HELD" --chunk "$GPTQ_CHUNK" \
          --calib-id "$CALIB_SHA256" \
          --check "${gptq_resume_args[@]}" --no-eval-unsloth \
          2>&1 | tee "/content/logs/gptq_${cand}_${RUN_ID}.log"
        verify_gptq_manifest "${gptq_out}.gptq.json"
        stage_mark_done "gptq_${cand}" "$gptq_key" "$gptq_out" "${gptq_out}.gptq.json"
        rm -f "$imat_out" "${imat_out}.sha256"
        echo "[$(date +%T)] Removed imat intermediate ${imat_out}; free disk:"
        df -h /content | tail -n 1
    else
        echo "[$(date +%T)] Resuming verified gptq_${cand} (key=${gptq_key})"
        verify_gptq_manifest "${gptq_out}.gptq.json"
    fi

    if [ "$already_stripped" -eq 0 ]; then
        kld_eval "kld_${cand}_gptq" "${label_base}_gptqd1" "$gptq_out" "$gptq_key"
        if [ "$STRIP_PLE" = "1" ] && [ -f /content/strip_ple_shard.py ]; then
            publish_stage "strip_${cand}" "running" "stripping 20.3 GB PLE shard from ${cand}" "$shard1_out"
            echo "[$(date +%T)] Stripping 20.3 GB PLE shard -> ${shard1_out} (Q8 blk40=${BLK40_CNT})..."
            local splice_args=()
            if [ "${BLK40_CNT:-0}" -gt 0 ]; then
                splice_args=(--splice-donor "$Q8" --splice-prefix "blk.40.")
            fi
            python3 /content/strip_ple_shard.py "$gptq_out" "$shard1_out" \
              --gguf-py /content/llama.cpp/gguf-py "${splice_args[@]}" \
              2>&1 | tee "/content/logs/strip_${cand}_${RUN_ID}.log"
            stage_mark_done "strip_${cand}" "$gptq_key" "$shard1_out" "${shard1_out}.package.json" "${gptq_out}.gptq.json"
            rm -f "$gptq_out" "${gptq_out}.sha256"
            echo "[$(date +%T)] Stripped PLE and removed monolithic ${gptq_out}; free disk:"
            df -h /content | tail -n 1
        fi
    fi
}

IFS=',' read -r -a CAND_LIST <<< "$CANDIDATES"
for cand in "${CAND_LIST[@]}"; do
    case "$cand" in
        dp_q6q8_29g)
            # Exact budget_c_isobyte_q6_97plus from research/obliterated_dp_quant_plan.json (43 Q8_0 / 38 Q6_K / 42 Q5_K)
            run_candidate "dp_q6q8_29g" "satv2_dp_q6q8_29g" "$DP29_IMAT" "$DP29_GPTQ" \
              "dp_budget_c_isobyte_q6_97plus:43Q8_38Q6K_42Q5K" \
              --tensor-type "blk\.(6|7)\.ffn_down_exps=Q6_K" \
              --tensor-type "blk\.(0|1|2|3|14|17|18|22|24|25|26|27|28|29|30|31|32|33|34|35|36|37)\.ffn_gate_exps=Q6_K" \
              --tensor-type "blk\.(0|1|2|3|26|32|33|34|35|36|37|38|39|40)\.ffn_up_exps=Q6_K" \
              --tensor-type "blk\.(4|5|6|7|8|9|10|11|12|13|15|16|19|20|21|23)\.ffn_gate_exps=Q5_K" \
              --tensor-type "blk\.(4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|27|28|29|31)\.ffn_up_exps=Q5_K"
            ;;
        dp_4bit_20g)
            # Exact budget_a_20_5gib from research/obliterated_dp_quant_plan.json (93 IQ4_XS / 28 Q5_K / 2 Q6_K)
            run_candidate "dp_4bit_20g" "satv2_dp_4bit_20g" "$DP20_IMAT" "$DP20_GPTQ" \
              "dp_budget_a_20_5gib:93IQ4XS_28Q5K_2Q6K" \
              --tensor-type "blk\.(35|39)\.ffn_down_exps=Q6_K" \
              --tensor-type "blk\.(0|1|2|3|14|16|17|18|20|21|22|23|24|25|26|27|28|29|30|31|32|33|34|36|37|38|40)\.ffn_down_exps=Q5_K" \
              --tensor-type "blk\.(39)\.ffn_gate_exps=Q5_K" \
              --tensor-type "ffn_.*_exps=IQ4_XS"
            ;;
        *)
            echo "[$(date +%T)] FATAL: Unknown candidate in CANDIDATES: ${cand}" >&2
            exit 1
            ;;
    esac
done

MANIFEST="/content/out/a100_satv2_dp_gptq_manifest_${RUN_ID}.json"
publish_stage "finalize" "running" "writing verified manifest" "$MANIFEST"
python3 - "$MANIFEST" "$RUN_ID" "$LLAMA_CPP_COMMIT" "$HF_Q8_REPO" "$HF_Q8_REVISION" "$Q8_SHA256" "$PIP_HUGGINGFACE_HUB_VERSION" "$PIP_DATASETS_VERSION" "$PIP_GGUF_VERSION" "$EXPECTED_KLD_SHA256" "$CALIB_SHA256" "$CALIB_WIKITEXT_REVISION" "$CALIB_CODEPARROT_REVISION" "$CALIB_GSM8K_REVISION" "$CANDIDATES" "$RESULTS_TXT" "$MOE_FLAGS" "$GPTQ_CHUNK" "$BLK40_CNT" "$Q8_TOTAL_TENSORS" <<'PY'
import json, os, sys, time
(
    manifest_path, run_id, commit, hf_repo, hf_rev, q8_sha,
    hf_v, ds_v, gguf_v, kld_sha, calib_sha, wiki_rev, code_rev, gsm_rev, candidates, results_txt, moe_flags, gptq_chunk, blk40_cnt, total_tensors,
) = sys.argv[1:21]
lines = [l.strip() for l in open(results_txt, encoding='utf-8').read().splitlines() if l.strip()]
payload = {
    'schema_version': 2,
    'ok': True,
    'run_id': run_id,
    'hardware': 'colab_a100_40gb',
    'moe_flags': moe_flags,
    'gptq_chunk': int(gptq_chunk),
    'llama_cpp_commit': commit,
    'hf_q8_repo': hf_repo,
    'hf_q8_revision': hf_rev,
    'q8_sha256': q8_sha,
    'q8_total_tensors': int(total_tensors),
    'q8_blk40_tensors': int(blk40_cnt),
    'pip_versions': {
        'huggingface_hub': hf_v,
        'datasets': ds_v,
        'gguf': gguf_v,
    },
    'kld_corpus_sha256': kld_sha,
    'kld_corpus_bytes': 68010,
    'kld_context': 512,
    'kld_chunks': 32,
    'calib_sha256': calib_sha,
    'calib_dataset_revisions': {
        'Salesforce/wikitext': wiki_rev,
        'codeparrot/codeparrot-clean-valid': code_rev,
        'openai/gsm8k': gsm_rev,
    },
    'candidates': [c for c in candidates.split(',') if c],
    'results': lines,
    'completed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
}
tmp = f'{manifest_path}.tmp.{os.getpid()}'
with open(tmp, 'w', encoding='utf-8') as f:
    json.dump(payload, f, indent=2)
os.replace(tmp, manifest_path)
PY

publish_stage "complete" "done" "all A100 satellitedown-v2 DP GPTQ candidates verified" "$MANIFEST" "0"
echo "[$(date +%T)] A100_SATV2_DP_GPTQ_ALL_DONE manifest=${MANIFEST}"
touch /content/a100_satv2_dp_gptq.done

#!/bin/bash
# VPS job: quantize OBLITERATED-Q6-97Plus (all dense Q8_0 + sensitive blk.0..3,24..39 ffn_down_exps Q8_0
# + remaining routed experts Q6_K with imatrix), run 32-chunk KLD vs obl_q8_base.kld on pinned KLD corpus,
# then strip 20.3 GiB PLE shard & splice all 30 blk.40.* embedded MTP tensors into Shard 1 with verified package gate!
set -euo pipefail
cd /srv/qwen4

EXPECTED_KLD_SHA256="57bd512a0efeb29f65499a0a9f16e8edcc365058a9ea515af9f30217336c4f63"
EXPECTED_KLD_BYTES=68010
KLD_CORPUS="/srv/qwen4/kld_corpus.txt"

B=/srv/qwen4/llama.cpp/build/bin
Q8=/srv/qwen4/models/OBLITERATED_Q8/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf
DONOR=/srv/qwen4/models/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
IMAT=/srv/qwen4/models/imatrix_unsloth.gguf_file
OUT_DIR=/srv/qwen4/models/OBLITERATED_MINE
OUT="${OUT_DIR}/Qwen4-35B-A3B-OBLITERATED-Q6-97Plus.gguf"
SHARD1="${OUT_DIR}/Qwen4-35B-A3B-OBLITERATED-Q6-97Plus-Q8PLE-00001-of-00002.gguf"
PKG_MANIFEST="${SHARD1}.package.json"
KLD_BASE=/srv/qwen4/kld/obl_q8_base.kld
EXPECTED_SPLICE_COUNT="${EXPECTED_SPLICE_COUNT:-30}"
PLE_SHARD="${PLE_SHARD:-}"
CACHED_SHA256_MIN_BYTES="${CACHED_SHA256_MIN_BYTES:-67108864}"

mkdir -p "$OUT_DIR" /srv/qwen4/logs

RUN_ID="${RUN_ID:-vps_q6_97plus_$(date -u +%Y%m%dT%H%M%SZ)}"
JOB_NAME="job_obl_q6_97plus"
ACTIVE_JSON="/srv/qwen4/active_job.json"
EVENTS_JSONL="/srv/qwen4/logs/${RUN_ID}.events.jsonl"
CURRENT_STAGE="init"
CURRENT_ARTIFACT=""
CURRENT_LOG="/srv/qwen4/logs/job_obl_q6_97plus.out"
RECIPE_SPEC="blk.([0-3]|2[4-9]|3[0-9]).ffn_down_exps=Q8_0;ffn_.*_exps=Q6_K;base=Q8_0;c=512;chunks=32"

publish_stage() {
    local stage="$1" status="$2" progress="${3:-}" artifact="${4:-}" log_path="${5:-}" exit_code="${6:-}"
    CURRENT_STAGE="$stage"
    [ -n "$artifact" ] && CURRENT_ARTIFACT="$artifact"
    [ -n "$log_path" ] && CURRENT_LOG="$log_path"
    python3 - "$ACTIVE_JSON" "$EVENTS_JSONL" "$RUN_ID" "$JOB_NAME" "${RECIPE_KEY:-pending}" "$$" "$stage" "$status" "$progress" "$CURRENT_ARTIFACT" "$CURRENT_LOG" "$exit_code" <<'PY'
import json, os, sys, time
from pathlib import Path

active_p, events_p, run_id, job_name, recipe_key, pid_s, stage, status, progress, artifact, log_path, rc_s = sys.argv[1:13]
now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
exit_code = int(rc_s) if rc_s and rc_s.lstrip('-').isdigit() else None
p = Path(active_p)
cur = {}
if p.is_file():
    try:
        cur = json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        cur = {}
if cur.get('run_id') != run_id:
    cur = {'started_at': now}
cur.update({
    'host': 'vps',
    'run_id': run_id,
    'job_name': job_name,
    'recipe_key': recipe_key,
    'pid': int(pid_s),
    'status': status,
    'stage': stage,
    'progress': progress or None,
    'artifact': artifact or None,
    'log_path': log_path or None,
    'exit_code': exit_code,
    'updated_at': now,
})
if status in ('done', 'failed', 'stopped'):
    cur['finished_at'] = now
tmp = p.with_suffix('.json.tmp.' + str(os.getpid()))
tmp.write_text(json.dumps(cur, indent=2), encoding='utf-8')
os.replace(tmp, p)
with open(events_p, 'a', encoding='utf-8') as ef:
    ef.write(json.dumps({
        'timestamp_utc': now,
        'run_id': run_id,
        'host': 'vps',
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
        publish_stage "$CURRENT_STAGE" "failed" "exited rc=$rc" "$CURRENT_ARTIFACT" "$CURRENT_LOG" "$rc" || true
        echo "[$(date +%T)] FATAL: VPS job failed at stage=${CURRENT_STAGE} rc=${rc}" >&2
    fi
}
trap on_exit EXIT

# 0. Verify pinned KLD corpus and required inputs (item #4)
publish_stage "verify_inputs" "running" "verifying pinned KLD corpus & inputs"
for req in "$Q8" "$DONOR" "$IMAT" "$KLD_BASE" "$KLD_CORPUS" /srv/qwen4/strip_ple_shard.py; do
    if [ ! -f "$req" ]; then
        echo "[$(date +%T)] FATAL: Required input missing: $req" >&2
        exit 1
    fi
done
ACTUAL_KLD_BYTES=$(wc -c < "$KLD_CORPUS" | tr -d '[:space:]')
ACTUAL_KLD_SHA256=$(sha256sum "$KLD_CORPUS" | awk '{print $1}')
if [ "$ACTUAL_KLD_BYTES" != "$EXPECTED_KLD_BYTES" ] || [ "$ACTUAL_KLD_SHA256" != "$EXPECTED_KLD_SHA256" ]; then
    echo "[$(date +%T)] FATAL: Pinned KLD corpus mismatch: got ${ACTUAL_KLD_BYTES} B sha256=${ACTUAL_KLD_SHA256}, expected ${EXPECTED_KLD_BYTES} B sha256=${EXPECTED_KLD_SHA256}" >&2
    exit 1
fi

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

# Exact recipe key covering immutable input SHA-256s, KLD corpus, donor, tools, llama.cpp commit, and quant recipe (item #18/#20)
Q8_SHA256=$(cached_sha256 "$Q8")
IMAT_SHA256=$(cached_sha256 "$IMAT")
DONOR_SHA256=$(cached_sha256 "$DONOR")
KLD_BASE_SHA256=$(cached_sha256 "$KLD_BASE")
STRIP_PY_SHA256=$(cached_sha256 /srv/qwen4/strip_ple_shard.py)
LLAMA_CPP_COMMIT=$(git -C /srv/qwen4/llama.cpp rev-parse HEAD 2>/dev/null || echo "unknown")
RECIPE_KEY=$(printf '%s' "q6_97plus_v2|${RECIPE_SPEC}|q8=${Q8_SHA256}|imat=${IMAT_SHA256}|donor=${DONOR_SHA256}|kld_base=${KLD_BASE_SHA256}|kld=${EXPECTED_KLD_SHA256}|strip_py=${STRIP_PY_SHA256}|llama=${LLAMA_CPP_COMMIT}|splice=${EXPECTED_SPLICE_COUNT}|ple=${PLE_SHARD}" | sha256sum | awk '{print substr($1,1,16)}')
STAGE_DIR="${OUT_DIR}/.stages/${RECIPE_KEY}"
mkdir -p "$STAGE_DIR"
echo "[$(date +%T)] run_id=${RUN_ID} recipe_key=${RECIPE_KEY} q8_sha256=${Q8_SHA256:0:12} kld_sha256=${ACTUAL_KLD_SHA256:0:12} llama=${LLAMA_CPP_COMMIT:0:12}"

stage_is_valid() {
    local stage="$1"
    shift
    local marker="${STAGE_DIR}/${stage}.done.json"
    [ -f "$marker" ] || return 1
    python3 - "$marker" "$RECIPE_KEY" "$CACHED_SHA256_MIN_BYTES" "$@" <<'PY'
import hashlib, json, os, sys

marker, recipe_key, min_cache_s, *paths = sys.argv[1:]
min_cache_bytes = int(min_cache_s)
try:
    d = json.loads(open(marker, encoding='utf-8').read())
except Exception:
    raise SystemExit(1)
if not d.get('ok') or d.get('recipe_key') != recipe_key:
    raise SystemExit(1)
recorded = d.get('artifacts')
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
    local stage="$1"
    shift
    local marker="${STAGE_DIR}/${stage}.done.json"
    local primary="${1:-}"
    python3 - "$marker" "$RUN_ID" "$RECIPE_KEY" "$stage" "$primary" "$CACHED_SHA256_MIN_BYTES" "$@" <<'PY'
import hashlib, json, os, sys, time

marker, run_id, recipe_key, stage, primary, min_cache_s, *paths = sys.argv[1:]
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
    'recipe_key': recipe_key,
    'stage': stage,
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

# Stage 1: Quantize monolithic GGUF (resumes cleanly if already verified for this exact RECIPE_KEY)
if ! stage_is_valid "quantize" "$OUT"; then
    publish_stage "quantize" "running" "llama-quantize Q6-97Plus" "$OUT" "/srv/qwen4/logs/quant_obl_q6_97plus.log"
    echo "[$(date +%T)] Quantizing OBLITERATED-Q6-97Plus..."
    "$B/llama-quantize" --allow-requantize --imatrix "$IMAT" \
      --tensor-type "blk\.([0-3]|2[4-9]|3[0-9])\.ffn_down_exps=Q8_0" \
      --tensor-type "ffn_.*_exps=Q6_K" \
      "$Q8" "$OUT" Q8_0 12 > /srv/qwen4/logs/quant_obl_q6_97plus.log 2>&1
    stage_mark_done "quantize" "$OUT"
    echo "[$(date +%T)] Quantized -> $(ls -lh "$OUT")"
else
    echo "[$(date +%T)] Resuming verified quantize stage (recipe_key=${RECIPE_KEY}) -> $(ls -lh "$OUT")"
fi

# Stage 2: 32-chunk KLD vs obl_q8_base.kld (preserved separately in q6_97plus.kld.done even if packaging fails)
KLD_LOG="/srv/qwen4/logs/kld_obl_q6_97plus.log"
KLD_DONE="${OUT_DIR}/q6_97plus.kld.done"
if ! stage_is_valid "kld" "$KLD_DONE" "$KLD_LOG"; then
    publish_stage "kld" "running" "32-chunk KLD on pinned corpus" "$OUT" "$KLD_LOG"
    echo "[$(date +%T)] Running 32-chunk KLD vs obl_q8_base.kld..."
    "$B/llama-perplexity" -m "$OUT" -f "$KLD_CORPUS" -c 512 --chunks 32 -t 12 \
      --kl-divergence-base "$KLD_BASE" --kl-divergence > "$KLD_LOG" 2>&1
    grep -E "Mean    KLD|Median  KLD|Same top p|RMS" "$KLD_LOG" | tee "$KLD_DONE"
    grep -q "Same top p" "$KLD_DONE" || { echo "[$(date +%T)] FATAL: KLD output missing Same top p!" >&2; exit 1; }
    stage_mark_done "kld" "$KLD_DONE" "$KLD_LOG"
else
    echo "[$(date +%T)] Resuming verified kld stage (recipe_key=${RECIPE_KEY})"
    cat "$KLD_DONE"
fi

# Stage 3: Strip 20.3 GiB PLE shard & splice 30 blk.40.* MTP tensors, verify shard1_transfer_ready=true
# (and package_ready=true ONLY when PLE_SHARD is supplied and verified) before marking .done (items #18, #19)
STRIP_LOG="/srv/qwen4/logs/strip_obl_q6_97plus.log"
if ! stage_is_valid "package" "$SHARD1" "$PKG_MANIFEST"; then
    publish_stage "package" "running" "strip PLE + splice blk.40.* + verify manifest" "$SHARD1" "$STRIP_LOG"
    echo "[$(date +%T)] Stripping 20.3 GiB PLE shard and splicing ${EXPECTED_SPLICE_COUNT} blk.40.* MTP tensors..."
    PY=/srv/qwen4/venv/bin/python3
    [ -x "$PY" ] || PY=python3
    STRIP_ARGS=("$OUT" "$SHARD1" --splice-donor "$DONOR" --splice-prefix "blk.40." --expected-splice-count "$EXPECTED_SPLICE_COUNT")
    if [ -n "$PLE_SHARD" ]; then
        STRIP_ARGS+=(--ple-shard "$PLE_SHARD")
    fi
    "$PY" /srv/qwen4/strip_ple_shard.py "${STRIP_ARGS[@]}" > "$STRIP_LOG" 2>&1

    python3 - "$PKG_MANIFEST" "$PLE_SHARD" <<'PY'
import json, sys
m = json.loads(open(sys.argv[1], encoding='utf-8').read())
ple_shard = sys.argv[2]
if m.get('shard1_transfer_ready') is not True:
    raise SystemExit(f"FATAL: package manifest is NOT shard1_transfer_ready=true: {m}")
if m.get('checks', {}).get('mtp_identity_verified') is not True:
    raise SystemExit(f"FATAL: MTP raw-byte verification did not pass: {m}")
if ple_shard:
    if m.get('package_ready') is not True or m.get('checks', {}).get('ple_identity_verified') is not True:
        raise SystemExit(f"FATAL: package_ready/ple_identity_verified must be true when --ple-shard is supplied: {m}")
else:
    if m.get('package_ready') is not False or m.get('checks', {}).get('ple_identity_verified') is not False:
        raise SystemExit(f"FATAL: package_ready/ple_identity_verified must stay false when --ple-shard is omitted: {m}")
print(
    f"[verify_package] OK shard1_transfer_ready=true package_ready={str(m['package_ready']).lower()} "
    f"shard1_sha256={m['shard1']['sha256']} tensors={m['coverage']['shard1_tensors']}/{m['coverage']['total_tensors_with_ple']}"
)
PY
    stage_mark_done "package" "$SHARD1" "$PKG_MANIFEST"
else
    echo "[$(date +%T)] Resuming verified package stage (recipe_key=${RECIPE_KEY}) -> $(ls -lh "$SHARD1")"
fi

# Emit final .done ONLY after quantize, KLD, AND verified shard1_transfer_ready=true all pass!
PKG_READY_FLAG=$(python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print('true' if m.get('package_ready') else 'false')" "$PKG_MANIFEST")
{
    cat "$KLD_DONE"
    echo "SHARD1_TRANSFER_READY=true PACKAGE_READY=${PKG_READY_FLAG} SHARD1=${SHARD1} MANIFEST=${PKG_MANIFEST} RECIPE_KEY=${RECIPE_KEY} RUN_ID=${RUN_ID}"
} > "${OUT_DIR}/q6_97plus.done"

publish_stage "complete" "done" "quantize + kld + verified shard1_transfer_ready (package_ready=${PKG_READY_FLAG})" "$SHARD1" "$STRIP_LOG" "0"
echo "[$(date +%T)] ALL DONE -> $(ls -lh "$SHARD1") (manifest: ${PKG_MANIFEST}, package_ready=${PKG_READY_FLAG})"

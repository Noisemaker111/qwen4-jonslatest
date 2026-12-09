#!/bin/bash
# ExLlamaV3 trellis quantization (mul1 codebook) of OBLITERATUS/Qwen4-35B-A3B-OBLITERATED on a Colab A100/H100-80GB,
# scored on the pinned Q8_0 gate with llama.cpp's own KLD / same-top formulas (colab/exl3_tool.py).
#   1. Setup: exllamav3 at a pinned commit (its CUDA extension restored from Drive or JIT-built and saved), the HF BF16
#      checkpoint (reused when already on the VM), the Q8_0 teacher logits on the pinned 32 x 512 corpus.
#   2. Smoke: convert.py quantizes the n-gram (PLE) table at NGRAM_BITS (default 8) into a standalone
#      ngram_embedding.safetensors (core and table stay separable: pair the core with our Q8_0 PLE, or this table),
#      then stops after SMOKE_MODULES modules.
#   3. Full convert.py (-b BITS -hq -cb mul1) resumes that work dir (-r), checkpointed every 120 s.
#   4. Gate: pinned KLD vs Q8_0; manifest (sha256 of every file + full tensor layout + quantization config); Drive copy.
# Launch (SMOKE_ONLY=1 stops after step 3):
#   python colab/job.py pack-run <session> colab/job_exl3_mul1_a100.sh colab/exl3_tool.py colab/qah_kl_heal.py \
#     colab/qwen4_stream.py [--env BITS=4.5 --env SMOKE_ONLY=1]
# Then to the VPS: python colab/relay_to_vps.py push <session> /content/exl3/out --dest /srv/qwen4/models/OBLITERATED-EXL3-mul1
set -euo pipefail
cd /content
source /content/lib_job.sh

BITS="${BITS:-4.5}"
HQ="${HQ:-1}"
HEAD_BITS="${HEAD_BITS:-8}"
MTP_BITS="${MTP_BITS:-4}"
NGRAM_BITS="${NGRAM_BITS:-8}"
CODEBOOK="${CODEBOOK:-mul1}"
MAE="${MAE:-}"                      # --moe_affinity_eps (per-expert Hessians), e.g. 0.01; empty = off
SMOKE_MODULES="${SMOKE_MODULES:-6}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"
EXL3_COMMIT="${EXL3_COMMIT:-56e52987512477e61531ea52b9faaf2b885b0f8f}"   # tag v1.7.0
TARGET_REPO="${TARGET_REPO:-OBLITERATUS/Qwen4-35B-A3B-OBLITERATED}"
TARGET_REVISION="${TARGET_REVISION:-f0e908ccd78b6138c1282bf95c45c3750c72a148}"
PIP_HUGGINGFACE_HUB_VERSION="${PIP_HUGGINGFACE_HUB_VERSION:-2.6.0}"
EXPECTED_Q8_SHA256="${EXPECTED_Q8_SHA256:-d3ca8df19aa68a98fc632e9772c27b6ce109ba3615a4fe859d4075e507f628d9}"
# the Q8_0 logits on the pinned corpus a previous job on this VM already made (job_qah_kl_heal.sh's q8_base.kld)
TEACHER_KLD="${TEACHER_KLD:-/content/qah/q8_base.kld}"

EXL=/content/exllamav3
HF_DIR=/content/target_obl
SRC=/content/exl3/src
W=/content/exl3
TAG="b${BITS}$([ "$HQ" = 1 ] && echo -hq)-h${HEAD_BITS}-ng${NGRAM_BITS}-${CODEBOOK}${MAE:+-mae${MAE}}"
OUT="$W/out/OBLITERATED-EXL3-${CODEBOOK}-${TAG}"
WORK="$W/work_${TAG}"
mkdir -p "$W/out"

# 0. Preflight
publish_stage "preflight" "running" "hardware, pinned corpus, bundled tools, disk"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
free -h | head -n 2
df -h /content | tail -n 1
verify_kld_corpus /content/kld_corpus.txt
for f in exl3_tool.py qah_kl_heal.py lib_job.sh stage_util.py milestone.py prebuilt.py; do
    [ -s "/content/$f" ] || { log "FATAL: bundled file missing: $f" >&2; exit 1; }
done
case "$TEACHER_KLD" in /*) ;; *) log "FATAL: TEACHER_KLD is not a Linux path (launcher shell rewrote it?): $TEACHER_KLD" >&2; exit 1 ;; esac
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')
[ "$VRAM_MIB" -ge 70000 ] || { log "FATAL: needs an 80 GB GPU, have ${VRAM_MIB} MiB" >&2; exit 1; }
FREE_GB=$(df -BG --output=avail /content | tail -n 1 | tr -dc '0-9')
HELD_GB=$( { du -sBG "$HF_DIR" "$W" 2>/dev/null || true; } | awk '{s+=$1} END {print s+0}')
# checkpoint 106 + output ~45 (core ~24 + 8-bit n-gram table ~21) + work copy of the core ~25
NEED_GB=180
[ $(( FREE_GB + HELD_GB )) -ge "$NEED_GB" ] || { log "FATAL: need >=${NEED_GB} GB for this job on /content, have $(( FREE_GB + HELD_GB )) GB" >&2; exit 1; }
[ -d /content/drive/MyDrive ] || log "WARNING: Drive not mounted; milestones stay on this VM only"

# 1. Setup: exllamav3 + its extension, HF checkpoint, Python deps
publish_stage "setup" "running" "exllamav3 ${EXL3_COMMIT:0:12}, extension, HF checkpoint"
if [ "$(git -C "$EXL" rev-parse HEAD 2>/dev/null)" != "$EXL3_COMMIT" ]; then
    rm -rf "$EXL"; git init -q "$EXL"
    git -C "$EXL" remote add origin https://github.com/turboderp-org/exllamav3
    git -C "$EXL" fetch -q --depth 1 origin "$EXL3_COMMIT"
    git -C "$EXL" checkout -q --detach FETCH_HEAD
fi
[ "$(git -C "$EXL" rev-parse HEAD)" = "$EXL3_COMMIT" ] || { log "FATAL: exllamav3 checkout mismatch" >&2; exit 1; }
pip_ensure "huggingface_hub==${PIP_HUGGINGFACE_HUB_VERSION}" "ninja==1.13.2" "marisa_trie==1.4.2" "llguidance==1.9.1" \
    "pyyaml==6.0.4" > /content/logs/pip_exl3.log 2>&1 || { tail -n 20 /content/logs/pip_exl3.log >&2; exit 1; }
export PYTHONPATH="$EXL:/content${PYTHONPATH:+:$PYTHONPATH}"
CC_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')
export TORCH_CUDA_ARCH_LIST="$CC_ARCH" TORCH_EXTENSIONS_DIR=/content/exl3_ext MAX_JOBS="$(nproc)"
EXT_KEY=$(recipe_key "exl3_ext_v1|${EXL3_COMMIT}|${CC_ARCH}|$(python3 -c 'import torch;print(torch.__version__)')|$(toolchain_id)")
T0=$SECONDS
if ! { [ "$(cat "$TORCH_EXTENSIONS_DIR/.prebuilt_key" 2>/dev/null)" = "$EXT_KEY" ] || prebuilt get exl3_ext "$EXT_KEY" "$TORCH_EXTENSIONS_DIR"; }; then
    rm -rf "$TORCH_EXTENSIONS_DIR"
    python3 -c "import exllamav3.ext" > /content/logs/exl3_ext_build.log 2>&1 || { tail -n 40 /content/logs/exl3_ext_build.log >&2; exit 1; }
    echo "$EXT_KEY" > "$TORCH_EXTENSIONS_DIR/.prebuilt_key"
    log "exllamav3 extension built in $((SECONDS - T0)) s"
    prebuilt put exl3_ext "$EXT_KEY" "$TORCH_EXTENSIONS_DIR" --recipe "{\"commit\": \"${EXL3_COMMIT}\", \"arch\": \"${CC_ARCH}\"}"
fi
echo "$EXT_KEY" > "$TORCH_EXTENSIONS_DIR/.prebuilt_key"
python3 -c "import exllamav3, exllamav3.ext; print('exllamav3', exllamav3.__version__ if hasattr(exllamav3,'__version__') else '?')"
if [ ! -s "$HF_DIR/model.safetensors.index.json" ]; then
    export HF_XET_HIGH_PERFORMANCE=1
    hf download "$TARGET_REPO" --revision "$TARGET_REVISION" --exclude "gguf/*" --local-dir "$HF_DIR" > /content/logs/dl_hf.log 2>&1
fi
[ -s "$HF_DIR/model.safetensors.index.json" ] && [ -s "$HF_DIR/tokenizer-compat/tokenizer.json" ] \
    || { log "FATAL: HF checkpoint incomplete at $HF_DIR" >&2; exit 1; }
# convert.py's input: a view of the checkpoint (symlinks, nothing copied) with what exllamav3 needs that this repo
# lacks. tokenizer.json lives under tokenizer-compat/, and the config declares one MTP layer while the checkpoint
# holds no mtp.* tensor (PolyStrata takes MTP from the GGUF's blk.40), so the view's config declares none.
python3 - "$HF_DIR" "$SRC" <<'PY'
import json, os, sys
hf, src = sys.argv[1:3]
os.makedirs(src, exist_ok=True)
for name in os.listdir(hf):
    dst = os.path.join(src, name)
    if name != "config.json" and not os.path.lexists(dst):
        os.symlink(os.path.join(hf, name), dst)
tok = os.path.join(src, "tokenizer.json")
if not os.path.lexists(tok):
    os.symlink(os.path.join(hf, "tokenizer-compat", "tokenizer.json"), tok)
cfg = json.load(open(os.path.join(hf, "config.json")))
keys = json.load(open(os.path.join(hf, "model.safetensors.index.json")))["weight_map"]
tc = cfg.get("text_config", cfg)
if not any(k.startswith("mtp.") for k in keys) and tc.get("mtp_num_hidden_layers"):
    print(f"view: checkpoint has no mtp.* tensors; mtp_num_hidden_layers {tc['mtp_num_hidden_layers']} -> 0")
    tc["mtp_num_hidden_layers"] = 0
json.dump(cfg, open(os.path.join(src, "config.json"), "w"), indent=2)
PY
log "setup done in $((SECONDS - T0)) s"

# 2. Teacher: Q8_0 logits on the pinned corpus (reused from this VM, else Drive, else made from the pinned Q8_0)
publish_stage "teacher" "running" "Q8_0 logits on the pinned 32 x 512 corpus"
TEACHER_KEY=$(stage_key_hash "q8_teacher_v1|${EXPECTED_Q8_SHA256}|$(cached_sha256 /content/kld_corpus.txt)|c512x32")
if [ ! -s "$TEACHER_KLD" ] && ! milestone_restore q8_teacher "$TEACHER_KEY"; then
    Q8=/content/models/Q8/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf
    fetch_pinned obl_q8 "$Q8"
    llama_cpp_ensure /content/q4_hdump.patch
    mkdir -p "$(dirname "$TEACHER_KLD")"
    /content/llama.cpp/build/bin/llama-perplexity -m "$Q8" -f /content/kld_corpus.txt --chunks 32 -c 512 -ncmoe 8 -ngl 99 \
        -fa on -t "$(nproc)" --kl-divergence-base "$TEACHER_KLD" > /content/logs/kld_teacher.log 2>&1
fi
python3 - "$TEACHER_KLD" <<'PY'
import sys
from qah_kl_heal import kl_base_header
h = kl_base_header(sys.argv[1])
assert (h["n_ctx"], h["n_chunk"], h["n_vocab"]) == (512, 32, 248320), (h["n_ctx"], h["n_chunk"], h["n_vocab"])
print(f"teacher: {h['n_chunk']} chunks x {h['n_ctx']}, {h['n_chunk'] * h['rows']} scored positions")
PY
milestone q8_teacher "$TEACHER_KEY" "$TEACHER_KLD"

CONVERT_ARGS=(-i "$SRC" -o "$OUT" -w "$WORK" -b "$BITS" -hb "$HEAD_BITS" -mb "$MTP_BITS" -ngb "$NGRAM_BITS" -cb "$CODEBOOK")
[ "$HQ" = 1 ] && CONVERT_ARGS+=(-hq)
[ -n "$MAE" ] && CONVERT_ARGS+=(-mae "$MAE")
CONV_KEY=$(stage_key_hash "exl3_convert_v1|${EXL3_COMMIT}|${TARGET_REVISION}|${TAG}")
CLOG=/content/logs/exl3_convert_${TAG}.log

# 3. Smoke = the first SMOKE_MODULES modules of the real job (the n-gram table is quantized first, inside convert.py,
#    which reads the row width from the model: util/convert_ngram.py assumes 160-wide rows, this model's are 128).
#    The full run resumes the same work dir, so the smoke's work is kept.
if ! stage_is_valid exl3_convert "$CONV_KEY" "$OUT/config.json" && [ ! -s "$WORK/args.json" ]; then
    publish_stage "smoke" "running" "n-gram table + convert.py --max_module ${SMOKE_MODULES}" "$OUT"
    T0=$SECONDS
    python3 "$EXL/convert.py" "${CONVERT_ARGS[@]}" --max_module "$SMOKE_MODULES" > "$CLOG" 2>&1 \
        || { tail -n 60 "$CLOG" >&2; exit 1; }
    grep -q -- '--max_module reached' "$CLOG" || { tail -n 40 "$CLOG" >&2; log "FATAL: smoke did not reach module ${SMOKE_MODULES}" >&2; exit 1; }
    log "smoke: n-gram table + ${SMOKE_MODULES} modules in $((SECONDS - T0)) s"; grep -v -E '^\s*$' "$CLOG" | tail -n 25
    cp "$CLOG" "$W/smoke_${TAG}.log"
fi
if [ "$SMOKE_ONLY" = 1 ]; then
    milestone_wait
    publish_stage "complete" "done" "smoke ok (${TAG})" "$OUT" "0"
    log "EXL3_SMOKE_DONE ${TAG}"; exit 0
fi

# 4. Full conversion: resumes the work dir (convert.py checkpoints every 120 s)
publish_stage "convert" "running" "convert.py ${TAG}" "$OUT"
if ! stage_is_valid exl3_convert "$CONV_KEY" "$OUT/config.json"; then
    T0=$SECONDS
    # a work dir started before the source view existed points at the raw checkpoint; resume it from the view
    python3 -c "import json,sys; p=sys.argv[1]; a=json.load(open(p)); a['in_dir']=sys.argv[2]; json.dump(a,open(p,'w'),indent=4)" \
        "$WORK/args.json" "$SRC"
    python3 "$EXL/convert.py" -w "$WORK" -r >> "$CLOG" 2>&1 || { tail -n 60 "$CLOG" >&2; exit 1; }
    log "convert done in $((SECONDS - T0)) s"; grep -v -E '^\s*$' "$CLOG" | tail -n 30
    [ -s "$OUT/config.json" ] || { log "FATAL: no config.json in $OUT" >&2; exit 1; }
    stage_mark_done exl3_convert "$CONV_KEY" "$OUT/config.json"
fi

# 5. Gate + manifest + Drive copy
publish_stage "kld" "running" "pinned KLD vs Q8_0" "$OUT"
python3 /content/exl3_tool.py kld --model "$OUT" --base "$TEACHER_KLD" --out "$W/results_${TAG}.json" --ngram-ram \
    > "/content/logs/kld_exl3_${TAG}.log" 2>&1 || { tail -n 40 "/content/logs/kld_exl3_${TAG}.log" >&2; exit 1; }
RESULT="${TAG} | $(kld_line "/content/logs/kld_exl3_${TAG}.log")"
log "$RESULT"
publish_stage "manifest" "running" "sha256 + tensor layout" "$OUT"
python3 /content/exl3_tool.py manifest --model "$OUT" --out "$W/manifest_${TAG}.json" --codebook "$CODEBOOK" \
    --source "${TARGET_REPO}@${TARGET_REVISION}" --exllamav3 "$EXL3_COMMIT"
cp "$W/manifest_${TAG}.json" "$OUT/exl3_manifest.json"
milestone_local results "$CONV_KEY" "$W/results_${TAG}.json" "$W/manifest_${TAG}.json" "/content/logs/kld_exl3_${TAG}.log"
# the ~43 GB model does not fit the VM's DriveFS cache (drive_full, 2026-12-06): its off-VM copy is the VPS push
publish_stage "drive_sync" "running" "waiting for milestone copies to reach Drive" "$OUT"
milestone_wait
publish_stage "complete" "done" "$RESULT" "$OUT" "0"
log "EXL3_DONE $RESULT"

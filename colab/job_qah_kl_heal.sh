#!/bin/bash
# KL-heal latest's 4-bit experts (UD-IQ4_XS gate/up + Q4_K down) toward Q8_0 with a same-graph teacher, on a
# 40 GB+ GPU (80 GB: experts resident, batch 16; 40 GB: experts streamed from pinned RAM, batch 8, gates -cmoe). colab/qah_kl_heal.py keeps every quantized code and learns one scale
# multiplier per 256-weight block; the multiplier folds into the GGUF block scales (same size, layout and speed).
#   1. Teacher: qah_kl_heal.py `teacher`, the trainer's own forward with the pinned Q8_0's experts (v1 used an A100
#      llama.cpp teacher, which Q8_0's own experts scored KL 0.155 against: healing fitted the engine gap).
#   2. Sanity, before any training: Q8_0's experts as the student vs that teacher must read <= SANITY_MAX, else exit 3.
#   3. Gates (pinned 32 x 512 corpus vs Q8_0): llama.cpp on this GPU for every snapshot (the curve), llama.cpp on this
#      VM's CPU for the unhealed and the best, and the hybrid "Q8_0 + the student's experts" that bounds the method.
#   4. Results + the best/last snapshots' multipliers (fp16, ~0.27 GB each) to /content/pb/logs for the pool to bring
#      back; the PC folds the same file into the same bytes (qah_kl_heal.py fold) for the PolyStrata gate.
# Launch through the pool (no Drive there, so every input comes from HF and llama.cpp compiles):
#   python colab/compute_stage.py <dir outside repo> colab/job_qah_kl_heal.sh colab/qah_kl_heal.py colab/qwen4_stream.py \
#       colab/gguf_stitch.py [--env STEPS=400]
#   compute run --need vram=40 --gcp-hours 8 --cwd <dir> --out "out/**" -- bash run.sh
set -euo pipefail
cd /content
source /content/lib_job.sh

HEAL_TOKENS="${HEAL_TOKENS:-1048576}"
HEAL_CTX="${HEAL_CTX:-1024}"
FIRST="${FIRST:-32}"
TOPK="${TOPK:-64}"
STEPS="${STEPS:-200}"
SNAP_STEPS="${SNAP_STEPS:-25,50,100,150,200}"
EVAL_EVERY="${EVAL_EVERY:-25}"
BATCH="${BATCH:-}"
LR="${LR:-2e-4}"
SANITY_MAX="${SANITY_MAX:-0.002}"
MOE_FLAGS="${MOE_FLAGS:-auto}"
CPU_GATE="${CPU_GATE:-1}"
STOP_AFTER="${STOP_AFTER:-}"   # sanity: stop after the sanity check and the base gates
THREADS="${THREADS:-$(nproc)}"

LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-59b716523f1ba73be12a9f0f51eb4c072b7fa523}"
PIP_HUGGINGFACE_HUB_VERSION="${PIP_HUGGINGFACE_HUB_VERSION:-2.6.0}"
PIP_DATASETS_VERSION="${PIP_DATASETS_VERSION:-5.2.0}"
PIP_GGUF_VERSION="${PIP_GGUF_VERSION:-0.19.0}"
TARGET_REPO="${TARGET_REPO:-OBLITERATUS/Qwen4-35B-A3B-OBLITERATED}"
TARGET_REVISION="${TARGET_REVISION:-f0e908ccd78b6138c1282bf95c45c3750c72a148}"
CALIB_WIKITEXT_REVISION="${CALIB_WIKITEXT_REVISION:-b08601e04326c79dfdd32d625aee71d232d685c3}"
CALIB_CODEPARROT_REVISION="${CALIB_CODEPARROT_REVISION:-4db92d2ec0c1b4c41eeb439cfae16854511d9dcd}"
CALIB_GSM8K_REVISION="${CALIB_GSM8K_REVISION:-740312add88f781978c0658806c59bc2815b9866}"

W=/content/qah
M=/content/models
Q8=$M/Q8/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf
STU_PREFIX=$M/stu/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE
STUDENT=${STU_PREFIX}-00001-of-00002.gguf
HF_DIR=/content/target_obl_slim
B=/content/llama.cpp/build/bin
PB=/content/pb/logs
CCOMMON="-f /content/kld_corpus.txt --chunks 32 -c 512 -fa on -t ${THREADS} -ngl 0"
mkdir -p "$W" "$PB" "$M/Q8" "$M/stu" /content/logs
RESULTS="$PB/results.txt"
touch "$RESULTS"
res() { echo "$*" | tee -a "$RESULTS"; }

# 0. Preflight: a 40 GB+ GPU and ~170 GB of disk (peak while the slim HF checkpoint downloads: Q8_0 59 + student
#    20.5 + PLE 21.7 + slim HF ~48 + shards in flight; the 38 GB hybrid is gated and deleted before that)
publish_stage "preflight" "running" "hardware, pinned corpus, bundled tools"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | tee "$PB/gpu.txt"
free -g | head -n 2; nproc
df -BG /content | tail -n 1
verify_kld_corpus /content/kld_corpus.txt
for f in qah_kl_heal.py qwen4_stream.py gguf_stitch.py lib_job.sh stage_util.py milestone.py prebuilt.py; do
    [ -s "/content/$f" ] || { log "FATAL: bundled file missing: $f" >&2; exit 1; }
done
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')
[ "$VRAM_MIB" -ge 39000 ] || { log "FATAL: needs a 40 GB+ GPU, have ${VRAM_MIB} MiB" >&2; exit 1; }
if [ "$VRAM_MIB" -ge 70000 ]; then BATCH="${BATCH:-16}"; [ "$MOE_FLAGS" = auto ] && MOE_FLAGS=""
else BATCH="${BATCH:-8}"; [ "$MOE_FLAGS" = auto ] && MOE_FLAGS="-cmoe"; fi
GCOMMON="-f /content/kld_corpus.txt --chunks 32 -c 512 -fa on -t ${THREADS} -ngl 99 ${MOE_FLAGS}"
FREE_GB=$(df -BG --output=avail /content | tail -n 1 | tr -dc '0-9')
HELD_GB=$( { du -sBG $M $W /content/target_obl_slim 2>/dev/null || true; } | awk '{s+=$1} END {print s+0}')
[ $(( FREE_GB + HELD_GB )) -ge 170 ] || { log "FATAL: need >=170 GB on /content, have ${FREE_GB} free + ${HELD_GB} held" >&2; exit 1; }
res "machine | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) ${VRAM_MIB} MiB | $(nproc) vCPU | $(free -g | awk '/Mem:/{print $2}') GB RAM | ${FREE_GB} GB disk | batch ${BATCH} | gate flags '${MOE_FLAGS}'"

# 1. Setup in parallel: llama.cpp, Q8_0, student shard 1, tokenizer (the slim HF checkpoint comes after the hybrid)
publish_stage "setup" "running" "llama.cpp + Q8_0 + student"
pip_ensure "huggingface_hub==${PIP_HUGGINGFACE_HUB_VERSION}" "datasets==${PIP_DATASETS_VERSION}" \
    "gguf==${PIP_GGUF_VERSION}" "safetensors>=0.4.5" "accelerate>=1.2" "transformers>=5.26.0" > /content/logs/pip.log 2>&1
python3 -c "from transformers import Qwen4MoeForConditionalGeneration" 2>/dev/null || \
    pip install -q --upgrade "git+https://github.com/huggingface/transformers.git" >> /content/logs/pip.log 2>&1
python3 -c "import torch, numpy, datasets, gguf, safetensors, accelerate, transformers, tokenizers; assert torch.cuda.is_available(); print('imports ok', transformers.__version__, torch.__version__)" \
    || { log "FATAL: Python imports failed (see /content/logs/pip.log)" >&2; exit 1; }
export HF_XET_HIGH_PERFORMANCE=1
T_SETUP=$SECONDS
( set -euo pipefail; llama_cpp_ensure /content/q4_hdump.patch; log "llama.cpp ready" ) > /content/logs/setup_llama.log 2>&1 &
P1=$!
( set -euo pipefail; fetch_pinned obl_q8 "$Q8"; log "Q8_0 ok" ) > /content/logs/setup_q8.log 2>&1 &
P2=$!
( set -euo pipefail; fetch_pinned obl_iq4_shard1 "$STUDENT"; log "student ok" ) > /content/logs/setup_stu.log 2>&1 &
P3=$!
( set -euo pipefail; fetch_pinned obl_tokenizer "$W/tokenizer.json"; log "tokenizer ok" ) > /content/logs/setup_tok.log 2>&1 &
P4=$!
RC=0
for p in $P1 $P2 $P3 $P4; do wait "$p" || RC=$?; done
tail -n 3 /content/logs/setup_*.log
[ "$RC" -eq 0 ] || { log "FATAL: setup failed (logs above)" >&2; exit 1; }
res "setup | $((SECONDS - T_SETUP)) s"

# 2. PLE shard 2 for llama.cpp (the student's own PLE is this Q8_0 PLE, sha 537fac73…)
[ -s "${STU_PREFIX}-00002-of-00002.gguf" ] || python3 /content/gguf_stitch.py ple-shard "$Q8" "$STU_PREFIX" > /dev/null

# 3. Heal corpus -> token chunks (prose/code/math mix past the calibration rows; pinned revisions)
publish_stage "corpus" "running" "heal corpus ${HEAL_TOKENS} tokens"
if [ ! -s "$W/tokens.npy" ]; then
  python3 - "$HEAL_TOKENS" "$CALIB_WIKITEXT_REVISION" "$CALIB_CODEPARROT_REVISION" "$CALIB_GSM8K_REVISION" "$W/heal.txt" <<'PY'
import os, sys
tokens, wiki_rev, code_rev, gsm_rev, out = int(sys.argv[1]), *sys.argv[2:5], sys.argv[5]
from datasets import load_dataset
budget = tokens * 4
def take(rows, n):
    s, k = [], 0
    for r in rows:
        s.append(r); k += len(r) + 2
        if k > n:
            break
    return s
wiki = (r['text'] for i, r in enumerate(load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='train', streaming=True, revision=wiki_rev)) if i > 400000 and len(r['text']) > 200)
code = (r['content'] for i, r in enumerate(load_dataset('codeparrot/codeparrot-clean-valid', split='train', streaming=True, revision=code_rev)) if i > 20000)
math = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in load_dataset('openai/gsm8k', 'main', split='test', revision=gsm_rev)]
docs = take(wiki, budget * 0.35) + take(code, budget * 0.4) + take(math, budget * 0.25)
open(out, 'w', encoding='utf-8').write('\n\n'.join(docs))
print(f'heal corpus: {len(docs)} documents, {os.path.getsize(out)} bytes', flush=True)
os._exit(0)  # datasets' streaming threads would block interpreter exit
PY
  python3 /content/qah_kl_heal.py tokens --corpus "$W/heal.txt" --tokenizer "$W/tokenizer.json" --ctx "$HEAL_CTX" \
      --out "$W/tokens.npy" | tee "$PB/tokens.json"
fi

# 4. Base gates: Q8_0 base logits (GPU and CPU), the unhealed student, and the hybrid bound
publish_stage "gates_base" "running" "Q8_0 bases, unhealed student, hybrid bound"
gate() {  # gate LABEL MODEL gpu|cpu
  local label="$1" model="$2" dev="$3" logf="/content/logs/kld_${1}_${3}.log" base="$W/q8_base_${3}.kld" t0=$SECONDS
  if [ "$dev" = cpu ]; then CUDA_VISIBLE_DEVICES=-1 "$B/llama-perplexity" -m "$model" $CCOMMON --kl-divergence-base "$base" --kl-divergence > "$logf" 2>&1
  else "$B/llama-perplexity" -m "$model" $GCOMMON --kl-divergence-base "$base" --kl-divergence > "$logf" 2>&1; fi
  res "gate_${dev} | ${label} | $(kld_line "$logf") | $((SECONDS - t0)) s"
}
[ -s "$W/q8_base_gpu.kld" ] || "$B/llama-perplexity" -m "$Q8" $GCOMMON --kl-divergence-base "$W/q8_base_gpu.kld" > /content/logs/kld_base_gpu.log 2>&1
gate student "$STUDENT" gpu
HYB_PREFIX=$M/stu/Qwen4-35B-A3B-OBLITERATED-Q8core-IQ4experts
python3 - "$Q8" "$STUDENT" "${HYB_PREFIX}-00001-of-00002.gguf" <<'PY'
import sys
sys.path.insert(0, '/content')
import gguf_stitch as gs
q8, stu = gs.gguf.GGUFReader(sys.argv[1]), gs.gguf.GGUFReader(sys.argv[2])
se = {t.name: t for t in stu.tensors if gs.is_expert(t.name)}
ts = [se.get(t.name, t) if gs.is_expert(t.name) else t for t in q8.tensors if t.name != gs.PLE_TENSOR]
print('hybrid: experts from the student', sum(gs.is_expert(t.name) and t.name in se for t in q8.tensors))
gs._write(sys.argv[3], q8, ts, split_no=0)
PY
ln -f "${STU_PREFIX}-00002-of-00002.gguf" "${HYB_PREFIX}-00002-of-00002.gguf"
gate hybrid_q8core_student_experts "${HYB_PREFIX}-00001-of-00002.gguf" gpu
rm -f "${HYB_PREFIX}"-0000*
# the slim HF checkpoint downloads while the CPU gates run
T_HF=$SECONDS
python3 /content/qah_kl_heal.py hf-slim --repo "$TARGET_REPO" --revision "$TARGET_REVISION" --keep-layers 0,39 \
    --out "$HF_DIR" > /content/logs/setup_hf.log 2>&1 &
P_HF=$!
if [ "$CPU_GATE" = "1" ]; then
  [ -s "$W/q8_base_cpu.kld" ] || CUDA_VISIBLE_DEVICES=-1 "$B/llama-perplexity" -m "$Q8" $CCOMMON --kl-divergence-base "$W/q8_base_cpu.kld" > /content/logs/kld_base_cpu.log 2>&1
  gate student "$STUDENT" cpu
fi
wait "$P_HF" || { tail -n 20 /content/logs/setup_hf.log >&2; log "FATAL: slim HF download failed" >&2; exit 1; }
res "slim_hf | $((SECONDS - T_HF)) s | $(du -sh "$HF_DIR" | cut -f1) | $(tail -n 1 /content/logs/setup_hf.log)"
df -BG /content | tail -n 1

# 5. Layout check: the HF expert params must be the Q8_0 GGUF's experts (fails before anything long)
publish_stage "layout_check" "running" "HF expert layout vs Q8_0"
[ -s "$W/layout.json" ] || python3 /content/qah_kl_heal.py check --hf-dir "$HF_DIR" --q8 "$Q8" --out "$W/layout.json" 2>&1 | tee /content/logs/qah_check.log
[ -s "$W/layout.json" ] || { log "FATAL: layout check failed" >&2; exit 1; }
MODEL_ARGS=(--hf-dir "$HF_DIR" --layout "$W/layout.json" --work "$W/work" --batch "$BATCH")

# 6. Teacher: this tool's forward with Q8_0's experts, top-k + tail
publish_stage "teacher" "running" "same-graph Q8_0 teacher top-${TOPK}"
T0=$SECONDS
python3 /content/qah_kl_heal.py teacher "${MODEL_ARGS[@]}" --q8 "$Q8" --tokens "$W/tokens.npy" --first "$FIRST" \
    --k "$TOPK" --out "$W/topk" 2>&1 | tee /content/logs/qah_teacher.log
[ -s "$W/topk/part_000/meta.json" ] || { log "FATAL: teacher did not finish" >&2; exit 1; }
res "teacher | $((SECONDS - T0)) s | $(cat "$W/topk/part_000/meta.json" | tr -d '\n ' | cut -c1-200)"

# 7. Sanity: Q8_0's own experts as the student must score ~0 against that teacher (v1: 0.1546)
publish_stage "sanity" "running" "Q8_0 experts as the student vs the new teacher"
python3 /content/qah_kl_heal.py train "${MODEL_ARGS[@]}" --student "$Q8" --topk "$W/topk" --state "$W/sanity.pt" \
    --best "$W/sanity_best.pt" --steps 0 2>&1 | tee /content/logs/qah_sanity.log
SANITY=$(grep '"start_val_kl"' /content/logs/qah_sanity.log | tail -n 1 | python3 -c "import json,sys;print(json.loads(sys.stdin.read())['start_val_kl'])")
res "sanity | Q8_0 experts as student, val KL vs same-graph teacher | ${SANITY} (v1 teacher: 0.1546) | max ${SANITY_MAX}"
rm -f "$W/sanity.pt" "$W/sanity_best.pt"
python3 -c "import sys; sys.exit(0 if float('${SANITY}') <= float('${SANITY_MAX}') else 3)" \
    || { log "FATAL: sanity ${SANITY} > ${SANITY_MAX}: the teacher is still not the student's graph; no healing run" >&2; exit 3; }

cp -f /content/logs/qah_*.log "$PB/" 2>/dev/null || true
if [ "$STOP_AFTER" = "sanity" ]; then publish_stage "complete" "done" "stopped after sanity"; log "QAH_SANITY_DONE"; exit 0; fi
rm -f "$Q8"   # nothing below reads the Q8_0 file: the teacher and both base logits are cached

# 8. Healing with snapshots along the curve
publish_stage "train" "running" "KL healing ${STEPS} steps x ${BATCH} chunks"
python3 /content/qah_kl_heal.py train "${MODEL_ARGS[@]}" --student "$STUDENT" --topk "$W/topk" --state "$W/state.pt" \
    --best "$W/best.pt" --steps "$STEPS" --lr "$LR" --eval-every "$EVAL_EVERY" --snap-steps "$SNAP_STEPS" \
    --snap-dir "$W/snaps" 2>&1 | tee -a /content/logs/qah_train.log
grep '^\[train\]' /content/logs/qah_train.log > "$PB/train_history.txt" || true

# 9. Curve: fold each snapshot, gate on this GPU, keep the best for the CPU gate
publish_stage "curve" "running" "fold + gate each snapshot"
HEAL_PREFIX=$M/stu/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-QAH
ln -f "${STU_PREFIX}-00002-of-00002.gguf" "${HEAL_PREFIX}-00002-of-00002.gguf"
for S in "$W"/snaps/snap_*.pt; do
  step=$(basename "$S" .pt | cut -c6-)
  python3 /content/qah_kl_heal.py fold --student "$STUDENT" --state "$S" --out "${HEAL_PREFIX}-00001-of-00002.gguf" | tee -a "$PB/fold.txt"
  gate "step_${step}" "${HEAL_PREFIX}-00001-of-00002.gguf" gpu
done
BEST=$(grep '^gate_gpu | step_' "$RESULTS" | awk -F'|' '{split($3,a," "); print a[3], $2}' | sort -g | head -n 1 | awk '{print $2}')
BEST_STEP=${BEST#step_}
log "best snapshot on the GPU gate: ${BEST_STEP}"
cp -f "$W/snaps/snap_${BEST_STEP}.pt" "$PB/"
LAST=$(ls "$W"/snaps/snap_*.pt | tail -n 1); cp -f "$LAST" "$PB/"
python3 /content/qah_kl_heal.py fold --student "$STUDENT" --state "$W/snaps/snap_${BEST_STEP}.pt" --out "${HEAL_PREFIX}-00001-of-00002.gguf" > /dev/null
res "best | step ${BEST_STEP} | shard sha256 $(sha256sum "${HEAL_PREFIX}-00001-of-00002.gguf" | cut -c1-64) | student sha256 $(sha256sum "$STUDENT" | cut -c1-64)"
[ "$CPU_GATE" = "1" ] && gate "step_${BEST_STEP}" "${HEAL_PREFIX}-00001-of-00002.gguf" cpu
cp -f /content/logs/qah_*.log /content/logs/kld_*.log "$PB/" 2>/dev/null || true
publish_stage "complete" "done" "best step ${BEST_STEP}"
log "QAH_DONE best step ${BEST_STEP}"

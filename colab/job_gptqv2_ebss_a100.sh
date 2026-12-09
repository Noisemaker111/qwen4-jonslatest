#!/bin/bash
# Next-wave Pole 1 quant on Colab A100/H100 (target: pinned-gate KLD <= 0.025 vs OBLITERATED-Q8_0 in fewer bytes
# than DP-Q6Q8-29G; `python tools/quant_tradeoff.py` predicts KLD and 3070 decode for a BUDGET_GIB first).
# BUDGET_GIB is shard 1 WITHOUT the blk.40.* MTP layer: the pinned Q8_0 has none, so the output has none either.
# On the VPS, after relay_to_vps.py push, splice it in (+0.85 GiB Q8_0) before PolyStrata runs it:
#   strip_ple_shard.py OUT OUT_MTP-00001-of-00002.gguf --src-manifest OUT.package.json \
#     --splice-donor models/mtp_donor/Qwen4-35B-A3B-Q8_0-00001-of-00002.blk40-sparse.gguf \
#     --ple-shard vault/ple-Q8_0-00002-of-00002.gguf --expected-splice-count 30
#   1. Expert-balanced calibration (MoEQuant EBSS, arXiv:2505.03804): the Q8_0 teacher writes its own
#      continuations through llama-server, every candidate is routed once (Q4_HDUMP_IDS_ONLY), and
#      colab/ebss_select.py picks TOKENS tokens that fill every (layer, expert) evenly.
#   2. Hot-expert precision (EvoPress, arXiv:2410.14649): per-tensor IQ4_XS/Q5_K/Q6_K/Q8_0 chosen by measured KLD
#      on a separate fitness corpus, seeded from routing hotness, under BUDGET_GIB of shard 1.
#   3. GPTQv2 asymmetric calibration (arXiv:2504.02692) in layer blocks: teacher (Q8_0) and student (our model so
#      far) Hessian dumps for LAYER_BLOCK layers at a time, so TOKENS can be 256K-512K without filling the disk.
#   4. Pinned 32-chunk KLD gate of the result. Output is shard 1 of 2 (pairs with the local Q8_0 PLE shard 2).
# Every finished stage is a milestone on Google Drive; a rerun on a fresh VM restores them and skips ahead.
# Launch: python colab/job.py pack-run <session> colab/job_gptqv2_ebss_a100.sh colab/q4_hdump.patch \
#   colab/gptq_quant.py colab/gptqv2_quant.py colab/ebss_generate.py colab/ebss_select.py colab/gguf_stitch.py \
#   colab/evopress_search.py research/obliterated_dp_quant_plan.json [--env TOKENS=524288 --env BUDGET_GIB=23]
set -euo pipefail
cd /content
source /content/lib_job.sh

TOKENS="${TOKENS:-262144}"
CORPUS_TOKENS="${CORPUS_TOKENS:-131072}"
GEN_TOKENS="${GEN_TOKENS:-393216}"
BUDGET_GIB="${BUDGET_GIB:-23}"
EVO_GENERATIONS="${EVO_GENERATIONS:-12}"
EVO_OFFSPRING="${EVO_OFFSPRING:-4}"
EVO_CHUNKS_FAST="${EVO_CHUNKS_FAST:-4}"
EVO_CHUNKS_FULL="${EVO_CHUNKS_FULL:-16}"
DAMP="${DAMP:-1.0}"
PRIOR="${PRIOR:-256}"
ASYM_ALPHA="${ASYM_ALPHA:-1.0}"
LAYER_BLOCK="${LAYER_BLOCK:-auto}"
N_LAYERS="${N_LAYERS:-40}"
MOE_FLAGS="${MOE_FLAGS:-auto}"
THREADS="${THREADS:-$(nproc)}"
GPTQ_CHUNK="${GPTQ_CHUNK:-32}"
SERVER_PARALLEL="${SERVER_PARALLEL:-16}"
# Optional direct exact-DP mode (e.g. DP_PLAN=budget_a, SECOND_DP_PLAN=budget_b): skips 3-bank EvoPress duplication,
# quantizes the exact DP plan from obliterated_dp_quant_plan.json with IMATRIX, runs a fail-first smoke (including
# PolyStrata poly_logits_dump load+score if poly_engine.tar.gz is bundled), then full 40-layer GPTQv2.
DP_PLAN="${DP_PLAN:-}"
SECOND_DP_PLAN="${SECOND_DP_PLAN:-}"
SMOKE_LAYERS="${SMOKE_LAYERS:-}"
TEMPLATE_MAX_KLD="${TEMPLATE_MAX_KLD:-}"
EARLY_STOP_DELTA="${EARLY_STOP_DELTA:-0.0015}"
KEEP_SHARD_MAX_KLD="${KEEP_SHARD_MAX_KLD:-0.027}"
POLY_CHUNKS_FULL="${POLY_CHUNKS_FULL:-32}"
# Expert levels EvoPress may pick below Q8_0 (one llama-quantize bank each; the smoke run uses one level).
BANK_LEVELS="${BANK_LEVELS:-IQ4_XS Q5_K Q6_K}"
# Optional offload flags for a Q8_0-vs-Q8_0 KLD on the gate corpus: the numeric floor of the gate itself.
FLOOR_FLAGS="${FLOOR_FLAGS:-}"
IMATRIX="${IMATRIX:-ab}"
UNSLOTH_IMAT_SHA256="${UNSLOTH_IMAT_SHA256:-47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694}"
HF_UNSLOTH_REPO="${HF_UNSLOTH_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
HF_UNSLOTH_REVISION="${HF_UNSLOTH_REVISION:-85a51187d937d87d799be9a10fa30732ee31432c}"

LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-59b716523f1ba73be12a9f0f51eb4c072b7fa523}"
PIP_HUGGINGFACE_HUB_VERSION="${PIP_HUGGINGFACE_HUB_VERSION:-2.6.0}"
PIP_DATASETS_VERSION="${PIP_DATASETS_VERSION:-5.2.0}"
PIP_GGUF_VERSION="${PIP_GGUF_VERSION:-0.19.0}"
HF_Q8_REPO="${HF_Q8_REPO:-dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF}"
HF_Q8_FILE="${HF_Q8_FILE:-Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf}"
HF_Q8_REVISION="${HF_Q8_REVISION:-6a04ed5bc9d472aec0bd130ad5d40d6bc7143d66}"
EXPECTED_Q8_SHA256="${EXPECTED_Q8_SHA256:-d3ca8df19aa68a98fc632e9772c27b6ce109ba3615a4fe859d4075e507f628d9}"
HF_TOKENIZER_REPO="${HF_TOKENIZER_REPO:-OBLITERATUS/Qwen4-35B-A3B-OBLITERATED}"
HF_TOKENIZER_REVISION="${HF_TOKENIZER_REVISION:-f0e908ccd78b6138c1282bf95c45c3750c72a148}"
# the repo root has only tiktoken.model; the HF-tokenizers copy lives under tokenizer-compat/
HF_TOKENIZER_FILE="${HF_TOKENIZER_FILE:-tokenizer-compat/tokenizer.json}"
CALIB_WIKITEXT_REVISION="${CALIB_WIKITEXT_REVISION:-b08601e04326c79dfdd32d625aee71d232d685c3}"
CALIB_CODEPARROT_REVISION="${CALIB_CODEPARROT_REVISION:-4db92d2ec0c1b4c41eeb439cfae16854511d9dcd}"
CALIB_GSM8K_REVISION="${CALIB_GSM8K_REVISION:-740312add88f781978c0658806c59bc2815b9866}"

W=/content/nw
Q8=/content/models/Q8/${HF_Q8_FILE}
if [ -n "$DP_PLAN" ]; then
  STEM=Qwen4-35B-A3B-OBLITERATED-GPTQv2-EBSS-${DP_PLAN}
else
  STEM=Qwen4-35B-A3B-OBLITERATED-GPTQv2-EBSS-${BUDGET_GIB}G
fi
TEMPLATE=/content/out/${STEM}-template-00001-of-00002.gguf
OUT=/content/out/${STEM}-00001-of-00002.gguf
B=/content/llama.cpp/build/bin
mkdir -p "$W" /content/out /content/models/Q8 "$W/evo"

# 0. Preflight: GPU, disk, pinned KLD corpus, bundled tools, Python deps (before any download)
publish_stage "preflight" "running" "hardware, pinned corpus, bundled tools"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
GPU_VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -dc '0-9')
if [ "$MOE_FLAGS" = "auto" ]; then
  if [ "${GPU_VRAM_MIB:-0}" -ge 75000 ]; then MOE_FLAGS="-ncmoe 0"
  elif [ "${GPU_VRAM_MIB:-0}" -ge 38000 ]; then MOE_FLAGS="-ncmoe 12"
  elif [ "${GPU_VRAM_MIB:-0}" -ge 20000 ]; then MOE_FLAGS="-ncmoe 28"
  else MOE_FLAGS="-ncmoe 36"; fi
fi
if [ "$GEN_TOKENS" = "auto" ]; then
  if [ "${GPU_VRAM_MIB:-0}" -ge 75000 ]; then GEN_TOKENS=196608
  elif [ "${GPU_VRAM_MIB:-0}" -ge 38000 ]; then GEN_TOKENS=98304
  else GEN_TOKENS=32768; fi
fi
if [ "$TOKENS" = "auto" ]; then
  if [ "${GPU_VRAM_MIB:-0}" -ge 38000 ]; then TOKENS=131072
  else TOKENS=65536; fi
fi
if [ "$CORPUS_TOKENS" = "auto" ]; then
  if [ "${GPU_VRAM_MIB:-0}" -ge 38000 ]; then CORPUS_TOKENS=131072
  else CORPUS_TOKENS=65536; fi
fi
if [ "${GPU_VRAM_MIB:-0}" -lt 38000 ] && [ "$SERVER_PARALLEL" -gt 8 ]; then
  SERVER_PARALLEL=8
fi
COMMON="${MOE_FLAGS} -c 512 -ngl 99 -fa on -t ${THREADS}"
log "GPU VRAM=${GPU_VRAM_MIB} MiB -> COMMON='${COMMON}' TOKENS=${TOKENS} CORPUS_TOKENS=${CORPUS_TOKENS} GEN_TOKENS=${GEN_TOKENS} NP=${SERVER_PARALLEL}"
free -h | head -n 2
df -h /content | tail -n 1
verify_kld_corpus /content/kld_corpus.txt
for f in q4_hdump.patch gptq_quant.py gptqv2_quant.py ebss_generate.py ebss_select.py gguf_stitch.py \
         evopress_search.py obliterated_dp_quant_plan.json lib_job.sh stage_util.py milestone.py; do
    [ -s "/content/$f" ] || { log "FATAL: bundled file missing: $f" >&2; exit 1; }
done
python3 -c "import torch, numpy; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__)"
FREE_GB=$(df -BG --output=avail /content | tail -n 1 | tr -dc '0-9')
# a resumed run already holds part of its footprint (Q8_0, banks, shards): count that as available
HELD_GB=$( { du -sBG /content/models /content/nw /content/out 2>/dev/null || true; } | awk '{s+=$1} END {print s+0}')
FREE_GB=$(( FREE_GB + HELD_GB ))
# Peak disk, from the stage order below (GB): Q8_0 59.1 + its PLE shard 21.8 + KLD bases/logs ~8, plus either
# (a) direct DP_PLAN mode: one monolithic quantize temp (~45 GB) before strip-core deletes it + one template & out (~24 GB each) = ~136 GB, or
# (b) EvoPress mode: every bank built so far + current bank twice + candidate (~206 GB default).
NEED_GB=$(python3 - "$BUDGET_GIB" "$IMATRIX" "$DP_PLAN" $BANK_LEVELS <<'PY'
import sys
budget, imatrix, dp_plan, *levels = sys.argv[1:]
fixed, quant_extra = 59.1 + 21.8 + 8, 3.1 + 21.8
if dp_plan:
    # Q8_0 + PLE + logs + monolithic llama-quantize output (core ~24 + PLE 21.8) -> stripped immediately
    print(int(fixed + 25.0 + 21.8) + 5)
    raise SystemExit(0)
bank = {lv: 34.23 * bpw / 8.5 for lv, bpw in (('IQ4_XS', 4.25), ('Q5_K', 5.5), ('Q6_K', 6.5625))}
peaks, held = [], 0.0
if imatrix == 'ab':  # both imatrices' IQ4_XS banks, the second one mid-build; the loser is deleted after
    peaks.append(fixed + 3 * bank['IQ4_XS'] + quant_extra)
    held = bank['IQ4_XS'] if 'IQ4_XS' in levels else 0.0
for lv in levels:
    if lv == 'IQ4_XS' and held:
        continue
    peaks.append(fixed + held + 2 * bank[lv] + quant_extra)
    held += bank[lv]
peaks.append(fixed + held + float(budget) * 1.0737)
print(int(max(peaks)) + 5)
PY
)
[ "$FREE_GB" -ge "$NEED_GB" ] || { log "FATAL: DP_PLAN=${DP_PLAN:-none} BUDGET_GIB=${BUDGET_GIB} IMATRIX=${IMATRIX} BANK_LEVELS='${BANK_LEVELS}' peaks at ~${NEED_GB} GB on /content, have ${FREE_GB} GB (run it on colab/gcp.py's 375 GB NVMe)" >&2; exit 1; }
log "disk: need ~${NEED_GB} GB at peak, have ${FREE_GB} GB"
[ -d /content/drive/MyDrive ] || log "WARNING: Drive not mounted; milestones stay on this VM only"
# each stage is keyed by the tools it runs, so fixing one tool reruns only the stages after it
tools_sha() { (cd /content && cat "$@") | sha256sum | cut -c1-16; }
SHA_EBSS=$(tools_sha q4_hdump.patch ebss_generate.py ebss_select.py)
SHA_EVO=$(tools_sha gguf_stitch.py evopress_search.py obliterated_dp_quant_plan.json)
SHA_GPTQ=$(tools_sha q4_hdump.patch gptq_quant.py gptqv2_quant.py)
TOOLS_SHA=$(tools_sha q4_hdump.patch gptq_quant.py gptqv2_quant.py ebss_select.py ebss_generate.py gguf_stitch.py evopress_search.py obliterated_dp_quant_plan.json)
log "Config: TOKENS=${TOKENS} GEN_TOKENS=${GEN_TOKENS} BUDGET_GIB=${BUDGET_GIB} EVO=${EVO_GENERATIONS}x${EVO_OFFSPRING} ALPHA=${ASYM_ALPHA} tools=${TOOLS_SHA}"

# 1. Pinned build (+ llama-server for self-sampling) in parallel with pinned Q8_0 + tokenizer downloads
publish_stage "setup" "running" "pinned llama.cpp build + Q8_0 download"
if [ -s /content/corpus.txt ] && [ -s /content/fitness.txt ]; then
  pip_ensure "huggingface_hub==${PIP_HUGGINGFACE_HUB_VERSION}" "gguf==${PIP_GGUF_VERSION}" > /content/logs/pip.log 2>&1
  python3 -c "import tokenizers" 2>/dev/null || pip install -q tokenizers >> /content/logs/pip.log 2>&1
  python3 -c "import torch, numpy, gguf, tokenizers, huggingface_hub; print('imports ok (prebuilt corpus)', gguf.__name__)" \
      || { log "FATAL: Python imports failed (see /content/logs/pip.log)" >&2; exit 1; }
else
  pip_ensure "huggingface_hub==${PIP_HUGGINGFACE_HUB_VERSION}" "datasets==${PIP_DATASETS_VERSION}" \
      "gguf==${PIP_GGUF_VERSION}" > /content/logs/pip.log 2>&1
  # tokenizers only reads tokenizer.json; a pin here conflicted with the pinned hub (2026-12-06 smoke), so take
  # Colab's preinstalled copy or whatever release the resolver pairs with the pinned hub.
  python3 -c "import tokenizers" 2>/dev/null || pip install -q tokenizers >> /content/logs/pip.log 2>&1
  # import preflight: every module the job's Python steps load, so a packaging problem fails here in seconds
  python3 -c "import torch, numpy, datasets, pyarrow, gguf, tokenizers, huggingface_hub; print('imports ok', datasets.__version__, gguf.__name__)" \
      || { log "FATAL: Python imports failed (see /content/logs/pip.log)" >&2; exit 1; }
fi
(
  set -euo pipefail
  llama_cpp_ensure /content/q4_hdump.patch   # Drive prebuilt (lib_job.sh), else build + save
  log "llama.cpp ready at ${LLAMA_CPP_COMMIT:0:12} (+Q4_HDUMP layers/ids-only)"
) &
PID_BUILD=$!
(
  set -euo pipefail
  export HF_XET_HIGH_PERFORMANCE=1
  # Drive prebuilt cache or the pinned HF revision, by sha256 (lib_job.sh fetch_blob)
  fetch_blob "$Q8" "$EXPECTED_Q8_SHA256" 0 "$HF_Q8_REPO" "$HF_Q8_FILE" "$HF_Q8_REVISION"
  hf download "$HF_TOKENIZER_REPO" "$HF_TOKENIZER_FILE" --revision "$HF_TOKENIZER_REVISION" --local-dir "$W/tok" > /content/logs/dl_tok.log 2>&1
  log "Q8_0 verified (${EXPECTED_Q8_SHA256:0:12}) + tokenizer (${HF_TOKENIZER_REVISION:0:12})"
) &
PID_DL=$!
PID_POLY=""
POLY_DUMP=""
if [ -s /content/poly_engine.tar.gz ] && [ -s /content/poly_kld.py ]; then
  (
    set -euo pipefail
    t0=$SECONDS
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '. ')
    rm -rf /content/poly_src /content/poly_build
    mkdir -p /content/poly_src /content/poly_build
    tar -xzf /content/poly_engine.tar.gz -C /content/poly_src
    cmake -S /content/poly_src/engine -B /content/poly_build -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q6K_EXPERTS=ON \
        "-DCMAKE_CUDA_ARCHITECTURES=${CC}-real" > /content/logs/poly_cmake.log 2>&1
    cmake --build /content/poly_build --target poly_logits_dump -j "$THREADS" > /content/logs/poly_build.log 2>&1
    log "PolyStrata poly_logits_dump (sm_${CC}) built in $((SECONDS - t0)) s"
  ) &
  PID_POLY=$!
fi
RC_B=0; wait "$PID_BUILD" || RC_B=$?
RC_D=0; wait "$PID_DL" || RC_D=$?
RC_P=0
if [ -n "$PID_POLY" ]; then
  wait "$PID_POLY" || RC_P=$?
  if [ "$RC_P" -eq 0 ]; then
    POLY_DUMP=$(find /content/poly_build -maxdepth 3 -name poly_logits_dump -type f -executable | head -n 1 || true)
    log "poly_logits_dump=${POLY_DUMP}"
  else
    log "FATAL: PolyStrata poly_logits_dump build failed (rc=${RC_P}); tail:" >&2
    tail -n 30 /content/logs/poly_build.log /content/logs/poly_cmake.log >&2 || true
    exit 1
  fi
fi
[ "$RC_B" -eq 0 ] && [ "$RC_D" -eq 0 ] || { log "FATAL: setup failed (build=${RC_B} download=${RC_D})" >&2; exit 1; }
Q8_SHA=$EXPECTED_Q8_SHA256
RUN_KEY=$(stage_key_hash "nw_v1|q8=${Q8_SHA}|llama=${LLAMA_CPP_COMMIT}|tools=${TOOLS_SHA}|tokens=${TOKENS}|gen=${GEN_TOKENS}|budget=${BUDGET_GIB}|imatrix=${IMATRIX}|banks=${BANK_LEVELS// /,}|evo=${EVO_GENERATIONS}x${EVO_OFFSPRING}x${EVO_CHUNKS_FAST}x${EVO_CHUNKS_FULL}|damp=${DAMP}|prior=${PRIOR}|alpha=${ASYM_ALPHA}|common=${COMMON}")
log "RUN_KEY=${RUN_KEY}"

# 2. Base corpus (prose 30%, code 40%, math 30%) and a disjoint fitness corpus for EvoPress.
#    If pre-built corpus.txt + fitness.txt were staged into /content (built off-GPU from the exact pinned HF
#    revisions), reuse them directly instead of streaming HF datasets on the GPU card.
CALIB_KEY=$(stage_key_hash "corpus_v1|${CORPUS_TOKENS}|${CALIB_WIKITEXT_REVISION}|${CALIB_CODEPARROT_REVISION}|${CALIB_GSM8K_REVISION}")
publish_stage "corpus" "running" "tokens=${CORPUS_TOKENS}"
if [ -s /content/corpus.txt ] && [ -s /content/fitness.txt ] && [ ! -s "$W/corpus.txt" ]; then
  cp -f /content/corpus.txt "$W/corpus.txt"
  cp -f /content/fitness.txt "$W/fitness.txt"
  stage_mark_done corpus "$CALIB_KEY" "$W/corpus.txt" "$W/fitness.txt"
  log "Using pre-built pinned corpus.txt ($(wc -c < "$W/corpus.txt") B) + fitness.txt ($(wc -c < "$W/fitness.txt") B)"
fi
if ! stage_is_valid corpus "$CALIB_KEY" "$W/corpus.txt" "$W/fitness.txt"; then
  python3 - "$CORPUS_TOKENS" "$CALIB_WIKITEXT_REVISION" "$CALIB_CODEPARROT_REVISION" "$CALIB_GSM8K_REVISION" "$W" <<'PY'
import itertools, os, sys
from datasets import load_dataset
tokens, wiki_rev, code_rev, gsm_rev, w = int(sys.argv[1]), *sys.argv[2:5], sys.argv[5]
def take(rows, n):
    s = []
    size = 0
    for r in rows:
        s.append(r); size += len(r) + 2
        if size > n:
            break
    return s
budget = tokens * 4
wiki = (r['text'] for r in load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='train', streaming=True, revision=wiki_rev) if len(r['text']) > 200)
code = (r['content'] for r in load_dataset('codeparrot/codeparrot-clean-valid', split='train', streaming=True, revision=code_rev))
g = load_dataset('openai/gsm8k', 'main', split='train', revision=gsm_rev)
math = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in g]
calib = take(wiki, budget * 0.3) + take(code, budget * 0.4) + take(math[len(math) // 2:], budget * 0.3)
# fitness: later wikitext/codeparrot rows and the other half of gsm8k, never seen by calibration
fit = take(wiki, budget * 0.03) + take(itertools.islice(code, 5000, None), budget * 0.04) + take(math[:len(math) // 2], budget * 0.03)
open(f'{w}/corpus.txt', 'w', encoding='utf-8').write('\n\n'.join(calib))
open(f'{w}/fitness.txt', 'w', encoding='utf-8').write('\n\n'.join(fit))
# datasets' half-read streaming iterators keep worker threads alive and the interpreter never exits (2026-12-06
# smoke: corpus written, process hung 10+ min); both files are closed above, so leave without the shutdown join.
os._exit(0)
PY
  stage_mark_done corpus "$CALIB_KEY" "$W/corpus.txt" "$W/fitness.txt"
fi

# 3. EBSS: self-sampled pool -> ids-only routing -> expert-balanced selection (+ per-layer hotness)
EBSS_KEY=$(stage_key_hash "ebss_v2|${Q8_SHA}|${LLAMA_CPP_COMMIT}|${SHA_EBSS}|${TOKENS}|${GEN_TOKENS}|${COMMON}|${CALIB_KEY}")
publish_stage "ebss" "running" "self-sampling ${GEN_TOKENS} tokens + balanced selection of ${TOKENS}"
if ! stage_is_valid ebss "$EBSS_KEY" "$W/calib_ebss.txt" "$W/ebss_report.json" "$W/hotness.json" \
   && ! milestone_restore ebss_calib "$EBSS_KEY"; then
  "$B/llama-server" -m "$Q8" ${MOE_FLAGS} -ngl 99 -fa on -t "$THREADS" -np "$SERVER_PARALLEL" \
      -c $((SERVER_PARALLEL * 1024)) --port 8090 > /content/logs/ebss_server.log 2>&1 &
  SERVER_PID=$!
  until curl -sf http://127.0.0.1:8090/health > /dev/null; do
    kill -0 "$SERVER_PID" 2>/dev/null || { log "FATAL: llama-server exited" >&2; tail -20 /content/logs/ebss_server.log >&2; exit 1; }
    sleep 2
  done
  python3 /content/ebss_generate.py --corpus "$W/corpus.txt" --server http://127.0.0.1:8090 \
      --tokenizer "$W/tok/${HF_TOKENIZER_FILE}" --gen-tokens "$GEN_TOKENS" --parallel "$SERVER_PARALLEL" \
      --out-jsonl "$W/pool.jsonl" --out-txt "$W/pool.txt" 2>&1 | tee /content/logs/ebss_generate.log
  kill "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null || true
  SEP_TOKENS=$(python3 -c "import json;print(json.load(open('$W/pool.jsonl.summary.json'))['sep_tokens'])")
  rm -rf "$W/ids"; mkdir -p "$W/ids"
  run_with_vram_probe ebss_route env Q4_HDUMP="$W/ids" Q4_HDUMP_IDS_ONLY=1 "$B/llama-imatrix" -m "$Q8" \
      -f "$W/pool.txt" $COMMON -o "$W/ids/routing.imatrix.gguf" > /content/logs/ebss_route.log 2>&1
  python3 /content/ebss_select.py --pool "$W/pool.jsonl" --ids-dir "$W/ids" --sep-tokens "$SEP_TOKENS" \
      --budget-tokens "$TOKENS" --out "$W/calib_ebss.txt" --report "$W/ebss_report.json" \
      --hotness-out "$W/hotness.json" 2>&1 | tee /content/logs/ebss_select.log
  rm -rf "$W/ids" "$W/pool.txt"
  stage_mark_done ebss "$EBSS_KEY" "$W/calib_ebss.txt" "$W/ebss_report.json" "$W/hotness.json"
  milestone_local ebss_calib "$EBSS_KEY" "$W/calib_ebss.txt" "$W/ebss_report.json" "$W/hotness.json"
fi
CALIB_SHA=$(cached_sha256 "$W/calib_ebss.txt")

# 4. Gate pieces used from here on: Q8_0 logits on the pinned corpus (named by what produced them, so a rerun
#    with another recipe on this VM never reuses them), kld_eval, and the PLE shard 2 every candidate pairs with
KCOMMON="-f /content/kld_corpus.txt --chunks 32 ${COMMON}"
GATE_BASE="$W/q8_base_$(stage_key_hash "${Q8_SHA}|${COMMON}").kld"
publish_stage "kld_base" "running" "Q8_0 logits on the pinned corpus"
[ -s "$GATE_BASE" ] || "$B/llama-perplexity" -m "$Q8" $KCOMMON --kl-divergence-base "$GATE_BASE" > /content/logs/kld_base.log 2>&1
RESULTS="$W/results.txt"
: > "$RESULTS"
kld_eval() {
  local label="$1" model="$2" logf="/content/logs/kld_$1.log"
  publish_stage "kld_${label}" "running" "pinned KLD ${label}" "$model"
  "$B/llama-perplexity" -m "$model" $KCOMMON --kl-divergence-base "$GATE_BASE" --kl-divergence > "$logf" 2>&1
  echo "${label} | $(kld_line "$logf") | core_bytes $(stat -c %s "$model")" | tee -a "$RESULTS"
}
if [ -n "$FLOOR_FLAGS" ]; then
  publish_stage "kld_floor" "running" "Q8_0 vs Q8_0 with ${FLOOR_FLAGS}"
  "$B/llama-perplexity" -m "$Q8" -f /content/kld_corpus.txt --chunks 32 -c 512 -ngl 99 -fa on -t "$THREADS" $FLOOR_FLAGS \
      --kl-divergence-base "$GATE_BASE" --kl-divergence > /content/logs/kld_q8_floor.log 2>&1
  echo "q8_floor(${FLOOR_FLAGS}) | $(kld_line /content/logs/kld_q8_floor.log)" | tee -a "$RESULTS"
fi
PLE="$W/ple-Q8_0-00002-of-00002.gguf"
[ -s "$PLE" ] || python3 /content/gguf_stitch.py ple-shard "$Q8" "$W/ple-Q8_0" > /dev/null
ln -f "$PLE" "${OUT%-00001-of-00002.gguf}-00002-of-00002.gguf"
ln -f "$PLE" "${TEMPLATE%-00001-of-00002.gguf}-00002-of-00002.gguf"
ln -f "$PLE" "$W/evo/cand-00002-of-00002.gguf"

# bank LEVEL IMATRIX KEY: the routed-expert tensors of Q8_0 quantized to LEVEL with IMATRIX, kept as $W/bank_LEVEL_KEY.gguf
make_bank() {
  local lv="$1" imat="$2" key="$3"
  if [ ! -s "$W/bank_${lv}_${key}.gguf" ]; then
    "$B/llama-quantize" --allow-requantize --imatrix "$imat" --tensor-type "ffn_.*_exps=${lv}" \
        "$Q8" "$W/q_${lv}.gguf" Q8_0 "$THREADS" > "/content/logs/quant_${lv}_${key}.log" 2>&1
    python3 /content/gguf_stitch.py bank "$W/q_${lv}.gguf" "$W/bank_${lv}_${key}.gguf"
    rm -f "$W/q_${lv}.gguf"
  fi
}

# 5. imatrix that drives the level banks. IMATRIX=unsloth: Unsloth's file from HF at a pinned revision (it beat
#    Colab-made OBLITERATED imatrices by 0.4-0.5 pts Same top-p on the DP recipes, docs/LOG.md 6df39c9);
#    ebss: llama-imatrix on the EBSS calibration; ab: both, each quantizes an all-IQ4_XS model that is scored on
#    the pinned gate, and the lower Mean KLD drives the rest of the run.
UNSLOTH_IMAT=/content/imatrix_unsloth.gguf
EBSS_IMAT_KEY=$(stage_key_hash "imat_v1|${EBSS_KEY}|${CALIB_SHA}")
UNSLOTH_IMAT_KEY=$(stage_key_hash "imat_unsloth|${UNSLOTH_IMAT_SHA256}")
ebss_imatrix() {
  publish_stage "imatrix" "running" "imatrix on EBSS calibration"
  if ! stage_is_valid imatrix "$EBSS_IMAT_KEY" "$W/imatrix.gguf" && ! milestone_restore imatrix "$EBSS_IMAT_KEY"; then
    run_with_vram_probe imatrix "$B/llama-imatrix" -m "$Q8" -f "$W/calib_ebss.txt" $COMMON -o "$W/imatrix.gguf" > /content/logs/imatrix.log 2>&1
    stage_mark_done imatrix "$EBSS_IMAT_KEY" "$W/imatrix.gguf"
    milestone imatrix "$EBSS_IMAT_KEY" "$W/imatrix.gguf"
  fi
}
check_unsloth() {
  if [ ! -s "$UNSLOTH_IMAT" ]; then
    hf download "$HF_UNSLOTH_REPO" imatrix_unsloth.gguf_file --revision "$HF_UNSLOTH_REVISION" --local-dir "$W/unsloth" > /content/logs/dl_unsloth.log 2>&1
    mv "$W/unsloth/imatrix_unsloth.gguf_file" "$UNSLOTH_IMAT"
  fi
  [ -s "$UNSLOTH_IMAT" ] && [ "$(cached_sha256 "$UNSLOTH_IMAT")" = "$UNSLOTH_IMAT_SHA256" ] || {
    log "FATAL: IMATRIX=${IMATRIX} needs Unsloth's imatrix at ${UNSLOTH_IMAT} (sha ${UNSLOTH_IMAT_SHA256:0:12}); see /content/logs/dl_unsloth.log" >&2; exit 1; }
}
case "$IMATRIX" in
  unsloth) check_unsloth; IMAT_FILE=$UNSLOTH_IMAT; IMAT_KEY=$UNSLOTH_IMAT_KEY ;;
  ebss) ebss_imatrix; IMAT_FILE="$W/imatrix.gguf"; IMAT_KEY=$EBSS_IMAT_KEY ;;
  ab)
    check_unsloth; ebss_imatrix
    AB_FILE="$W/imatrix_ab_$(stage_key_hash "${UNSLOTH_IMAT_KEY}|${EBSS_IMAT_KEY}|${COMMON}|$(sha256sum /content/gguf_stitch.py | cut -c1-16)").txt"
    if [ ! -s "$AB_FILE" ]; then
      : > "$AB_FILE.tmp"
      for NAME in unsloth ebss; do
        if [ "$NAME" = unsloth ]; then F=$UNSLOTH_IMAT; K=$UNSLOTH_IMAT_KEY; else F="$W/imatrix.gguf"; K=$EBSS_IMAT_KEY; fi
        publish_stage "imatrix_ab_${NAME}" "running" "all-IQ4_XS model from the ${NAME} imatrix"
        make_bank IQ4_XS "$F" "$K"
        AB_S1="$W/ab_${NAME}-00001-of-00002.gguf"
        ln -f "$PLE" "$W/ab_${NAME}-00002-of-00002.gguf"
        python3 - "$Q8" "$W/bank_IQ4_XS_${K}.gguf" "$AB_S1" <<'PY'
import sys
sys.path.insert(0, '/content')
import gguf_stitch as gs
q8, bank, out = sys.argv[1:4]
b = gs.Banks(q8, {'IQ4_XS': bank})
b.stitch({n: 'IQ4_XS' for n in b.experts}, out)
PY
        kld_eval "imat_${NAME}_iq4xs" "$AB_S1"
        echo "$NAME $(grep -m1 '^Mean    KLD' /content/logs/kld_imat_${NAME}_iq4xs.log | awk '{print $3}') $(tail -n 1 "$RESULTS")" >> "$AB_FILE.tmp"
        rm -f "$AB_S1" "$W/ab_${NAME}-00002-of-00002.gguf"
      done
      mv "$AB_FILE.tmp" "$AB_FILE"
    else
      cut -d' ' -f3- "$AB_FILE" >> "$RESULTS"
    fi
    WIN=$(sort -k2,2g "$AB_FILE" | head -n 1 | cut -d' ' -f1)
    log "imatrix A/B: $(tr '\n' ';' < "$AB_FILE") -> ${WIN}"
    echo "imatrix_ab_winner | ${WIN}" >> "$RESULTS"
    if [ "$WIN" = unsloth ]; then IMAT_FILE=$UNSLOTH_IMAT; IMAT_KEY=$UNSLOTH_IMAT_KEY; rm -f "$W/bank_IQ4_XS_${EBSS_IMAT_KEY}.gguf"
    else IMAT_FILE="$W/imatrix.gguf"; IMAT_KEY=$EBSS_IMAT_KEY; rm -f "$W/bank_IQ4_XS_${UNSLOTH_IMAT_KEY}.gguf"; fi
    ;;
  *) log "FATAL: IMATRIX must be unsloth, ebss or ab (got ${IMATRIX})" >&2; exit 1 ;;
esac

extract_kld() {
  grep -m1 '^Mean    KLD' "$1" | awk '{print $3}'
}

poly_kld_eval() {
  local label="$1" model="$2" chunks="${3:-$POLY_CHUNKS_FULL}"
  [ -n "$POLY_DUMP" ] && [ -x "$POLY_DUMP" ] || return 0
  publish_stage "poly_kld_${label}" "running" "PolyStrata KLD ${label} (${chunks} chunks)" "$model"
  rm -rf "$W/poly_${label}"
  python3 /content/poly_kld.py --base "$GATE_BASE" --dump "$POLY_DUMP" --model "$model" \
      --chunks "$chunks" --out "$W/poly_${label}" --json "$W/poly_${label}.json" \
      --freeze-experts --gpu-experts 800 --ram-experts-mib 24576 \
      > "/content/logs/poly_kld_${label}.log" 2>&1
  python3 - "$W/poly_${label}.json" "$label" "$model" <<'PY' | tee -a "$RESULTS"
import json, math, os, sys
j = json.load(open(sys.argv[1]))
kld = float(j['kld'])
if not math.isfinite(kld) or kld <= 0.0 or kld > 0.5:
    raise SystemExit(f"FATAL: PolyStrata KLD out of sane range for {sys.argv[2]}: {j}")
print(f"poly_{sys.argv[2]} | Mean KLD: {kld:.6f} +- {j['kld_err']:.6f} | Same top-p: {j['same_top_pct']:.3f}% | chunks {j['chunks']} | core_bytes {os.path.getsize(sys.argv[3])}")
PY
  rm -rf "$W/poly_${label}"
}

build_dp_template() {
  local plan="$1" out_s1="$2"
  publish_stage "quant_${plan}" "running" "llama-quantize exact DP plan ${plan}"
  local mono="$W/q_${plan}.gguf"
  mapfile -t TT_ARGS < <(python3 - /content/obliterated_dp_quant_plan.json "$plan" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))['plans'][sys.argv[2]]
for a in p['llama_quantize']['tensor_type_flags']:
    print(a)
PY
  )
  "$B/llama-quantize" --allow-requantize --imatrix "$IMAT_FILE" "${TT_ARGS[@]}" \
      "$Q8" "$mono" Q8_0 "$THREADS" > "/content/logs/quant_${plan}.log" 2>&1
  python3 /content/gguf_stitch.py strip-core "$mono" "$out_s1"
  rm -f "$mono"
  ln -f "$PLE" "${out_s1%-00001-of-00002.gguf}-00002-of-00002.gguf"
}

run_gptqv2_blocks() {
  local plan_tag="$1" tmpl="$2" out_s1="$3"
  local tmpl_sha gptq_key lb prev lo hi blk_key
  tmpl_sha=$(cached_sha256 "$tmpl")
  gptq_key=$(stage_key_hash "gptqv2_v2|${plan_tag}|${tmpl_sha}|${CALIB_SHA}|${SHA_GPTQ}|${COMMON}")
  milestone_restore "gptqv2_${plan_tag}" "$gptq_key" || true
  if [ ! -s "$out_s1" ] || [ ! -f "${out_s1}.key" ] || [ "$(cat "${out_s1}.key")" != "$gptq_key" ] || [ ! -s "${out_s1}.layer_block" ]; then
    lb="$LAYER_BLOCK"
    if [ "$lb" = "auto" ]; then
      FREE_B=$(df -B1 --output=avail /content | tail -n 1 | tr -dc '0-9')
      lb=$(( (FREE_B - 30 * 1024 * 1024 * 1024 - $(stat -c %s "$tmpl")) / PAIR_BYTES ))
      [ "$lb" -gt 10 ] && lb=10
      [ "$lb" -ge 1 ] || { log "FATAL: not enough disk for one layer of dumps at TOKENS=${TOKENS}" >&2; exit 1; }
    fi
    cp "$tmpl" "$out_s1"
    ln -f "$PLE" "${out_s1%-00001-of-00002.gguf}-00002-of-00002.gguf"
    rm -f "$out_s1".gptqv2.*.json "$out_s1".block_*.key
    echo "$lb" > "${out_s1}.layer_block"
    echo "$gptq_key" > "${out_s1}.key"
  fi
  lb=$(cat "${out_s1}.layer_block")
  log "[${plan_tag}] GPTQv2 layer block = ${lb} (dumps ~$(( lb * PAIR_BYTES / 1024 / 1024 / 1024 )) GB per block)"
  prev="start"
  for (( lo = 0; lo < N_LAYERS; lo += lb )); do
    hi=$(( lo + lb - 1 )); [ "$hi" -ge "$N_LAYERS" ] && hi=$(( N_LAYERS - 1 ))
    blk_key=$(stage_key_hash "${gptq_key}|L${lo}-${hi}|alpha=${ASYM_ALPHA}|damp=${DAMP}|prior=${PRIOR}")
    if [ -f "${out_s1}.block_L${lo}-${hi}.key" ] && [ "$(cat "${out_s1}.block_L${lo}-${hi}.key")" = "$blk_key" ]; then
      log "[${plan_tag}] block L${lo}-${hi} already done"; prev="$blk_key"; continue
    fi
    publish_stage "gptqv2_${plan_tag}_L${lo}-${hi}" "running" "teacher+student dumps and GPTQv2 for layers ${lo}-${hi}" "$out_s1"
    rm -rf "$W/hd_t" "$W/hd_s"; mkdir -p "$W/hd_t" "$W/hd_s"
    run_with_vram_probe "dump_t_${plan_tag}_${lo}" env Q4_HDUMP="$W/hd_t" Q4_HDUMP_LAYERS="${lo}-${hi}" "$B/llama-imatrix" \
        -m "$Q8" -f "$W/calib_ebss.txt" $COMMON -o "$W/hd_t/imatrix.gguf" > "/content/logs/dump_t_${plan_tag}_${lo}.log" 2>&1
    run_with_vram_probe "dump_s_${plan_tag}_${lo}" env Q4_HDUMP="$W/hd_s" Q4_HDUMP_LAYERS="${lo}-${hi}" "$B/llama-imatrix" \
        -m "$out_s1" -f "$W/calib_ebss.txt" $COMMON -o "$W/hd_s/imatrix.gguf" > "/content/logs/dump_s_${plan_tag}_${lo}.log" 2>&1
    python3 /content/gptqv2_quant.py --q8 "$Q8" --ud "$tmpl" --hdump-teacher "$W/hd_t" --hdump-student "$W/hd_s" \
        --hdump-teacher-id "${Q8_SHA}|${CALIB_SHA}|L${lo}-${hi}" --hdump-student-id "${prev}|${CALIB_SHA}" \
        --out "$out_s1" --layers "${lo}-${hi}" --damp "$DAMP" --prior "$PRIOR" --asym-alpha "$ASYM_ALPHA" \
        --chunk "$GPTQ_CHUNK" --check 2>&1 | tee "/content/logs/gptqv2_${plan_tag}_L${lo}-${hi}.log"
    rm -rf "$W/hd_t" "$W/hd_s"
    echo "$blk_key" > "${out_s1}.block_L${lo}-${hi}.key"
    prev="$blk_key"
    milestone "gptqv2_${plan_tag}" "$gptq_key" "$out_s1" "${out_s1}.key" "${out_s1}.layer_block" "$out_s1".gptqv2.*.json "$out_s1".block_*.key
  done
}

# 6. Template shard 1: either exact DP plan (DP_PLAN set) or EvoPress hot-expert precision search
if [ -n "$DP_PLAN" ]; then
  EVO_KEY=$(stage_key_hash "dp_direct_v1|${DP_PLAN}|${IMAT_KEY}|${COMMON}")
  if ! stage_is_valid dp_template "$EVO_KEY" "$TEMPLATE"; then
    build_dp_template "$DP_PLAN" "$TEMPLATE"
    python3 - /content/obliterated_dp_quant_plan.json "$DP_PLAN" "$TEMPLATE" "$W/genome.json" <<'PY'
import json, os, sys
p = json.load(open(sys.argv[1]))['plans'][sys.argv[2]]
counts = {lv: len([n for n in ns if not n.startswith('blk.40.')]) for lv, ns in p['routed_experts_by_type'].items()}
json.dump({'plan': sys.argv[2], 'level_counts': counts, 'core_gib': os.path.getsize(sys.argv[3]) / (1024**3)}, open(sys.argv[4], 'w'), indent=2)
PY
    stage_mark_done dp_template "$EVO_KEY" "$TEMPLATE" "$W/genome.json"
  fi
  kld_eval "${DP_PLAN}_plain_dp" "$TEMPLATE"
  TMPL_KLD=$(extract_kld "/content/logs/kld_${DP_PLAN}_plain_dp.log")
  if [ -n "$TEMPLATE_MAX_KLD" ]; then
    python3 - "$TMPL_KLD" "$TEMPLATE_MAX_KLD" "$DP_PLAN" <<'PY'
import sys
got, lim, plan = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
if got > lim:
    raise SystemExit(f"FATAL: {plan} plain DP template KLD {got:.6f} > TEMPLATE_MAX_KLD {lim:.6f}")
print(f"[guard] {plan} template KLD {got:.6f} <= {lim:.6f} OK")
PY
  fi
  poly_kld_eval "${DP_PLAN}_plain_dp" "$TEMPLATE" "$POLY_CHUNKS_FULL"
else
  EVO_KEY=$(stage_key_hash "evo_v2|${IMAT_KEY}|${CALIB_KEY}|${BUDGET_GIB}|${BANK_LEVELS// /,}|${EVO_GENERATIONS}x${EVO_OFFSPRING}x${EVO_CHUNKS_FAST}x${EVO_CHUNKS_FULL}|${COMMON}|${SHA_EVO}")
  FIT_BASE="$W/fitness_q8_$(stage_key_hash "${CALIB_KEY}|${EVO_CHUNKS_FULL}|${COMMON}").kld"
  publish_stage "evopress" "running" "level banks + KLD-scored search under ${BUDGET_GIB} GiB"
  if ! stage_is_valid evopress "$EVO_KEY" "$TEMPLATE" "$W/genome.json" && ! milestone_restore template "$EVO_KEY"; then
    BANK_ARGS=()
    for LV in $BANK_LEVELS; do
      make_bank "$LV" "$IMAT_FILE" "$IMAT_KEY"
      BANK_ARGS+=(--bank "${LV}=$W/bank_${LV}_${IMAT_KEY}.gguf")
    done
    if [ ! -s "$FIT_BASE" ]; then
      "$B/llama-perplexity" -m "$Q8" -f "$W/fitness.txt" --chunks "$EVO_CHUNKS_FULL" $COMMON \
          --kl-divergence-base "$FIT_BASE" > /content/logs/fitness_base.log 2>&1
    fi
    python3 /content/evopress_search.py --base "$Q8" "${BANK_ARGS[@]}" --budget-gib "$BUDGET_GIB" \
        --levels "${BANK_LEVELS// /,},Q8_0" \
        --hotness "$W/hotness.json" --seed-plan /content/obliterated_dp_quant_plan.json --kld-base "$FIT_BASE" --fitness-corpus "$W/fitness.txt" \
        --perplexity "$B/llama-perplexity" --llama-args "$COMMON" --work "$W/evo" --state "$W/evo_state_${EVO_KEY}.json" \
        --generations "$EVO_GENERATIONS" --offspring "$EVO_OFFSPRING" --chunks-fast "$EVO_CHUNKS_FAST" \
        --chunks-full "$EVO_CHUNKS_FULL" --out-genome "$W/genome.json" 2>&1 | tee /content/logs/evopress.log
    rm -f "$W/evo/cand-00001-of-00002.gguf"   # the template takes its place on disk
    python3 - "$Q8" "$W" "$TEMPLATE" "$IMAT_KEY" $BANK_LEVELS <<'PY'
import json, sys
sys.path.insert(0, '/content')
import gguf_stitch as gs
q8, w, out, key, *levels = sys.argv[1:]
banks = gs.Banks(q8, {lv: f'{w}/bank_{lv}_{key}.gguf' for lv in levels})
banks.stitch(json.load(open(f'{w}/genome.json'))['genome'], out)
PY
    rm -f "$W"/bank_*.gguf "$W/evo/cand-00001-of-00002.gguf"
    stage_mark_done evopress "$EVO_KEY" "$TEMPLATE" "$W/genome.json"
    milestone template "$EVO_KEY" "$TEMPLATE" "$W/genome.json"
  fi
  kld_eval evopress_imat "$TEMPLATE"
  TMPL_KLD=$(extract_kld "/content/logs/kld_evopress_imat.log")
fi

# 6b. Fail-first smoke on SMOKE_LAYERS (e.g. 0-1): layer-0 (damp, alpha) dry diagnostic, 2-layer GPTQv2 rewrite,
#     llama-perplexity KLD check, and PolyStrata poly_logits_dump load+score verification before the full 40-layer run.
PAIR_BYTES=$(( 2 * TOKENS * (16 + 4096 + 8 * 1026) ))
if [ -n "$SMOKE_LAYERS" ]; then
  publish_stage "smoke" "running" "fail-first smoke on layers ${SMOKE_LAYERS}"
  SMOKE_OUT="$W/smoke-00001-of-00002.gguf"
  cp "$TEMPLATE" "$SMOKE_OUT"
  ln -f "$PLE" "$W/smoke-00002-of-00002.gguf"
  rm -rf "$W/hd_t_smoke" "$W/hd_s_smoke"; mkdir -p "$W/hd_t_smoke" "$W/hd_s_smoke"
  run_with_vram_probe "dump_t_smoke" env Q4_HDUMP="$W/hd_t_smoke" Q4_HDUMP_LAYERS="$SMOKE_LAYERS" "$B/llama-imatrix" \
      -m "$Q8" -f "$W/calib_ebss.txt" $COMMON -o "$W/hd_t_smoke/imatrix.gguf" > /content/logs/dump_t_smoke.log 2>&1
  run_with_vram_probe "dump_s_smoke" env Q4_HDUMP="$W/hd_s_smoke" Q4_HDUMP_LAYERS="$SMOKE_LAYERS" "$B/llama-imatrix" \
      -m "$SMOKE_OUT" -f "$W/calib_ebss.txt" $COMMON -o "$W/hd_s_smoke/imatrix.gguf" > /content/logs/dump_s_smoke.log 2>&1
  : > "$W/smoke_diag.jsonl"
  for D_TRY in 1.0 0.1; do
    for A_TRY in 1.0 0.0; do
      python3 /content/gptqv2_quant.py --q8 "$Q8" --ud "$TEMPLATE" --hdump-teacher "$W/hd_t_smoke" \
          --hdump-student "$W/hd_s_smoke" --out "$SMOKE_OUT" --layers 0-0 --kinds gate,down \
          --damp "$D_TRY" --prior "$PRIOR" --asym-alpha "$A_TRY" --chunk "$GPTQ_CHUNK" --dry \
          2>&1 | tee -a /content/logs/smoke_diag.log | grep '^{"dry": true' >> "$W/smoke_diag.jsonl"
    done
  done
  python3 /content/gptqv2_quant.py --q8 "$Q8" --ud "$TEMPLATE" --hdump-teacher "$W/hd_t_smoke" \
      --hdump-student "$W/hd_s_smoke" --out "$SMOKE_OUT" --layers "$SMOKE_LAYERS" \
      --damp "$DAMP" --prior "$PRIOR" --asym-alpha "$ASYM_ALPHA" --chunk "$GPTQ_CHUNK" --check \
      2>&1 | tee /content/logs/gptqv2_smoke.log
  kld_eval "smoke_L${SMOKE_LAYERS}" "$SMOKE_OUT"
  SMOKE_KLD=$(extract_kld "/content/logs/kld_smoke_L${SMOKE_LAYERS}.log")
  python3 - "$SMOKE_KLD" "$TMPL_KLD" <<'PY'
import math, sys
s, t = float(sys.argv[1]), float(sys.argv[2])
if not math.isfinite(s) or s > t + 0.002:
    raise SystemExit(f"FATAL: smoke KLD {s:.6f} regressed vs template {t:.6f}")
print(f"[smoke] llama.cpp KLD {s:.6f} vs template {t:.6f} OK")
PY
  poly_kld_eval "smoke_L${SMOKE_LAYERS}" "$SMOKE_OUT" 4
  rm -rf "$W/hd_t_smoke" "$W/hd_s_smoke" "$SMOKE_OUT" "$W/smoke-00002-of-00002.gguf" "$SMOKE_OUT".gptqv2.*.json
  log "SMOKE_PASSED layers=${SMOKE_LAYERS} kld=${SMOKE_KLD} template=${TMPL_KLD}"
fi

# 7. GPTQv2 in layer blocks: teacher + student dumps for one block at a time, then rewrite that block in OUT
TAG1="${DP_PLAN:-evopress}"
run_gptqv2_blocks "$TAG1" "$TEMPLATE" "$OUT"

# 8. Gate: pinned KLD of the final model (+ PolyStrata if built), early-stop check, optional SECOND_DP_PLAN
kld_eval "${TAG1}_gptqv2_ebss" "$OUT"
GPTQ_KLD=$(extract_kld "/content/logs/kld_${TAG1}_gptqv2_ebss.log")
poly_kld_eval "${TAG1}_gptqv2_ebss" "$OUT" "$POLY_CHUNKS_FULL"
DELTA1=$(python3 -c "print(f'{float(${TMPL_KLD}) - float(${GPTQ_KLD}):.6f}')")
log "VERDICT_DELTA ${TAG1} plain=${TMPL_KLD} gptqv2=${GPTQ_KLD} delta=${DELTA1}"
echo "verdict_delta_${TAG1} | plain=${TMPL_KLD} | gptqv2=${GPTQ_KLD} | delta=${DELTA1}" >> "$RESULTS"

# Package shard 1 only if it clears KEEP_SHARD_MAX_KLD (or non-DP_PLAN mode); otherwise delete shards so no dead model leaves the VM
KEEP_OUT=$(python3 -c "print(1 if (not '${DP_PLAN}' or float('${GPTQ_KLD}') <= float('${KEEP_SHARD_MAX_KLD}')) else 0)")
if [ "$KEEP_OUT" = "1" ]; then
  python3 /content/gguf_stitch.py package "$OUT" "$PLE"
else
  rm -f "$OUT" "${OUT%-00001-of-00002.gguf}-00002-of-00002.gguf" "$OUT".gptqv2.*.json "$OUT".block_*.key "${OUT}.key" "${OUT}.layer_block"
fi
rm -f "$TEMPLATE" "${TEMPLATE%-00001-of-00002.gguf}-00002-of-00002.gguf"

# 8b. Optional second exact-DP plan (e.g. budget_b ~23.4 GiB) on the same warm VM
if [ -n "$SECOND_DP_PLAN" ]; then
  STEM2="Qwen4-35B-A3B-OBLITERATED-GPTQv2-EBSS-${SECOND_DP_PLAN}"
  TMPL2="/content/out/${STEM2}-template-00001-of-00002.gguf"
  OUT2="/content/out/${STEM2}-00001-of-00002.gguf"
  build_dp_template "$SECOND_DP_PLAN" "$TMPL2"
  kld_eval "${SECOND_DP_PLAN}_plain_dp" "$TMPL2"
  TMPL2_KLD=$(extract_kld "/content/logs/kld_${SECOND_DP_PLAN}_plain_dp.log")
  poly_kld_eval "${SECOND_DP_PLAN}_plain_dp" "$TMPL2" "$POLY_CHUNKS_FULL"
  DO_SECOND=$(python3 -c "print(1 if float('${DELTA1}') >= float('${EARLY_STOP_DELTA}') else 0)")
  if [ "$DO_SECOND" = "1" ]; then
    run_gptqv2_blocks "$SECOND_DP_PLAN" "$TMPL2" "$OUT2"
    kld_eval "${SECOND_DP_PLAN}_gptqv2_ebss" "$OUT2"
    GPTQ2_KLD=$(extract_kld "/content/logs/kld_${SECOND_DP_PLAN}_gptqv2_ebss.log")
    poly_kld_eval "${SECOND_DP_PLAN}_gptqv2_ebss" "$OUT2" "$POLY_CHUNKS_FULL"
    DELTA2=$(python3 -c "print(f'{float(${TMPL2_KLD}) - float(${GPTQ2_KLD}):.6f}')")
    log "VERDICT_DELTA ${SECOND_DP_PLAN} plain=${TMPL2_KLD} gptqv2=${GPTQ2_KLD} delta=${DELTA2}"
    echo "verdict_delta_${SECOND_DP_PLAN} | plain=${TMPL2_KLD} | gptqv2=${GPTQ2_KLD} | delta=${DELTA2}" >> "$RESULTS"
    KEEP_OUT2=$(python3 -c "print(1 if float('${GPTQ2_KLD}') <= float('${KEEP_SHARD_MAX_KLD}') else 0)")
    if [ "$KEEP_OUT2" = "1" ]; then
      python3 /content/gguf_stitch.py package "$OUT2" "$PLE"
    else
      rm -f "$OUT2" "${OUT2%-00001-of-00002.gguf}-00002-of-00002.gguf" "$OUT2".gptqv2.*.json "$OUT2".block_*.key "${OUT2}.key" "${OUT2}.layer_block"
    fi
  else
    log "EARLY_STOP: ${TAG1} GPTQ delta=${DELTA1} < EARLY_STOP_DELTA=${EARLY_STOP_DELTA}; skipping ${SECOND_DP_PLAN} GPTQv2"
    echo "early_stop | ${TAG1}_delta=${DELTA1} < ${EARLY_STOP_DELTA} | skipped ${SECOND_DP_PLAN}_gptqv2" >> "$RESULTS"
  fi
  rm -f "$TMPL2" "${TMPL2%-00001-of-00002.gguf}-00002-of-00002.gguf"
fi

python3 - "$RESULTS" "$W" "$RUN_ID" "$RUN_KEY" "$OUT" > "$W/manifest.json" <<'PY'
import json, os, sys
results, w, run_id, run_key, out = sys.argv[1:6]
diag = [json.loads(l) for l in open(f'{w}/smoke_diag.jsonl') if l.strip()] if os.path.isfile(f'{w}/smoke_diag.jsonl') else []
print(json.dumps({'run_id': run_id, 'run_key': run_key, 'output_shard1': out if os.path.isfile(out) else None,
                  'results': [l.strip() for l in open(results) if l.strip()],
                  'smoke_diag': diag,
                  'ebss': json.load(open(f'{w}/ebss_report.json')) if os.path.isfile(f'{w}/ebss_report.json') else None,
                  'genome': {k: v for k, v in json.load(open(f'{w}/genome.json')).items() if k != 'genome'} if os.path.isfile(f'{w}/genome.json') else None}, indent=2))
PY
RES_FILES=("$W/manifest.json" "$RESULTS" "$W/genome.json")
[ -f "${OUT}.package.json" ] && RES_FILES+=("${OUT}.package.json")
[ -f "$W/smoke_diag.jsonl" ] && RES_FILES+=("$W/smoke_diag.jsonl")
milestone_local results "$RUN_KEY" "${RES_FILES[@]}"
publish_stage "drive_sync" "running" "waiting for milestone copies to reach Drive" "$OUT"
milestone_wait
publish_stage "complete" "done" "$(tail -n 1 "$RESULTS")" "$OUT" "0"
log "GPTQV2_EBSS_DONE $(tail -n 1 "$RESULTS")"

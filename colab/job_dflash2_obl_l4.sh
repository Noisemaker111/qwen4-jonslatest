#!/bin/bash
# Colab L4 (24 GB VRAM, ~53 GB RAM) / T4 High-RAM (16 GB VRAM, ~51 GB RAM) job:
# Warm-start recalibrate RadixArk/Qwen4-35B-A3B-Dflash2 (395M, 5 causal GQA layers, 81 BF16 tensors)
# onto OBLITERATUS/Qwen4-35B-A3B-OBLITERATED so PolyStrata (--dflash2) regains high acceptance length
# on 4-bit OBLITERATUS.
#
# Key L4/T4 adaptation vs H100 (job_dflash2_obl.sh):
#   - Phase 1 feature extraction streams layers 0..35 one layer at a time from mmap'd safetensors shards
#     onto GPU (~1.6 GiB BF16 on L4 / ~3.3 GiB FP32 on T4 per layer, keeping layers.1.ple on CPU RAM
#     ONLY during layer 1 and freeing immediately after). Zero quantization drift, exact [19,23,27,31,35]
#     HC-mean taps, identical [T, 5*H] BF16 cache format to H100!
#   - Phase 2 trains the 395M DFlash2 drafter (~10-12 GiB VRAM) with BF16 autocast on SM80+ (L4/A100/H100)
#     or FP16 autocast + GradScaler on SM75 (T4), always exporting exact 81 BF16 tensors validated by
#     validate_polystrata_export().
#
# Output: /content/dflash_obl/out/{config.json, model.safetensors}
set -euo pipefail
cd /content

TARGET_REPO="${TARGET_REPO:-OBLITERATUS/Qwen4-35B-A3B-OBLITERATED}"
TARGET_REVISION="${TARGET_REVISION:-f0e908ccd78b6138c1282bf95c45c3750c72a148}"
DFLASH_BASE_REPO="${DFLASH_BASE_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DFLASH_BASE_REVISION="${DFLASH_BASE_REVISION:-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7}"
GSM8K_REVISION="${GSM8K_REVISION:-740312add88f781978c0658806c59bc2815b9866}"
CODE_INST_REVISION="${CODE_INST_REVISION:-7cae181e29701a8663a07a3ea43c8e105b663ba1}"
CODEPARROT_REVISION="${CODEPARROT_REVISION:-4db92d2ec0c1b4c41eeb439cfae16854511d9dcd}"
ULTRACHAT_REVISION="${ULTRACHAT_REVISION:-8049631c405ae6576f93f445c6b8166f76f5505a}"
TARGET_DIR="${TARGET_DIR:-/content/target_obl}"
DFLASH_BASE_DIR="${DFLASH_BASE_DIR:-/content/dflash_base}"
WORK_DIR="${WORK_DIR:-/content/dflash_obl}"
OUT_DIR="${OUT_DIR:-$WORK_DIR/out}"
ROLLOUTS_FILE="${ROLLOUTS_FILE:-}"
RUN_ID="${RUN_ID:-dflash2_obl_l4_$(date -u +%Y%m%dT%H%M%SZ)}"
JOB_NAME="${JOB_NAME:-job_dflash2_obl_l4}"
RUN_STATE_PATH="${RUN_STATE_PATH:-/content/logs/${RUN_ID}.state.json}"
RUN_EVENTS_PATH="${RUN_EVENTS_PATH:-/content/logs/${RUN_ID}.events.jsonl}"
MIN_FREE_DISK_GB="${MIN_FREE_DISK_GB:-135}"

PREFILL_SAMPLES="${PREFILL_SAMPLES:-512}"
MACRO_BATCH="${MACRO_BATCH:-512}"
VAL_SAMPLES="${VAL_SAMPLES:-32}"
MAX_LEN="${MAX_LEN:-768}"
ANCHORS_PER_SEQ="${ANCHORS_PER_SEQ:-96}"
LM_CHUNK_SIZE="${LM_CHUNK_SIZE:-64}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-2e-5}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SELECTOR_COEFF="${SELECTOR_COEFF:-1.0}"
DECAY_GAMMA="${DECAY_GAMMA:-7.0}"
SKIP_CLEANUP="${SKIP_CLEANUP:-0}"

export HF_XET_HIGH_PERFORMANCE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false

mkdir -p "$WORK_DIR/cache" "$OUT_DIR" /content/logs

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
        echo "[$(date +%T)] FATAL: job_dflash2_obl_l4 failed at stage=${CURRENT_STAGE} rc=${rc}" >&2
    fi
}
trap on_exit EXIT

publish_stage "preflight" "running" "checking GPU VRAM, RAM, and free disk"
echo "[$(date +%T)] === Qwen4 OBLITERATUS DFlash2 Warm-Start Recalibration (L4/T4 Streaming) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap --format=csv,noheader
free -h | head -n 2
df -h /content | tail -n 1

GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${GPU_MIB:-0}" -lt 14000 ]; then
  echo "ERROR: Expected >=14 GiB GPU (T4/L4/A100/H100/G4), detected ${GPU_MIB:-0} MiB VRAM." >&2
  exit 1
fi

if [ ! -f "$TARGET_DIR/model.safetensors.index.json" ] || [ ! -f "$TARGET_DIR/model-00003-of-00003.safetensors" ]; then
  FREE_GB=$(df -BG /content | awk 'NR==2 {gsub(/G/,"",$4); print $4}')
  if [ "${FREE_GB:-0}" -lt "$MIN_FREE_DISK_GB" ]; then
    echo "ERROR: Need >=${MIN_FREE_DISK_GB} GB free on /content before downloading 112 GB BF16 target, found ${FREE_GB:-0} GB." >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# 1. Dependency install + pinned base DFlash2 + pinned OBLITERATUS BF16 download
# ---------------------------------------------------------------------------
publish_stage "setup_and_download" "running" "pip + pinned HF downloads"
echo "[$(date +%T)] Step 1/4: Installing deps + downloading base DFlash2 & OBLITERATUS BF16 target in parallel..."

pip install -q --upgrade "huggingface_hub>=0.30" > /content/logs/pip_dflash.log 2>&1

(
  set -euo pipefail
  pip install -q --upgrade "safetensors>=0.4.5" "accelerate>=1.2" "datasets>=3.0" "transformers>=5.26.0" "xgrammar" "tiktoken" >> /content/logs/pip_dflash.log 2>&1
  if ! python3 -c "from transformers import Qwen4MoeForConditionalGeneration" 2>/dev/null; then
    echo "[$(date +%T)] PyPI transformers lacks Qwen4MoeForConditionalGeneration; installing transformers from git main..." >> /content/logs/pip_dflash.log
    pip install -q --upgrade "git+https://github.com/huggingface/transformers.git" >> /content/logs/pip_dflash.log 2>&1
  fi
  python3 -c "import torch, transformers, accelerate, safetensors, xgrammar, tiktoken; print('deps ok:', torch.__version__, transformers.__version__, 'bf16=', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)" >> /content/logs/pip_dflash.log 2>&1
  echo "[$(date +%T)] Dependencies ready!"
) &
PID_PIP=$!

hf_dl() {
  if command -v hf >/dev/null 2>&1; then
    hf download "$@"
  else
    huggingface-cli download "$@"
  fi
}

(
  set -euo pipefail
  if [ ! -f "$DFLASH_BASE_DIR/model.safetensors" ] || [ ! -f "$DFLASH_BASE_DIR/config.json" ]; then
    hf_dl "$DFLASH_BASE_REPO" --revision "$DFLASH_BASE_REVISION" --local-dir "$DFLASH_BASE_DIR" > /content/logs/dl_dflash_base.log 2>&1
  fi
  [ -s "$DFLASH_BASE_DIR/model.safetensors" ] && [ -s "$DFLASH_BASE_DIR/config.json" ]
  echo "[$(date +%T)] Base DFlash2 ready ($DFLASH_BASE_DIR, rev=${DFLASH_BASE_REVISION:0:12})!"
) &
PID_BASE=$!

(
  set -euo pipefail
  if [ ! -f "$TARGET_DIR/model.safetensors.index.json" ] || [ ! -f "$TARGET_DIR/model-00003-of-00003.safetensors" ]; then
    hf_dl "$TARGET_REPO" --revision "$TARGET_REVISION" --exclude "gguf/*" --local-dir "$TARGET_DIR" > /content/logs/dl_target_obl.log 2>&1
  fi
  [ -s "$TARGET_DIR/model.safetensors.index.json" ] && [ -s "$TARGET_DIR/model-00003-of-00003.safetensors" ]
  echo "[$(date +%T)] OBLITERATUS BF16 target ready ($TARGET_DIR, rev=${TARGET_REVISION:0:12})!"
) &
PID_TGT=$!

RC_PIP=0; wait "$PID_PIP" || RC_PIP=$?
RC_BASE=0; wait "$PID_BASE" || RC_BASE=$?
RC_TGT=0; wait "$PID_TGT" || RC_TGT=$?
if [ "$RC_PIP" -ne 0 ] || [ "$RC_BASE" -ne 0 ] || [ "$RC_TGT" -ne 0 ]; then
  echo "[$(date +%T)] FATAL: Step 1/4 failed (pip_rc=${RC_PIP}, base_rc=${RC_BASE}, tgt_rc=${RC_TGT})" >&2
  exit 1
fi
echo "[$(date +%T)] Step 1/4 complete!"

# ---------------------------------------------------------------------------
# 2. Materialize L4/T4 layer-streaming extractor + DFlash2 trainer + validator
# ---------------------------------------------------------------------------
cat <<'PYEOF' > "$WORK_DIR/train_dflash2_obl_l4.py"
#!/usr/bin/env python3
"""
Self-contained 2-phase DFlash2 warm-start recalibration for Qwen4-35B-A3B-OBLITERATED
adapted for 15-24 GB VRAM GPUs (Colab L4 24 GB SM89 & T4 High-RAM 16 GB SM75):
  - Phase 1: Exact layer-by-layer streaming from mmap'd BF16 safetensors (1 layer at a time on GPU,
    PLE on CPU RAM during layer 1 only, immediately freed). Zero quantization drift in target taps!
  - Phase 2: Warm-start training of the 395M DFlash2 drafter (~10-12 GiB VRAM) with BF16 autocast on
    SM80+ or FP16 autocast + GradScaler on SM75, exporting exact 81 BF16 tensors validated against
    PolyStrata's DFlash2Drafter::load().
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file


def _cuda_supports_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return True


def _pick_extract_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if _cuda_supports_bf16():
        return torch.bfloat16
    # SM75 (T4): FP32 per single layer (~3.26 GiB VRAM) avoids FP16 activation overflow completely
    return torch.float32


def _pick_train_amp_dtype(device: torch.device) -> Tuple[torch.dtype, bool]:
    """Returns (amp_dtype, use_grad_scaler). Avoid FP16 on Qwen4/DFlash2 (activations overflow FP16 max 65504)."""
    if device.type != "cuda":
        return torch.float32, False
    if _cuda_supports_bf16():
        return torch.bfloat16, False
    try:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
    except Exception:
        pass
    return torch.float32, False


# ============================================================================
# Exact DFlash2 PyTorch Model (1:1 tensor names & math with dflash2_poly.cu)
# ============================================================================

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def build_rope_cache(positions: torch.Tensor, head_dim: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    idx = torch.arange(half, device=positions.device, dtype=torch.float64)
    inv_freq = torch.pow(torch.tensor(float(theta), device=positions.device, dtype=torch.float64), -(2.0 * idx) / float(head_dim))
    angles = positions.to(torch.float64).unsqueeze(-1) * inv_freq
    return torch.cos(angles).float(), torch.sin(angles).float()


def apply_neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1).to(x.dtype)


class GroupedCausalConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16):
        super().__init__()
        assert kernel_size == 2, f"PolyStrata requires conv_kernel_size == 2, got {kernel_size}"
        assert hidden_size % group_size == 0
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * self.num_groups, bias=False)

    def _convolve(self, hidden: torch.Tensor, dyn: torch.Tensor, side: int) -> torch.Tensor:
        M, B, H = hidden.shape
        x = hidden.view(M, B, self.num_groups, self.group_size)
        base = self.base_kernel[side].to(hidden.dtype).view(1, 1, self.kernel_size, self.num_groups, self.group_size)
        coeffs = base + dyn.to(hidden.dtype).unsqueeze(-1)
        out = coeffs[:, :, 0] * x
        shifted = F.pad(x[:, :-1], (0, 0, 0, 0, 1, 0))
        out = out + coeffs[:, :, 1] * shifted
        return out.reshape(M, B, H)

    def prepare(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        M, B, _ = hidden.shape
        coeffs = self.kernel_projection(hidden).view(M, B, 2, self.kernel_size, self.num_groups)
        return self._convolve(hidden, coeffs[:, :, 0], side=0), coeffs[:, :, 1]

    def finish(self, hidden: torch.Tensor, out_coeffs: torch.Tensor) -> torch.Tensor:
        return self._convolve(hidden, out_coeffs, side=1)


class DFlash2Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int, rms_eps: float):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rms_eps = rms_eps
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = nn.Module()
        self.q_norm.weight = nn.Parameter(torch.ones(head_dim))
        self.k_norm = nn.Module()
        self.k_norm.weight = nn.Parameter(torch.ones(head_dim))

    def project_context_kv(
        self, h_ctx: torch.Tensor, cos_ctx: torch.Tensor, sin_ctx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T = h_ctx.shape[0]
        k = self.k_proj(h_ctx).view(T, self.num_kv_heads, self.head_dim)
        k = rms_norm(k, self.k_norm.weight, self.rms_eps)
        k = apply_neox_rope(k, cos_ctx.unsqueeze(1), sin_ctx.unsqueeze(1))
        v = self.v_proj(h_ctx).view(T, self.num_kv_heads, self.head_dim)
        return k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)

    def forward(
        self,
        xc: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        M, B, _ = xc.shape
        q = self.q_proj(xc).view(M * B, self.num_heads, self.head_dim)
        k = self.k_proj(xc).view(M * B, self.num_kv_heads, self.head_dim)
        v = self.v_proj(xc).view(M * B, self.num_kv_heads, self.head_dim)

        q = rms_norm(q, self.q_norm.weight, self.rms_eps)
        k = rms_norm(k, self.k_norm.weight, self.rms_eps)
        q = apply_neox_rope(q, cos_blk, sin_blk)
        k = apply_neox_rope(k, cos_blk, sin_blk)

        q = q.transpose(0, 1).unsqueeze(0)
        k_blk = k.transpose(0, 1).unsqueeze(0)
        v_blk = v.transpose(0, 1).unsqueeze(0)

        k_all = torch.cat([k_ctx, k_blk], dim=2)
        v_all = torch.cat([v_ctx, v_blk], dim=2)

        rep = self.num_heads // self.num_kv_heads
        if rep > 1:
            k_all = k_all.repeat_interleave(rep, dim=1)
            v_all = v_all.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
        out = out.squeeze(0).transpose(0, 1).contiguous().view(M, B, self.num_heads * self.head_dim)
        return self.o_proj(out)


class DFlash2MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2Layer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h = int(cfg["hidden_size"])
        dc = cfg["dflash_config"]
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rms_eps = eps
        self.input_layernorm = nn.Module()
        self.input_layernorm.weight = nn.Parameter(torch.ones(h))
        self.post_attention_layernorm = nn.Module()
        self.post_attention_layernorm.weight = nn.Parameter(torch.ones(h))
        self.attention_conv = GroupedCausalConv(h, int(dc.get("conv_kernel_size", 2)), int(dc.get("conv_group_size", 16)))
        self.mlp_conv = GroupedCausalConv(h, int(dc.get("conv_kernel_size", 2)), int(dc.get("conv_group_size", 16)))
        self.self_attn = DFlash2Attention(
            h,
            int(cfg["num_attention_heads"]),
            int(cfg["num_key_value_heads"]),
            int(cfg.get("head_dim", 128)),
            eps,
        )
        self.mlp = DFlash2MLP(h, int(cfg["intermediate_size"]))

    def forward(
        self,
        h: torch.Tensor,
        h_ctx: torch.Tensor,
        cos_ctx: torch.Tensor,
        sin_ctx: torch.Tensor,
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        k_ctx, v_ctx = self.self_attn.project_context_kv(h_ctx, cos_ctx, sin_ctx)
        xn = rms_norm(h, self.input_layernorm.weight, self.rms_eps)
        xc, attn_out_c = self.attention_conv.prepare(xn)
        o = self.self_attn(xc, k_ctx, v_ctx, cos_blk, sin_blk, attn_mask)
        h = h + self.attention_conv.finish(o, attn_out_c)

        xn = rms_norm(h, self.post_attention_layernorm.weight, self.rms_eps)
        xc, mlp_out_c = self.mlp_conv.prepare(xn)
        m = self.mlp(xc)
        h = h + self.mlp_conv.finish(m, mlp_out_c)
        return h


class CandidateSelector(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, rank: int = 256, top_k: int = 16):
        super().__init__()
        self.rank = rank
        self.top_k = top_k
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.zeros(vocab_size, rank))
        self.successor_codebook = nn.Parameter(torch.zeros(vocab_size, rank))

    def score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        predecessor_ids: torch.Tensor,
    ) -> torch.Tensor:
        pred = self.predecessor_codebook[predecessor_ids].float()
        succ = self.successor_codebook[candidate_ids].float()
        hp = self.hidden_projection(hidden_states.to(self.hidden_projection.weight.dtype)).float()
        ctx = pred * hp
        trans = torch.einsum("...r,...kr->...k", ctx, succ)
        return unary_logits.float() + trans

    @torch.no_grad()
    def greedy_path(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        prev = anchor_token_ids
        picks = []
        for pos in range(candidate_ids.shape[1]):
            scores = self.score_candidates(
                candidate_ids=candidate_ids[:, pos],
                unary_logits=unary_logits[:, pos],
                hidden_states=hidden_states[:, pos],
                predecessor_ids=prev,
            )
            best = scores.argmax(dim=-1, keepdim=True)
            prev = candidate_ids[:, pos].gather(-1, best).squeeze(-1)
            picks.append(prev)
        return torch.stack(picks, dim=1)


class DFlash2DraftModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        dc = cfg["dflash_config"]
        self.hidden_size = int(cfg["hidden_size"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.head_dim = int(cfg.get("head_dim", 128))
        self.vocab_size = int(cfg.get("draft_vocab_size") or cfg["vocab_size"])
        self.block_size = int(dc.get("block_size", cfg.get("block_size", 8)))
        self.sliding_window = int(cfg.get("sliding_window", 2048))
        self.use_sliding_window = bool(cfg.get("use_sliding_window", True))
        self.is_causal = bool(cfg.get("is_causal", True))
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(
            (cfg.get("rope_parameters") or {}).get(
                "rope_theta", (cfg.get("rope_scaling") or {}).get("rope_theta", cfg.get("rope_theta", 10000000.0))
            )
        )
        self.mask_token_id = int(dc["mask_token_id"])
        self.tap_layers = [int(x) for x in dc["target_layer_ids"]]
        self.selector_rank = int(dc.get("selector_rank", 256))
        self.selector_top_k = int(dc.get("selector_top_k", 16))
        self.output_multiplier = float(dc.get("output_multiplier", 1.0))
        softcap = dc.get("final_logit_softcapping")
        self.logit_softcap = float(softcap) if softcap else 0.0

        self.fc = nn.Linear(len(self.tap_layers) * self.hidden_size, self.hidden_size, bias=False)
        self.hidden_norm = nn.Module()
        self.hidden_norm.weight = nn.Parameter(torch.ones(self.hidden_size))
        self.layers = nn.ModuleList([DFlash2Layer(cfg) for _ in range(self.num_layers)])
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(self.hidden_size))
        self.candidate_selector = CandidateSelector(
            self.hidden_size, self.vocab_size, self.selector_rank, self.selector_top_k
        )

    def build_block_mask(self, seq_len: int, anchors: torch.Tensor) -> torch.Tensor:
        device = anchors.device
        M = anchors.shape[0]
        B = self.block_size
        q_block = torch.arange(M, device=device).repeat_interleave(B)
        q_row = torch.arange(B, device=device).repeat(M)
        q_anchor = anchors.repeat_interleave(B)
        q_pos = q_anchor + q_row

        k_ctx_pos = torch.arange(seq_len, device=device).unsqueeze(0)
        ctx_ok = k_ctx_pos < q_anchor.unsqueeze(1)
        if self.use_sliding_window and self.sliding_window > 0:
            ctx_ok = ctx_ok & (k_ctx_pos > (q_pos.unsqueeze(1) - self.sliding_window))

        same_blk = q_block.unsqueeze(1) == q_block.unsqueeze(0)
        if self.is_causal:
            blk_ok = same_blk & (q_row.unsqueeze(0) <= q_row.unsqueeze(1))
        else:
            blk_ok = same_blk

        return torch.cat([ctx_ok, blk_ok], dim=1).unsqueeze(0).unsqueeze(0)

    def forward_blocks(
        self,
        taps: torch.Tensor,
        block_emb: torch.Tensor,
        anchors: torch.Tensor,
    ) -> torch.Tensor:
        T = taps.shape[0]
        M, B, _ = block_emb.shape
        device = block_emb.device
        if not torch.is_autocast_enabled():
            w_dtype = self.fc.weight.dtype
            taps = taps.to(w_dtype)
            block_emb = block_emb.to(w_dtype)

        h_ctx = rms_norm(self.fc(taps), self.hidden_norm.weight, self.rms_eps)
        ctx_pos = torch.arange(T, device=device, dtype=torch.int64)
        cos_ctx, sin_ctx = build_rope_cache(ctx_pos, self.head_dim, self.rope_theta)

        blk_pos = (anchors.unsqueeze(1) + torch.arange(B, device=device).unsqueeze(0)).reshape(-1)
        cos_blk, sin_blk = build_rope_cache(blk_pos, self.head_dim, self.rope_theta)
        cos_blk = cos_blk.unsqueeze(1)
        sin_blk = sin_blk.unsqueeze(1)

        attn_mask = self.build_block_mask(T, anchors)

        h = block_emb
        for layer in self.layers:
            h = layer(h, h_ctx, cos_ctx, sin_ctx, cos_blk, sin_blk, attn_mask)

        fn = rms_norm(h, self.norm.weight, self.rms_eps)
        return fn[:, 1:, :]


# ============================================================================
# PolyStrata --dflash2 strict compatibility validator
# ============================================================================

def validate_polystrata_export(out_dir: str, target_n_layer: int = 40, target_n_embd: int = 2048, target_n_vocab: int = 248320) -> dict:
    p = Path(out_dir)
    cfg_path = p / "config.json"
    st_path = p / "model.safetensors"
    if not cfg_path.is_file():
        raise RuntimeError(f"Missing {cfg_path}")
    if not st_path.is_file():
        raise RuntimeError(f"Missing {st_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dc = cfg.get("dflash_config")
    if not isinstance(dc, dict):
        raise RuntimeError("config.json missing dflash_config object")

    N = int(cfg["hidden_size"])
    L = int(cfg["num_hidden_layers"])
    NH = int(cfg["num_attention_heads"])
    NKV = int(cfg["num_key_value_heads"])
    HD = int(cfg.get("head_dim", 128))
    I = int(cfg["intermediate_size"])
    V = int(cfg.get("draft_vocab_size") or cfg["vocab_size"])
    B = int(dc.get("block_size", cfg.get("block_size", 8)))
    WIN = int(cfg.get("sliding_window", 2048))
    USE_SW = bool(cfg.get("use_sliding_window", True))
    CK = int(dc.get("conv_kernel_size", 2))
    CG = int(dc.get("conv_group_size", 16))
    R = int(dc.get("selector_rank", 256))
    TOPK = int(dc.get("selector_top_k", 16))
    MASK = int(dc.get("mask_token_id", -1))
    TAPS = [int(x) for x in dc.get("target_layer_ids", [])]

    assert TAPS and all(0 <= t < target_n_layer for t in TAPS), f"Invalid tap_layers: {TAPS}"
    assert N == target_n_embd and N % 512 == 0 and N <= 3072
    assert V <= target_n_vocab and 0 <= MASK < V
    assert I > 0 and I % 512 == 0 and 1 <= L <= 8 and HD == 128
    assert 1 <= NKV <= 16 and NH >= NKV and NH % NKV == 0 and (NH // NKV) % 4 == 0
    assert 2 <= B <= 8 and CK == 2 and CG > 0 and N % CG == 0
    assert (2 * CK * (N // CG)) % 16 == 0
    assert R == 256 and TOPK == 16
    assert (not USE_SW) or (B <= WIN and WIN + 16 <= 2064)

    TAP_N = len(TAPS) * N
    HQ = NH * HD
    KV = NKV * HD
    DYN_R = 2 * CK * (N // CG)

    expected: List[Tuple[str, int, bool]] = [
        ("fc.weight", N * TAP_N, True),
        ("hidden_norm.weight", N, False),
        ("norm.weight", N, False),
        ("candidate_selector.hidden_projection.weight", R * N, True),
        ("candidate_selector.predecessor_codebook", V * R, True),
        ("candidate_selector.successor_codebook", V * R, True),
    ]
    for l in range(L):
        pre = f"layers.{l}."
        expected.extend([
            (pre + "input_layernorm.weight", N, False),
            (pre + "post_attention_layernorm.weight", N, False),
            (pre + "self_attn.q_norm.weight", HD, False),
            (pre + "self_attn.k_norm.weight", HD, False),
            (pre + "attention_conv.base_kernel", 4 * N, False),
            (pre + "mlp_conv.base_kernel", 4 * N, False),
            (pre + "attention_conv.kernel_projection.weight", DYN_R * N, True),
            (pre + "mlp_conv.kernel_projection.weight", DYN_R * N, True),
            (pre + "self_attn.q_proj.weight", HQ * N, True),
            (pre + "self_attn.k_proj.weight", KV * N, True),
            (pre + "self_attn.v_proj.weight", KV * N, True),
            (pre + "self_attn.o_proj.weight", N * HQ, True),
            (pre + "mlp.gate_proj.weight", I * N, True),
            (pre + "mlp.up_proj.weight", I * N, True),
            (pre + "mlp.down_proj.weight", N * I, True),
        ])

    total_params = 0
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for name, nel, must_bf16 in expected:
            if name not in keys:
                raise RuntimeError(f"Missing required tensor '{name}' in {st_path}")
            t = f.get_tensor(name)
            if t.numel() != nel:
                raise RuntimeError(f"Tensor '{name}' element mismatch: got {t.numel()}, expected {nel}")
            if must_bf16 and t.dtype != torch.bfloat16:
                raise RuntimeError(f"Tensor '{name}' must be BF16 for PolyStrata, got {t.dtype}")
            if t.dtype not in (torch.bfloat16, torch.float32):
                raise RuntimeError(f"Tensor '{name}' has unsupported dtype {t.dtype}")
            if not torch.isfinite(t).all():
                raise RuntimeError(f"Tensor '{name}' contains NaN or Inf!")
            total_params += t.numel()

    summary = {
        "valid_polystrata_dflash2": True,
        "tensors_checked": len(expected),
        "total_params": total_params,
        "file_mb": round(st_path.stat().st_size / (1024 * 1024), 2),
        "tap_layers": TAPS,
        "block_size": B,
    }
    print(f"[verify] PASS: {summary}", flush=True)
    return summary


# ============================================================================
# Phase 1: Exact Layer-by-Layer Streaming Feature Extraction (L4 / T4)
# ============================================================================

def _find_language_model(model: nn.Module) -> Tuple[nn.Module, str, nn.Module, nn.Module]:
    lm_head = getattr(model, "lm_head", None)
    base = getattr(model, "model", model)
    if hasattr(base, "language_model"):
        lm = base.language_model
        lm_prefix = "model.language_model" if hasattr(model, "model") else "language_model"
    else:
        lm = base
        lm_prefix = "model" if hasattr(model, "model") else ""
    if lm_head is None:
        lm_head = getattr(lm, "lm_head", None)
    embed = getattr(lm, "embed_tokens", None)
    if not hasattr(lm, "layers") or embed is None or lm_head is None:
        raise RuntimeError(f"Could not locate language_model.layers / embed_tokens / lm_head on {type(model).__name__}")
    return lm, lm_prefix, embed, lm_head


def _reduce_hc_tap(raw_out, hidden_size: int, hc_count: int = 4) -> torch.Tensor:
    h = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
    if h.ndim == 4:
        if h.shape[-2] == hc_count and h.shape[-1] == hidden_size:
            return h.float().mean(dim=-2).to(torch.bfloat16)
        if h.shape[1] == hc_count and h.shape[-1] == hidden_size:
            return h.float().mean(dim=1).to(torch.bfloat16)
        raise RuntimeError(f"Unexpected 4D layer output shape {tuple(h.shape)}")
    if h.ndim == 3:
        if h.shape[-1] == hidden_size:
            return h.to(torch.bfloat16)
        if h.shape[-1] == hc_count * hidden_size:
            return h.view(h.shape[0], h.shape[1], hc_count, hidden_size).float().mean(dim=-2).to(torch.bfloat16)
    raise RuntimeError(f"Unexpected layer output shape {tuple(h.shape)}")


def _build_corpus(
    tokenizer,
    prefill_samples: int,
    val_samples: int,
    max_len: int,
    rollouts_file: Optional[str] = None,
    seed: int = 42,
) -> Tuple[List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    on_policy_pairs: List[Tuple[List[int], List[int]]] = []
    if rollouts_file and Path(rollouts_file).is_file():
        raw = json.loads(Path(rollouts_file).read_text(encoding="utf-8"))
        for row in raw:
            seq = [int(x) for x in row["input_ids"]][:max_len]
            mask = [int(x) for x in row["loss_mask"]][: len(seq)]
            if len(seq) >= 64 and sum(mask) >= 24:
                on_policy_pairs.append((seq, mask))
        print(f"[corpus] Loaded {len(on_policy_pairs)} pre-generated on-policy OBLITERATUS rollouts from {rollouts_file}", flush=True)

    prefill_pairs: List[Tuple[List[int], List[int]]] = []

    def format_chat(messages: List[dict], add_gen: bool = False) -> List[int]:
        try:
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_gen)
            if isinstance(ids, dict):
                ids = ids["input_ids"]
            return list(ids)
        except Exception:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            if add_gen:
                text += "\nassistant: "
            return tokenizer.encode(text, add_special_tokens=True)

    def make_pair_from_qa(user_msg: str, asst_msg: str) -> Optional[Tuple[List[int], List[int]]]:
        prompt_ids = format_chat([{"role": "user", "content": user_msg}], add_gen=True)
        full_ids = format_chat([{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_msg}], add_gen=False)
        if len(full_ids) < 64 or len(prompt_ids) >= max_len - 32:
            return None
        full_ids = full_ids[:max_len]
        p_len = min(len(prompt_ids), len(full_ids))
        mask = [0] * p_len + [1] * (len(full_ids) - p_len)
        if sum(mask) < 32:
            return None
        return full_ids, mask

    n_total_prefill = prefill_samples + val_samples
    n_math = int(n_total_prefill * 0.30)
    n_code = int(n_total_prefill * 0.35)
    n_chat = n_total_prefill - n_math - n_code

    print("[corpus] Loading gsm8k(train), python_code_instructions, ultrachat_200k...", flush=True)

    gsm_rev = os.environ.get("GSM8K_REVISION") or None
    gsm = load_dataset("openai/gsm8k", "main", split="train", revision=gsm_rev)
    gsm_indices = list(range(len(gsm)))
    rng.shuffle(gsm_indices)
    math_added = 0
    for idx in gsm_indices:
        row = gsm[idx]
        q = f"Solve this math problem step by step:\n\n{row['question']}"
        pair = make_pair_from_qa(q, row["answer"])
        if pair is not None:
            prefill_pairs.append(pair)
            math_added += 1
        if math_added >= n_math:
            break

    code_added = 0
    code_inst_rev = os.environ.get("CODE_INST_REVISION") or None
    codeparrot_rev = os.environ.get("CODEPARROT_REVISION") or None
    try:
        ds_code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True, revision=code_inst_rev)
        for row in ds_code:
            inst = row.get("instruction", "").strip()
            inp = row.get("input", "").strip()
            out = row.get("output", "").strip()
            if not inst or not out:
                continue
            q = f"{inst}\n\n{inp}".strip() if inp else inst
            pair = make_pair_from_qa(q, out)
            if pair is not None:
                prefill_pairs.append(pair)
                code_added += 1
            if code_added >= n_code:
                break
    except Exception as e:
        print(f"[corpus] python_code_instructions failed ({e}), falling back to codeparrot-clean-valid", flush=True)

    if code_added < n_code:
        ds_cp = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True, revision=codeparrot_rev)
        for row in ds_cp:
            txt = row.get("content", "")
            if len(txt) < 400:
                continue
            ids = tokenizer.encode(txt, add_special_tokens=True)[:max_len]
            if len(ids) >= 128:
                mask = [0] * 32 + [1] * (len(ids) - 32)
                prefill_pairs.append((ids, mask))
                code_added += 1
            if code_added >= n_code:
                break

    chat_added = 0
    ultrachat_rev = os.environ.get("ULTRACHAT_REVISION") or None
    ds_chat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, revision=ultrachat_rev)
    for row in ds_chat:
        msgs = row.get("messages") or []
        if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        pair = make_pair_from_qa(msgs[0]["content"], msgs[1]["content"])
        if pair is not None:
            prefill_pairs.append(pair)
            chat_added += 1
        if chat_added >= n_chat:
            break

    rng.shuffle(prefill_pairs)
    print(f"[corpus] Built {len(prefill_pairs)} prefill sequences (math={math_added}, code={code_added}, chat={chat_added}) + {len(on_policy_pairs)} on-policy", flush=True)
    return on_policy_pairs, prefill_pairs


def _move_tree(obj: Any, device: Any, float_dtype: Optional[torch.dtype] = None) -> Any:
    if isinstance(obj, torch.Tensor):
        if float_dtype is not None and obj.is_floating_point():
            return obj.to(device=device, dtype=float_dtype)
        return obj.to(device=device)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device, float_dtype) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device, float_dtype) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device, float_dtype) for k, v in obj.items()}
    return obj


class _CaptureNoOpLayer(nn.Module):
    """Lightweight stand-in for lm.layers[l] that records exact args/kwargs constructed by lm.forward()."""

    def __init__(self, orig_layer: nn.Module, layer_idx: int, record_dict: Dict[int, dict], dedup_cache: Dict[int, Any]):
        super().__init__()
        object.__setattr__(self, "_orig_layer", orig_layer)
        object.__setattr__(self, "_layer_idx", layer_idx)
        object.__setattr__(self, "_record_dict", record_dict)
        object.__setattr__(self, "_dedup_cache", dedup_cache)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_orig_layer"), name)

    def _to_cpu_dedup(self, obj: Any) -> Any:
        cache = object.__getattribute__(self, "_dedup_cache")
        if isinstance(obj, torch.Tensor):
            oid = id(obj)
            if oid not in cache:
                cache[oid] = obj.detach().to(device="cpu", dtype=torch.bfloat16) if obj.is_floating_point() else obj.detach().to(device="cpu")
            return cache[oid]
        if isinstance(obj, tuple):
            return tuple(self._to_cpu_dedup(x) for x in obj)
        if isinstance(obj, list):
            return [self._to_cpu_dedup(x) for x in obj]
        if isinstance(obj, dict):
            return {k: self._to_cpu_dedup(v) for k, v in obj.items()}
        return obj

    def forward(self, *args, **kwargs):
        idx = object.__getattribute__(self, "_layer_idx")
        rec = object.__getattribute__(self, "_record_dict")
        h_in = args[0] if args else kwargs.get("hidden_states")
        extra_args = args[1:] if len(args) > 1 else ()
        kw_clean = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        rec[idx] = {
            "h_in": h_in.detach().to(device="cpu", dtype=torch.bfloat16) if (idx == 0 and isinstance(h_in, torch.Tensor)) else None,
            "extra_args": self._to_cpu_dedup(extra_args) if extra_args else (),
            "kwargs": self._to_cpu_dedup(kw_clean),
        }
        return h_in


def _materialize_module_from_shards(
    mod: nn.Module,
    full_prefix: str,
    target_device: str,
    compute_dtype: torch.dtype,
    weight_map: Dict[str, str],
    shards: Dict[str, Any],
    cpu_submods: Tuple[str, ...] = ("ple",),
) -> int:
    from accelerate.utils import set_module_tensor_to_device

    loaded = 0
    for name, _ in list(mod.named_parameters(recurse=True)) + list(mod.named_buffers(recurse=True)):
        key = f"{full_prefix}.{name}" if full_prefix else name
        if key not in weight_map:
            continue
        shard_file = weight_map[key]
        t = shards[shard_file].get_tensor(key)
        parts = name.split(".")
        is_cpu_sub = any(seg in cpu_submods for seg in parts)
        if is_cpu_sub:
            dev = "cpu"
            if t.is_floating_point():
                t = t.to(dtype=torch.bfloat16)
        else:
            dev = target_device
            if t.is_floating_point():
                t = t.to(dtype=compute_dtype)
        set_module_tensor_to_device(mod, name, dev, value=t, dtype=t.dtype)
        loaded += 1
    return loaded


def _release_module_to_meta(mod: nn.Module) -> None:
    from accelerate.utils import set_module_tensor_to_device

    for name, param in list(mod.named_parameters(recurse=True)):
        set_module_tensor_to_device(mod, name, "meta")
    for name, buf in list(mod.named_buffers(recurse=True)):
        if getattr(buf, "device", None) is not None and buf.device.type != "meta":
            set_module_tensor_to_device(mod, name, "meta")


class _CaptureNGramIds(nn.Module):
    """Captures exact ngram_ids produced by Qwen4MoeTextNGramEmbedding.forward without allocating the 38 GiB table."""

    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.empty(0, device="cpu"), persistent=False)
        self.captured: Optional[torch.Tensor] = None

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        self.captured = ngram_ids.detach().to(device="cpu", dtype=torch.int64)
        return torch.zeros((*ngram_ids.shape, 1), dtype=torch.bfloat16, device="cpu")


class _PrecomputedNGramLookup(nn.Module):
    """Serves precomputed [1, seq_len, ngram_heads, head_dim] PLE embeddings on CPU; Qwen4MoeTextNGramEmbedding bridges to GPU."""

    def __init__(self, out_dtype: torch.dtype):
        super().__init__()
        self.register_buffer("weight", torch.empty(0, device="cpu"), persistent=False)
        self.out_dtype = out_dtype
        self.current_emb: Optional[torch.Tensor] = None

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        assert self.current_emb is not None, "Precomputed PLE embedding not set for current sequence"
        return self.current_emb.to(device="cpu", dtype=self.out_dtype)


def _find_ple_ngram_shards(weight_map: Dict[str, str], layer_prefix: str) -> List[str]:
    prefix = f"{layer_prefix}.ple.ple_embedding.ngram_embedding.shard_"
    keys = [k for k in weight_map if k.startswith(prefix) and k.endswith(".weight")]
    keys.sort(key=lambda s: int(s[len(prefix) : -len(".weight")]))
    return keys


def _precompute_sharded_ple_cache(
    orig_layers: nn.ModuleList,
    lm_prefix: str,
    max_tap: int,
    weight_map: Dict[str, str],
    shards: Dict[str, Any],
    splits: Dict[str, List[Tuple[List[int], List[int]]]],
    cache_path: Optional[Path] = None,
) -> Dict[int, Dict[str, List[Optional[torch.Tensor]]]]:
    """Precompute sharded PLE ngram_embedding outputs for all sequences in ONE sequential sweep over shard_0..shard_N."""
    expected_lens = {k: len(v) for k, v in splits.items()}
    if cache_path is not None and cache_path.is_file():
        try:
            saved = torch.load(cache_path, map_location="cpu", weights_only=True)
            if isinstance(saved, dict) and saved.get("_expected_lens") == expected_lens and isinstance(saved.get("layers"), dict):
                print(f"[extract] Loaded precomputed PLE cache from {cache_path}", flush=True)
                return saved["layers"]
        except Exception as exc:
            print(f"[extract] Ignoring stale PLE cache {cache_path}: {exc}", flush=True)

    ple_cache: Dict[int, Dict[str, List[Optional[torch.Tensor]]]] = {}
    for l in range(max_tap + 1):
        layer_prefix = f"{lm_prefix}.layers.{l}" if lm_prefix else f"layers.{l}"
        shard_keys = _find_ple_ngram_shards(weight_map, layer_prefix)
        if not shard_keys:
            continue
        layer = orig_layers[l]
        ple_mod = getattr(layer, "ple", None)
        if ple_mod is None or not hasattr(ple_mod, "ple_embedding"):
            continue

        t_ple = time.time()
        ple_emb = ple_mod.ple_embedding
        ple_emb_prefix = f"{layer_prefix}.ple.ple_embedding"
        _materialize_module_from_shards(ple_emb, ple_emb_prefix, "cpu", torch.bfloat16, weight_map, shards, cpu_submods=())

        orig_ngram = ple_emb.ngram_embedding
        capturer = _CaptureNGramIds()
        ple_emb.ngram_embedding = capturer

        seq_meta: List[Tuple[str, int, Tuple[int, ...], int, int]] = []
        id_chunks: List[torch.Tensor] = []
        offset = 0
        with torch.no_grad():
            for split_name, pairs in splits.items():
                for idx, (toks, _mask) in enumerate(pairs):
                    inp = torch.tensor([toks], dtype=torch.long, device="cpu")
                    _ = ple_emb(inp, None)
                    ids = capturer.captured
                    assert ids is not None
                    flat = ids.reshape(-1)
                    n_el = flat.numel()
                    seq_meta.append((split_name, idx, tuple(ids.shape), offset, offset + n_el))
                    id_chunks.append(flat)
                    offset += n_el

        ple_emb.ngram_embedding = orig_ngram
        _release_module_to_meta(ple_emb)

        flat_ids = torch.cat(id_chunks, dim=0)
        del id_chunks

        first_slice = shards[weight_map[shard_keys[0]]].get_slice(shard_keys[0])
        head_dim = int(first_slice.get_shape()[1])
        flat_out = torch.empty((flat_ids.numel(), head_dim), dtype=torch.bfloat16)

        row_lo = 0
        shards_hit = 0
        for s_i, sk in enumerate(shard_keys):
            sf_obj = shards[weight_map[sk]]
            n_rows = int(sf_obj.get_slice(sk).get_shape()[0])
            row_hi = row_lo + n_rows
            mask = (flat_ids >= row_lo) & (flat_ids < row_hi)
            if mask.any():
                st = sf_obj.get_tensor(sk)
                flat_out[mask] = st[flat_ids[mask] - row_lo].to(dtype=torch.bfloat16)
                del st
                shards_hit += 1
            row_lo = row_hi
            if (s_i + 1) % 32 == 0 or (s_i + 1) == len(shard_keys):
                print(
                    f"[extract] PLE layer {l} shard sweep {s_i + 1}/{len(shard_keys)} "
                    f"({time.time() - t_ple:.1f}s, {flat_ids.numel()/1e6:.2f}M lookups)",
                    flush=True,
                )

        if int(flat_ids.max().item()) >= row_lo:
            raise RuntimeError(f"PLE ngram_id {int(flat_ids.max().item())} >= total shard rows {row_lo}")
        del flat_ids

        layer_dict: Dict[str, List[Optional[torch.Tensor]]] = {k: [None] * len(v) for k, v in splits.items()}
        for split_name, idx, shape, s0, s1 in seq_meta:
            layer_dict[split_name][idx] = flat_out[s0:s1].view(*shape, head_dim).clone()
        del flat_out
        gc.collect()

        ple_cache[l] = layer_dict
        mb_cached = sum(t.numel() * t.element_size() for lst in layer_dict.values() for t in lst if t is not None) / (1024 ** 2)
        print(
            f"[extract] Precomputed PLE layer {l} ({shards_hit}/{len(shard_keys)} shards, "
            f"{mb_cached:.1f} MiB cached) in {time.time() - t_ple:.1f}s",
            flush=True,
        )
    if cache_path is not None and ple_cache:
        tmp_p = cache_path.with_suffix(".pt.tmp")
        torch.save({"_expected_lens": expected_lens, "layers": ple_cache}, tmp_p)
        os.replace(tmp_p, cache_path)
        print(f"[extract] Saved PLE cache to {cache_path}", flush=True)
    return ple_cache


def run_extract(args) -> None:
    t0 = time.time()
    work_dir = Path(args.work_dir)
    cache_dir = work_dir / "cache"
    manifest_path = cache_dir / "manifest.json"
    io_path = work_dir / "target_io.pt"

    if manifest_path.is_file() and io_path.is_file() and not args.force_extract:
        print(f"[extract] Found existing cache at {manifest_path} and {io_path}; skipping extraction.", flush=True)
        return

    cache_dir.mkdir(parents=True, exist_ok=True)
    dflash_cfg = json.loads((Path(args.dflash_base_dir) / "config.json").read_text(encoding="utf-8"))
    tap_layers = [int(x) for x in dflash_cfg["dflash_config"]["target_layer_ids"]]
    max_tap = max(tap_layers)
    hidden_size = int(dflash_cfg["hidden_size"])

    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoTokenizer
    try:
        from transformers import Qwen4MoeForConditionalGeneration as TargetCls
    except ImportError:
        from transformers import AutoModelForImageTextToText as TargetCls

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    compute_dtype = _pick_extract_dtype(device)
    print(f"[extract] Device={device}, streaming compute_dtype={compute_dtype}, tap_layers={tap_layers} (streaming layers 0..{max_tap})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 248044

    on_policy_pairs, prefill_pairs = _build_corpus(
        tokenizer,
        prefill_samples=args.prefill_samples,
        val_samples=args.val_samples,
        max_len=args.max_len,
        rollouts_file=args.rollouts_file or None,
        seed=args.seed,
    )

    n_val_on = min(args.val_samples // 2, len(on_policy_pairs) // 4)
    val_pairs = on_policy_pairs[:n_val_on] + prefill_pairs[: args.val_samples - n_val_on]
    train_pairs = on_policy_pairs[n_val_on:] + prefill_pairs[args.val_samples - n_val_on :]
    random.Random(args.seed + 1).shuffle(train_pairs)
    print(
        f"[extract] Final split: {len(train_pairs)} train ({len(on_policy_pairs) - n_val_on} on-policy), "
        f"{len(val_pairs)} val ({n_val_on} on-policy)",
        flush=True,
    )

    idx_path = Path(args.target_dir) / "model.safetensors.index.json"
    weight_map: Dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    shard_names = sorted(set(weight_map.values()))
    shards = {sn: safe_open(str(Path(args.target_dir) / sn), framework="pt", device="cpu") for sn in shard_names}

    # Save frozen target embed_tokens & lm_head directly from safetensors shards (zero GPU VRAM!)
    embed_key = next(k for k in weight_map if k.endswith("embed_tokens.weight"))
    lm_head_key = next(k for k in weight_map if k.endswith("lm_head.weight"))
    print(f"[extract] Saving frozen {embed_key} + {lm_head_key} to {io_path}...", flush=True)
    torch.save(
        {
            "embed_tokens": shards[weight_map[embed_key]].get_tensor(embed_key).to(dtype=torch.bfloat16).contiguous(),
            "lm_head": shards[weight_map[lm_head_key]].get_tensor(lm_head_key).to(dtype=torch.bfloat16).contiguous(),
        },
        io_path,
    )

    config = AutoConfig.from_pretrained(args.target_dir, trust_remote_code=True)
    hc_count = int(getattr(getattr(config, "text_config", config), "hc_count", 4))
    with init_empty_weights():
        model = TargetCls(config)
    model.eval()
    lm, lm_prefix, _embed_mod, _lm_head_mod = _find_language_model(model)

    # Materialize all non-layer submodules of lm (embed_tokens, hyper_connection_mixer, rotary_emb, norm)
    for sub_name, sub_mod in lm.named_children():
        if sub_name == "layers":
            continue
        sub_prefix = f"{lm_prefix}.{sub_name}" if lm_prefix else sub_name
        cnt = _materialize_module_from_shards(sub_mod, sub_prefix, str(device), compute_dtype, weight_map, shards, cpu_submods=())
        # Re-initialize computed buffers (e.g. rotary_emb.inv_freq) if not present in weight_map
        has_meta = any(b.device.type == "meta" for b in sub_mod.buffers()) or any(p.device.type == "meta" for p in sub_mod.parameters())
        if has_meta:
            if sub_name == "rotary_emb":
                text_cfg = getattr(config, "text_config", config)
                fresh = type(sub_mod)(config=text_cfg)
                fresh = fresh.to(device=device)
                setattr(lm, sub_name, fresh)
                print(f"[extract] Re-initialized non-weight submodule lm.{sub_name} on {device}", flush=True)
            else:
                print(f"[extract] Note: lm.{sub_name} loaded {cnt} tensors (still has meta buffers)", flush=True)

    orig_layers = lm.layers
    ple_cache = _precompute_sharded_ple_cache(
        orig_layers,
        lm_prefix,
        max_tap,
        weight_map,
        shards,
        {"val": val_pairs, "train": train_pairs},
        cache_path=work_dir / "ple_cache.pt",
    )

    def stream_split(pairs: List[Tuple[List[int], List[int]]], prefix: str, macro_batch: int) -> List[str]:
        shard_files: List[str] = []
        t_split = time.time()
        total_toks_done = 0
        logged_shape = False

        for mb_start in range(0, len(pairs), macro_batch):
            mb_pairs = pairs[mb_start : mb_start + macro_batch]
            mb_n = len(mb_pairs)
            t_mb = time.time()

            # Step A: Capture exact per-sequence initial hidden_states + per-layer kwargs via no-op lm.forward
            states: List[torch.Tensor] = []
            seq_layer_meta: List[Dict[int, dict]] = []
            for toks, _mask in mb_pairs:
                rec: Dict[int, dict] = {}
                dedup: Dict[int, Any] = {}
                lm.layers = nn.ModuleList([_CaptureNoOpLayer(orig_layers[l], l, rec, dedup) for l in range(len(orig_layers))])
                inp = torch.tensor([toks], dtype=torch.long, device=device)
                with torch.no_grad():
                    _ = lm(input_ids=inp, use_cache=False)
                states.append(rec[0]["h_in"])
                layer_meta = {}
                for l in range(max_tap + 1):
                    layer_meta[l] = {"extra_args": rec[l]["extra_args"], "kwargs": rec[l]["kwargs"]}
                seq_layer_meta.append(layer_meta)
            lm.layers = orig_layers

            taps_accum: List[Dict[int, torch.Tensor]] = [{} for _ in range(mb_n)]

            # Step B: Stream layers 0..max_tap one layer at a time
            for l in range(max_tap + 1):
                layer = orig_layers[l]
                layer_prefix = f"{lm_prefix}.layers.{l}" if lm_prefix else f"layers.{l}"
                has_precomputed_ple = l in ple_cache
                _materialize_module_from_shards(
                    layer,
                    layer_prefix,
                    str(device),
                    compute_dtype,
                    weight_map,
                    shards,
                    cpu_submods=(),
                )
                layer.eval()
                orig_ngram_emb = None
                ple_lookup_mod = None
                if has_precomputed_ple:
                    orig_ngram_emb = layer.ple.ple_embedding.ngram_embedding
                    ple_lookup_mod = _PrecomputedNGramLookup(compute_dtype)
                    layer.ple.ple_embedding.ngram_embedding = ple_lookup_mod

                try:
                    for i in range(mb_n):
                        if ple_lookup_mod is not None:
                            ple_lookup_mod.current_emb = ple_cache[l][prefix][mb_start + i]
                        h_gpu = states[i].to(device=device, dtype=compute_dtype)
                        ea = _move_tree(seq_layer_meta[i][l]["extra_args"], device, compute_dtype)
                        kw = _move_tree(seq_layer_meta[i][l]["kwargs"], device, compute_dtype)
                        with torch.no_grad():
                            out = layer(h_gpu, *ea, **kw)
                        if ple_lookup_mod is not None:
                            ple_lookup_mod.current_emb = None
                            ple_cache[l][prefix][mb_start + i] = None
                        h_next = out[0] if isinstance(out, (tuple, list)) else out
                        if not logged_shape and l == tap_layers[0]:
                            print(f"[extract] Raw layer {l} output shape={tuple(h_next.shape)} dtype={h_next.dtype}", flush=True)
                            logged_shape = True
                        states[i] = h_next.detach().to(device="cpu", dtype=torch.bfloat16)
                        if l in tap_layers:
                            taps_accum[i][l] = _reduce_hc_tap(out, hidden_size, hc_count).detach().cpu()[0]
                        # Free this layer's cached kwargs immediately
                        seq_layer_meta[i].pop(l, None)
                finally:
                    if orig_ngram_emb is not None:
                        layer.ple.ple_embedding.ngram_embedding = orig_ngram_emb
                    _release_module_to_meta(layer)
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                if (l + 1) % 6 == 0 or l == max_tap or l == 1:
                    vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
                    print(
                        f"[extract] {prefix} macro [{mb_start}:{mb_start+mb_n}/{len(pairs)}] "
                        f"layer {l}/{max_tap} done ({time.time() - t_mb:.1f}s, peak_vram={vram_gb:.2f} GiB)",
                        flush=True,
                    )

            # Save macro-batch in chunks of 64 sequences
            sub_shard_sz = 32 if prefix == "val" else 64
            for s0 in range(0, mb_n, sub_shard_sz):
                buf = []
                for i in range(s0, min(s0 + sub_shard_sz, mb_n)):
                    toks, mask = mb_pairs[i]
                    taps = torch.cat([taps_accum[i][tl] for tl in tap_layers], dim=-1).contiguous()
                    buf.append({
                        "input_ids": torch.tensor(toks, dtype=torch.int32),
                        "loss_mask": torch.tensor(mask, dtype=torch.bool),
                        "taps": taps,
                    })
                    total_toks_done += len(toks)
                sf = cache_dir / f"{prefix}_{len(shard_files):03d}.pt"
                torch.save(buf, sf)
                shard_files.append(sf.name)

            del states, seq_layer_meta, taps_accum
            gc.collect()

        el = time.time() - t_split
        print(f"[extract] Finished {prefix}: {len(pairs)} seqs, {total_toks_done/1e3:.1f}k toks in {el:.1f}s", flush=True)
        return shard_files

    val_shards = stream_split(val_pairs, "val", macro_batch=max(1, min(args.macro_batch, len(val_pairs))))
    train_shards = stream_split(train_pairs, "train", macro_batch=args.macro_batch)

    manifest = {
        "target_repo": args.target_repo,
        "tap_layers": tap_layers,
        "train_shards": train_shards,
        "val_shards": val_shards,
        "n_train": len(train_pairs),
        "n_val": len(val_pairs),
        "n_on_policy_train": len(on_policy_pairs) - n_val_on,
        "n_on_policy_val": n_val_on,
        "extract_seconds": round(time.time() - t0, 1),
        "extract_mode": f"layer_streaming_{str(compute_dtype).replace('torch.', '')}",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[extract] Complete in {time.time() - t0:.1f}s!", flush=True)

    del model, lm, shards
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================================
# Phase 2: Warm-Start DFlash2 Recalibration (L4 BF16 / T4 FP16+GradScaler)
# ============================================================================

def sample_anchors(loss_mask: torch.Tensor, seq_len: int, block_size: int, max_anchors: int, rng: random.Random) -> torch.Tensor:
    hi = seq_len - block_size
    if hi < 1:
        return torch.empty(0, dtype=torch.long)
    mask_list = loss_mask.tolist()
    valid = [s for s in range(1, hi + 1) if any(mask_list[s + 1 : s + block_size])]
    if not valid:
        valid = list(range(1, hi + 1))
    if len(valid) > max_anchors:
        valid = sorted(rng.sample(valid, max_anchors))
    return torch.tensor(valid, dtype=torch.long)


def compute_dflash2_loss(
    model: DFlash2DraftModel,
    lm_head_w: torch.Tensor,
    embed_w: torch.Tensor,
    item: dict,
    anchors: torch.Tensor,
    decay_weights: torch.Tensor,
    selector_coeff: float,
    chunk_size: int = 64,
    io_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, dict]:
    device = embed_w.device
    B = model.block_size
    M = anchors.shape[0]
    input_ids = item["input_ids"].to(device=device, dtype=torch.long)
    loss_mask = item["loss_mask"].to(device=device)
    taps = item["taps"].to(device=device, dtype=io_dtype)
    anchors = anchors.to(device=device)

    block_toks = torch.full((M, B), model.mask_token_id, dtype=torch.long, device=device)
    block_toks[:, 0] = input_ids[anchors]
    block_emb = F.embedding(block_toks, embed_w)

    offsets = torch.arange(1, B, device=device).unsqueeze(0)
    lbl_pos = anchors.unsqueeze(1) + offsets
    labels = input_ids[lbl_pos]
    preds = input_ids[lbl_pos - 1]
    valid_mask = loss_mask[lbl_pos]

    prop_hidden = model.forward_blocks(taps, block_emb, anchors)

    flat_h = prop_hidden.reshape(M * (B - 1), model.hidden_size)
    flat_lbl = labels.reshape(-1)
    flat_pred = preds.reshape(-1)
    flat_mask = valid_mask.reshape(-1).float()
    flat_w = decay_weights.unsqueeze(0).expand(M, B - 1).reshape(-1) * flat_mask

    denom = flat_w.sum().clamp_min(1.0)
    unary_num = torch.zeros((), device=device, dtype=torch.float32)
    sel_num = torch.zeros((), device=device, dtype=torch.float32)
    topk = model.selector_top_k
    total_rows = flat_h.shape[0]

    for start in range(0, total_rows, chunk_size):
        end = min(start + chunk_size, total_rows)
        hc = flat_h[start:end]
        lc = flat_lbl[start:end]
        pc = flat_pred[start:end]
        wc = flat_w[start:end]

        logits = F.linear(hc.to(lm_head_w.dtype), lm_head_w).float()
        if model.output_multiplier != 1.0:
            logits = logits * model.output_multiplier
        if model.logit_softcap > 0.0:
            logits = torch.tanh(logits / model.logit_softcap) * model.logit_softcap

        ce = F.cross_entropy(logits, lc, reduction="none")
        unary_num = unary_num + (ce * wc).sum()

        if selector_coeff > 0.0:
            top_vals, top_ids = logits.topk(topk, dim=-1)
            scores = model.candidate_selector.score_candidates(
                candidate_ids=top_ids,
                unary_logits=top_vals,
                hidden_states=hc,
                predecessor_ids=pc,
            )
            covered = top_ids == lc.unsqueeze(-1)
            has_cov = covered.any(dim=-1).float()
            target_idx = covered.long().argmax(dim=-1)
            sel_ce = F.cross_entropy(scores, target_idx, reduction="none")
            sel_num = sel_num + (sel_ce * wc * has_cov).sum()

    unary_loss = unary_num / denom
    sel_loss = sel_num / denom
    total_loss = unary_loss + selector_coeff * sel_loss
    stats = {
        "loss": float(total_loss.detach().item()),
        "unary_loss": float(unary_loss.detach().item()),
        "sel_loss": float(sel_loss.detach().item()),
    }
    return total_loss, stats


@torch.no_grad()
def evaluate_dflash2(
    model: DFlash2DraftModel,
    lm_head_w: torch.Tensor,
    embed_w: torch.Tensor,
    val_items: List[dict],
    anchors_per_seq: int = 64,
    chunk_size: int = 64,
    seed: int = 1234,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict:
    model.eval()
    device = embed_w.device
    B = model.block_size
    nd = B - 1
    topk = model.selector_top_k
    rng = random.Random(seed)

    pos_unary_correct = torch.zeros(nd, dtype=torch.long)
    pos_topk_hit = torch.zeros(nd, dtype=torch.long)
    pos_sel_correct = torch.zeros(nd, dtype=torch.long)
    pos_total = torch.zeros(nd, dtype=torch.long)
    total_blocks = 0
    total_accepted_tokens = 0
    ce_sum = 0.0
    ce_cnt = 0

    for item in val_items:
        T = int(item["input_ids"].shape[0])
        anchors = sample_anchors(item["loss_mask"], T, B, anchors_per_seq, rng)
        if anchors.numel() == 0:
            continue
        M = anchors.shape[0]
        input_ids = item["input_ids"].to(device=device, dtype=torch.long)
        taps = item["taps"].to(device=device, dtype=amp_dtype)
        anchors_d = anchors.to(device=device)

        block_toks = torch.full((M, B), model.mask_token_id, dtype=torch.long, device=device)
        block_toks[:, 0] = input_ids[anchors_d]
        block_emb = F.embedding(block_toks, embed_w)

        offsets = torch.arange(1, B, device=device).unsqueeze(0)
        labels = input_ids[anchors_d.unsqueeze(1) + offsets]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and amp_dtype != torch.float32)):
            prop_h = model.forward_blocks(taps, block_emb, anchors_d)

        flat_h = prop_h.reshape(M * nd, model.hidden_size)
        flat_lbl = labels.reshape(-1)
        all_top_ids = []
        all_top_vals = []
        for s in range(0, flat_h.shape[0], chunk_size):
            e = min(s + chunk_size, flat_h.shape[0])
            logits = F.linear(flat_h[s:e].to(lm_head_w.dtype), lm_head_w).float()
            if model.output_multiplier != 1.0:
                logits = logits * model.output_multiplier
            if model.logit_softcap > 0.0:
                logits = torch.tanh(logits / model.logit_softcap) * model.logit_softcap
            ce_sum += float(F.cross_entropy(logits, flat_lbl[s:e], reduction="sum").item())
            ce_cnt += (e - s)
            tv, ti = logits.topk(topk, dim=-1)
            all_top_vals.append(tv)
            all_top_ids.append(ti)

        top_vals = torch.cat(all_top_vals, dim=0).view(M, nd, topk)
        top_ids = torch.cat(all_top_ids, dim=0).view(M, nd, topk)

        picked = model.candidate_selector.greedy_path(
            candidate_ids=top_ids,
            unary_logits=top_vals,
            hidden_states=prop_h,
            anchor_token_ids=input_ids[anchors_d],
        )

        unary_top1 = top_ids[:, :, 0]
        matches_sel = (picked == labels).cpu()
        matches_unary = (unary_top1 == labels).cpu()
        hits_topk = (top_ids == labels.unsqueeze(-1)).any(dim=-1).cpu()

        pos_unary_correct += matches_unary.sum(dim=0)
        pos_topk_hit += hits_topk.sum(dim=0)
        pos_sel_correct += matches_sel.sum(dim=0)
        pos_total += M

        prefix = torch.cumprod(matches_sel.long(), dim=1).sum(dim=1)
        total_accepted_tokens += int((1 + prefix).sum().item())
        total_blocks += M

    model.train()
    per_pos_sel = [(pos_sel_correct[i].item() / max(pos_total[i].item(), 1)) for i in range(nd)]
    per_pos_unary = [(pos_unary_correct[i].item() / max(pos_total[i].item(), 1)) for i in range(nd)]
    per_pos_topk = [(pos_topk_hit[i].item() / max(pos_total[i].item(), 1)) for i in range(nd)]
    return {
        "mean_al": round(total_accepted_tokens / max(total_blocks, 1), 4),
        "val_ce": round(ce_sum / max(ce_cnt, 1), 4),
        "pos1_acc": round(per_pos_sel[0], 4),
        "top16_recall_mean": round(sum(per_pos_topk) / nd, 4),
        "per_pos_sel_acc": [round(x, 4) for x in per_pos_sel],
        "per_pos_unary_acc": [round(x, 4) for x in per_pos_unary],
        "per_pos_top16_recall": [round(x, 4) for x in per_pos_topk],
        "eval_blocks": total_blocks,
    }


def export_polystrata_checkpoint(model: DFlash2DraftModel, base_dir: str, out_dir: str) -> None:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(base_dir) / "config.json", out_p / "config.json")
    sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    st_save_file(sd, str(out_p / "model.safetensors"))


def run_train(args) -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_dtype, use_scaler = _pick_train_amp_dtype(device)
    print(f"[train] Device={device}, amp_dtype={amp_dtype}, use_grad_scaler={use_scaler}", flush=True)

    work_dir = Path(args.work_dir)
    cache_dir = work_dir / "cache"
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))

    cfg = json.loads((Path(args.dflash_base_dir) / "config.json").read_text(encoding="utf-8"))
    model = DFlash2DraftModel(cfg)

    base_sd = st_load_file(str(Path(args.dflash_base_dir) / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(base_sd, strict=True)
    assert not missing and not unexpected, f"State dict mismatch: missing={missing}, unexpected={unexpected}"
    model = model.to(device=device, dtype=torch.float32)

    io_data = torch.load(work_dir / "target_io.pt", map_location="cpu", weights_only=True)
    embed_w = io_data["embed_tokens"].to(device=device, dtype=amp_dtype)
    lm_head_w = io_data["lm_head"].to(device=device, dtype=amp_dtype)
    del io_data

    val_items = []
    for sf in manifest["val_shards"]:
        val_items.extend(torch.load(cache_dir / sf, map_location="cpu", weights_only=True))

    print(f"[train] Loaded warm-start checkpoint ({sum(p.numel() for p in model.parameters()):,} params) + {len(val_items)} val seqs.", flush=True)

    base_metrics = evaluate_dflash2(model, lm_head_w, embed_w, val_items, anchors_per_seq=64, chunk_size=args.lm_chunk_size, seed=args.seed, amp_dtype=amp_dtype)
    print(f"[train] STEP-0 BASELINE on OBLITERATUS: {json.dumps(base_metrics)}", flush=True)
    if base_metrics["pos1_acc"] < args.parity_min_acc:
        raise RuntimeError(
            f"STEP-0 PARITY GATE FAILED: pos1_acc={base_metrics['pos1_acc']:.4f} < {args.parity_min_acc}. "
            f"Check target tap layers, HC-mean reduction, or RoPE/mask alignment before training!"
        )

    B = model.block_size
    decay_weights = torch.exp(-torch.arange(B - 1, device=device, dtype=torch.float32) / float(args.decay_gamma))

    n_train = int(manifest["n_train"])
    steps_per_epoch = max(1, math.ceil(n_train / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * 0.05))

    use_fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
        fused=use_fused,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_al = base_metrics["mean_al"]
    best_metrics = dict(base_metrics)
    export_polystrata_checkpoint(model, args.dflash_base_dir, args.out_dir)

    rng = random.Random(args.seed)
    global_step = 0
    accum_count = 0
    log_loss = log_u = log_s = 0.0
    log_n = 0
    optimizer.zero_grad(set_to_none=True)

    train_shards = list(manifest["train_shards"])
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_shards)
        t_ep = time.time()
        for sf in train_shards:
            items = torch.load(cache_dir / sf, map_location="cpu", weights_only=True)
            rng.shuffle(items)
            for item in items:
                T = int(item["input_ids"].shape[0])
                anchors = sample_anchors(item["loss_mask"], T, B, args.anchors_per_seq, rng)
                if anchors.numel() == 0:
                    continue
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and amp_dtype != torch.float32)):
                    loss, st = compute_dflash2_loss(
                        model,
                        lm_head_w,
                        embed_w,
                        item,
                        anchors,
                        decay_weights,
                        args.selector_coeff,
                        chunk_size=args.lm_chunk_size,
                        io_dtype=amp_dtype,
                    )
                if use_scaler:
                    scaler.scale(loss / args.grad_accum).backward()
                else:
                    (loss / args.grad_accum).backward()
                accum_count += 1
                log_loss += st["loss"]
                log_u += st["unary_loss"]
                log_s += st["sel_loss"]
                log_n += 1

                if accum_count >= args.grad_accum:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_count = 0
                    global_step += 1

                    if global_step % args.log_every == 0 or global_step == 1:
                        cur_lr = scheduler.get_last_lr()[0]
                        print(
                            f"[train] ep {epoch}/{args.epochs} step {global_step}/{total_steps} | "
                            f"loss={log_loss/log_n:.4f} (unary={log_u/log_n:.4f}, sel={log_s/log_n:.4f}) | "
                            f"lr={cur_lr:.2e} | {time.time() - t0:.1f}s",
                            flush=True,
                        )
                        log_loss = log_u = log_s = 0.0
                        log_n = 0

        if accum_count > 0:
            if use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            global_step += 1

        ev = evaluate_dflash2(model, lm_head_w, embed_w, val_items, anchors_per_seq=64, chunk_size=args.lm_chunk_size, seed=args.seed, amp_dtype=amp_dtype)
        print(f"[train] END EPOCH {epoch}/{args.epochs} ({time.time() - t_ep:.1f}s): {json.dumps(ev)}", flush=True)
        if ev["mean_al"] >= best_al:
            best_al = ev["mean_al"]
            best_metrics = dict(ev)
            export_polystrata_checkpoint(model, args.dflash_base_dir, args.out_dir)
            print(f"[train] New best AL={best_al:.4f} exported to {args.out_dir}", flush=True)

    peak_vram_gib = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
    val_summary = validate_polystrata_export(args.out_dir)
    results = {
        "target_repo": manifest["target_repo"],
        "dflash_base_repo": args.dflash_base_repo,
        "out_dir": args.out_dir,
        "extract_mode": manifest.get("extract_mode"),
        "train_amp_dtype": str(amp_dtype),
        "baseline_metrics": base_metrics,
        "best_metrics": best_metrics,
        "al_gain": round(best_metrics["mean_al"] - base_metrics["mean_al"], 4),
        "train_seconds": round(time.time() - t0, 1),
        "extract_seconds": manifest["extract_seconds"],
        "peak_train_vram_gib": round(peak_vram_gib, 2),
        "optimizer_steps": global_step,
        "polystrata_validation": val_summary,
    }
    (work_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[train] DONE: {json.dumps(results, indent=2)}", flush=True)


def run_selftest(_args) -> None:
    import tempfile

    cfg = {
        "hidden_size": 512,
        "vocab_size": 1024,
        "draft_vocab_size": 1024,
        "num_hidden_layers": 2,
        "intermediate_size": 1024,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "is_causal": True,
        "use_sliding_window": True,
        "sliding_window": 2048,
        "rope_theta": 10000000.0,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "mask_token_id": 1000,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
    }
    model = DFlash2DraftModel(cfg)
    embed_w = torch.randn(1024, 512, dtype=torch.float32) * 0.02
    lm_head_w = torch.randn(1024, 512, dtype=torch.float32) * 0.02
    item = {
        "input_ids": torch.randint(0, 999, (32,), dtype=torch.int32),
        "loss_mask": torch.ones(32, dtype=torch.bool),
        "taps": torch.randn(32, 5 * 512, dtype=torch.bfloat16) * 0.02,
    }
    anchors = torch.tensor([4, 12, 20], dtype=torch.long)
    decay = torch.exp(-torch.arange(7, dtype=torch.float32) / 7.0)
    loss, st = compute_dflash2_loss(model, lm_head_w, embed_w, item, anchors, decay, 1.0, chunk_size=16, io_dtype=torch.float32)
    loss.backward()
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    ev = evaluate_dflash2(model, lm_head_w, embed_w, [item], anchors_per_seq=4, chunk_size=16, amp_dtype=torch.float32)
    assert 1.0 <= ev["mean_al"] <= 8.0
    with tempfile.TemporaryDirectory() as td:
        base_d = Path(td) / "base"
        out_d = Path(td) / "out"
        base_d.mkdir()
        (base_d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        export_polystrata_checkpoint(model, str(base_d), str(out_d))
        validate_polystrata_export(str(out_d), target_n_layer=40, target_n_embd=512, target_n_vocab=1024)
    print(f"[selftest] PASS! loss={st['loss']:.4f}, eval={ev}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract")
    pe.add_argument("--target-repo", required=True)
    pe.add_argument("--target-dir", required=True)
    pe.add_argument("--dflash-base-dir", required=True)
    pe.add_argument("--work-dir", required=True)
    pe.add_argument("--prefill-samples", type=int, default=512)
    pe.add_argument("--macro-batch", type=int, default=256)
    pe.add_argument("--val-samples", type=int, default=32)
    pe.add_argument("--max-len", type=int, default=768)
    pe.add_argument("--rollouts-file", default="")
    pe.add_argument("--seed", type=int, default=42)
    pe.add_argument("--force-extract", action="store_true")

    pt = sub.add_parser("train")
    pt.add_argument("--dflash-base-repo", required=True)
    pt.add_argument("--dflash-base-dir", required=True)
    pt.add_argument("--work-dir", required=True)
    pt.add_argument("--out-dir", required=True)
    pt.add_argument("--epochs", type=int, default=2)
    pt.add_argument("--lr", type=float, default=2e-5)
    pt.add_argument("--weight-decay", type=float, default=0.01)
    pt.add_argument("--max-grad-norm", type=float, default=1.0)
    pt.add_argument("--grad-accum", type=int, default=4)
    pt.add_argument("--anchors-per-seq", type=int, default=96)
    pt.add_argument("--selector-coeff", type=float, default=1.0)
    pt.add_argument("--decay-gamma", type=float, default=7.0)
    pt.add_argument("--lm-chunk-size", type=int, default=64)
    pt.add_argument("--log-every", type=int, default=20)
    pt.add_argument("--parity-min-acc", type=float, default=0.30)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--cpu", action="store_true")

    pv = sub.add_parser("verify")
    pv.add_argument("--out-dir", required=True)

    sub.add_parser("selftest")

    args = p.parse_args()
    if args.cmd == "extract":
        run_extract(args)
    elif args.cmd == "train":
        run_train(args)
    elif args.cmd == "verify":
        validate_polystrata_export(args.out_dir)
    elif args.cmd == "selftest":
        run_selftest(args)


if __name__ == "__main__":
    main()
PYEOF
chmod +x "$WORK_DIR/train_dflash2_obl_l4.py"

# ---------------------------------------------------------------------------
# 3. Phase 1: Layer-streaming extraction of OBLITERATUS [19,23,27,31,35] taps
# ---------------------------------------------------------------------------
publish_stage "extract" "running" "streaming OBLITERATUS hidden states (layers 0..35)" "$WORK_DIR/cache/manifest.json"
echo "[$(date +%T)] Step 2/4: Extracting OBLITERATUS target hidden states via exact layer-by-layer streaming..."
GSM8K_REVISION="$GSM8K_REVISION" CODE_INST_REVISION="$CODE_INST_REVISION" CODEPARROT_REVISION="$CODEPARROT_REVISION" ULTRACHAT_REVISION="$ULTRACHAT_REVISION" \
python3 "$WORK_DIR/train_dflash2_obl_l4.py" extract \
  --target-repo "$TARGET_REPO" \
  --target-dir "$TARGET_DIR" \
  --dflash-base-dir "$DFLASH_BASE_DIR" \
  --work-dir "$WORK_DIR" \
  --prefill-samples "$PREFILL_SAMPLES" \
  --macro-batch "$MACRO_BATCH" \
  --val-samples "$VAL_SAMPLES" \
  --max-len "$MAX_LEN" \
  --rollouts-file "$ROLLOUTS_FILE" \
  2>&1 | tee /content/logs/dflash2_extract.log

# ---------------------------------------------------------------------------
# 4. Phase 2: Warm-start DFlash2 recalibration + PolyStrata export validation
# ---------------------------------------------------------------------------
publish_stage "train" "running" "warm-start recalibrating DFlash2 drafter" "$OUT_DIR/model.safetensors"
echo "[$(date +%T)] Step 3/4: Warm-start recalibrating DFlash2 drafter..."
python3 "$WORK_DIR/train_dflash2_obl_l4.py" train \
  --dflash-base-repo "$DFLASH_BASE_REPO" \
  --dflash-base-dir "$DFLASH_BASE_DIR" \
  --work-dir "$WORK_DIR" \
  --out-dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --grad-accum "$GRAD_ACCUM" \
  --anchors-per-seq "$ANCHORS_PER_SEQ" \
  --selector-coeff "$SELECTOR_COEFF" \
  --decay-gamma "$DECAY_GAMMA" \
  --lm-chunk-size "$LM_CHUNK_SIZE" \
  2>&1 | tee /content/logs/dflash2_train.log

publish_stage "verify" "running" "validating PolyStrata --dflash2 export" "$OUT_DIR/model.safetensors"
echo "[$(date +%T)] Step 4/4: Final PolyStrata --dflash2 format verification..."
python3 "$WORK_DIR/train_dflash2_obl_l4.py" verify --out-dir "$OUT_DIR"

if [ "$SKIP_CLEANUP" != "1" ]; then
  rm -rf "$WORK_DIR/cache" "$WORK_DIR/target_io.pt" "$WORK_DIR/ple_cache.pt"
fi

publish_stage "complete" "done" "DFlash2 OBLITERATUS recalibration verified" "$OUT_DIR/model.safetensors" "0"
echo "[$(date +%T)] DFLASH2_OBL_L4_DONE -> $OUT_DIR (config.json + model.safetensors)"
ls -lh "$OUT_DIR"
cat "$WORK_DIR/results.json"
touch /content/dflash_obl.done

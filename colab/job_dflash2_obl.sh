#!/bin/bash
# Colab H100/A100/G4 (80-96 GB VRAM) job:
# Warm-start recalibrate RadixArk/Qwen4-35B-A3B-Dflash2 (395M, 5 causal GQA layers, 81 BF16 tensors)
# onto OBLITERATUS/Qwen4-35B-A3B-OBLITERATED so PolyStrata (--dflash2) regains high acceptance length
# on 4-bit OBLITERATUS.
#
# Why clean 2-phase PyTorch distillation instead of SpecForge online/offline CLI:
#   1. SpecForge online mode requires >=2 GPUs (capture server + trainer must use disjoint GPUs).
#   2. SpecForge offline capture requires Mooncake + custom day-0 SGLang capture plugin.
#   3. OBLITERATUS/Qwen4-35B-A3B-OBLITERATED is 111.9 GB BF16 (65.2 GiB 40-layer LM + 38.2 GiB PLE + 0.8 GiB vision):
#      keeping PLE (layers.1.ple) + vision on CPU RAM lets all 40 LM layers run in pure BF16 on one 80 GB H100/A100
#      (~65.2 GiB VRAM, ~13.9 GiB headroom) for Phase 1 extraction, then Phase 2 frees the target and trains the 395M
#      DFlash2 drafter in ~12 GiB VRAM using the exact SpecForge DFlash2Objective (unary CE + top-16 selector CE).
#
# Output: /content/dflash_obl/out/{config.json, model.safetensors}
#   Directly loadable by strata-poly --dflash2 /content/dflash_obl/out with zero conversion.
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
RUN_ID="${RUN_ID:-dflash2_obl_$(date -u +%Y%m%dT%H%M%SZ)}"
JOB_NAME="${JOB_NAME:-job_dflash2_obl}"
RUN_STATE_PATH="${RUN_STATE_PATH:-/content/logs/${RUN_ID}.state.json}"
RUN_EVENTS_PATH="${RUN_EVENTS_PATH:-/content/logs/${RUN_ID}.events.jsonl}"
MIN_FREE_DISK_GB="${MIN_FREE_DISK_GB:-135}"

PREFILL_SAMPLES="${PREFILL_SAMPLES:-1024}"
ROLLOUT_PROMPTS="${ROLLOUT_PROMPTS:-128}"
ROLLOUT_MAX_NEW="${ROLLOUT_MAX_NEW:-256}"
ROLLOUT_BATCH="${ROLLOUT_BATCH:-16}"
ROLLOUT_TIME_BUDGET_S="${ROLLOUT_TIME_BUDGET_S:-240}"
VAL_SAMPLES="${VAL_SAMPLES:-32}"
MAX_LEN="${MAX_LEN:-1024}"
ANCHORS_PER_SEQ="${ANCHORS_PER_SEQ:-128}"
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
        echo "[$(date +%T)] FATAL: job_dflash2_obl failed at stage=${CURRENT_STAGE} rc=${rc}" >&2
    fi
}
trap on_exit EXIT

publish_stage "preflight" "running" "checking GPU VRAM and free disk"
echo "[$(date +%T)] === Qwen4 OBLITERATUS DFlash2 Warm-Start Recalibration ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
free -h | head -n 2
df -h /content | tail -n 1

# Verify >=70 GiB VRAM (H100 80 GB / A100 80 GB / G4 96 GB)
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${GPU_MIB:-0}" -lt 70000 ]; then
  echo "ERROR: Expected >=70 GiB H100/A100/G4 GPU, detected ${GPU_MIB:-0} MiB VRAM." >&2
  exit 1
fi

# Verify enough disk space before downloading 111.9 GB BF16 target (unless already downloaded)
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
echo "[$(date +%T)] Step 1/4: Installing huggingface_hub, then running deps + pinned model downloads in parallel..."

# Ensure huggingface_hub is ready BEFORE parallel downloads so pip never upgrades it mid-download
pip install -q --upgrade "huggingface_hub>=0.30" > /content/logs/pip_dflash.log 2>&1

(
  set -euo pipefail
  pip install -q --upgrade "safetensors>=0.4.5" "accelerate>=1.2" "datasets>=3.0" "transformers>=5.26.0" "xgrammar" "tiktoken" >> /content/logs/pip_dflash.log 2>&1
  if ! python3 -c "from transformers import Qwen4MoeForConditionalGeneration" 2>/dev/null; then
    echo "[$(date +%T)] PyPI transformers lacks Qwen4MoeForConditionalGeneration; installing transformers from git main..." >> /content/logs/pip_dflash.log
    pip install -q --upgrade "git+https://github.com/huggingface/transformers.git" >> /content/logs/pip_dflash.log 2>&1
  fi
  python3 -c "import torch, transformers, accelerate, safetensors, xgrammar, tiktoken; print('deps ok:', torch.__version__, transformers.__version__)" >> /content/logs/pip_dflash.log 2>&1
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
  # CRITICAL: --exclude "gguf/*" skips the 94.6 GB GGUF copies inside the repo so Colab disk (235 GB) stays clean.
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
# 2. Materialize self-contained trainer/extractor/validator script
# ---------------------------------------------------------------------------
cat <<'PYEOF' > "$WORK_DIR/train_dflash2_obl.py"
#!/usr/bin/env python3
"""
Self-contained 2-phase DFlash2 warm-start recalibration for Qwen4-35B-A3B-OBLITERATED.

Matches PolyStrata's native CUDA DFlash2 engine (research/external/PolyStrata/engine/src/poly/dflash2_poly.cu)
and SpecForge's DFlash2Objective (unary CE + rank-256 top-16 CandidateSelector CE) bit-for-bit:
  - Target taps: layers [19, 23, 27, 31, 35], arithmetic mean across the 4 hyper-connection streams.
  - Draft backbone: 5 causal GQA layers (16Q/2KV, head_dim=128, sliding_window=2048, NeoX RoPE theta=1e7,
    per-head Q/K RMSNorm before RoPE, grouped dynamic causal conv k=2 g=16 before+after attn & MLP, SwiGLU).
  - Selector: rank-256 bilinear path scorer over unary top-16 candidates.
  - Export: exact 81 BF16 tensors in model.safetensors + verbatim config.json, validated against every
    check in DFlash2Drafter::load().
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
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file


# ============================================================================
# Exact DFlash2 PyTorch Model (1:1 tensor names & math with dflash2_poly.cu)
# ============================================================================

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def build_rope_cache(positions: torch.Tensor, head_dim: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """NeoX half-split RoPE computed in float64 (matches rope_inv_kernel / rope_table_inv_kernel)."""
    half = head_dim // 2
    idx = torch.arange(half, device=positions.device, dtype=torch.float64)
    inv_freq = torch.pow(torch.tensor(float(theta), device=positions.device, dtype=torch.float64), -(2.0 * idx) / float(head_dim))
    angles = positions.to(torch.float64).unsqueeze(-1) * inv_freq
    return torch.cos(angles).float(), torch.sin(angles).float()


def apply_neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., seq, heads, head_dim], cos/sin: [..., seq, 1, head_dim//2]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1).to(x.dtype)


class GroupedCausalConv(nn.Module):
    """Exact match to SpecForge GroupedCausalConv & dflash2_poly.cu conv_quant_kernel."""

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
        # hidden: [M, B, H], dyn: [M, B, K, G]
        M, B, H = hidden.shape
        x = hidden.view(M, B, self.num_groups, self.group_size)
        base = self.base_kernel[side].to(hidden.dtype).view(1, 1, self.kernel_size, self.num_groups, self.group_size)
        coeffs = base + dyn.to(hidden.dtype).unsqueeze(-1)  # [M, B, K, G, group_size]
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
        # h_ctx: [T, H] -> returns k_ctx, v_ctx: [1, num_kv_heads, T, head_dim]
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
        # xc: [M, B, H]; k_ctx, v_ctx: [1, n_kv, T, hd]; cos_blk/sin_blk: [M*B, 1, hd//2]
        M, B, _ = xc.shape
        q = self.q_proj(xc).view(M * B, self.num_heads, self.head_dim)
        k = self.k_proj(xc).view(M * B, self.num_kv_heads, self.head_dim)
        v = self.v_proj(xc).view(M * B, self.num_kv_heads, self.head_dim)

        q = rms_norm(q, self.q_norm.weight, self.rms_eps)
        k = rms_norm(k, self.k_norm.weight, self.rms_eps)
        q = apply_neox_rope(q, cos_blk, sin_blk)
        k = apply_neox_rope(k, cos_blk, sin_blk)

        q = q.transpose(0, 1).unsqueeze(0)          # [1, n_q, M*B, hd]
        k_blk = k.transpose(0, 1).unsqueeze(0)      # [1, n_kv, M*B, hd]
        v_blk = v.transpose(0, 1).unsqueeze(0)      # [1, n_kv, M*B, hd]

        k_all = torch.cat([k_ctx, k_blk], dim=2)    # [1, n_kv, T + M*B, hd]
        v_all = torch.cat([v_ctx, v_blk], dim=2)    # [1, n_kv, T + M*B, hd]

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
    """Exact match to SpecForge CandidateSelector & dflash2_poly.cu select_kernel."""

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
        pred = self.predecessor_codebook[predecessor_ids].float()       # [..., R]
        succ = self.successor_codebook[candidate_ids].float()           # [..., K, R]
        hp = self.hidden_projection(hidden_states.to(self.hidden_projection.weight.dtype)).float()  # [..., R]
        ctx = pred * hp                                                 # [..., R]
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
        # candidate_ids/unary_logits: [M, B-1, K], hidden_states: [M, B-1, H], anchor_token_ids: [M]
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
    """Standalone DFlash2 draft model with exact RadixArk/PolyStrata parameter names."""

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
        """Exact boolean attention mask [1, 1, M*B, T + M*B] matching dflash2_poly.cu:868-872."""
        device = anchors.device
        M = anchors.shape[0]
        B = self.block_size
        q_block = torch.arange(M, device=device).repeat_interleave(B)           # [M*B]
        q_row = torch.arange(B, device=device).repeat(M)                        # [M*B]
        q_anchor = anchors.repeat_interleave(B)                                 # [M*B]
        q_pos = q_anchor + q_row                                                # [M*B]

        # Context keys p in [0, T): visible iff p < anchor AND (not sliding_window or p > q_pos - window)
        k_ctx_pos = torch.arange(seq_len, device=device).unsqueeze(0)           # [1, T]
        ctx_ok = k_ctx_pos < q_anchor.unsqueeze(1)
        if self.use_sliding_window and self.sliding_window > 0:
            ctx_ok = ctx_ok & (k_ctx_pos > (q_pos.unsqueeze(1) - self.sliding_window))

        # Block keys: same block AND (j <= row if is_causal)
        same_blk = q_block.unsqueeze(1) == q_block.unsqueeze(0)                 # [M*B, M*B]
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
        """
        taps: [T, n_taps * H]
        block_emb: [M, B, H] (anchor token at row 0, mask token at rows 1..B-1)
        anchors: [M] int64 anchor positions (each in [1, T - B])
        Returns final normalized hidden states for proposal rows 1..B-1: [M, B-1, H].
        """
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
        return fn[:, 1:, :]  # proposal positions +1..+(B-1)


# ============================================================================
# PolyStrata --dflash2 strict compatibility validator (dflash2_poly.cu:3331-3498)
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
# Phase 1: Target Feature Extraction (OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)
# ============================================================================

def _find_language_model(model: nn.Module) -> Tuple[nn.Module, nn.Module, nn.Module]:
    """Return (lm_backbone_with_layers, embed_tokens, lm_head)."""
    lm_head = getattr(model, "lm_head", None)
    base = getattr(model, "model", model)
    lm = getattr(base, "language_model", base)
    if lm_head is None:
        lm_head = getattr(lm, "lm_head", None)
    embed = getattr(lm, "embed_tokens", None)
    if not hasattr(lm, "layers") or embed is None or lm_head is None:
        raise RuntimeError(f"Could not locate language_model.layers / embed_tokens / lm_head on {type(model).__name__}")
    return lm, embed, lm_head


def _reduce_hc_tap(raw_out, hidden_size: int, hc_count: int = 4) -> torch.Tensor:
    """Reduce Qwen4 decoder layer output to [B, T, hidden_size] HC-mean (matches tap_hc_mean_kernel)."""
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


def _build_device_map(target_dir: str, ple_layer_whole: bool = False) -> Dict[str, str]:
    """
    Place all 40 language layers + embed_tokens + lm_head on cuda:0 (~65.2 GiB BF16),
    keeping the 38.2 GiB PLE n-gram table and 0.8 GiB vision encoder on CPU RAM.
    """
    idx_path = Path(target_dir) / "model.safetensors.index.json"
    wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    # 65.2 GiB fits comfortably on >=76 GiB (H100/A100 80 GB). If smaller, spill tail layers.
    n_gpu_layers = 40 if total_gib >= 76.0 else max(36, int((total_gib - 12.0) / 1.65))

    dmap: Dict[str, str] = {}
    has_visual = any(k.startswith("model.visual.") for k in wm)
    if has_visual:
        dmap["model.visual"] = "cpu"
    dmap["model.language_model.embed_tokens"] = "cuda:0"
    if any(k.startswith("model.language_model.hyper_connection_mixer.") for k in wm):
        dmap["model.language_model.hyper_connection_mixer"] = "cuda:0"
    if any(k.startswith("model.language_model.norm.") for k in wm):
        dmap["model.language_model.norm"] = "cuda:0"
    dmap["lm_head"] = "cuda:0"

    ple_layers = sorted({
        int(k.split(".")[3])
        for k in wm
        if ".ple." in k and k.startswith("model.language_model.layers.")
    })

    for il in range(40):
        pfx = f"model.language_model.layers.{il}"
        dev = "cuda:0" if il < n_gpu_layers else "cpu"
        if il in ple_layers:
            if ple_layer_whole:
                dmap[pfx] = "cpu"
            else:
                # Place PLE submodule on CPU; keep all other layer submodules on GPU.
                submods = sorted({
                    k.split(".")[4]
                    for k in wm
                    if k.startswith(pfx + ".")
                })
                for sm in submods:
                    dmap[f"{pfx}.{sm}"] = "cpu" if sm == "ple" else dev
        else:
            dmap[pfx] = dev
    return dmap


def _build_corpus(
    tokenizer,
    prefill_samples: int,
    rollout_prompts: int,
    val_samples: int,
    max_len: int,
    seed: int = 42,
) -> Tuple[List[List[int]], List[Tuple[List[int], List[int]]]]:
    """
    Build diverse non-contaminated prompts + training/val sequences from public HF datasets:
      - Math: openai/gsm8k (TRAIN split ONLY — never touches test split!)
      - Chat: HuggingFaceH4/ultrachat_200k (train_sft)
      - Code: iamtarun/python_code_instructions_18k_alpaca + codeparrot/codeparrot-clean-valid
    Returns (rollout_prompt_token_lists, prefill_token_and_mask_pairs).
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    rollout_prompts_ids: List[List[int]] = []
    prefill_pairs: List[Tuple[List[int], List[int]]] = []

    def format_chat(messages: List[dict], add_gen: bool = False) -> List[int]:
        try:
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=add_gen
            )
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

    print(f"[corpus] Loading gsm8k(train), python_code_instructions, ultrachat_200k...", flush=True)

    # 1. Math (gsm8k train split only, pinned revision)
    gsm_rev = os.environ.get("GSM8K_REVISION") or None
    gsm = load_dataset("openai/gsm8k", "main", split="train", revision=gsm_rev)
    gsm_indices = list(range(len(gsm)))
    rng.shuffle(gsm_indices)
    math_added = 0
    for idx in gsm_indices:
        row = gsm[idx]
        q = f"Solve this math problem step by step:\n\n{row['question']}"
        if len(rollout_prompts_ids) < rollout_prompts // 3:
            p = format_chat([{"role": "user", "content": q}], add_gen=True)
            if 16 <= len(p) <= 384:
                rollout_prompts_ids.append(p)
                continue
        if math_added < n_math:
            pair = make_pair_from_qa(q, row["answer"])
            if pair is not None:
                prefill_pairs.append(pair)
                math_added += 1
        if math_added >= n_math and len(rollout_prompts_ids) >= rollout_prompts // 3:
            break

    # 2. Code (python_code_instructions + codeparrot fallback, pinned revisions)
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
            if len(rollout_prompts_ids) < (2 * rollout_prompts) // 3:
                p = format_chat([{"role": "user", "content": q}], add_gen=True)
                if 16 <= len(p) <= 384:
                    rollout_prompts_ids.append(p)
                    continue
            if code_added < n_code:
                pair = make_pair_from_qa(q, out)
                if pair is not None:
                    prefill_pairs.append(pair)
                    code_added += 1
            if code_added >= n_code and len(rollout_prompts_ids) >= (2 * rollout_prompts) // 3:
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

    # 3. Chat (ultrachat_200k train_sft, pinned revision)
    chat_added = 0
    ultrachat_rev = os.environ.get("ULTRACHAT_REVISION") or None
    ds_chat = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, revision=ultrachat_rev)
    for row in ds_chat:
        msgs = row.get("messages") or []
        if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        if len(rollout_prompts_ids) < rollout_prompts:
            p = format_chat([msgs[0]], add_gen=True)
            if 16 <= len(p) <= 384:
                rollout_prompts_ids.append(p)
                continue
        if chat_added < n_chat:
            pair = make_pair_from_qa(msgs[0]["content"], msgs[1]["content"])
            if pair is not None:
                prefill_pairs.append(pair)
                chat_added += 1
        if chat_added >= n_chat and len(rollout_prompts_ids) >= rollout_prompts:
            break

    rng.shuffle(prefill_pairs)
    print(
        f"[corpus] Built {len(rollout_prompts_ids)} rollout prompts + {len(prefill_pairs)} prefill sequences "
        f"(math={math_added}, code={code_added}, chat={chat_added})",
        flush=True,
    )
    return rollout_prompts_ids, prefill_pairs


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
    hidden_size = int(dflash_cfg["hidden_size"])

    from transformers import AutoTokenizer
    try:
        from transformers import Qwen4MoeForConditionalGeneration as TargetCls
    except ImportError:
        from transformers import AutoModelForImageTextToText as TargetCls

    print(f"[extract] Loading tokenizer from {args.target_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.target_dir, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 248044

    rollout_prompts_ids, prefill_pairs = _build_corpus(
        tokenizer,
        prefill_samples=args.prefill_samples,
        rollout_prompts=args.rollout_prompts,
        val_samples=args.val_samples,
        max_len=args.max_len,
        seed=args.seed,
    )

    def load_target(ple_layer_whole: bool):
        dmap = _build_device_map(args.target_dir, ple_layer_whole=ple_layer_whole)
        print(
            f"[extract] Loading {args.target_dir} (BF16, PLE on CPU, whole_ple_layer={ple_layer_whole})...",
            flush=True,
        )
        m = TargetCls.from_pretrained(
            args.target_dir,
            dtype=torch.bfloat16,
            device_map=dmap,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        m.eval()
        return m

    model = load_target(ple_layer_whole=False)
    lm, embed_mod, lm_head_mod = _find_language_model(model)

    # Smoke test 8-token forward to verify PLE CPU->GPU boundary works cleanly
    try:
        with torch.no_grad():
            smoke_ids = torch.tensor([[248045, 872, 198, 9707, 248046, 198, 248045, 77091]], device="cuda:0")
            _ = model(input_ids=smoke_ids, use_cache=False)
    except RuntimeError as e:
        if "Expected all tensors to be on the same device" in str(e):
            print(f"[extract] PLE submodule split hit device mismatch ({e}); reloading with whole layers.1 on CPU...", flush=True)
            del model, lm, embed_mod, lm_head_mod
            gc.collect()
            torch.cuda.empty_cache()
            model = load_target(ple_layer_whole=True)
            lm, embed_mod, lm_head_mod = _find_language_model(model)
            with torch.no_grad():
                smoke_ids = torch.tensor([[248045, 872, 198, 9707, 248046, 198, 248045, 77091]], device="cuda:0")
                _ = model(input_ids=smoke_ids, use_cache=False)
        else:
            raise

    vram_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[extract] Target loaded cleanly! Allocated VRAM: {vram_gib:.2f} GiB", flush=True)

    # Save frozen target embed_tokens & lm_head weights immediately
    print(f"[extract] Saving frozen target embed_tokens + lm_head to {io_path}...", flush=True)
    torch.save(
        {
            "embed_tokens": embed_mod.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "lm_head": lm_head_mod.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        },
        io_path,
    )

    # Phase 1A: On-policy greedy rollouts from OBLITERATUS (time-bounded)
    on_policy_pairs: List[Tuple[List[int], List[int]]] = []
    if rollout_prompts_ids and args.rollout_max_new > 0:
        t_roll = time.time()
        print(
            f"[extract] Generating up to {len(rollout_prompts_ids)} on-policy OBLITERATUS rollouts "
            f"(batch={args.rollout_batch}, max_new={args.rollout_max_new}, budget={args.rollout_time_budget_s}s)...",
            flush=True,
        )
        pad_id = tokenizer.pad_token_id
        for i in range(0, len(rollout_prompts_ids), args.rollout_batch):
            if time.time() - t_roll > args.rollout_time_budget_s:
                print(f"[extract] Rollout time budget reached after {len(on_policy_pairs)} rollouts.", flush=True)
                break
            batch_prompts = rollout_prompts_ids[i : i + args.rollout_batch]
            max_p = max(len(p) for p in batch_prompts)
            input_ids = torch.full((len(batch_prompts), max_p), pad_id, dtype=torch.long, device="cuda:0")
            attn_mask = torch.zeros((len(batch_prompts), max_p), dtype=torch.long, device="cuda:0")
            for b, p in enumerate(batch_prompts):
                input_ids[b, max_p - len(p) :] = torch.tensor(p, dtype=torch.long)
                attn_mask[b, max_p - len(p) :] = 1
            with torch.no_grad():
                gen = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=args.rollout_max_new,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                )
            gen_cpu = gen.cpu()
            for b, p in enumerate(batch_prompts):
                seq = gen_cpu[b, max_p - len(p) :].tolist()
                # Strip trailing pad tokens if any
                while seq and seq[-1] == pad_id:
                    seq.pop()
                seq = seq[: args.max_len]
                p_len = min(len(p), len(seq))
                mask = [0] * p_len + [1] * (len(seq) - p_len)
                if sum(mask) >= 24:
                    on_policy_pairs.append((seq, mask))
            print(
                f"[extract] Rollouts: {len(on_policy_pairs)}/{len(rollout_prompts_ids)} "
                f"({time.time() - t_roll:.1f}s)",
                flush=True,
            )

    # Split held-out val set: half on-policy OBLITERATUS rollouts + half diverse prefill
    n_val_on = min(args.val_samples // 2, len(on_policy_pairs) // 4)
    val_pairs = on_policy_pairs[:n_val_on] + prefill_pairs[: args.val_samples - n_val_on]
    train_pairs = on_policy_pairs[n_val_on:] + prefill_pairs[args.val_samples - n_val_on :]
    random.Random(args.seed + 1).shuffle(train_pairs)
    print(
        f"[extract] Final split: {len(train_pairs)} train ({len(on_policy_pairs) - n_val_on} on-policy), "
        f"{len(val_pairs)} val ({n_val_on} on-policy)",
        flush=True,
    )

    # Phase 1B: Capture exact [19, 23, 27, 31, 35] HC-mean hidden states via forward hooks
    hc_count = int(getattr(getattr(model.config, "text_config", model.config), "hc_count", 4))
    captured: Dict[int, torch.Tensor] = {}
    logged_shape = False

    def make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            nonlocal logged_shape
            if not logged_shape and layer_idx == tap_layers[0]:
                raw = out[0] if isinstance(out, (tuple, list)) else out
                print(f"[extract] Raw hook output shape at layer {layer_idx}: {tuple(raw.shape)} dtype={raw.dtype}", flush=True)
                logged_shape = True
            captured[layer_idx] = _reduce_hc_tap(out, hidden_size, hc_count).detach().cpu()
        return _hook

    hooks = [lm.layers[il].register_forward_hook(make_hook(il)) for il in tap_layers]

    def extract_split(pairs: List[Tuple[List[int], List[int]]], prefix: str, shard_size: int = 64) -> List[str]:
        shard_files: List[str] = []
        buf = []
        t_s = time.time()
        total_toks = 0
        for idx, (toks, mask) in enumerate(pairs):
            captured.clear()
            inp = torch.tensor([toks], dtype=torch.long, device="cuda:0")
            with torch.no_grad():
                _ = lm(input_ids=inp, use_cache=False)
            taps = torch.cat([captured[il][0] for il in tap_layers], dim=-1).contiguous()  # [T, 5*2048] bf16
            buf.append({
                "input_ids": torch.tensor(toks, dtype=torch.int32),
                "loss_mask": torch.tensor(mask, dtype=torch.bool),
                "taps": taps,
            })
            total_toks += len(toks)
            if len(buf) >= shard_size or idx == len(pairs) - 1:
                sf = cache_dir / f"{prefix}_{len(shard_files):03d}.pt"
                torch.save(buf, sf)
                shard_files.append(sf.name)
                buf.clear()
                el = time.time() - t_s
                print(
                    f"[extract] {prefix}: {idx + 1}/{len(pairs)} seqs | {total_toks/1e3:.1f}k toks | "
                    f"{total_toks / max(el, 1e-3):.0f} tok/s | {el:.1f}s",
                    flush=True,
                )
        return shard_files

    try:
        val_shards = extract_split(val_pairs, "val", shard_size=32)
        train_shards = extract_split(train_pairs, "train", shard_size=64)
    finally:
        for h in hooks:
            h.remove()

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
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[extract] Complete in {time.time() - t0:.1f}s! Freeing target model...", flush=True)

    del model, lm, embed_mod, lm_head_mod
    gc.collect()
    torch.cuda.empty_cache()


# ============================================================================
# Phase 2: Warm-Start DFlash2 Recalibration
# ============================================================================

def sample_anchors(loss_mask: torch.Tensor, seq_len: int, block_size: int, max_anchors: int, rng: random.Random) -> torch.Tensor:
    """Sample sorted anchor positions s in [1, seq_len - block_size] where at least one drafted token is masked-in."""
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
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, dict]:
    device = embed_w.device
    B = model.block_size
    M = anchors.shape[0]
    input_ids = item["input_ids"].to(device=device, dtype=torch.long)
    loss_mask = item["loss_mask"].to(device=device)
    taps = item["taps"].to(device=device, dtype=torch.bfloat16)
    anchors = anchors.to(device=device)

    # Build block token embeddings: [M, B, H]
    block_toks = torch.full((M, B), model.mask_token_id, dtype=torch.long, device=device)
    block_toks[:, 0] = input_ids[anchors]
    block_emb = F.embedding(block_toks, embed_w)

    # Ground-truth labels [M, B-1] & predecessors [M, B-1] & mask [M, B-1]
    offsets = torch.arange(1, B, device=device).unsqueeze(0)
    lbl_pos = anchors.unsqueeze(1) + offsets
    labels = input_ids[lbl_pos]                       # [M, B-1]
    preds = input_ids[lbl_pos - 1]                    # [M, B-1]
    valid_mask = loss_mask[lbl_pos]                   # [M, B-1] bool

    # Forward draft backbone
    prop_hidden = model.forward_blocks(taps, block_emb, anchors)  # [M, B-1, H]

    # Flatten proposal rows for chunked LM head projection (saves ~4-6 GiB VRAM)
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
    chunk_size: int = 128,
    seed: int = 1234,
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
    total_accepted_tokens = 0  # includes anchor (+1) + accepted prefix length
    ce_sum = 0.0
    ce_cnt = 0

    for item in val_items:
        T = int(item["input_ids"].shape[0])
        anchors = sample_anchors(item["loss_mask"], T, B, anchors_per_seq, rng)
        if anchors.numel() == 0:
            continue
        M = anchors.shape[0]
        input_ids = item["input_ids"].to(device=device, dtype=torch.long)
        taps = item["taps"].to(device=device, dtype=torch.bfloat16)
        anchors_d = anchors.to(device=device)

        block_toks = torch.full((M, B), model.mask_token_id, dtype=torch.long, device=device)
        block_toks[:, 0] = input_ids[anchors_d]
        block_emb = F.embedding(block_toks, embed_w)

        offsets = torch.arange(1, B, device=device).unsqueeze(0)
        labels = input_ids[anchors_d.unsqueeze(1) + offsets]  # [M, nd]

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            prop_h = model.forward_blocks(taps, block_emb, anchors_d)  # [M, nd, H]

        # Chunked LM head -> gather top-16 ids & vals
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

        # Exact PolyStrata greedy path walk
        picked = model.candidate_selector.greedy_path(
            candidate_ids=top_ids,
            unary_logits=top_vals,
            hidden_states=prop_h,
            anchor_token_ids=input_ids[anchors_d],
        )  # [M, nd]

        unary_top1 = top_ids[:, :, 0]
        matches_sel = (picked == labels).cpu()
        matches_unary = (unary_top1 == labels).cpu()
        hits_topk = (top_ids == labels.unsqueeze(-1)).any(dim=-1).cpu()

        pos_unary_correct += matches_unary.sum(dim=0)
        pos_topk_hit += hits_topk.sum(dim=0)
        pos_sel_correct += matches_sel.sum(dim=0)
        pos_total += M

        # Exact prefix acceptance length per block: 1 (anchor) + length of contiguous True prefix in matches_sel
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
    work_dir = Path(args.work_dir)
    cache_dir = work_dir / "cache"
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))

    cfg = json.loads((Path(args.dflash_base_dir) / "config.json").read_text(encoding="utf-8"))
    model = DFlash2DraftModel(cfg)

    base_sd = st_load_file(str(Path(args.dflash_base_dir) / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(base_sd, strict=True)
    assert not missing and not unexpected, f"State dict mismatch: missing={missing}, unexpected={unexpected}"
    # Keep FP32 master weights on GPU (~1.58 GiB) for stable low-LR warm-start AdamW updates
    model = model.to(device=device, dtype=torch.float32)

    io_data = torch.load(work_dir / "target_io.pt", map_location="cpu", weights_only=True)
    embed_w = io_data["embed_tokens"].to(device=device, dtype=torch.bfloat16)
    lm_head_w = io_data["lm_head"].to(device=device, dtype=torch.bfloat16)
    del io_data

    val_items = []
    for sf in manifest["val_shards"]:
        val_items.extend(torch.load(cache_dir / sf, map_location="cpu", weights_only=True))

    print(f"[train] Loaded warm-start checkpoint ({sum(p.numel() for p in model.parameters()):,} params) + {len(val_items)} val seqs.", flush=True)

    # Step-0 Parity Gate & Baseline Evaluation
    base_metrics = evaluate_dflash2(model, lm_head_w, embed_w, val_items, anchors_per_seq=64, seed=args.seed)
    print(f"[train] STEP-0 BASELINE on OBLITERATUS: {json.dumps(base_metrics)}", flush=True)
    if base_metrics["pos1_acc"] < args.parity_min_acc:
        raise RuntimeError(
            f"STEP-0 PARITY GATE FAILED: pos1_acc={base_metrics['pos1_acc']:.4f} < {args.parity_min_acc}. "
            f"Check target tap layers, HC-mean reduction, or RoPE/mask alignment before training!"
        )

    B = model.block_size
    decay_weights = torch.exp(-torch.arange(B - 1, device=device, dtype=torch.float32) / float(args.decay_gamma))

    # Optimizer & Cosine LR schedule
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

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_al = base_metrics["mean_al"]
    best_metrics = dict(base_metrics)
    # Seed output with baseline first so output is always valid
    export_polystrata_checkpoint(model, args.dflash_base_dir, args.out_dir)

    rng = random.Random(args.seed)
    global_step = 0
    accum_count = 0
    log_loss = 0.0
    log_u = 0.0
    log_s = 0.0
    log_n = 0
    optimizer.zero_grad(set_to_none=True)

    train_shards = list(manifest["train_shards"])
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_shards)
        t_ep = time.time()
        for shard_idx, sf in enumerate(train_shards):
            items = torch.load(cache_dir / sf, map_location="cpu", weights_only=True)
            rng.shuffle(items)
            for item in items:
                T = int(item["input_ids"].shape[0])
                anchors = sample_anchors(item["loss_mask"], T, B, args.anchors_per_seq, rng)
                if anchors.numel() == 0:
                    continue
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss, st = compute_dflash2_loss(
                        model,
                        lm_head_w,
                        embed_w,
                        item,
                        anchors,
                        decay_weights,
                        args.selector_coeff,
                        chunk_size=args.lm_chunk_size,
                    )
                (loss / args.grad_accum).backward()
                accum_count += 1
                log_loss += st["loss"]
                log_u += st["unary_loss"]
                log_s += st["sel_loss"]
                log_n += 1

                if accum_count >= args.grad_accum:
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

        # Flush tail micro-batches at end of epoch
        if accum_count > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            global_step += 1

        ev = evaluate_dflash2(model, lm_head_w, embed_w, val_items, anchors_per_seq=64, seed=args.seed)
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
    """Fast CPU-only unit test of forward, backward, greedy_path, export, and PolyStrata validator."""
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
    embed_w = torch.randn(1024, 512, dtype=torch.bfloat16) * 0.02
    lm_head_w = torch.randn(1024, 512, dtype=torch.bfloat16) * 0.02
    item = {
        "input_ids": torch.randint(0, 999, (32,), dtype=torch.int32),
        "loss_mask": torch.ones(32, dtype=torch.bool),
        "taps": torch.randn(32, 5 * 512, dtype=torch.bfloat16) * 0.02,
    }
    anchors = torch.tensor([4, 12, 20], dtype=torch.long)
    decay = torch.exp(-torch.arange(7, dtype=torch.float32) / 7.0)
    loss, st = compute_dflash2_loss(model, lm_head_w, embed_w, item, anchors, decay, 1.0, chunk_size=16)
    loss.backward()
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    ev = evaluate_dflash2(model, lm_head_w, embed_w, [item], anchors_per_seq=4, chunk_size=16)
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
    pe.add_argument("--prefill-samples", type=int, default=1024)
    pe.add_argument("--rollout-prompts", type=int, default=128)
    pe.add_argument("--rollout-max-new", type=int, default=256)
    pe.add_argument("--rollout-batch", type=int, default=16)
    pe.add_argument("--rollout-time-budget-s", type=int, default=240)
    pe.add_argument("--val-samples", type=int, default=32)
    pe.add_argument("--max-len", type=int, default=1024)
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
    pt.add_argument("--anchors-per-seq", type=int, default=128)
    pt.add_argument("--selector-coeff", type=float, default=1.0)
    pt.add_argument("--decay-gamma", type=float, default=7.0)
    pt.add_argument("--lm-chunk-size", type=int, default=128)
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
chmod +x "$WORK_DIR/train_dflash2_obl.py"

# ---------------------------------------------------------------------------
# 3. Phase 1: Extract OBLITERATUS [19, 23, 27, 31, 35] HC-mean hidden states
# ---------------------------------------------------------------------------
publish_stage "extract" "running" "extracting OBLITERATUS hidden states + on-policy rollouts" "$WORK_DIR/cache/manifest.json"
echo "[$(date +%T)] Step 2/4: Extracting OBLITERATUS target hidden states + on-policy rollouts..."
GSM8K_REVISION="$GSM8K_REVISION" CODE_INST_REVISION="$CODE_INST_REVISION" CODEPARROT_REVISION="$CODEPARROT_REVISION" ULTRACHAT_REVISION="$ULTRACHAT_REVISION" \
python3 "$WORK_DIR/train_dflash2_obl.py" extract \
  --target-repo "$TARGET_REPO" \
  --target-dir "$TARGET_DIR" \
  --dflash-base-dir "$DFLASH_BASE_DIR" \
  --work-dir "$WORK_DIR" \
  --prefill-samples "$PREFILL_SAMPLES" \
  --rollout-prompts "$ROLLOUT_PROMPTS" \
  --rollout-max-new "$ROLLOUT_MAX_NEW" \
  --rollout-batch "$ROLLOUT_BATCH" \
  --rollout-time-budget-s "$ROLLOUT_TIME_BUDGET_S" \
  --val-samples "$VAL_SAMPLES" \
  --max-len "$MAX_LEN" \
  2>&1 | tee /content/logs/dflash2_extract.log

# ---------------------------------------------------------------------------
# 4. Phase 2: Warm-start DFlash2 recalibration + PolyStrata export validation
# ---------------------------------------------------------------------------
publish_stage "train" "running" "warm-start recalibrating DFlash2 drafter" "$OUT_DIR/model.safetensors"
echo "[$(date +%T)] Step 3/4: Warm-start recalibrating DFlash2 drafter..."
python3 "$WORK_DIR/train_dflash2_obl.py" train \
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
  2>&1 | tee /content/logs/dflash2_train.log

publish_stage "verify" "running" "validating PolyStrata --dflash2 export" "$OUT_DIR/model.safetensors"
echo "[$(date +%T)] Step 4/4: Final PolyStrata --dflash2 format verification..."
python3 "$WORK_DIR/train_dflash2_obl.py" verify --out-dir "$OUT_DIR"

if [ "$SKIP_CLEANUP" != "1" ]; then
  rm -rf "$WORK_DIR/cache" "$WORK_DIR/target_io.pt"
fi

publish_stage "complete" "done" "DFlash2 OBLITERATUS recalibration verified" "$OUT_DIR/model.safetensors" "0"
echo "[$(date +%T)] DFLASH2_OBL_DONE -> $OUT_DIR (config.json + model.safetensors)"
ls -lh "$OUT_DIR"
cat "$WORK_DIR/results.json"
touch /content/dflash_obl.done

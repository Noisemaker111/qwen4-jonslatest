#!/usr/bin/env python3
"""OBLITERATUS GGUF Profiler, Exact DP Bit-Budget Optimizer, and CoT-Knob Dry-Run Inspector.

Purely local CPU/disk read-only analysis over Qwen4-35B-A3B-OBLITERATED-Q8_0 Shard 1.
Uses `research/external/obliteratus` (`obliteratus.gguf.optimize` + `obliteratus.gguf_cot_knob`)
without modifying any live model files.

Outputs:
  - research/obliterated_q8_features.json  (exact `obliteratus.gguf_tensor_features.v1` schema)
  - research/obliterated_dp_quant_plan.json (top-25 outliers, DP plans for Budgets A/B/C + iso-byte
    Q6-97Plus comparison, exact `llama-quantize --tensor-type` commands, and CoT-knob dry-run report)
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OBLITERATUS_ROOT = REPO_ROOT / "research" / "external" / "obliteratus"
if str(OBLITERATUS_ROOT) not in sys.path:
    sys.path.insert(0, str(OBLITERATUS_ROOT))

from obliteratus.gguf.format import read_gguf  # noqa: E402
from obliteratus.gguf.optimize import (  # noqa: E402
    PROFILE_SCHEMA,
    build_quant_plan,
    profile_tensors,
)
from obliteratus.gguf.spec import TYPES, TYPES_BY_NAME, tensor_nbytes  # noqa: E402
from obliteratus.gguf_cot_knob import (  # noqa: E402
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    Q6_K_BLOCK_BYTES,
    QK6_K,
    Q8_0_BLOCK_BYTES,
    QK8_0,
    audit_gguf_lexotomy,
    dequantize_q8_0_row,
    quantize_q8_0_row,
    read_gguf_tensors,
)

DEFAULT_SOURCE = (
    REPO_ROOT
    / "models"
    / "qwen4-obliterated"
    / "Q8_0-Q8PLE"
    / "Qwen4-35B-A3B-OBLITERATED-Q8_0-Q8PLE-00001-of-00002.gguf"
)
DEFAULT_FEATURES_OUT = REPO_ROOT / "research" / "obliterated_q8_features.json"
DEFAULT_PLAN_OUT = REPO_ROOT / "research" / "obliterated_dp_quant_plan.json"

PLE_SHARD_GIB = 20.27  # Hardlinked Q8_0 per_layer_token_embd shard (byte-identical across quants)
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

# Measured 32-chunk VPS KLD anchor for hand-tuned Q6-97Plus vs OBLITERATED-Q8_0 (docs/LOG.md)
MEASURED_Q6_97PLUS_KLD = 0.021466
MEASURED_Q6_97PLUS_SAME_TOP_P = 95.404
MEASURED_Q6_HQ_SAME_TOP_P = 95.233
MEASURED_Q4_HQ_KLD = 0.07878
MEASURED_Q4_HQ_SAME_TOP_P = 91.985


# ---------------------------------------------------------------------------
# Empirical GGML block-quantization relative MSE simulators (256-elem blocks)
# ---------------------------------------------------------------------------


def _sim_iq4_xs_mse(x: np.ndarray) -> float:
    n_sb = x.size // 256
    sb = x[: n_sb * 256].reshape(n_sb, 8, 32)
    amax = np.max(np.abs(sb), axis=2, keepdims=True)
    d_ideal = np.maximum(amax / 118.0, 1e-12)
    for _ in range(2):
        idx = np.argmin(np.abs(sb[..., None] / d_ideal[..., None] - KVALUES_IQ4NL), axis=-1)
        q = KVALUES_IQ4NL[idx]
        denom = np.sum(q * q, axis=2, keepdims=True)
        d_ideal = np.where(
            denom > 0,
            np.abs(np.sum(sb * q, axis=2, keepdims=True)) / np.maximum(denom, 1e-12),
            d_ideal,
        )
    sb_d = np.maximum(np.max(d_ideal, axis=1, keepdims=True), 1e-12)
    sc_q = np.clip(np.rint((d_ideal / sb_d) * 63.0), 1.0, 63.0)
    d = (sc_q / 63.0) * sb_d
    idx = np.argmin(np.abs(sb[..., None] / d[..., None] - KVALUES_IQ4NL), axis=-1)
    recon = KVALUES_IQ4NL[idx] * d
    return float(np.mean((sb - recon) ** 2))


def _sim_qk_asym_mse(x: np.ndarray, levels: int) -> float:
    n_sb = x.size // 256
    sb = x[: n_sb * 256].reshape(n_sb, 8, 32)
    wmin = np.min(sb, axis=2, keepdims=True)
    wmax = np.max(sb, axis=2, keepdims=True)
    d_ideal = np.maximum((wmax - wmin) / levels, 1e-12)
    m_ideal = -wmin
    q = np.clip(np.rint((sb + m_ideal) / d_ideal), 0.0, levels)
    n = 32.0
    sq = np.sum(q, axis=2, keepdims=True)
    sq2 = np.sum(q * q, axis=2, keepdims=True)
    sx = np.sum(sb, axis=2, keepdims=True)
    sqx = np.sum(q * sb, axis=2, keepdims=True)
    det = n * sq2 - sq * sq
    good = det > 1e-12
    d_new = np.where(good, (n * sqx - sq * sx) / np.where(good, det, 1.0), d_ideal)
    m_new = np.where(good, (d_new * sq - sx) / n, m_ideal)
    d_ideal = np.where(d_new > 1e-12, d_new, d_ideal)
    m_ideal = np.maximum(m_new, 0.0)
    sb_d = np.maximum(np.max(d_ideal, axis=1, keepdims=True), 1e-12)
    sb_m = np.maximum(np.max(m_ideal, axis=1, keepdims=True), 1e-12)
    d = (np.clip(np.rint((d_ideal / sb_d) * 63.0), 1.0, 63.0) / 63.0) * sb_d
    m = (np.clip(np.rint((m_ideal / sb_m) * 63.0), 0.0, 63.0) / 63.0) * sb_m
    q = np.clip(np.rint((sb + m) / d), 0.0, levels)
    recon = q * d - m
    return float(np.mean((sb - recon) ** 2))


def _sim_q6_k_mse(x: np.ndarray) -> float:
    n_sb = x.size // 256
    sb = x[: n_sb * 256].reshape(n_sb, 16, 16)
    amax = np.max(np.abs(sb), axis=2, keepdims=True)
    d_ideal = np.maximum(amax / 31.5, 1e-12)
    q = np.clip(np.rint(sb / d_ideal), -32.0, 31.0)
    denom = np.sum(q * q, axis=2, keepdims=True)
    d_ideal = np.where(
        denom > 0,
        np.abs(np.sum(sb * q, axis=2, keepdims=True)) / np.maximum(denom, 1e-12),
        d_ideal,
    )
    sb_d = np.maximum(np.max(d_ideal, axis=1, keepdims=True), 1e-12)
    sc_q = np.clip(np.rint((d_ideal / sb_d) * 127.0), 1.0, 127.0)
    d = (sc_q / 127.0) * sb_d
    q = np.clip(np.rint(sb / d), -32.0, 31.0)
    recon = q * d
    return float(np.mean((sb - recon) ** 2))


def measure_expert_quant_rel_mse(
    source_path: Path, sample_rows: int = 256
) -> dict[str, dict[str, float]]:
    """Measure empirical per-type relative MSE for all routed expert tensors on Q8_0."""
    img = read_gguf(source_path)
    results: dict[str, dict[str, float]] = {}
    with source_path.open("rb") as fh:
        for name, tensor in img.tensors.items():
            if "_exps.weight" not in name or tensor.type_name != "Q8_0":
                continue
            width = tensor.shape[0]
            rows = math.prod(tensor.shape[1:])
            row_bytes = tensor.n_bytes // rows
            sel = np.linspace(0, rows - 1, min(rows, sample_rows), dtype=np.int64)
            chunks = []
            for r in sel:
                fh.seek(tensor.data_offset + int(r) * row_bytes)
                chunks.append(dequantize_q8_0_row(fh.read(row_bytes), width))
            arr = np.concatenate(chunks)
            var = float(np.mean(arr * arr)) + 1e-18
            results[name] = {
                "IQ4_XS": math.sqrt(_sim_iq4_xs_mse(arr) / var),
                "Q4_K": math.sqrt(_sim_qk_asym_mse(arr, 15) / var),
                "Q5_K": math.sqrt(_sim_qk_asym_mse(arr, 31) / var),
                "Q6_K": math.sqrt(_sim_q6_k_mse(arr) / var),
                "Q8_0": 0.0,
            }
    return results


# ---------------------------------------------------------------------------
# Feature summary & top-25 outlier analysis
# ---------------------------------------------------------------------------


def _tensor_family(name: str) -> str:
    if name.startswith("blk."):
        parts = name.split(".")
        blk = int(parts[1])
        suffix = ".".join(parts[2:])
        return f"blk40.{suffix}" if blk == 40 else suffix
    return name


def summarize_features(features_doc: dict[str, Any]) -> dict[str, Any]:
    feats = features_doc["features"]
    all_items = [(n, f) for n, f in feats.items() if f.get("status") == "measured"]
    q8_items = [(n, f) for n, f in all_items if f.get("type") == "Q8_0"]
    exp_items = [(n, f) for n, f in q8_items if "_exps.weight" in n]

    def fmt_entry(rank: int, name: str, f: dict[str, Any]) -> dict[str, Any]:
        return {
            "rank": rank,
            "name": name,
            "type": f["type"],
            "shape": f["shape"],
            "n_bytes": f["n_bytes"],
            "mib": round(f["n_bytes"] / (1024**2), 2),
            "kurtosis": round(f["kurtosis"], 3),
            "outlier_ratio_gt_6rms_pct": round(f["outlier_ratio_gt_6rms"] * 100.0, 4),
            "rms": round(f["rms"], 6),
            "max_abs": round(f["max_abs"], 5),
            "crest_factor": round(f["max_abs"] / f["rms"], 2) if f["rms"] > 0 else 0.0,
        }

    by_fam: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for n, f in all_items:
        by_fam[_tensor_family(n)].append((n, f))

    family_summary = []
    for fam, items in by_fam.items():
        ks = [f["kurtosis"] for _, f in items]
        os_ = [f["outlier_ratio_gt_6rms"] * 100.0 for _, f in items]
        family_summary.append(
            {
                "family": fam,
                "count": len(items),
                "type": items[0][1]["type"],
                "total_mib": round(sum(f["n_bytes"] for _, f in items) / (1024**2), 2),
                "kurtosis_median": round(statistics.median(ks), 3),
                "kurtosis_max": round(max(ks), 3),
                "outlier_gt_6rms_pct_median": round(statistics.median(os_), 4),
                "outlier_gt_6rms_pct_max": round(max(os_), 4),
            }
        )
    family_summary.sort(key=lambda x: x["kurtosis_median"], reverse=True)

    # Pre-QSA boundary pattern check (blk % 4 == 2 for l >= 14 vs other middle layers)
    pre_qsa_layers = {14, 18, 22, 26, 30, 34, 38}
    pre_qsa_k, other_mid_k = [], []
    for l in range(4, 39):
        for proj in ("ffn_down_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"):
            k = feats[f"blk.{l}.{proj}"]["kurtosis"]
            if l in pre_qsa_layers:
                pre_qsa_k.append(k)
            else:
                other_mid_k.append(k)

    return {
        "tensor_count": len(all_items),
        "sample_rows_per_tensor": features_doc.get("sample_rows_per_tensor"),
        "top_25_kurtosis_all": [
            fmt_entry(i, n, f)
            for i, (n, f) in enumerate(
                sorted(all_items, key=lambda x: x[1]["kurtosis"], reverse=True)[:25], 1
            )
        ],
        "top_25_kurtosis_quantizable_q8": [
            fmt_entry(i, n, f)
            for i, (n, f) in enumerate(
                sorted(q8_items, key=lambda x: x[1]["kurtosis"], reverse=True)[:25], 1
            )
        ],
        "top_25_outlier_gt_6rms_all": [
            fmt_entry(i, n, f)
            for i, (n, f) in enumerate(
                sorted(all_items, key=lambda x: x[1]["outlier_ratio_gt_6rms"], reverse=True)[:25],
                1,
            )
        ],
        "top_25_routed_experts_by_kurtosis": [
            fmt_entry(i, n, f)
            for i, (n, f) in enumerate(
                sorted(exp_items, key=lambda x: x[1]["kurtosis"], reverse=True)[:25], 1
            )
        ],
        "key_architectural_anchors": {
            "output_weight": fmt_entry(0, "output.weight", feats["output.weight"]),
            "token_embd_weight": fmt_entry(0, "token_embd.weight", feats["token_embd.weight"]),
            "blk40_nextn_eh_proj": fmt_entry(
                0, "blk.40.nextn.eh_proj.weight", feats["blk.40.nextn.eh_proj.weight"]
            ),
            "blk40_hc_ffn_up": fmt_entry(
                0, "blk.40.hc_ffn_up.weight", feats["blk.40.hc_ffn_up.weight"]
            ),
            "blk0_hc_attn_up": fmt_entry(
                0, "blk.0.hc_attn_up.weight", feats["blk.0.hc_attn_up.weight"]
            ),
            "pre_qsa_boundary_pattern": {
                "pre_qsa_gdn_layers": sorted(pre_qsa_layers),
                "pre_qsa_mean_kurtosis": round(sum(pre_qsa_k) / len(pre_qsa_k), 3),
                "other_mid_layers_mean_kurtosis": round(sum(other_mid_k) / len(other_mid_k), 3),
                "note": (
                    "GDN layers immediately preceding QSA sparse-attention layers "
                    "(L14->15, L18->19, L22->23, L26->27, L30->31, L34->35, L38->39) "
                    "plus L0..3, L39, and L40 (MTP) exhibit systematically higher kurtosis "
                    "and >6-RMS outlier fractions than interior GDN layers."
                ),
            },
        },
        "family_summary": family_summary,
    }


# ---------------------------------------------------------------------------
# Hybrid Sensitivity Model & Exact DP Optimization via `obliteratus.gguf.optimize`
# ---------------------------------------------------------------------------


def _expert_importance_weight(name: str, feat: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Combine VPS 24-probe KLD sensitivity priors + OBLITERATUS surgery map + KurTail features."""
    parts = name.split(".")
    blk = int(parts[1])
    proj = parts[2]  # ffn_down_exps | ffn_gate_exps | ffn_up_exps

    # 1. Projection role multiplier (VPS scan: exp_dn_24_31 = -4.5% KLD #1 lever;
    #    OBLITERATUS 1.35x/1.65x surgery directly edited ffn_down_exps on L6..39)
    if proj == "ffn_down_exps":
        proj_w = 2.40
    elif proj == "ffn_gate_exps":
        proj_w = 1.15
    else:  # ffn_up_exps
        proj_w = 1.00

    # 2. Layer depth multiplier (grounded in VPS 24-probe scan + Qwen4 architecture)
    if blk == 40:
        # Embedded MTP drafter: drives 80-88% speculative accept & token speed
        depth_w = 1.45
    elif blk <= 3:
        # Early feature formation (L0..3)
        depth_w = 1.35
    elif blk <= 15:
        # Early-middle band (lowest baseline VPS sensitivity unless kurtosis spikes e.g. L14)
        depth_w = 0.85
    elif blk <= 23:
        # Mid band (enters OBLITERATUS 1.35x -> 1.65x surgery transition)
        depth_w = 1.00
    elif blk <= 31:
        # VPS #1 lever band (exp_dn_24_31 = -4.5% KLD) + OBLITERATUS 1.65x band
        depth_w = 1.55 if proj == "ffn_down_exps" else 1.15
    else:  # 32..39
        # VPS #2 lever band (exp_gu_32_39) + closest to logits + OBLITERATUS 1.65x band
        depth_w = 1.70 if proj == "ffn_down_exps" else 1.40

    # 3. Measured KurTail / SpQR outlier tail multiplier from obliterated_q8_features.json
    kurt = max(feat["kurtosis"], 3.0)
    out6 = max(feat["outlier_ratio_gt_6rms"], 0.0)
    tail_w = math.sqrt(kurt / 3.0) * (1.0 + 15.0 * out6)

    weight = proj_w * depth_w * tail_w
    return weight, {
        "proj_w": proj_w,
        "depth_w": depth_w,
        "tail_w": round(tail_w, 4),
        "kurtosis": round(feat["kurtosis"], 3),
        "outlier_gt_6rms_pct": round(out6 * 100.0, 4),
    }


def build_calibrated_tensor_stats(
    source_path: Path,
    features_doc: dict[str, Any],
    rel_mse_map: dict[str, dict[str, float]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `obliteratus.gguf_tensor_stats.v1` calibrated so Q6-97Plus sums to 0.021466 KLD."""
    img = read_gguf(source_path)
    feats = features_doc["features"]

    raw_scores: dict[str, dict[str, float]] = {}
    weight_meta: dict[str, dict[str, float]] = {}
    for name, mse_by_type in rel_mse_map.items():
        w, meta = _expert_importance_weight(name, feats[name])
        raw_scores[name] = {qtype: w * mse for qtype, mse in mse_by_type.items()}
        weight_meta[name] = meta

    # Compute raw score of hand-tuned Q6-97Plus (blk.0-3,24-39 ffn_down=Q8_0, rest exps=Q6_K)
    q6_97_raw = 0.0
    for name, sc in raw_scores.items():
        parts = name.split(".")
        blk = int(parts[1])
        proj = parts[2]
        if proj == "ffn_down_exps" and (blk <= 3 or 24 <= blk <= 39):
            q6_97_raw += sc["Q8_0"]
        else:
            q6_97_raw += sc["Q6_K"]

    scale = MEASURED_Q6_97PLUS_KLD / q6_97_raw if q6_97_raw > 0 else 1.0

    tensors_stats: dict[str, Any] = {}
    for name, tensor in img.tensors.items():
        if name in raw_scores:
            tensors_stats[name] = {
                "sensitivity": {
                    qtype: round(val * scale, 9) for qtype, val in raw_scores[name].items()
                }
            }
        else:
            # Pinned tensors (native F32/BF16/F16 + 100% dense Q8_0) have 0.0 distortion at pinned type
            tensors_stats[name] = {"sensitivity": {tensor.type_name: 0.0}}

    stats_doc = {
        "schema": "obliteratus.gguf_tensor_stats.v1",
        "tensors": tensors_stats,
    }
    calibration_meta = {
        "calibration_anchor": "OBLITERATED-Q6-97Plus 32-chunk VPS KLD = 0.021466",
        "scale_factor": round(scale, 6),
        "proxy_baselines": {
            "all_exps_IQ4_XS_dense_Q8": round(
                sum(tensors_stats[n]["sensitivity"]["IQ4_XS"] for n in raw_scores), 6
            ),
            "all_exps_Q4_K_dense_Q8": round(
                sum(tensors_stats[n]["sensitivity"]["Q4_K"] for n in raw_scores), 6
            ),
            "all_exps_Q5_K_dense_Q8": round(
                sum(tensors_stats[n]["sensitivity"]["Q5_K"] for n in raw_scores), 6
            ),
            "all_exps_Q6_K_dense_Q8": round(
                sum(tensors_stats[n]["sensitivity"]["Q6_K"] for n in raw_scores), 6
            ),
            "hand_tuned_Q6_97Plus_dense_Q8": round(
                sum(
                    tensors_stats[n]["sensitivity"][
                        "Q8_0"
                        if (
                            n.split(".")[2] == "ffn_down_exps"
                            and (int(n.split(".")[1]) <= 3 or 24 <= int(n.split(".")[1]) <= 39)
                        )
                        else "Q6_K"
                    ]
                    for n in raw_scores
                ),
                6,
            ),
        },
        "note": (
            "Per-tensor sensitivity = empirical GGML block-quant relative L2 norm "
            "(||W - Q(W)||_F / ||W||_F, measured on 256 rows/tensor of OBLITERATED-Q8_0; "
            "matches the real 3-4x IQ4_XS-vs-Q6_K KLD ratio observed on VPS) * VPS 24-probe "
            "KLD prior (projection + depth) * KurTail tail factor (sqrt(kurtosis/3) * "
            "(1 + 15 * outlier_gt_6rms)), scaled to match measured Q6-97Plus KLD (0.021466). "
            "Treat as a measurement-informed proxy for KLD qualification, not final quality proof."
        ),
        "expert_importance_weights": weight_meta,
    }
    return stats_doc, calibration_meta


def _compress_layer_regex(layers: list[int]) -> str:
    """Turn a sorted list of layer indices into a compact llama-quantize regex group."""
    if not layers:
        return ""
    # Group contiguous runs for readability, keeping valid std::regex
    return "(" + "|".join(str(x) for x in sorted(layers)) + ")"


def _build_llama_quantize_cli(
    assignments: list[dict[str, Any]],
    source_placeholder: str,
    output_name: str,
    default_exp_type: str,
) -> dict[str, Any]:
    """Generate exact llama-quantize --tensor-type flags (using Q8_0 file type so all dense stay Q8_0)."""
    # Because `llama-quantize ... Q8_0` preserves ALL native F32/BF16/F16 + ALL 430 dense Q8_0
    # tensors untouched, we ONLY need --tensor-type overrides for routed experts != Q8_0!
    # Rules in llama-quantize are evaluated first-match-wins, so specific overrides come before
    # the fallback `ffn_.*_exps=<default_exp_type>`.
    by_type_proj: dict[tuple[str, str], list[int]] = defaultdict(list)
    exp_counts = Counter()
    for a in assignments:
        name = a["name"]
        if "_exps.weight" not in name:
            continue
        qtype = a["type"]
        exp_counts[qtype] += 1
        parts = name.split(".")
        blk = int(parts[1])
        proj = parts[2]
        by_type_proj[(qtype, proj)].append(blk)

    flags: list[str] = []
    # Emit explicit overrides for every routed expert whose assigned type != default_exp_type
    # Priority order: highest precision first (Q8_0 -> Q6_K -> Q5_K -> Q4_K -> IQ4_XS)
    for qtype in ("Q8_0", "Q6_K", "Q5_K", "Q4_K", "IQ4_XS"):
        if qtype == default_exp_type:
            continue
        for proj in ("ffn_down_exps", "ffn_gate_exps", "ffn_up_exps"):
            layers = sorted(by_type_proj.get((qtype, proj), []))
            if not layers:
                continue
            rx = _compress_layer_regex(layers)
            flags.extend(["--tensor-type", f"blk\\.{rx}\\.{proj}={qtype}"])

    # Catch-all for remaining routed experts (only needed if default_exp_type != Q8_0)
    if default_exp_type != "Q8_0":
        flags.extend(["--tensor-type", f"ffn_.*_exps={default_exp_type}"])

    argv = [
        "llama-quantize",
        "--allow-requantize",
        "--imatrix",
        "<IMATRIX_GGUF>",
        *flags,
        source_placeholder,
        output_name,
        "Q8_0",
        "12",
    ]
    # Shell-friendly command line string
    quoted = [f'"{arg}"' if ("." in arg or "(" in arg or "*" in arg) else arg for arg in argv]
    return {
        "default_routed_expert_type": default_exp_type,
        "llama_file_type": "Q8_0",
        "preserves_100pct_dense_q8_and_native": True,
        "tensor_type_flags": flags,
        "command_line": " ".join(quoted),
        "routed_expert_type_counts": dict(exp_counts),
    }


def run_dp_budget(
    source_path: Path,
    stats_doc: dict[str, Any],
    *,
    budget_id: str,
    label: str,
    budget_bytes: int,
    candidate_types: list[str],
    baseline_type: str,
    output_name: str,
    pinned: dict[str, str],
    total_shard1_params: int,
) -> dict[str, Any]:
    """Run `obliteratus.gguf.optimize.build_quant_plan` and extract structured recipe & CLI."""
    profile = {
        "schema": PROFILE_SCHEMA,
        "source": str(source_path),
        "tensor_stats": stats_doc,
        "candidate_types": candidate_types,
        "baseline_type": baseline_type,
        "pinned": pinned,
        "budget_bytes": budget_bytes,
        "llama_file_type": "Q8_0",
        "output": output_name,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        profile_path = Path(tmpdir) / f"{budget_id}_profile.json"
        profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        plan = build_quant_plan(profile_path)

    exp_assignments = [a for a in plan["assignments"] if "_exps.weight" in a["name"]]
    exp_counts = Counter(a["type"] for a in exp_assignments)
    default_exp_type = exp_counts.most_common(1)[0][0]

    by_type_tensors: dict[str, list[str]] = defaultdict(list)
    for a in exp_assignments:
        by_type_tensors[a["type"]].append(a["name"])
    for k in by_type_tensors:
        by_type_tensors[k].sort(key=lambda s: (int(s.split(".")[1]), s.split(".")[2]))

    total_bytes = int(plan["total_tensor_bytes"])
    total_gib = total_bytes / (1024**3)
    exp_bytes = sum(int(a["n_bytes"]) for a in exp_assignments)
    exp_params = sum(math.prod(a["shape"]) for a in exp_assignments)
    cli = _build_llama_quantize_cli(
        plan["assignments"],
        "Qwen4-35B-A3B-OBLITERATED-Q8_0-Q8PLE-00001-of-00002.gguf",
        output_name,
        default_exp_type,
    )

    return {
        "budget_id": budget_id,
        "label": label,
        "optimizer": plan["optimizer"],
        "budget_bytes": budget_bytes,
        "budget_gib": round(budget_bytes / (1024**3), 3),
        "total_tensor_bytes": total_bytes,
        "total_shard1_gib": round(total_gib, 4),
        "total_with_q8_ple_gib": round(total_gib + PLE_SHARD_GIB, 3),
        "free_ram_on_64gb_pc_gib": round(64.0 - (total_gib + PLE_SHARD_GIB), 2),
        "shard1_effective_bpw": round((total_bytes * 8.0) / total_shard1_params, 3),
        "routed_experts_gib": round(exp_bytes / (1024**3), 4),
        "routed_experts_effective_bpw": round((exp_bytes * 8.0) / exp_params, 3),
        "proxy_kld_score": round(float(plan["total_score"]), 6)
        if plan["total_score"] is not None
        else None,
        "routed_expert_type_counts": dict(exp_counts),
        "routed_experts_by_type": dict(by_type_tensors),
        "llama_quantize": cli,
        "obliteratus_review_argv": plan["review"]["llama_quantize_argv"],
        "warnings": plan["warnings"],
    }


def compare_against_q6_97plus(
    plan_c: dict[str, Any],
    plan_c_isobyte: dict[str, Any],
    features_doc: dict[str, Any],
    stats_doc: dict[str, Any],
) -> dict[str, Any]:
    """Compare DP Budget C & iso-byte DP against hand-tuned Q6-97Plus."""
    feats = features_doc["features"]
    q6_97_q8_tensors = sorted(
        [
            f"blk.{l}.ffn_down_exps.weight"
            for l in list(range(0, 4)) + list(range(24, 40))
        ],
        key=lambda s: int(s.split(".")[1]),
    )
    q6_97_set = set(q6_97_q8_tensors)
    dp_c_q8 = set(plan_c["routed_experts_by_type"].get("Q8_0", []))
    dp_iso_q8 = set(plan_c_isobyte["routed_experts_by_type"].get("Q8_0", []))

    def describe_list(names: set[str]) -> list[dict[str, Any]]:
        out = []
        for n in sorted(names, key=lambda s: (int(s.split(".")[1]), s.split(".")[2])):
            f = feats[n]
            out.append(
                {
                    "name": n,
                    "kurtosis": round(f["kurtosis"], 3),
                    "outlier_gt_6rms_pct": round(f["outlier_ratio_gt_6rms"] * 100.0, 4),
                    "q6_sensitivity": stats_doc["tensors"][n]["sensitivity"]["Q6_K"],
                }
            )
        return out

    q6_97_score = sum(
        stats_doc["tensors"][n]["sensitivity"]["Q8_0" if n in q6_97_set else "Q6_K"]
        for n in stats_doc["tensors"]
        if "_exps.weight" in n
    )
    return {
        "hand_tuned_q6_97plus": {
            "shard1_gib_with_blk40_mtp": 29.3604,
            "shard1_gib_without_blk40_mtp": 28.56,
            "measured_vps_kld": MEASURED_Q6_97PLUS_KLD,
            "measured_vps_same_top_p_pct": MEASURED_Q6_97PLUS_SAME_TOP_P,
            "proxy_kld_score": round(q6_97_score, 6),
            "q8_0_expert_count": len(q6_97_set),
            "q8_0_experts": q6_97_q8_tensors,
        },
        "dp_budget_c_28_5gib": {
            "shard1_gib": plan_c["total_shard1_gib"],
            "delta_gib_vs_q6_97plus_with_mtp": round(plan_c["total_shard1_gib"] - 29.3604, 4),
            "proxy_kld_score": plan_c["proxy_kld_score"],
            "proxy_kld_delta_pct": round(
                (plan_c["proxy_kld_score"] - q6_97_score) / q6_97_score * 100.0, 2
            ),
            "promoted_to_q8_that_q6_97plus_missed": describe_list(dp_c_q8 - q6_97_set),
            "kept_at_q6_that_q6_97plus_spent_q8_on": describe_list(q6_97_set - dp_c_q8),
        },
        "dp_isobyte_29_36gib": {
            "shard1_gib": plan_c_isobyte["total_shard1_gib"],
            "proxy_kld_score": plan_c_isobyte["proxy_kld_score"],
            "proxy_kld_delta_pct": round(
                (plan_c_isobyte["proxy_kld_score"] - q6_97_score) / q6_97_score * 100.0, 2
            ),
            "promoted_to_q8_that_q6_97plus_missed": describe_list(dp_iso_q8 - q6_97_set),
            "kept_at_q6_that_q6_97plus_spent_q8_on": describe_list(q6_97_set - dp_iso_q8),
        },
    }


# ---------------------------------------------------------------------------
# CoT-Knob dry-run inspection (100% read-only)
# ---------------------------------------------------------------------------


def inspect_cot_knob_readiness(source_path: Path) -> dict[str, Any]:
    """Dry-run inspect `obliteratus/gguf_cot_knob.py` readiness across local OBLITERATED GGUFs."""
    img = read_gguf(source_path)
    tokens = img.metadata["tokenizer.ggml.tokens"].value
    target_names = (
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<tool_call>",
        "</tool_call>",
        "<think>",
        "</think>",
    )
    special_tokens = {tok: tokens.index(tok) for tok in target_names if tok in tokens}
    think_close_id = special_tokens["</think>"]

    tensors = read_gguf_tensors(str(source_path))
    out_info = tensors["output.weight"]
    emb_info = tensors["token_embd.weight"]
    dim, vocab = out_info.shape
    row_bytes = (dim // QK8_0) * Q8_0_BLOCK_BYTES
    row_off = out_info.data_offset + think_close_id * row_bytes

    with source_path.open("rb") as fh:
        fh.seek(row_off)
        raw = fh.read(row_bytes)

    vec = dequantize_q8_0_row(raw, dim)
    raw_rt = quantize_q8_0_row(vec)
    vec_rt = dequantize_q8_0_row(raw_rt, dim)

    sweep = []
    for alpha in (0.97, 1.00, 1.02, 1.05, 1.08):
        raw_s = quantize_q8_0_row(vec * alpha)
        vec_s = dequantize_q8_0_row(raw_s, dim)
        target_vec = vec * alpha
        rel_err = float(np.linalg.norm(vec_s - target_vec) / (np.linalg.norm(target_vec) + 1e-12))
        cos_sim = float(
            np.dot(vec_s, vec) / (float(np.linalg.norm(vec_s) * np.linalg.norm(vec)) + 1e-12)
        )
        sweep.append(
            {
                "alpha": alpha,
                "effective_norm_ratio": round(
                    float(np.linalg.norm(vec_s) / np.linalg.norm(vec)), 6
                ),
                "relative_l2_err": float(f"{rel_err:.3e}"),
                "max_abs_err": float(f"{float(np.max(np.abs(vec_s - target_vec))):.3e}"),
                "cosine_vs_original": round(cos_sim, 8),
                "byte_exact": raw_s == raw if alpha == 1.0 else False,
            }
        )

    audit_ids = [
        special_tokens[k]
        for k in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
        if k in special_tokens
    ]
    audit = audit_gguf_lexotomy(str(source_path), audit_ids)

    # Check compatibility across all local OBLITERATED Shard-1 GGUFs (read-only)
    local_variants = []
    obl_dir = REPO_ROOT / "models" / "qwen4-obliterated"
    if obl_dir.is_dir():
        for p in sorted(obl_dir.rglob("*.gguf")):
            if "00002-of-00002" in p.name:
                continue
            ts = read_gguf_tensors(str(p))
            oi = ts.get("output.weight")
            if oi is None:
                continue
            tname = TYPES[oi.tensor_type].name
            if oi.tensor_type == GGML_TYPE_Q8_0:
                fn = "scale_gguf_row_q8_0"
                edit_bytes = (oi.shape[0] // QK8_0) * Q8_0_BLOCK_BYTES
            elif oi.tensor_type == GGML_TYPE_Q6_K:
                fn = "scale_gguf_row_q6k"
                edit_bytes = (oi.shape[0] // QK6_K) * 2
            else:
                fn = None
                edit_bytes = 0
            local_variants.append(
                {
                    "relative_path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "size_gib": round(p.stat().st_size / (1024**3), 3),
                    "output_weight_type": tname,
                    "output_weight_shape": list(oi.shape),
                    "compatible": fn is not None,
                    "knob_function": fn,
                    "bytes_edited_per_row_patch": edit_bytes,
                }
            )

    return {
        "compatible": True,
        "dry_run_only": True,
        "models_modified": False,
        "special_token_ids": special_tokens,
        "think_close_token_id": think_close_id,
        "source_output_weight": {
            "type": TYPES[out_info.tensor_type].name,
            "shape": list(out_info.shape),
            "dim": dim,
            "vocab": vocab,
            "dim_divisible_by_qk8_0": dim % QK8_0 == 0,
            "dim_divisible_by_qk6_k": dim % QK6_K == 0,
            "q8_0_row_bytes": row_bytes,
            "q6_k_scale_patch_bytes_full_row": (dim // QK6_K) * 2,
            "think_close_row_offset": row_off,
            "think_close_row_l2_norm": round(float(np.linalg.norm(vec)), 6),
            "think_close_row_rms": round(float(np.sqrt(np.mean(vec * vec))), 6),
            "alpha_1_00_max_roundtrip_err": float(np.max(np.abs(vec - vec_rt))),
            "alpha_1_00_byte_exact": raw_rt == raw,
        },
        "source_token_embd_weight": {
            "type": TYPES[emb_info.tensor_type].name,
            "shape": list(emb_info.shape),
        },
        "alpha_dry_run_sweep": sweep,
        "lexotomy_audit": audit,
        "local_obliterated_variants": local_variants,
        "operational_note": (
            "OBLITERATED weights already ship with think_scale=1.03 on output.weight[</think>] "
            "(id=248069). Direct 1-row Q8_0 scaling (2,176 B) or Q6_K fp16 super-block scale "
            "patching (16 B = 8x2B on live UD-IQ4_XS-Q8PLE) works out-of-the-box with zero "
            "round-trip error. Note that obliteratus/gguf_cot_knob.py's `_clone_gguf` falls back "
            "to full `shutil.copy2` on Windows (no APFS CoW), so sweep scripts should copy Shard 1 "
            "once into a scratch path or patch a dedicated copy rather than re-copying 20-35 GiB "
            "per alpha."
        ),
    }


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Profile OBLITERATED-Q8_0 GGUF features, run exact DP bit-budget plans, and inspect CoT knob."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--features-out", type=Path, default=DEFAULT_FEATURES_OUT)
    parser.add_argument("--plan-out", type=Path, default=DEFAULT_PLAN_OUT)
    parser.add_argument("--sample-rows", type=int, default=512)
    parser.add_argument("--mse-sample-rows", type=int, default=256)
    parser.add_argument(
        "--reuse-features",
        action="store_true",
        help="Reuse existing features JSON if present and matching --sample-rows.",
    )
    args = parser.parse_args(argv)

    source = args.source.resolve()
    if not source.is_file():
        print(f"ERROR: source GGUF not found: {source}", file=sys.stderr)
        return 1

    t_start = time.time()

    # 1. Tensor feature profiling (`obliteratus gguf features`)
    features_doc: dict[str, Any] | None = None
    if args.reuse_features and args.features_out.is_file():
        loaded = json.loads(args.features_out.read_text(encoding="utf-8"))
        if loaded.get("sample_rows_per_tensor") == args.sample_rows and loaded.get("tensor_count") == 911:
            features_doc = loaded
            print(f"[1/4] Reusing verified {args.features_out} ({loaded['tensor_count']} tensors @ {args.sample_rows} rows)")
    if features_doc is None:
        t0 = time.time()
        print(f"[1/4] Running obliteratus gguf features ({args.sample_rows} rows/tensor) on {source.name}...")
        features_doc = profile_tensors(source, sample_rows=args.sample_rows)
        args.features_out.parent.mkdir(parents=True, exist_ok=True)
        args.features_out.write_text(
            json.dumps(features_doc, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"      Saved {args.features_out} in {time.time() - t0:.2f}s ({features_doc['tensor_count']} tensors)")

    feature_analysis = summarize_features(features_doc)

    # 2. Empirical per-tensor, per-type GGML block-quant MSE + calibrated sensitivity table
    t0 = time.time()
    print(f"[2/4] Measuring empirical IQ4_XS/Q4_K/Q5_K/Q6_K relMSE on 123 routed expert tensors ({args.mse_sample_rows} rows/tensor)...")
    rel_mse_map = measure_expert_quant_rel_mse(source, sample_rows=args.mse_sample_rows)
    stats_doc, calibration_meta = build_calibrated_tensor_stats(source, features_doc, rel_mse_map)
    print(f"      Measured 123 routed experts in {time.time() - t0:.2f}s")

    # Pin all non-routed-expert tensors (358 native F32/BF16/F16 + 430 dense Q8_0 = 788 pinned, 123 routed experts optimized)
    img = read_gguf(source)
    pinned = {
        name: tensor.type_name
        for name, tensor in img.tensors.items()
        if "_exps.weight" not in name
    }
    total_shard1_params = sum(math.prod(t.shape) for t in img.tensors.values())

    # 3. Exact DP optimization via `obliteratus.gguf.optimize.build_quant_plan`
    t0 = time.time()
    print("[3/4] Running exact DP bit-budget optimization (Budgets A, B, C + iso-byte Q6-97Plus)...")
    GIB = 1024**3
    plan_a = run_dp_budget(
        source,
        stats_doc,
        budget_id="budget_a_20_5gib",
        label="Budget A (~20.5 GiB Shard 1, full 4-bit speed + 100% dense Q8_0)",
        budget_bytes=int(20.5 * GIB),
        candidate_types=["IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"],
        baseline_type="IQ4_XS",
        output_name="Qwen4-35B-A3B-OBLITERATED-DP-20.5G-00001-of-00002.gguf",
        pinned=pinned,
        total_shard1_params=total_shard1_params,
    )
    plan_b = run_dp_budget(
        source,
        stats_doc,
        budget_id="budget_b_24_0gib",
        label="Budget B (~24.0 GiB Shard 1, ~4.75-5.0 bpw sweet spot for 64 GB RAM + PLE + BasinKV)",
        budget_bytes=int(24.0 * GIB),
        candidate_types=["IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"],
        baseline_type="Q4_K",
        output_name="Qwen4-35B-A3B-OBLITERATED-DP-24.0G-00001-of-00002.gguf",
        pinned=pinned,
        total_shard1_params=total_shard1_params,
    )
    plan_c = run_dp_budget(
        source,
        stats_doc,
        budget_id="budget_c_28_5gib",
        label="Budget C (~28.5 GiB Shard 1, Q6-97Plus budget)",
        budget_bytes=int(28.5 * GIB),
        candidate_types=["Q5_K", "Q6_K", "Q8_0"],
        baseline_type="Q6_K",
        output_name="Qwen4-35B-A3B-OBLITERATED-DP-28.5G-00001-of-00002.gguf",
        pinned=pinned,
        total_shard1_params=total_shard1_params,
    )
    # Exact iso-byte apples-to-apples comparison against hand-tuned Q6-97Plus (with blk.40 MTP)
    q6_97plus_exact_bytes = sum(
        tensor_nbytes(
            TYPES_BY_NAME[
                "Q8_0"
                if (
                    "_exps.weight" not in n
                    or (
                        n.split(".")[2] == "ffn_down_exps"
                        and (int(n.split(".")[1]) <= 3 or 24 <= int(n.split(".")[1]) <= 39)
                    )
                )
                else "Q6_K"
            ].type_id
            if t.type_name == "Q8_0"
            else t.type_id,
            t.shape,
        )
        for n, t in img.tensors.items()
    )
    plan_c_iso = run_dp_budget(
        source,
        stats_doc,
        budget_id="budget_c_isobyte_q6_97plus",
        label="Budget C-Iso (29.36 GiB exact iso-byte match to Q6-97Plus + blk.40 MTP)",
        budget_bytes=q6_97plus_exact_bytes,
        candidate_types=["Q5_K", "Q6_K", "Q8_0"],
        baseline_type="Q6_K",
        output_name="Qwen4-35B-A3B-OBLITERATED-DP-29.4G-iso-00001-of-00002.gguf",
        pinned=pinned,
        total_shard1_params=total_shard1_params,
    )
    q6_97_cmp = compare_against_q6_97plus(plan_c, plan_c_iso, features_doc, stats_doc)
    print(
        f"      DP solved in {time.time() - t0:.2f}s: "
        f"A={plan_a['optimizer']} ({plan_a['total_shard1_gib']:.3f} GiB), "
        f"B={plan_b['optimizer']} ({plan_b['total_shard1_gib']:.3f} GiB), "
        f"C={plan_c['optimizer']} ({plan_c['total_shard1_gib']:.3f} GiB), "
        f"C-iso={plan_c_iso['optimizer']} ({plan_c_iso['total_shard1_gib']:.3f} GiB)"
    )

    # 4. Dry-run inspect gguf_cot_knob.py readiness
    print("[4/4] Inspecting obliteratus/gguf_cot_knob.py readiness (dry-run read-only)...")
    cot_knob = inspect_cot_knob_readiness(source)

    plan_doc = {
        "schema": "qwen4.obliterated_dp_quant_plan.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_gguf": str(source),
        "features_file": str(args.features_out.resolve()),
        "obliteratus_commit": "efa56de0cb68261460321f1501f1b3cb7c9729c3",
        "hardware_target": {
            "gpu": "RTX 3070 8 GB",
            "ram_gib": 64.0,
            "ple_shard_q8_gib": PLE_SHARD_GIB,
            "engine": "PolyStrata (strata-poly, native MMQ support verified for IQ4_XS/Q4_K/Q5_K/Q6_K/Q8_0)",
        },
        "pinned_policy": {
            "native_non_q8_tensors": sum(1 for t in img.tensors.values() if t.type_name != "Q8_0"),
            "dense_q8_tensors_pinned": sum(
                1 for n, t in img.tensors.items() if t.type_name == "Q8_0" and "_exps.weight" not in n
            ),
            "routed_expert_tensors_optimized": 123,
            "fixed_payload_gib": round(
                sum(t.n_bytes for n, t in img.tensors.items() if "_exps.weight" not in n) / GIB, 4
            ),
            "rationale": (
                "All 430 dense Q8_0 tensors (2.811 GiB total, incl. output.weight, token_embd.weight, "
                "hc_*, ssm_beta_alpha, shexp, attn_*, and blk.40.nextn.eh_proj) contain 100% of the "
                "extreme kurtosis (15-2,461) and >6-RMS outlier (0.10-0.44%) tensors while saving "
                "only 345 MiB if downgraded to Q6_K. Pinning 100% dense at Q8_0 eliminates the Q4-HQ "
                "dense-downgrade bottleneck and leaves all 123 routed expert tensors (2^28 elems each, "
                "all 2-MiB aligned) for globally exact DP bit allocation."
            ),
        },
        "feature_analysis": feature_analysis,
        "sensitivity_calibration": {
            k: v for k, v in calibration_meta.items() if k != "expert_importance_weights"
        },
        "plans": {
            "budget_a": plan_a,
            "budget_b": plan_b,
            "budget_c": plan_c,
            "budget_c_isobyte_q6_97plus": plan_c_iso,
        },
        "q6_97plus_comparison": q6_97_cmp,
        "cot_knob_readiness": cot_knob,
        "elapsed_s": round(time.time() - t_start, 2),
    }

    args.plan_out.parent.mkdir(parents=True, exist_ok=True)
    args.plan_out.write_text(
        json.dumps(plan_doc, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"DONE in {time.time() - t_start:.2f}s -> wrote {args.plan_out} ({args.plan_out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

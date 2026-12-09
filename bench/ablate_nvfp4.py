#!/usr/bin/env python3
"""Real-weight ablation: Two-level NVFP4 (with per-expert global FP32 scale + UE4M3 micro-scales)
vs Naive GGML NVFP4 vs live UD-IQ4_XS (IQ4_XS gate/up + Q4_K down) vs Two-level NVFP4 + WHT Hadamard
on Qwen4-35B-A3B OBLITERATED-Q8_0 routed expert tensors.

Also verifies bit-exact round-trip parity of our Python/NumPy block_nvfp4 packer against
llama.cpp's ggml-base.dll `dequantize_row_nvfp4` and `quantize_row_nvfp4_ref`.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
GGUF_PY = REPO_ROOT / "src" / "llama.cpp-59b716523" / "gguf-py"
if str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))
import gguf  # noqa: E402

# ---------------------------------------------------------------------------
# Exact NVFP4 tables matching llama.cpp (ggml-impl.h / ggml-quants.c) and
# PolyStrata (src/quant/internal.hpp / src/quant/dequant.cpp)
# ---------------------------------------------------------------------------

# Doubled E2M1 codebook (kvalues_mxfp4 / kvalues_fp4)
KVALUES_FP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)
# Actual E2M1 magnitudes for positive codes 0..7 (half of KVALUES_FP4[:8])
E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
# Exact midpoint decision boundaries between adjacent positive E2M1 levels
# (matching best_index_mxfp4's strict `<` on ties -> lower index wins on exact midpoint)
E2M1_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def build_ue4m3_tables() -> tuple[np.ndarray, np.ndarray]:
    """Return (raw_table[256], half_table[256]) matching ggml_ue4m3_to_fp32 / strata::quant::ue4m3_formula."""
    raw = np.zeros(256, dtype=np.float32)
    for x in range(256):
        if x == 0 or x == 0x7F:
            raw[x] = 0.0
            continue
        exp = (x >> 3) & 0xF
        man = x & 0x7
        if exp == 0:
            raw[x] = math.ldexp(float(man), -9)
        else:
            raw[x] = math.ldexp(1.0 + float(man) / 8.0, exp - 7)
    return raw, raw * np.float32(0.5)


UE4M3_RAW, UE4M3_HALF = build_ue4m3_tables()
# Strictly increasing valid UE4M3 codes: 0x00 .. 0x7E (127 entries, values 0.0 .. 448.0)
UE4M3_VALID_RAW = UE4M3_RAW[:0x7F].copy()  # length 127, index == uint8 code


def fp32_to_ue4m3_ggml_vec(x: np.ndarray) -> np.ndarray:
    """Vectorized exact match to ggml_fp32_to_ue4m3 in src/llama.cpp/ggml/src/ggml-impl.h."""
    xf = np.asarray(x, dtype=np.float32)
    out = np.zeros(xf.shape, dtype=np.uint8)
    pos = xf > 0.0
    if not np.any(pos):
        return out
    xp = np.minimum(xf[pos], np.float32(448.0))
    bits = xp.view(np.uint32)
    fp32_exp = ((bits >> 23) & 0xFF).astype(np.int32) - 127
    fp32_man = ((bits >> 20) & 0x7).astype(np.int32)
    ue4m3_exp = fp32_exp + 7

    res = np.zeros(xp.shape, dtype=np.uint8)
    sub = ue4m3_exp <= 0
    if np.any(sub):
        man = np.floor(xp[sub] * np.float32(512.0) + np.float32(0.5)).astype(np.int32)
        man = np.clip(man, 0, 7)
        res[sub] = man.astype(np.uint8)
    ovf = ue4m3_exp >= 15
    if np.any(ovf):
        res[ovf] = np.uint8(0x7E)
    norm = (~sub) & (~ovf)
    if np.any(norm):
        # ggml_fp32_to_ue4m3 rounds nearest-half-up on the remaining 20 mantissa bits
        rem = bits[norm] & 0xFFFFF
        man = fp32_man[norm].copy()
        exp = ue4m3_exp[norm].copy()
        carry = rem >= 0x80000
        man[carry] += 1
        man_ovf = man > 7
        man[man_ovf] = 0
        exp[man_ovf] += 1
        exp_ovf = exp >= 15
        code = ((exp << 3) | man).astype(np.uint8)
        code[exp_ovf] = np.uint8(0x7E)
        res[norm] = code
    out[pos] = res
    return out


def fp32_to_ue4m3_nearest_vec(x: np.ndarray) -> np.ndarray:
    """Nearest UE4M3 code in [0x00..0x7E] by absolute distance (proper ties-to-even / exact UE4M3FN)."""
    xf = np.clip(np.asarray(x, dtype=np.float32), 0.0, 448.0)
    idx = np.searchsorted(UE4M3_VALID_RAW, xf, side="left")
    idx_hi = np.minimum(idx, 126)
    idx_lo = np.maximum(idx - 1, 0)
    d_lo = np.abs(xf - UE4M3_VALID_RAW[idx_lo])
    d_hi = np.abs(UE4M3_VALID_RAW[idx_hi] - xf)
    best = np.where(d_hi < d_lo, idx_hi, idx_lo)
    return best.astype(np.uint8)


def quantize_e2m1_codes_vec(w_sub: np.ndarray, ue_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize w_sub [..., 16] given ue_raw [..., 1] to 4-bit E2M1 codes [..., 16] and dequantized values.

    Matches ggml best_index_mxfp4:
      code in 0..7 for >=0, 8..15 for <0 (code 8 is -0, same value as 0).
    """
    # Avoid div-by-zero when ue_raw == 0
    zero_s = ue_raw <= 0.0
    safe_s = np.where(zero_s, np.float32(1.0), ue_raw)
    scaled = w_sub / safe_s
    abs_s = np.abs(scaled)
    # Strict `>` matches best_index_mxfp4's strict `<` tie-break toward smaller magnitude
    mag_idx = (
        (abs_s > np.float32(0.25)).astype(np.uint8)
        + (abs_s > np.float32(0.75)).astype(np.uint8)
        + (abs_s > np.float32(1.25)).astype(np.uint8)
        + (abs_s > np.float32(1.75)).astype(np.uint8)
        + (abs_s > np.float32(2.5)).astype(np.uint8)
        + (abs_s > np.float32(3.5)).astype(np.uint8)
        + (abs_s > np.float32(5.0)).astype(np.uint8)
    )
    neg = (w_sub < 0.0) & (mag_idx > 0)
    codes = mag_idx | (neg.astype(np.uint8) << 3)
    codes = np.where(zero_s, np.uint8(0), codes)
    q_vals = E2M1_POS[mag_idx] * ue_raw
    q_vals = np.where(w_sub < 0.0, -q_vals, q_vals)
    q_vals = np.where(zero_s, np.float32(0.0), q_vals)
    return codes, q_vals


def pack_block_nvfp4(ue_codes: np.ndarray, e2m1_codes: np.ndarray) -> np.ndarray:
    """Pack ue_codes [N_blocks, 4] uint8 and e2m1_codes [N_blocks, 4, 16] uint8 into [N_blocks, 36] uint8.

    Matches ggml / PolyStrata block_nvfp4:
      bytes 0..3: d[0..3]
      bytes 4..35: qs[s*8 + j] = low(j) | (high(j+8) << 4)
    """
    nb = ue_codes.shape[0]
    out = np.empty((nb, 36), dtype=np.uint8)
    out[:, :4] = ue_codes
    lo = e2m1_codes[:, :, :8]
    hi = e2m1_codes[:, :, 8:]
    qs = (lo | (hi << 4)).reshape(nb, 32)
    out[:, 4:] = qs
    return out


def unpack_dequant_nvfp4(packed: np.ndarray) -> np.ndarray:
    """Dequantize [N_blocks, 36] uint8 block_nvfp4 -> [N_blocks * 64] float32 (exact PolyStrata formula)."""
    nb = packed.shape[0]
    d = UE4M3_HALF[packed[:, :4]]  # [nb, 4]
    qs = packed[:, 4:].reshape(nb, 4, 8)
    lo = KVALUES_FP4[qs & 0x0F]
    hi = KVALUES_FP4[qs >> 4]
    y = np.empty((nb, 4, 16), dtype=np.float32)
    y[:, :, :8] = lo * d[:, :, None]
    y[:, :, 8:] = hi * d[:, :, None]
    return y.reshape(-1)


def quantize_nvfp4_matrix(
    w: np.ndarray,
    *,
    two_level: bool = True,
    mse_search: bool = False,
    search_down: int = 5,
    search_up: int = 1,
    global_scale_mult: float = 1.0,
    use_ggml_ue_round: bool = False,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Quantize float32 matrix w [rows, cols] (cols % 64 == 0) to NVFP4.

    Returns (packed_bytes [n_blocks, 36], global_scale_f32, diagnostics).
    """
    assert w.dtype == np.float32 and w.ndim == 2 and w.shape[1] % 64 == 0
    rows, cols = w.shape
    nb = (rows * cols) // 64

    if two_level:
        amax_all = float(np.max(np.abs(w)))
        if amax_all == 0.0:
            return np.zeros((nb, 36), dtype=np.uint8), 1.0, {"subnormal_pct": 0.0, "zero_pct": 100.0}
        # Map global max so max sub-block scale (amax / 6.0) hits 448.0 * global_scale_mult
        s_global = np.float32((amax_all / (6.0 * 448.0)) * global_scale_mult)
        w_work = w / s_global
    else:
        s_global = np.float32(1.0)
        w_work = w

    w_sub = w_work.reshape(-1, 16)  # [nb*4, 16]
    sub_amax = np.max(np.abs(w_sub), axis=1)  # [nb*4]
    raw_scale = sub_amax / np.float32(6.0)

    if use_ggml_ue_round:
        ue_base = fp32_to_ue4m3_ggml_vec(raw_scale)
    else:
        ue_base = fp32_to_ue4m3_nearest_vec(raw_scale)

    if not mse_search:
        ue_best = ue_base
        ue_raw = UE4M3_RAW[ue_best][:, None]
        codes_best, _ = quantize_e2m1_codes_vec(w_sub, ue_raw)
    else:
        # Vectorized per-16-block MSE search over [ue_base - search_down .. ue_base + search_up]
        ue_best = ue_base.copy()
        ue_raw0 = UE4M3_RAW[ue_best][:, None]
        codes_best, q0 = quantize_e2m1_codes_vec(w_sub, ue_raw0)
        best_err = np.sum((w_sub - q0) ** 2, axis=1)

        base_i = ue_base.astype(np.int32)
        for delta in range(-search_down, search_up + 1):
            if delta == 0:
                continue
            cand = np.clip(base_i + delta, 0, 0x7E).astype(np.uint8)
            cand_raw = UE4M3_RAW[cand][:, None]
            cand_codes, cand_q = quantize_e2m1_codes_vec(w_sub, cand_raw)
            cand_err = np.sum((w_sub - cand_q) ** 2, axis=1)
            better = cand_err < best_err
            if np.any(better):
                best_err = np.where(better, cand_err, best_err)
                ue_best = np.where(better, cand, ue_best)
                codes_best = np.where(better[:, None], cand_codes, codes_best)

    subnormal_pct = float(np.mean((ue_best > 0) & (ue_best < 8)) * 100.0)
    zero_pct = float(np.mean(ue_best == 0) * 100.0)
    packed = pack_block_nvfp4(ue_best.reshape(nb, 4), codes_best.reshape(nb, 4, 16))
    return packed, float(s_global), {"subnormal_pct": round(subnormal_pct, 3), "zero_pct": round(zero_pct, 3)}


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform (orthogonal, normalized by 1/sqrt(B))
# ---------------------------------------------------------------------------

def fwht_last_axis(x: np.ndarray, block: int) -> np.ndarray:
    """Orthogonal block Walsh-Hadamard transform along last axis (self-inverse)."""
    orig_shape = x.shape
    y = x.reshape(-1, block).astype(np.float32, copy=True)
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :]
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    y = y.reshape(orig_shape)
    y *= np.float32(1.0 / math.sqrt(block))
    return y


# ---------------------------------------------------------------------------
# ggml-base.dll loader for exact reference verification and Q8_0/IQ4_XS/Q4_K decode
# ---------------------------------------------------------------------------

def load_ggml_lib() -> ctypes.CDLL:
    dll_path = REPO_ROOT / "src" / "llama.cpp-59b716523" / "build" / "bin" / "ggml-base.dll"
    if not dll_path.is_file():
        raise FileNotFoundError(f"ggml-base.dll not found at {dll_path}")
    lib = ctypes.CDLL(str(dll_path))
    f_ptr = ctypes.POINTER(ctypes.c_float)
    v_ptr = ctypes.c_void_p
    for fn in ("dequantize_row_nvfp4", "dequantize_row_iq4_xs", "dequantize_row_q4_K", "dequantize_row_q8_0"):
        f = getattr(lib, fn)
        f.argtypes = [v_ptr, f_ptr, ctypes.c_int64]
        f.restype = None
    lib.quantize_row_nvfp4_ref.argtypes = [f_ptr, v_ptr, ctypes.c_int64]
    lib.quantize_row_nvfp4_ref.restype = None
    for qfn in ("quantize_iq4_xs", "quantize_q4_K"):
        f = getattr(lib, qfn)
        f.argtypes = [f_ptr, v_ptr, ctypes.c_int64, ctypes.c_int64, f_ptr]
        f.restype = ctypes.c_size_t
    return lib


def ggml_roundtrip_matrix(lib: ctypes.CDLL, w: np.ndarray, kind: str) -> np.ndarray:
    """Round-trip float32 [rows, cols] through ggml-base.dll quantizer + dequantizer (RTN, no imatrix)."""
    rows, cols = w.shape
    n_elems = rows * cols
    wc = np.ascontiguousarray(w, dtype=np.float32)
    out = np.empty_like(wc)
    null_f = ctypes.POINTER(ctypes.c_float)()
    if kind == "iq4_xs":
        buf = np.empty((n_elems // 256) * 136, dtype=np.uint8)
        lib.quantize_iq4_xs(wc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), buf.ctypes.data_as(ctypes.c_void_p), rows, cols, null_f)
        lib.dequantize_row_iq4_xs(buf.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_elems)
    elif kind == "q4_K":
        buf = np.empty((n_elems // 256) * 144, dtype=np.uint8)
        lib.quantize_q4_K(wc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), buf.ctypes.data_as(ctypes.c_void_p), rows, cols, null_f)
        lib.dequantize_row_q4_K(buf.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_elems)
    else:
        raise ValueError(kind)
    return out


def verify_roundtrip_vs_ggml(lib: ctypes.CDLL) -> dict[str, Any]:
    """Verify bit-exact parity of our packer & unpacker against ggml-base.dll."""
    rng = np.random.default_rng(42)
    # Mix of normal-scale weights, tiny weights (subnormal test), zeros, negatives, large outliers
    w = rng.normal(0.0, 0.05, size=(64, 512)).astype(np.float32)
    w[0, :64] *= 50.0   # big values
    w[1, :64] *= 0.01   # tiny subnormal-regime values
    w[2, :16] = 0.0     # exact zeros
    w[3, :64] = np.linspace(-2000.0, 2000.0, 64, dtype=np.float32)

    n_elems = w.size
    nb = n_elems // 64

    # 1. Compare naive quantize_nvfp4_matrix (use_ggml_ue_round=True) vs ggml quantize_row_nvfp4_ref
    our_packed, _, _ = quantize_nvfp4_matrix(w, two_level=False, mse_search=False, use_ggml_ue_round=True)
    ggml_packed = np.empty((nb, 36), dtype=np.uint8)
    lib.quantize_row_nvfp4_ref(
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ggml_packed.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(n_elems),
    )

    # 2. Dequantize our_packed via ggml dequantize_row_nvfp4 vs our unpack_dequant_nvfp4
    ggml_deq_ours = np.empty(n_elems, dtype=np.float32)
    lib.dequantize_row_nvfp4(
        our_packed.ctypes.data_as(ctypes.c_void_p),
        ggml_deq_ours.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(n_elems),
    )
    py_deq_ours = unpack_dequant_nvfp4(our_packed)
    max_deq_diff = float(np.max(np.abs(ggml_deq_ours - py_deq_ours)))

    # 3. Also compare dequant of ggml_packed vs dequant of our_packed
    ggml_deq_ref = np.empty(n_elems, dtype=np.float32)
    lib.dequantize_row_nvfp4(
        ggml_packed.ctypes.data_as(ctypes.c_void_p),
        ggml_deq_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(n_elems),
    )
    max_enc_deq_diff = float(np.max(np.abs(ggml_deq_ours - ggml_deq_ref)))
    byte_mismatches = int(np.sum(our_packed != ggml_packed))
    ue_mismatches = int(np.sum(our_packed[:, :4] != ggml_packed[:, :4]))

    # 4. Also check two-level packed bytes decode bit-identically in ggml dequantize_row_nvfp4
    tl_packed, tl_s, _ = quantize_nvfp4_matrix(w, two_level=True, mse_search=True)
    tl_ggml = np.empty(n_elems, dtype=np.float32)
    lib.dequantize_row_nvfp4(
        tl_packed.ctypes.data_as(ctypes.c_void_p),
        tl_ggml.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(n_elems),
    )
    tl_py = unpack_dequant_nvfp4(tl_packed)
    tl_max_diff = float(np.max(np.abs(tl_ggml * np.float32(tl_s) - tl_py * np.float32(tl_s))))

    ok = (max_deq_diff == 0.0) and (tl_max_diff == 0.0) and (max_enc_deq_diff == 0.0)
    return {
        "ok": ok,
        "dequant_max_abs_diff": max_deq_diff,
        "two_level_dequant_max_abs_diff": tl_max_diff,
        "encode_vs_ggml_ref_dequant_max_diff": max_enc_deq_diff,
        "encode_byte_mismatches": byte_mismatches,
        "encode_ue_mismatches": ue_mismatches,
    }


def dequant_tensor_experts(
    lib: ctypes.CDLL,
    reader: gguf.GGUFReader,
    tensor_name: str,
    expert_ids: list[int],
) -> tuple[np.ndarray, str]:
    """Read selected experts [E, out_dim, in_dim] float32 from a GGUF file using ggml-base.dll."""
    t = next((x for x in reader.tensors if x.name == tensor_name), None)
    if t is None:
        raise KeyError(f"Tensor {tensor_name} not found")
    in_dim, out_dim, n_exp = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
    tname = t.tensor_type.name
    fn_map = {
        "Q8_0": lib.dequantize_row_q8_0,
        "IQ4_XS": lib.dequantize_row_iq4_xs,
        "Q4_K": lib.dequantize_row_q4_K,
        "NVFP4": lib.dequantize_row_nvfp4,
    }
    if tname not in fn_map:
        raise ValueError(f"Unsupported tensor type {tname} for {tensor_name}")
    fn = fn_map[tname]
    raw_bytes = t.data.view(np.uint8).reshape(n_exp, -1)
    n_elems_exp = out_dim * in_dim
    out = np.empty((len(expert_ids), out_dim, in_dim), dtype=np.float32)
    for i, eid in enumerate(expert_ids):
        exp_raw = np.ascontiguousarray(raw_bytes[eid])
        fn(
            exp_raw.ctypes.data_as(ctypes.c_void_p),
            out[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(n_elems_exp),
        )
    return out, tname


def compute_metrics(w_ref: np.ndarray, w_hat: np.ndarray) -> dict[str, float]:
    diff = (w_hat - w_ref).astype(np.float64)
    ref64 = w_ref.astype(np.float64)
    err2 = float(np.sum(diff * diff))
    ref2 = float(np.sum(ref64 * ref64))
    rel_l2 = math.sqrt(err2 / max(ref2, 1e-30))
    snr_db = -20.0 * math.log10(max(rel_l2, 1e-12))
    max_err = float(np.max(np.abs(diff)))
    # Activation-like synthetic test: random Gaussian + heavy-tail outlier channels (matching PolyStrata expert_parity)
    return {
        "rel_l2_pct": round(100.0 * rel_l2, 4),
        "snr_db": round(snr_db, 3),
        "max_abs_err": round(max_err, 6),
        "err2": err2,
        "ref2": ref2,
    }


def eval_act_output_error(w_ref: np.ndarray, w_hat: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Compute output Y = W @ X^T squared error and reference energy."""
    y_ref = (w_ref @ x.T).astype(np.float64)
    y_hat = (w_hat @ x.T).astype(np.float64)
    d = y_hat - y_ref
    return float(np.sum(d * d)), float(np.sum(y_ref * y_ref))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--q8-gguf",
        default=str(REPO_ROOT / "models" / "qwen4-obliterated" / "Q8_0-Q8PLE" / "Qwen4-35B-A3B-OBLITERATED-Q8_0-Q8PLE-00001-of-00002.gguf"),
    )
    ap.add_argument(
        "--iq4-gguf",
        default=str(REPO_ROOT / "models" / "qwen4-obliterated" / "UD-IQ4_XS-Q8PLE" / "Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"),
    )
    ap.add_argument("--layers", default="0,15,30,39")
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--had-block", type=int, default=64)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    lib = load_ggml_lib()
    print("=== 1. Bit-exact round-trip parity vs ggml-base.dll ===")
    rt = verify_roundtrip_vs_ggml(lib)
    print(json.dumps(rt, indent=2))
    if not rt["ok"]:
        print("FATAL: round-trip parity failed!", file=sys.stderr)
        return 1

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    expert_ids = list(range(0, 256, max(1, 256 // args.n_experts)))[: args.n_experts]
    print(f"\n=== 2. Loading Q8_0 gold & UD-IQ4_XS live shard (layers={layers}, experts={expert_ids}) ===")

    r_q8 = gguf.GGUFReader(args.q8_gguf, "r")
    r_iq4 = gguf.GGUFReader(args.iq4_gguf, "r")

    schemes = [
        "ud_iq4_xs_live",
        "iq4_xs_rtn",
        "q4_K_rtn",
        "nvfp4_naive",
        "nvfp4_2lvl_absmax",
        "nvfp4_2lvl_wide_mseopt",
        f"nvfp4_2lvl_had{args.had_block}_wide_mseopt",
    ]
    agg: dict[str, dict[str, Any]] = {
        s: {"w_err2": 0.0, "w_ref2": 0.0, "a_err2": 0.0, "a_ref2": 0.0, "max_err": 0.0, "sub_pcts": [], "zero_pcts": [], "dt": 0.0}
        for s in schemes
    }
    by_proj: dict[str, dict[str, dict[str, float]]] = {
        p: {s: {"w_err2": 0.0, "w_ref2": 0.0, "a_err2": 0.0, "a_ref2": 0.0, "max_err": 0.0} for s in schemes}
        for p in ("gate", "up", "down")
    }
    per_tensor_rows: list[dict[str, Any]] = []

    rng = np.random.default_rng(20261205)
    # Synthetic realistic activations (32 tokens, normal + 2% heavy-tail outlier channels like transformer hidden states)
    x_cache: dict[int, np.ndarray] = {}
    for dim in (2048, 512):
        x = rng.normal(0.0, 0.05, size=(32, dim)).astype(np.float32)
        x[:, ::47] *= 15.0
        x_cache[dim] = x
    # Fixed random +/-1 sign vector per dim for RHT (Randomized Hadamard Transform)
    sign_cache = {
        dim: rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim)
        for dim in (2048, 512)
    }

    for il in layers:
        for proj in ("gate", "up", "down"):
            tname = f"blk.{il}.ffn_{proj}_exps.weight"
            w_q8, _ = dequant_tensor_experts(lib, r_q8, tname, expert_ids)
            w_iq4, iq4_type = dequant_tensor_experts(lib, r_iq4, tname, expert_ids)
            E, out_dim, in_dim = w_q8.shape
            x_act = x_cache[in_dim]
            signs = sign_cache[in_dim]

            t_amax = float(np.max(np.abs(w_q8)))
            t_rms = float(np.sqrt(np.mean(w_q8.astype(np.float64) ** 2)))
            row_summary: dict[str, Any] = {
                "tensor": tname,
                "live_type": iq4_type,
                "amax": round(t_amax, 5),
                "rms": round(t_rms, 5),
            }

            def record(scheme: str, w_hat_all: np.ndarray, dt: float, diag: dict[str, float] | None = None) -> None:
                m = compute_metrics(w_q8, w_hat_all)
                a_e2, a_r2 = 0.0, 0.0
                for ei in range(E):
                    e2, r2 = eval_act_output_error(w_q8[ei], w_hat_all[ei], x_act)
                    a_e2 += e2
                    a_r2 += r2
                agg[scheme]["w_err2"] += m["err2"]
                agg[scheme]["w_ref2"] += m["ref2"]
                agg[scheme]["a_err2"] += a_e2
                agg[scheme]["a_ref2"] += a_r2
                agg[scheme]["max_err"] = max(agg[scheme]["max_err"], m["max_abs_err"])
                agg[scheme]["dt"] += dt
                if diag:
                    agg[scheme]["sub_pcts"].append(diag["subnormal_pct"])
                    agg[scheme]["zero_pcts"].append(diag["zero_pct"])
                bp = by_proj[proj][scheme]
                bp["w_err2"] += m["err2"]
                bp["w_ref2"] += m["ref2"]
                bp["a_err2"] += a_e2
                bp["a_ref2"] += a_r2
                bp["max_err"] = max(bp["max_err"], m["max_abs_err"])
                row_summary[scheme] = {
                    "snr_db": m["snr_db"],
                    "rel_l2_pct": m["rel_l2_pct"],
                    "act_snr_db": round(-20.0 * math.log10(max(math.sqrt(a_e2 / max(a_r2, 1e-30)), 1e-12)), 3),
                }

            # (a) Live UD-IQ4_XS (IQ4_XS for gate/up, Q4_K for down)
            record("ud_iq4_xs_live", w_iq4, 0.0)

            # (a2) Pure ggml RTN IQ4_XS (4.25 bpw) & Q4_K (4.50 bpw) without imatrix
            t0 = time.perf_counter()
            w_hat = np.empty_like(w_q8)
            for ei in range(E):
                w_hat[ei] = ggml_roundtrip_matrix(lib, w_q8[ei], "iq4_xs")
            record("iq4_xs_rtn", w_hat, time.perf_counter() - t0)

            t0 = time.perf_counter()
            w_hat = np.empty_like(w_q8)
            for ei in range(E):
                w_hat[ei] = ggml_roundtrip_matrix(lib, w_q8[ei], "q4_K")
            record("q4_K_rtn", w_hat, time.perf_counter() - t0)

            # (b) Naive GGML NVFP4 (no global scale)
            t0 = time.perf_counter()
            w_hat = np.empty_like(w_q8)
            sub_p, zero_p = [], []
            for ei in range(E):
                pk, sg, dg = quantize_nvfp4_matrix(w_q8[ei], two_level=False, mse_search=False, use_ggml_ue_round=True)
                w_hat[ei] = unpack_dequant_nvfp4(pk).reshape(out_dim, in_dim) * np.float32(sg)
                sub_p.append(dg["subnormal_pct"])
                zero_p.append(dg["zero_pct"])
            record("nvfp4_naive", w_hat, time.perf_counter() - t0, {"subnormal_pct": float(np.mean(sub_p)), "zero_pct": float(np.mean(zero_p))})

            # (c1) Proper two-level NVFP4 (absmax)
            t0 = time.perf_counter()
            w_hat = np.empty_like(w_q8)
            sub_p, zero_p = [], []
            for ei in range(E):
                pk, sg, dg = quantize_nvfp4_matrix(w_q8[ei], two_level=True, mse_search=False)
                w_hat[ei] = unpack_dequant_nvfp4(pk).reshape(out_dim, in_dim) * np.float32(sg)
                sub_p.append(dg["subnormal_pct"])
                zero_p.append(dg["zero_pct"])
            record("nvfp4_2lvl_absmax", w_hat, time.perf_counter() - t0, {"subnormal_pct": float(np.mean(sub_p)), "zero_pct": float(np.mean(zero_p))})

            # (c2) Proper two-level NVFP4 (wide MSE-optimal per-16 UE4M3 micro-scale search + 2x global headroom)
            t0 = time.perf_counter()
            w_hat = np.empty_like(w_q8)
            sub_p, zero_p = [], []
            for ei in range(E):
                pk, sg, dg = quantize_nvfp4_matrix(
                    w_q8[ei], two_level=True, mse_search=True, search_down=10, search_up=12, global_scale_mult=2.0
                )
                w_hat[ei] = unpack_dequant_nvfp4(pk).reshape(out_dim, in_dim) * np.float32(sg)
                sub_p.append(dg["subnormal_pct"])
                zero_p.append(dg["zero_pct"])
            record("nvfp4_2lvl_wide_mseopt", w_hat, time.perf_counter() - t0, {"subnormal_pct": float(np.mean(sub_p)), "zero_pct": float(np.mean(zero_p))})

            # (d) Two-level NVFP4 + Randomized Hadamard Rotation (wide MSE-opt)
            t0 = time.perf_counter()
            w_hat = np.empty_like(w_q8)
            sub_p, zero_p = [], []
            for ei in range(E):
                w_rot = fwht_last_axis(w_q8[ei] * signs[None, :], args.had_block)
                pk, sg, dg = quantize_nvfp4_matrix(
                    w_rot, two_level=True, mse_search=True, search_down=10, search_up=12, global_scale_mult=2.0
                )
                w_q_rot = unpack_dequant_nvfp4(pk).reshape(out_dim, in_dim) * np.float32(sg)
                w_hat[ei] = fwht_last_axis(w_q_rot, args.had_block) * signs[None, :]
                sub_p.append(dg["subnormal_pct"])
                zero_p.append(dg["zero_pct"])
            record(f"nvfp4_2lvl_had{args.had_block}_wide_mseopt", w_hat, time.perf_counter() - t0, {"subnormal_pct": float(np.mean(sub_p)), "zero_pct": float(np.mean(zero_p))})

            per_tensor_rows.append(row_summary)
            print(
                f"  {tname:28s} (live={iq4_type:6s} amax={t_amax:.4f}) | "
                f"live={row_summary['ud_iq4_xs_live']['snr_db']:6.2f} | "
                f"iq4xs={row_summary['iq4_xs_rtn']['snr_db']:6.2f} | "
                f"q4K={row_summary['q4_K_rtn']['snr_db']:6.2f} | "
                f"naive={row_summary['nvfp4_naive']['snr_db']:6.2f} | "
                f"2lvl={row_summary['nvfp4_2lvl_absmax']['snr_db']:6.2f} | "
                f"2lvl+Opt={row_summary['nvfp4_2lvl_wide_mseopt']['snr_db']:6.2f} | "
                f"Had+Opt={row_summary[f'nvfp4_2lvl_had{args.had_block}_wide_mseopt']['snr_db']:6.2f}"
            )

    print("\n=== 3. Aggregate Results Across All Tested Layers & Projections ===")
    summary: dict[str, Any] = {"roundtrip_vs_ggml": rt, "overall": {}, "by_proj": {}, "per_tensor": per_tensor_rows}
    hdr = f"{'Scheme':28s} | {'W_SNR(dB)':>9s} | {'W_RelL2%':>8s} | {'ActSNR(dB)':>10s} | {'MaxErr':>8s} | {'Subn%':>6s} | {'Zero%':>6s} | {'Time(s)':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for s in schemes:
        d = agg[s]
        rel = math.sqrt(d["w_err2"] / max(d["w_ref2"], 1e-30))
        snr = -20.0 * math.log10(max(rel, 1e-12))
        arel = math.sqrt(d["a_err2"] / max(d["a_ref2"], 1e-30))
        asnr = -20.0 * math.log10(max(arel, 1e-12))
        subp = float(np.mean(d["sub_pcts"])) if d["sub_pcts"] else 0.0
        zerop = float(np.mean(d["zero_pcts"])) if d["zero_pcts"] else 0.0
        summary["overall"][s] = {
            "w_snr_db": round(snr, 3),
            "w_rel_l2_pct": round(100.0 * rel, 4),
            "act_snr_db": round(asnr, 3),
            "act_rel_l2_pct": round(100.0 * arel, 4),
            "max_abs_err": round(d["max_err"], 6),
            "subnormal_pct": round(subp, 3),
            "zero_pct": round(zerop, 3),
            "elapsed_s": round(d["dt"], 2),
        }
        print(
            f"{s:28s} | {snr:9.3f} | {100.0 * rel:8.4f} | {asnr:10.3f} | {d['max_err']:8.5f} | {subp:6.2f} | {zerop:6.2f} | {d['dt']:7.2f}"
        )

    print("\n=== 4. Breakdown by Projection (gate/up = IQ4_XS live, down = Q4_K live) ===")
    for proj in ("gate", "up", "down"):
        summary["by_proj"][proj] = {}
        line = [f"  {proj:4s}:"]
        for s in schemes:
            bp = by_proj[proj][s]
            rel = math.sqrt(bp["w_err2"] / max(bp["w_ref2"], 1e-30))
            snr = -20.0 * math.log10(max(rel, 1e-12))
            arel = math.sqrt(bp["a_err2"] / max(bp["a_ref2"], 1e-30))
            asnr = -20.0 * math.log10(max(arel, 1e-12))
            summary["by_proj"][proj][s] = {
                "w_snr_db": round(snr, 3),
                "w_rel_l2_pct": round(100.0 * rel, 4),
                "act_snr_db": round(asnr, 3),
            }
            short = s.replace("nvfp4_", "").replace("ud_iq4_xs_", "")
            line.append(f"{short}={snr:.2f}dB")
        print(" ".join(line))

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

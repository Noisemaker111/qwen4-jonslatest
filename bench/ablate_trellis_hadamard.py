#!/usr/bin/env python3
"""Real-weight ablation of PolyStrata native trellis (ids 144..149 + experimental TQP8)
and QuaRot / Activation-Whitened Walsh-Hadamard rotation on Qwen4-35B-A3B OBLITERATED-Q8_0.

Measures on real Qwen4 routed experts (ffn_down_exps, ffn_gate_exps, ffn_up_exps) using
exact llama.cpp libggml-base.so quantizers and exact PolyStrata Viterbi trellis encoders:
  - Kurtosis & crest factor reduction (before vs after Hadamard B=128/256/512)
  - Uniform weight SNR (dB) and relative RMSE
  - TRUE activation-weighted output SNR (dB) and relative RMSE using real per-expert imatrix
  - Exact quantization speed (blocks/s & extrapolated full 40-layer conversion time)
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


def _add_gguf_py() -> None:
    for p in (
        os.environ.get("GGUF_PY", ""),
        "/srv/qwen4/llama.cpp/gguf-py",
        str(Path(__file__).resolve().parent.parent / "src" / "llama.cpp-59b716523" / "gguf-py"),
    ):
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
            return


_add_gguf_py()
import gguf  # noqa: E402


def load_core_lib(so_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(so_path)
    f_ptr = ctypes.POINTER(ctypes.c_float)
    u8_ptr = ctypes.POINTER(ctypes.c_uint8)

    lib.ablate_hadamard_rows.argtypes = [f_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, f_ptr]
    lib.ablate_hadamard_rows.restype = None

    lib.ablate_ggml_roundtrip.argtypes = [ctypes.c_int, f_ptr, f_ptr, ctypes.c_int, ctypes.c_int, f_ptr]
    lib.ablate_ggml_roundtrip.restype = None

    lib.ablate_trellis_roundtrip.argtypes = [
        ctypes.c_int, f_ptr, f_ptr, ctypes.c_int, ctypes.c_int, f_ptr, ctypes.c_int, u8_ptr
    ]
    lib.ablate_trellis_roundtrip.restype = None

    lib.ablate_dequant_q8_0.argtypes = [ctypes.c_void_p, f_ptr, ctypes.c_int64]
    lib.ablate_dequant_q8_0.restype = None

    lib.ablate_lut_rms.argtypes = []
    lib.ablate_lut_rms.restype = ctypes.c_float
    return lib


def fptr(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def hadamard_inplace(lib: ctypes.CDLL, mat: np.ndarray, block: int, scales: np.ndarray | None) -> None:
    nrows, ncols = mat.shape
    lib.ablate_hadamard_rows(fptr(mat), nrows, ncols, block, fptr(scales))


def load_expert_slice_q8(
    lib: ctypes.CDLL,
    reader: gguf.GGUFReader,
    tensor_name: str,
    expert_ids: list[int],
) -> tuple[np.ndarray, int, int]:
    """Read specific experts [len(expert_ids), rows, cols] as contiguous float32."""
    target = None
    for t in reader.tensors:
        if t.name == tensor_name:
            target = t
            break
    if target is None:
        raise KeyError(f"Tensor not found: {tensor_name}")
    # GGUF shape is [ne0=in_dim, ne1=out_dim, ne2=n_experts]
    in_dim, out_dim, n_exp = int(target.shape[0]), int(target.shape[1]), int(target.shape[2])
    raw = target.data  # uint8 view of shape [n_exp, out_dim, row_bytes] or flat
    raw_bytes = raw.view(np.uint8).reshape(n_exp, -1)
    n_elems_exp = out_dim * in_dim
    out = np.empty((len(expert_ids), out_dim, in_dim), dtype=np.float32)
    for idx, eid in enumerate(expert_ids):
        exp_raw = np.ascontiguousarray(raw_bytes[eid])
        lib.ablate_dequant_q8_0(
            exp_raw.ctypes.data_as(ctypes.c_void_p),
            fptr(out[idx]),
            ctypes.c_int64(n_elems_exp),
        )
    return out, out_dim, in_dim


def load_imatrix_variances(
    imat_reader: gguf.GGUFReader,
    tensor_name: str,
    expert_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (per_expert_imp [E, in_dim], shared_imp [in_dim]) from imatrix GGUF."""
    t_sum2 = None
    t_cnt = None
    k_sum2 = f"{tensor_name}.in_sum2"
    k_cnt = f"{tensor_name}.counts"
    for t in imat_reader.tensors:
        if t.name == k_sum2:
            t_sum2 = t
        elif t.name == k_cnt:
            t_cnt = t
    if t_sum2 is None or t_cnt is None:
        raise KeyError(f"Imatrix missing {k_sum2} / {k_cnt}")
    # numpy view of gguf tensor is reversed shape: [n_exp, in_dim] and [n_exp, 1]
    sum2 = np.array(t_sum2.data, dtype=np.float64)
    cnt = np.array(t_cnt.data, dtype=np.float64).reshape(-1, 1)
    per_exp_all = sum2 / np.maximum(cnt, 1.0)
    shared = sum2.sum(axis=0) / np.maximum(cnt.sum(), 1.0)
    per_exp = np.ascontiguousarray(per_exp_all[expert_ids], dtype=np.float32)
    return per_exp, np.ascontiguousarray(shared, dtype=np.float32)


def weight_stats(w: np.ndarray, block: int = 256) -> dict[str, float]:
    flat = w.astype(np.float64).ravel()
    mean = flat.mean()
    xc = flat - mean
    var = np.mean(xc * xc) + 1e-30
    rms = math.sqrt(np.mean(flat * flat) + 1e-30)
    kurt = float(np.mean(xc ** 4) / (var * var))
    crest = float(np.max(np.abs(flat)) / rms)
    blks = w.astype(np.float64).reshape(-1, block)
    b_rms = np.sqrt(np.mean(blks * blks, axis=1) + 1e-30)
    b_max = np.max(np.abs(blks), axis=1)
    blk_crest = float(np.mean(b_max / b_rms))
    blk_crest_p99 = float(np.percentile(b_max / b_rms, 99))
    return {
        "kurtosis": round(kurt, 3),
        "global_crest": round(crest, 3),
        "blk256_crest_mean": round(blk_crest, 3),
        "blk256_crest_p99": round(blk_crest_p99, 3),
    }


def eval_scheme(
    lib: ctypes.CDLL,
    w_exps: np.ndarray,       # [E, out_dim, in_dim]
    imp_exps: np.ndarray,     # [E, in_dim]
    imp_shared: np.ndarray,   # [in_dim]
    *,
    quant_kind: str,          # "ggml" or "trellis"
    type_id: int,
    bpw: float,
    had_block: int = 0,       # 0 = none, else 128/256/512
    whiten_alpha: float = 0.0, # 0.0 = ±1 signs only; >0 = s * I^alpha
    whiten_mode: str = "shared", # "shared" (1 vec/layer) or "per_expert"
    use_imatrix: bool = False,
    trellis_iters: int = 2,
    seed: int = 20261205,
) -> dict[str, Any]:
    E, out_dim, in_dim = w_exps.shape
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=in_dim)

    tot_w2 = 0.0
    tot_err2 = 0.0
    tot_iw2 = 0.0
    tot_ierr2 = 0.0
    t0 = time.perf_counter()

    for ei in range(E):
        W = np.ascontiguousarray(w_exps[ei], dtype=np.float32)
        imp = np.ascontiguousarray(imp_exps[ei], dtype=np.float32)

        if had_block > 0:
            if whiten_alpha > 0.0:
                base_imp = imp_shared if whiten_mode == "shared" else imp
                # Normalize d so geometric mean is 1, clamp to avoid numerical blowup on dead channels
                norm_imp = np.maximum(base_imp.astype(np.float64), 1e-12)
                norm_imp = norm_imp / np.exp(np.mean(np.log(norm_imp)))
                d_mag = np.clip(norm_imp ** whiten_alpha, 0.1, 10.0).astype(np.float32)
                d_vec = np.ascontiguousarray(signs * d_mag, dtype=np.float32)
            else:
                d_vec = signs
            W_rot = W.copy()
            hadamard_inplace(lib, W_rot, had_block, d_vec)
            # In rotated basis, diagonal of H diag(I / d^2) H^T is block-averaged (I / d^2)
            if use_imatrix:
                eff_imp = (imp.astype(np.float64) / (d_vec.astype(np.float64) ** 2))
                blk_avg = eff_imp.reshape(-1, had_block).mean(axis=1, keepdims=True)
                rot_imp = np.broadcast_to(blk_avg, (in_dim // had_block, had_block)).reshape(in_dim)
                q_imp = np.ascontiguousarray(rot_imp, dtype=np.float32)
            else:
                q_imp = None
            W_q_rot = np.empty_like(W_rot)
            if quant_kind == "ggml":
                lib.ablate_ggml_roundtrip(type_id, fptr(W_rot), fptr(W_q_rot), out_dim, in_dim, fptr(q_imp))
            else:
                lib.ablate_trellis_roundtrip(
                    type_id, fptr(W_rot), fptr(W_q_rot), out_dim, in_dim, fptr(q_imp),
                    trellis_iters, ctypes.POINTER(ctypes.c_uint8)()
                )
            # Inverse transform back to original weight basis: W_hat = (W_q_rot @ H_B) / d_vec
            W_hat = W_q_rot.copy()
            hadamard_inplace(lib, W_hat, had_block, None)
            W_hat /= d_vec[None, :]
        else:
            W_hat = np.empty_like(W)
            q_imp = imp if use_imatrix else None
            if quant_kind == "ggml":
                lib.ablate_ggml_roundtrip(type_id, fptr(W), fptr(W_hat), out_dim, in_dim, fptr(q_imp))
            else:
                lib.ablate_trellis_roundtrip(
                    type_id, fptr(W), fptr(W_hat), out_dim, in_dim, fptr(q_imp),
                    trellis_iters, ctypes.POINTER(ctypes.c_uint8)()
                )

        diff = (W_hat - W).astype(np.float64)
        W64 = W.astype(np.float64)
        imp64 = imp.astype(np.float64)[None, :]
        tot_w2 += float(np.sum(W64 * W64))
        tot_err2 += float(np.sum(diff * diff))
        tot_iw2 += float(np.sum((W64 * W64) * imp64))
        tot_ierr2 += float(np.sum((diff * diff) * imp64))

    dt = time.perf_counter() - t0
    rel_rmse = math.sqrt(tot_err2 / max(tot_w2, 1e-30))
    snr_db = -20.0 * math.log10(max(rel_rmse, 1e-12))
    irel_rmse = math.sqrt(tot_ierr2 / max(tot_iw2, 1e-30))
    isnr_db = -20.0 * math.log10(max(irel_rmse, 1e-12))
    n_elems = E * out_dim * in_dim
    return {
        "bpw": bpw,
        "w_rel_rmse_pct": round(100.0 * rel_rmse, 4),
        "w_snr_db": round(snr_db, 3),
        "act_rel_rmse_pct": round(100.0 * irel_rmse, 4),
        "act_snr_db": round(isnr_db, 3),
        "ms_per_expert": round(1000.0 * dt / E, 2),
        "elems_per_sec_M": round((n_elems / max(dt, 1e-9)) / 1e6, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--so", required=True)
    ap.add_argument("--layers", default="0,19,32,39")
    ap.add_argument("--experts", type=int, default=4, help="Number of routed experts per layer to sample")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    lib = load_core_lib(args.so)
    print(f"Loaded core lib ({args.so}), tq_lut_f16 RMS = {lib.ablate_lut_rms():.5f}")

    reader = gguf.GGUFReader(args.gguf, "r")
    imat_reader = gguf.GGUFReader(args.imatrix, "r")

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    expert_ids = list(range(args.experts))

    # Schemes to compare apples-to-apples
    schemes = [
        # Baselines (unrotated)
        ("IQ4_XS (no imat)",          dict(quant_kind="ggml", type_id=23, bpw=4.25, had_block=0, use_imatrix=False)),
        ("IQ4_XS + imat [LATEST]",  dict(quant_kind="ggml", type_id=23, bpw=4.25, had_block=0, use_imatrix=True)),
        ("Q4_K + imat",               dict(quant_kind="ggml", type_id=12, bpw=4.50, had_block=0, use_imatrix=True)),
        ("IQ4_NL + imat",             dict(quant_kind="ggml", type_id=20, bpw=4.50, had_block=0, use_imatrix=True)),
        ("Q5_K + imat [REF]",         dict(quant_kind="ggml", type_id=13, bpw=5.50, had_block=0, use_imatrix=True)),
        ("Q6_K + imat [REF 95.4%]",   dict(quant_kind="ggml", type_id=14, bpw=6.56, had_block=0, use_imatrix=True)),

        # QuaRot Hadamard + IQ4_XS / Q4_K (zero extra bpw!)
        ("Had128 + IQ4_XS",           dict(quant_kind="ggml", type_id=23, bpw=4.25, had_block=128, whiten_alpha=0.0, use_imatrix=True)),
        ("Had256 + IQ4_XS",           dict(quant_kind="ggml", type_id=23, bpw=4.25, had_block=256, whiten_alpha=0.0, use_imatrix=True)),
        ("Had512 + IQ4_XS",           dict(quant_kind="ggml", type_id=23, bpw=4.25, had_block=512, whiten_alpha=0.0, use_imatrix=True)),
        ("Had256 + Q4_K",             dict(quant_kind="ggml", type_id=12, bpw=4.50, had_block=256, whiten_alpha=0.0, use_imatrix=True)),
        ("Had512 + Q4_K",             dict(quant_kind="ggml", type_id=12, bpw=4.50, had_block=512, whiten_alpha=0.0, use_imatrix=True)),

        # Activation-Whitened Hadamard (scales = s * I^alpha folded into signs[] for 0 extra ops!)
        ("WhHad256(a=0.25) + IQ4_XS", dict(quant_kind="ggml", type_id=23, bpw=4.25, had_block=256, whiten_alpha=0.25, whiten_mode="shared", use_imatrix=True)),
        ("WhHad256(a=0.50) + IQ4_XS", dict(quant_kind="ggml", type_id=23, bpw=4.25, had_block=256, whiten_alpha=0.50, whiten_mode="shared", use_imatrix=True)),
        ("WhHad512(a=0.50) + IQ4_XS", dict(quant_kind="ggml", type_id=23, bpw=4.25, had_block=512, whiten_alpha=0.50, whiten_mode="shared", use_imatrix=True)),
        ("WhHad512(a=0.50) + Q4_K",   dict(quant_kind="ggml", type_id=12, bpw=4.50, had_block=512, whiten_alpha=0.50, whiten_mode="shared", use_imatrix=True)),
        ("WhHad512(exp0.5) + IQ4_XS", dict(quant_kind="ggml", type_id=23, bpw=4.25, had_block=512, whiten_alpha=0.50, whiten_mode="per_expert", use_imatrix=True)),

        # PolyStrata Native Trellis (ids 144..149) + experimental TQP8 (4.125 bpw)
        ("TQ2_T(144) + Had128",       dict(quant_kind="trellis", type_id=144, bpw=2.125, had_block=128, whiten_alpha=0.0, use_imatrix=False)),
        ("TQP5(147) + Had128",        dict(quant_kind="trellis", type_id=147, bpw=2.625, had_block=128, whiten_alpha=0.0, use_imatrix=False)),
        ("TQP6(148) + Had128",        dict(quant_kind="trellis", type_id=148, bpw=3.125, had_block=128, whiten_alpha=0.0, use_imatrix=False)),
        ("TQP7(149) plain (no Had)",  dict(quant_kind="trellis", type_id=149, bpw=3.625, had_block=0,   whiten_alpha=0.0, use_imatrix=False)),
        ("TQP7(149) + Had128",        dict(quant_kind="trellis", type_id=149, bpw=3.625, had_block=128, whiten_alpha=0.0, use_imatrix=False)),
        ("TQP7(149) + WhHad512(0.5)", dict(quant_kind="trellis", type_id=149, bpw=3.625, had_block=512, whiten_alpha=0.50, whiten_mode="shared", use_imatrix=False)),
        ("TQP8*(4.125) + Had128",     dict(quant_kind="trellis", type_id=150, bpw=4.125, had_block=128, whiten_alpha=0.0, use_imatrix=False)),
        ("TQP8*(4.125) + WhHad512",   dict(quant_kind="trellis", type_id=150, bpw=4.125, had_block=512, whiten_alpha=0.50, whiten_mode="shared", use_imatrix=False)),
    ]

    report: dict[str, Any] = {"layers": layers, "experts": expert_ids, "tensors": {}}

    for role in ("ffn_down_exps", "ffn_gate_exps", "ffn_up_exps"):
        print(f"\n==================== ROLE: {role} ====================")
        agg: dict[str, dict[str, list[float]]] = {name: {"w_snr": [], "a_snr": [], "w_rmse": [], "a_rmse": [], "ms": []} for name, _ in schemes}
        outlier_before: list[dict[str, float]] = []
        outlier_after128: list[dict[str, float]] = []
        outlier_after512: list[dict[str, float]] = []

        for l in layers:
            tname = f"blk.{l}.{role}.weight"
            w_exps, out_dim, in_dim = load_expert_slice_q8(lib, reader, tname, expert_ids)
            imp_exps, imp_shared = load_imatrix_variances(imat_reader, tname, expert_ids)

            # Weight outlier stats before & after Hadamard
            st0 = weight_stats(w_exps)
            rng = np.random.default_rng(20261205)
            s_vec = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=in_dim)
            w128 = w_exps.copy().reshape(-1, in_dim)
            hadamard_inplace(lib, w128, 128, s_vec)
            st128 = weight_stats(w128)
            w512 = w_exps.copy().reshape(-1, in_dim)
            hadamard_inplace(lib, w512, 512, s_vec)
            st512 = weight_stats(w512)
            outlier_before.append(st0)
            outlier_after128.append(st128)
            outlier_after512.append(st512)

            # Imap dynamic range
            imp_ratio = float(np.max(imp_shared) / max(float(np.median(imp_shared)), 1e-12))
            print(f"\n[{tname}] shape=[{len(expert_ids)}x{out_dim}x{in_dim}] imat max/med={imp_ratio:.1f}x")
            print(f"  Outliers: orig kurt={st0['kurtosis']} crest={st0['global_crest']} blk256={st0['blk256_crest_mean']} "
                  f"-> Had128 kurt={st128['kurtosis']} blk256={st128['blk256_crest_mean']} "
                  f"-> Had512 kurt={st512['kurtosis']} blk256={st512['blk256_crest_mean']}")

            layer_res = {}
            for name, kw in schemes:
                res = eval_scheme(lib, w_exps, imp_exps, imp_shared, **kw)
                layer_res[name] = res
                agg[name]["w_snr"].append(res["w_snr_db"])
                agg[name]["a_snr"].append(res["act_snr_db"])
                agg[name]["w_rmse"].append(res["w_rel_rmse_pct"])
                agg[name]["a_rmse"].append(res["act_rel_rmse_pct"])
                agg[name]["ms"].append(res["ms_per_expert"])
            report["tensors"][tname] = {"stats": {"orig": st0, "had128": st128, "had512": st512}, "imat_max_med": round(imp_ratio, 2), "schemes": layer_res}

        print(f"\n--- MEAN ACROSS LAYERS {layers} ({role}) ---")
        print(f"{'Scheme':28s} | {'bpw':>5s} | {'W-SNR':>7s} | {'Act-SNR':>7s} | {'Act-RMSE':>8s} | {'ms/exp':>7s}")
        print("-" * 78)
        summary = {}
        for name, kw in schemes:
            m_wsnr = float(np.mean(agg[name]["w_snr"]))
            m_asnr = float(np.mean(agg[name]["a_snr"]))
            m_armse = float(np.mean(agg[name]["a_rmse"]))
            m_ms = float(np.mean(agg[name]["ms"]))
            print(f"{name:28s} | {kw['bpw']:5.3f} | {m_wsnr:6.2f}d | {m_asnr:6.2f}d | {m_armse:7.3f}% | {m_ms:7.1f}")
            summary[name] = {
                "bpw": kw["bpw"],
                "mean_w_snr_db": round(m_wsnr, 3),
                "mean_act_snr_db": round(m_asnr, 3),
                "mean_act_rmse_pct": round(m_armse, 4),
                "mean_ms_per_expert": round(m_ms, 2),
            }
        report[f"summary_{role}"] = summary

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote full JSON report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

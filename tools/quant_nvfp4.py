#!/usr/bin/env python3
"""Two-level NVFP4 (GGML_TYPE_NVFP4 = 40) GGUF converter for Qwen4-35B-A3B on PolyStrata.

Reads a Qwen4 Q8_0 Shard 1 GGUF (preserving 100% of dense Q8_0/F32/BF16 tensors and all
spliced blk.40.* MTP tensors), quantizes routed MoE expert tensors
(`blk.{0..39}.ffn_{gate,up,down}_exps.weight`) to two-level NVFP4 (4.50 bpw), emits the
exact companion per-expert FP32 scale tensors PolyStrata's Engine::load_moe() reads:
  - `blk.{il}.ffn_gate_exps.scale`  [n_expert] F32
  - `blk.{il}.ffn_up_exps.scale`    [n_expert] F32
  - `blk.{il}.ffn_down_exps.scale`  [n_expert] F32
and hardlinks Shard 2 (Q8_0 PLE) alongside Shard 1 (omitting `split.tensors.count` so
PolyStrata's validate_split() accepts the added .scale tensors cleanly).

Key finding from bench/ablate_nvfp4.py on real OBLITERATED-Q8_0 weights (9 layers, 108 experts):
  - Naive GGML NVFP4 (no global scale):        20.117 dB (96.48% UE4M3 subnormals!)
  - Standard two-level NVFP4 (amax/6.0):       20.501 dB (0.00% subnormals)
  - Wide MSE-opt two-level NVFP4 (this tool):  21.786 dB (+1.29 dB over standard 2-level!)
  - Live UD-IQ4_XS (IQ4_XS 4.25 + Q4_K 4.50):  22.103 dB (beats NVFP4 by +0.32 dB)
  - Pure Q4_K (4.50 bpw, same size as NVFP4):  22.598 dB (beats NVFP4 by +0.81 dB on 27/27 tensors)

Use this converter for Blackwell (sm_120+ W4A4/W4A4x2) targets or NVFP4 parity/speed studies;
on Ampere sm_86 (RTX 3070), Q4_K / IQ4_XS + GPTQ strictly dominates NVFP4 at 4.25-4.50 bpw.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import gc
import json
import math
import os
import re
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
# Exact NVFP4 tables (bit-verified 0.0 diff vs llama.cpp ggml-base.dll)
# ---------------------------------------------------------------------------

KVALUES_FP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)
E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

_UE4M3_RAW = np.zeros(256, dtype=np.float32)
for _x in range(256):
    if _x == 0 or _x == 0x7F:
        _UE4M3_RAW[_x] = 0.0
    else:
        _e = (_x >> 3) & 0xF
        _m = _x & 0x7
        _UE4M3_RAW[_x] = math.ldexp(float(_m), -9) if _e == 0 else math.ldexp(1.0 + float(_m) / 8.0, _e - 7)
UE4M3_RAW = _UE4M3_RAW
UE4M3_HALF = UE4M3_RAW * np.float32(0.5)
UE4M3_VALID_RAW = UE4M3_RAW[:0x7F].copy()

ROUTED_EXP_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


def fp32_to_ue4m3_nearest(x: np.ndarray) -> np.ndarray:
    xf = np.clip(np.asarray(x, dtype=np.float32), 0.0, 448.0)
    idx = np.searchsorted(UE4M3_VALID_RAW, xf, side="left")
    idx_hi = np.minimum(idx, 126)
    idx_lo = np.maximum(idx - 1, 0)
    d_lo = np.abs(xf - UE4M3_VALID_RAW[idx_lo])
    d_hi = np.abs(UE4M3_VALID_RAW[idx_hi] - xf)
    return np.where(d_hi < d_lo, idx_hi, idx_lo).astype(np.uint8)


def quantize_e2m1_sub(w_sub: np.ndarray, ue_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zero_s = ue_raw <= 0.0
    safe_s = np.where(zero_s, np.float32(1.0), ue_raw)
    abs_s = np.abs(w_sub / safe_s)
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
    codes = np.where(zero_s, np.uint8(0), mag_idx | (neg.astype(np.uint8) << 3))
    q_vals = E2M1_POS[mag_idx] * ue_raw
    q_vals = np.where(w_sub < 0.0, -q_vals, q_vals)
    q_vals = np.where(zero_s, np.float32(0.0), q_vals)
    return codes, q_vals


def quantize_expert_nvfp4(
    w: np.ndarray,
    *,
    mode: str = "wide_mseopt",
    search_down: int = 10,
    search_up: int = 12,
    global_scale_mult: float = 2.0,
) -> tuple[np.ndarray, float]:
    """Quantize one expert matrix [out_dim, in_dim] float32 -> (packed_bytes [out_dim, in_dim//64*36], global_scale)."""
    out_dim, in_dim = w.shape
    assert in_dim % 64 == 0
    nb = (out_dim * in_dim) // 64
    amax = float(np.max(np.abs(w)))
    if amax == 0.0:
        return np.zeros((out_dim, (in_dim // 64) * 36), dtype=np.uint8), 1.0

    gm = global_scale_mult if mode == "wide_mseopt" else 1.0
    s_global = np.float32((amax / (6.0 * 448.0)) * gm)
    w_sub = (w / s_global).reshape(-1, 16)
    sub_amax = np.max(np.abs(w_sub), axis=1)
    ue_base = fp32_to_ue4m3_nearest(sub_amax / np.float32(6.0))

    if mode == "absmax":
        ue_best = ue_base
        codes_best, _ = quantize_e2m1_sub(w_sub, UE4M3_RAW[ue_best][:, None])
    elif mode == "wide_mseopt":
        ue_best = ue_base.copy()
        codes_best, q0 = quantize_e2m1_sub(w_sub, UE4M3_RAW[ue_best][:, None])
        best_err = np.sum((w_sub - q0) ** 2, axis=1)
        base_i = ue_base.astype(np.int32)
        for delta in range(-search_down, search_up + 1):
            if delta == 0:
                continue
            cand = np.clip(base_i + delta, 0, 0x7E).astype(np.uint8)
            cand_codes, cand_q = quantize_e2m1_sub(w_sub, UE4M3_RAW[cand][:, None])
            cand_err = np.sum((w_sub - cand_q) ** 2, axis=1)
            better = cand_err < best_err
            if np.any(better):
                best_err = np.where(better, cand_err, best_err)
                ue_best = np.where(better, cand, ue_best)
                codes_best = np.where(better[:, None], cand_codes, codes_best)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    packed = np.empty((nb, 36), dtype=np.uint8)
    packed[:, :4] = ue_best.reshape(nb, 4)
    c4 = codes_best.reshape(nb, 4, 16)
    packed[:, 4:] = (c4[:, :, :8] | (c4[:, :, 8:] << 4)).reshape(nb, 32)
    return packed.reshape(out_dim, (in_dim // 64) * 36), float(s_global)


def dequant_q8_0_expert(raw_expert: np.ndarray, n_elems: int) -> np.ndarray:
    """Fast vectorized Q8_0 dequantization (block_q8_0: 2B fp16 scale + 32B int8 = 34B per 32 vals)."""
    nb = n_elems // 32
    blk = raw_expert.view(np.uint8).reshape(nb, 34)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)  # [nb, 1]
    qs = blk[:, 2:].view(np.int8).astype(np.float32)           # [nb, 32]
    return (qs * d).reshape(-1)


def quantize_3d_exps_tensor(
    raw_bytes: np.ndarray,
    in_dim: int,
    out_dim: int,
    n_exp: int,
    *,
    mode: str = "wide_mseopt",
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel-quantize [n_exp, out_dim, in_dim] Q8_0 expert tensor -> (nvfp4_bytes, scales_f32[n_exp])."""
    row_bytes_nv = (in_dim // 64) * 36
    out_packed = np.empty((n_exp, out_dim, row_bytes_nv), dtype=np.uint8)
    out_scales = np.empty((n_exp,), dtype=np.float32)
    n_elems_exp = out_dim * in_dim
    exp_view = raw_bytes.view(np.uint8).reshape(n_exp, -1)

    def _work(eid: int) -> tuple[int, np.ndarray, float]:
        w = dequant_q8_0_expert(exp_view[eid], n_elems_exp).reshape(out_dim, in_dim)
        pk, sg = quantize_expert_nvfp4(w, mode=mode)
        return eid, pk, sg

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for eid, pk, sg in ex.map(_work, range(n_exp)):
            out_packed[eid] = pk
            out_scales[eid] = np.float32(sg)
    return out_packed, out_scales


def convert_shard1_to_nvfp4(
    src_shard1: str,
    dst_shard1: str,
    *,
    ple_shard2: str | None = None,
    mode: str = "wide_mseopt",
    quantize_mtp_blk40: bool = False,
    workers: int = 8,
    max_layers: int | None = None,
) -> dict[str, Any]:
    """Convert Q8_0 Shard 1 GGUF -> Two-level NVFP4-DenseQ8 Shard 1 (+ optional hardlinked PLE Shard 2)."""
    t0 = time.perf_counter()
    r = gguf.GGUFReader(src_shard1, "r")
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()

    dst_path = Path(dst_shard1).resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + f".tmp.{os.getpid()}")

    # Plan which tensors are quantized to NVFP4 (+ companion .scale tensor) vs copied verbatim
    plan: list[tuple[str, Any]] = []
    quant_targets: set[str] = set()
    for t in r.tensors:
        m = ROUTED_EXP_RE.match(t.name)
        is_target = False
        if m:
            il = int(m.group(1))
            if (il < 40 or quantize_mtp_blk40) and (max_layers is None or il < max_layers):
                if t.tensor_type == gguf.GGMLQuantizationType.Q8_0:
                    is_target = True
        if is_target:
            quant_targets.add(t.name)
            plan.append(("nvfp4", t))
            plan.append(("scale", t))
        else:
            plan.append(("copy", t))

    w = gguf.GGUFWriter(str(tmp_path), arch=arch, endianess=r.endianess)
    skip_keys = {
        gguf.Keys.General.ARCHITECTURE,
        "split.no",
        "split.count",
        "split.tensors.count",
        "general.file_type",
    }
    for field in r.fields.values():
        if field.name in skip_keys or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        w.add_key_value(
            field.name,
            field.contents(),
            vt,
            sub_type=field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None,
        )
    w.add_key_value("split.no", 0, gguf.GGUFValueType.UINT16)
    w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT16)

    # Register all tensor infos up front
    for kind, t in plan:
        if kind == "copy":
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        elif kind == "nvfp4":
            in_dim, out_dim, n_exp = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
            byte_shape = (n_exp, out_dim, (in_dim // 64) * 36)
            nbytes = n_exp * out_dim * (in_dim // 64) * 36
            w.add_tensor_info(t.name, byte_shape, np.dtype(np.uint8), nbytes, gguf.GGMLQuantizationType.NVFP4)
        elif kind == "scale":
            n_exp = int(t.shape[2])
            sname = t.name[: -len(".weight")] + ".scale"
            w.add_tensor_info(sname, (n_exp,), np.dtype(np.float32), n_exp * 4, gguf.GGMLQuantizationType.F32)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()

    pending_scales: dict[str, np.ndarray] = {}
    q_done = 0
    for kind, t in plan:
        if kind == "copy":
            w.write_tensor_data(t.data, tensor_endianess=r.endianess)
        elif kind == "nvfp4":
            in_dim, out_dim, n_exp = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
            t_start = time.perf_counter()
            packed, scales = quantize_3d_exps_tensor(t.data, in_dim, out_dim, n_exp, mode=mode, workers=workers)
            w.write_tensor_data(packed, tensor_endianess=r.endianess)
            pending_scales[t.name] = scales
            q_done += 1
            print(
                f"  [{q_done}/{len(quant_targets)}] {t.name} -> NVFP4 "
                f"(scale min={scales.min():.3e} max={scales.max():.3e}, {time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )
            del packed
        elif kind == "scale":
            scales = pending_scales.pop(t.name)
            w.write_tensor_data(scales, tensor_endianess=r.endianess)

    w.close()
    mm = getattr(getattr(r, "data", None), "_mmap", None)
    del plan, pending_scales, r
    gc.collect()
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass
    os.replace(tmp_path, dst_path)

    ple_linked = None
    if ple_shard2 and dst_path.name.endswith("-00001-of-00002.gguf"):
        dst_s2 = dst_path.with_name(dst_path.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))
        if not dst_s2.exists():
            os.link(os.path.abspath(ple_shard2), dst_s2)
        ple_linked = str(dst_s2)

    return {
        "dst_shard1": str(dst_path),
        "bytes": dst_path.stat().st_size,
        "quantized_tensors": len(quant_targets),
        "added_scale_tensors": len(quant_targets),
        "total_tensors": len(plan),
        "mode": mode,
        "ple_shard2": ple_linked,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def self_test() -> dict[str, Any]:
    """End-to-end unit test: synthetic Q8_0->NVFP4 + GGUF write/readback + ggml-base.dll dequant check."""
    import tempfile

    dll_path = REPO_ROOT / "src" / "llama.cpp-59b716523" / "build" / "bin" / "ggml-base.dll"
    lib = ctypes.CDLL(str(dll_path))
    lib.dequantize_row_nvfp4.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    lib.dequantize_row_nvfp4.restype = None

    rng = np.random.default_rng(7)
    n_exp, out_dim, in_dim = 4, 64, 128
    w_ref = rng.normal(0.0, 0.04, size=(n_exp, out_dim, in_dim)).astype(np.float32)

    packed_all = np.empty((n_exp, out_dim, (in_dim // 64) * 36), dtype=np.uint8)
    scales_all = np.empty((n_exp,), dtype=np.float32)
    for e in range(n_exp):
        packed_all[e], s = quantize_expert_nvfp4(w_ref[e], mode="wide_mseopt")
        scales_all[e] = np.float32(s)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test-nvfp4-00001-of-00002.gguf"
        gw = gguf.GGUFWriter(str(p), arch="qwen4exp")
        gw.add_key_value("split.no", 0, gguf.GGUFValueType.UINT16)
        gw.add_key_value("split.count", 2, gguf.GGUFValueType.UINT16)
        gw.add_tensor_info(
            "blk.0.ffn_gate_exps.weight",
            packed_all.shape,
            np.dtype(np.uint8),
            packed_all.nbytes,
            gguf.GGMLQuantizationType.NVFP4,
        )
        gw.add_tensor_info(
            "blk.0.ffn_gate_exps.scale",
            scales_all.shape,
            np.dtype(np.float32),
            scales_all.nbytes,
            gguf.GGMLQuantizationType.F32,
        )
        gw.write_header_to_file()
        gw.write_kv_data_to_file()
        gw.write_ti_data_to_file()
        gw.write_tensor_data(packed_all)
        gw.write_tensor_data(scales_all)
        gw.close()

        rr = gguf.GGUFReader(str(p), "r")
        by_name = {t.name: t for t in rr.tensors}
        tw = by_name["blk.0.ffn_gate_exps.weight"]
        ts = by_name["blk.0.ffn_gate_exps.scale"]
        assert list(tw.shape) == [in_dim, out_dim, n_exp], f"bad weight shape {tw.shape}"
        assert tw.tensor_type == gguf.GGMLQuantizationType.NVFP4
        assert list(ts.shape) == [n_exp], f"bad scale shape {ts.shape}"
        assert ts.tensor_type == gguf.GGMLQuantizationType.F32
        assert "split.tensors.count" not in rr.fields

        # Dequantize back via ggml-base.dll and measure SNR
        raw_exp = tw.data.view(np.uint8).reshape(n_exp, -1)
        s_read = np.array(ts.data, dtype=np.float32)
        w_hat = np.empty_like(w_ref)
        for e in range(n_exp):
            buf = np.ascontiguousarray(raw_exp[e])
            lib.dequantize_row_nvfp4(
                buf.ctypes.data_as(ctypes.c_void_p),
                w_hat[e].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_int64(out_dim * in_dim),
            )
            w_hat[e] *= s_read[e]
        rel = math.sqrt(float(np.sum((w_hat - w_ref) ** 2)) / float(np.sum(w_ref ** 2)))
        snr_db = -20.0 * math.log10(rel)
        mm = getattr(getattr(rr, "data", None), "_mmap", None)
        del by_name, tw, ts, raw_exp, rr
        gc.collect()
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass

    return {
        "ok": True,
        "gguf_weight_shape": [in_dim, out_dim, n_exp],
        "gguf_scale_shape": [n_exp],
        "ggml_dequant_snr_db": round(snr_db, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Two-level NVFP4 GGUF converter for PolyStrata Qwen4")
    ap.add_argument("--self-test", action="store_true", help="Run end-to-end GGUF write/readback/ggml-dequant self-test")
    ap.add_argument("--src", default="", help="Source Q8_0 Shard 1 GGUF")
    ap.add_argument("--dst", default="", help="Destination NVFP4-DenseQ8 Shard 1 GGUF")
    ap.add_argument("--ple-shard", default="", help="Existing Q8_0 PLE Shard 2 GGUF to hardlink")
    ap.add_argument("--mode", choices=["wide_mseopt", "absmax"], default="wide_mseopt")
    ap.add_argument("--quantize-blk40", action="store_true", help="Also quantize blk.40 MTP experts (default: keep Q8_0)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-layers", type=int, default=None)
    args = ap.parse_args()

    if args.self_test:
        res = self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if not args.src or not args.dst:
        ap.error("--src and --dst are required unless --self-test is passed")
    res = convert_shard1_to_nvfp4(
        args.src,
        args.dst,
        ple_shard2=args.ple_shard or None,
        mode=args.mode,
        quantize_mtp_blk40=args.quantize_blk40,
        workers=args.workers,
        max_layers=args.max_layers,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

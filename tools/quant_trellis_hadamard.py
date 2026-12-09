#!/usr/bin/env python3
"""Quantize Qwen4-35B-A3B OBLITERATED-Q8_0 Shard 1 with Cauchy-Schwarz Activation-Whitened
Block-Hadamard (CSHad256) + uniform (Q4_K / IQ4_XS) or per-tensor DP bit allocation
(IQ4_XS / Q4_K / Q5_K / Q6_K / lossless Q8_0 passthrough) on routed MoE experts, keeping
100% of dense/MTP-dense/router/hc tensors at exact lossless Q8_0 / F32 / BF16 passthrough,
and hardlinking the 20.3 GiB Q8_0 PLE Shard 2 (zero extra disk).

Supported modes:
  - cshad-q4k   : 100% dense Q8_0, gate/up exps CSHad256(I^0.25/W^0.25)+Q4_K, down exps Q4_K+imat
  - cshad-iq4xs : 100% dense Q8_0, gate/up exps CSHad256(I^0.25/W^0.25)+IQ4_XS, down exps IQ4_XS+imat
  - cshad-dp    : 100% dense Q8_0, blk.0..39 gate/up exps CSHad256 + per-tensor DP types (--dp-plan)
  - q4k         : 100% dense Q8_0, all routed exps Q4_K+imat (unrotated control)
  - iq4xs       : 100% dense Q8_0, all routed exps IQ4_XS+imat (unrotated control)
  - dp          : 100% dense Q8_0, per-tensor DP types (--dp-plan, unrotated control)

Writes standard prism.hadamard.* GGUF metadata (version=1, block_size=256,
transform='normalized-sylvester-walsh-hadamard', axis='input-last-dimension',
sign_mode='per_layer_scale', weight_names=[...], and prism.hadamard.layer_scales.<il> = float32[2048] = 1/d_k).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import re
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

TYPE_INFO = {
    "q4_k":   (12, gguf.GGMLQuantizationType.Q4_K,   256, 144),
    "iq4_xs": (23, gguf.GGMLQuantizationType.IQ4_XS, 256, 136),
    "q5_k":   (13, gguf.GGMLQuantizationType.Q5_K,   256, 176),
    "q6_k":   (14, gguf.GGMLQuantizationType.Q6_K,   256, 210),
}

EXP_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_exps|ffn_up_exps|ffn_down_exps)\.weight$")


def load_core_lib(so_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(so_path)
    u8_ptr = ctypes.POINTER(ctypes.c_uint8)
    f_ptr = ctypes.POINTER(ctypes.c_float)

    lib.ablate_quantize_q8_experts.argtypes = [
        u8_ptr, u8_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, f_ptr, f_ptr,
    ]
    lib.ablate_quantize_q8_experts.restype = ctypes.c_size_t

    lib.ablate_q8_col_rms.argtypes = [u8_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, f_ptr]
    lib.ablate_q8_col_rms.restype = None
    return lib


def fptr(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def u8ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def load_imatrix_map(imat_path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Map tensor_name -> (per_exp [n_exp, in_dim] f32, shared [in_dim] f32)."""
    r = gguf.GGUFReader(imat_path, "r")
    by_name = {t.name: t for t in r.tensors}
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, t_sum2 in by_name.items():
        if not name.endswith(".in_sum2"):
            continue
        base = name[:-8]
        t_cnt = by_name.get(f"{base}.counts")
        if t_cnt is None or not EXP_RE.match(base):
            continue
        sum2 = np.array(t_sum2.data, dtype=np.float64)
        cnt = np.array(t_cnt.data, dtype=np.float64).reshape(-1, 1)
        per_exp = np.ascontiguousarray(sum2 / np.maximum(cnt, 1.0), dtype=np.float32)
        shared = np.ascontiguousarray(sum2.sum(axis=0) / np.maximum(cnt.sum(), 1.0), dtype=np.float32)
        out[base] = (per_exp, shared)
    return out


def compute_layer_cshad_scales(
    lib: ctypes.CDLL,
    tensors_by_name: dict[str, Any],
    imat_map: dict[str, tuple[np.ndarray, np.ndarray]],
    n_layers: int,
    alpha: float,
    beta: float,
    clip_min: float,
    clip_max: float,
    seed: int,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute per-layer forward d_vec (for weight fold) and inv_d_vec (for runtime activation)."""
    rng = np.random.default_rng(seed)
    d_fwd: dict[int, np.ndarray] = {}
    d_inv: dict[int, np.ndarray] = {}
    for il in range(n_layers):
        g_name = f"blk.{il}.ffn_gate_exps.weight"
        u_name = f"blk.{il}.ffn_up_exps.weight"
        tg = tensors_by_name.get(g_name)
        tu = tensors_by_name.get(u_name)
        if tg is None or tu is None:
            continue
        in_dim, out_dim, n_exp = int(tg.shape[0]), int(tg.shape[1]), int(tg.shape[2])
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=in_dim)
        if alpha > 0.0 or beta > 0.0:
            _, imp_g = imat_map[g_name]
            _, imp_u = imat_map[u_name]
            imp_shared = 0.5 * (imp_g.astype(np.float64) + imp_u.astype(np.float64))
            imp_n = np.maximum(imp_shared, 1e-12)
            imp_n = imp_n / np.exp(np.mean(np.log(imp_n)))

            rms_g = np.empty(in_dim, dtype=np.float32)
            rms_u = np.empty(in_dim, dtype=np.float32)
            g_raw = np.ascontiguousarray(tg.data.view(np.uint8))
            u_raw = np.ascontiguousarray(tu.data.view(np.uint8))
            lib.ablate_q8_col_rms(u8ptr(g_raw), n_exp, out_dim, in_dim, fptr(rms_g))
            lib.ablate_q8_col_rms(u8ptr(u_raw), n_exp, out_dim, in_dim, fptr(rms_u))
            w_rms = np.sqrt(0.5 * (rms_g.astype(np.float64) ** 2 + rms_u.astype(np.float64) ** 2) + 1e-12)
            w_n = w_rms / np.exp(np.mean(np.log(w_rms)))

            mag = (imp_n ** alpha) / (w_n ** beta)
            mag = np.clip(mag, clip_min, clip_max).astype(np.float32)
            dv = np.ascontiguousarray(signs * mag, dtype=np.float32)
        else:
            dv = np.ascontiguousarray(signs, dtype=np.float32)
        d_fwd[il] = dv
        d_inv[il] = np.ascontiguousarray(1.0 / dv, dtype=np.float32)
    return d_fwd, d_inv


def load_dp_plan(plan_path: str, budget_key: str) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Load per-tensor routed-expert types from an OBLITERATUS DP quant plan JSON."""
    raw = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    plans = raw.get("plans")
    if not isinstance(plans, dict) or not plans:
        raise ValueError(f"DP plan {plan_path} has no 'plans' mapping")

    resolved_key = budget_key
    budget_obj = plans.get(budget_key)
    if budget_obj is None:
        for k, v in plans.items():
            if isinstance(v, dict) and v.get("budget_id") == budget_key:
                resolved_key = k
                budget_obj = v
                break
    if not isinstance(budget_obj, dict):
        avail = ", ".join(sorted(plans.keys()))
        raise ValueError(f"Budget '{budget_key}' not found in {plan_path} (available: {avail})")

    by_type = budget_obj.get("routed_experts_by_type")
    if not isinstance(by_type, dict) or not by_type:
        raise ValueError(f"Budget '{resolved_key}' in {plan_path} has no 'routed_experts_by_type'")

    dp_map: dict[str, str] = {}
    for qtype_raw, names in by_type.items():
        qtype = str(qtype_raw).strip().lower()
        if qtype != "q8_0" and qtype not in TYPE_INFO:
            raise ValueError(f"Unsupported DP quant type '{qtype_raw}' in budget '{resolved_key}'")
        for name in names:
            if name in dp_map:
                raise ValueError(f"Duplicate tensor '{name}' in DP budget '{resolved_key}'")
            dp_map[name] = qtype
    return resolved_key, dp_map, budget_obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Input Q8_0 Shard 1 GGUF")
    ap.add_argument("--dst", required=True, help="Output Shard 1 GGUF (...-00001-of-00002.gguf)")
    ap.add_argument("--imatrix", required=True, help="Imatrix GGUF")
    ap.add_argument("--so", required=True, help="Compiled trellis_ablate.so")
    ap.add_argument("--ple-shard2", default="", help="Existing Q8_0 PLE Shard 2 to hardlink as 00002-of-00002")
    ap.add_argument(
        "--mode",
        choices=["cshad-q4k", "cshad-iq4xs", "cshad-dp", "q4k", "iq4xs", "dp"],
        default="cshad-q4k",
    )
    ap.add_argument("--dp-plan", default="", help="OBLITERATUS DP bit-allocation JSON (enables per-tensor expert types)")
    ap.add_argument("--budget", default="budget_a", help="Budget key or budget_id inside --dp-plan (default: budget_a)")
    ap.add_argument("--had-block", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=0.25, help="Imatrix exponent for CSHad")
    ap.add_argument("--beta", type=float, default=0.25, help="Weight col-RMS exponent for CSHad")
    ap.add_argument("--n-layers", type=int, default=40, help="Trunk layer count for CSHad folding (excludes blk.40 MTP)")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--meta-out", default="", help="Optional JSON summary path")
    args = ap.parse_args()

    t_start = time.perf_counter()
    dp_budget_key = ""
    dp_map: dict[str, str] | None = None
    dp_budget_obj: dict[str, Any] | None = None
    if args.dp_plan:
        dp_budget_key, dp_map, dp_budget_obj = load_dp_plan(args.dp_plan, args.budget)
        use_had = args.mode.startswith("cshad")
        eff_mode = "cshad-dp" if use_had else "dp"
        uniform_qname = ""
    else:
        if args.mode in ("cshad-dp", "dp"):
            raise ValueError(f"--mode {args.mode} requires --dp-plan <plan_json>")
        use_had = args.mode.startswith("cshad-")
        eff_mode = args.mode
        uniform_qname = "q4_k" if args.mode.endswith("q4k") else "iq4_xs"

    lib = load_core_lib(args.so)
    print(f"[{eff_mode}] Loading imatrix from {args.imatrix}...", flush=True)
    imat_map = load_imatrix_map(args.imatrix)
    print(f"Loaded {len(imat_map)} routed-expert imatrix entries in {time.perf_counter() - t_start:.1f}s", flush=True)

    r = gguf.GGUFReader(args.src, "r")
    tensors_by_name = {t.name: t for t in r.tensors}
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()

    if dp_map is not None:
        missing = sorted(name for name in dp_map if name not in tensors_by_name)
        if missing:
            raise ValueError(f"DP plan references {len(missing)} tensor(s) absent from {args.src}: {missing[:5]}")

    # Build per-tensor action plan before writing GGUF headers/metadata so prism.hadamard matches folded weights exactly.
    # Each entry: (tensor, action in {"copy", "quant", "quant_had"}, layer_idx_or_none, target_qname)
    plan: list[tuple[Any, str, int | None, str]] = []
    routed_type_counts: dict[str, int] = {}
    folded_by_type: dict[str, int] = {}
    all_type_counts: dict[str, int] = {}
    routed_q8_passthrough = 0

    for t in r.tensors:
        m = EXP_RE.match(t.name)
        if dp_map is not None:
            target_q = dp_map.get(t.name)
            if target_q is not None:
                qlabel = target_q.upper()
                routed_type_counts[qlabel] = routed_type_counts.get(qlabel, 0) + 1
                if target_q == "q8_0":
                    assert t.tensor_type == gguf.GGMLQuantizationType.Q8_0, (
                        f"Expected lossless Q8_0 source for {t.name}, got {t.tensor_type.name}"
                    )
                    plan.append((t, "copy", None, "q8_0"))
                    routed_q8_passthrough += 1
                    all_type_counts[t.tensor_type.name] = all_type_counts.get(t.tensor_type.name, 0) + 1
                else:
                    il = int(m.group(1)) if m else None
                    role = m.group(2) if m else ""
                    do_had = use_had and (il is not None) and (il < args.n_layers) and (role in ("ffn_gate_exps", "ffn_up_exps"))
                    action = "quant_had" if do_had else "quant"
                    plan.append((t, action, il, target_q))
                    if do_had:
                        folded_by_type[qlabel] = folded_by_type.get(qlabel, 0) + 1
                    all_type_counts[qlabel] = all_type_counts.get(qlabel, 0) + 1
            else:
                plan.append((t, "copy", None, t.tensor_type.name.lower()))
                all_type_counts[t.tensor_type.name] = all_type_counts.get(t.tensor_type.name, 0) + 1
        else:
            if m and int(m.group(1)) < args.n_layers:
                il = int(m.group(1))
                role = m.group(2)
                do_had = use_had and role in ("ffn_gate_exps", "ffn_up_exps")
                action = "quant_had" if do_had else "quant"
                qlabel = uniform_qname.upper()
                plan.append((t, action, il, uniform_qname))
                routed_type_counts[qlabel] = routed_type_counts.get(qlabel, 0) + 1
                if do_had:
                    folded_by_type[qlabel] = folded_by_type.get(qlabel, 0) + 1
                all_type_counts[qlabel] = all_type_counts.get(qlabel, 0) + 1
            else:
                plan.append((t, "copy", None, t.tensor_type.name.lower()))
                all_type_counts[t.tensor_type.name] = all_type_counts.get(t.tensor_type.name, 0) + 1

    folded_names = [t.name for (t, action, _il, _q) in plan if action == "quant_had"]
    folded_layers = sorted({il for (_t, action, il, _q) in plan if action == "quant_had" and il is not None})

    d_fwd: dict[int, np.ndarray] = {}
    d_inv: dict[int, np.ndarray] = {}
    if use_had and folded_names:
        t_sc = time.perf_counter()
        print(f"Computing per-layer CSHad{args.had_block} scales (alpha={args.alpha}, beta={args.beta})...", flush=True)
        d_fwd, d_inv = compute_layer_cshad_scales(
            lib, tensors_by_name, imat_map, args.n_layers,
            args.alpha, args.beta, 0.2, 5.0, args.seed,
        )
        print(
            f"Computed {len(d_fwd)} layer scale vectors ({len(folded_names)} folded tensors across "
            f"{len(folded_layers)} layers) in {time.perf_counter() - t_sc:.1f}s",
            flush=True,
        )

    total_to_quant = sum(1 for (_t, action, _il, _q) in plan if action != "copy")
    if dp_map is not None:
        print(
            f"DP plan '{dp_budget_key}': routed={routed_type_counts}, folded={folded_by_type}, "
            f"to_quant={total_to_quant}, passthrough_q8_routed={routed_q8_passthrough}",
            flush=True,
        )

    # Plan output tensor info
    tmp_dst = f"{args.dst}.tmp.{os.getpid()}"
    w = gguf.GGUFWriter(tmp_dst, arch=arch, endianess=r.endianess)
    skip_keys = {
        gguf.Keys.General.ARCHITECTURE,
        "split.no",
        "split.count",
        "split.tensors.count",
        "general.quantization_version",
        "general.file_type",
    }
    for field in r.fields.values():
        if field.name in skip_keys or field.name.startswith("GGUF.") or field.name.startswith("prism.hadamard."):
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
    w.add_key_value("split.tensors.count", len(r.tensors) + 1, gguf.GGUFValueType.INT32)

    if use_had and folded_names:
        w.add_key_value("prism.hadamard.version", 1, gguf.GGUFValueType.UINT32)
        w.add_key_value("prism.hadamard.block_size", int(args.had_block), gguf.GGUFValueType.UINT32)
        w.add_key_value("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard", gguf.GGUFValueType.STRING)
        w.add_key_value("prism.hadamard.axis", "input-last-dimension", gguf.GGUFValueType.STRING)
        w.add_key_value("prism.hadamard.sign_mode", "per_layer_scale", gguf.GGUFValueType.STRING)
        w.add_key_value("prism.hadamard.weight_names", folded_names, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.STRING)
        for il in folded_layers:
            w.add_key_value(
                f"prism.hadamard.layer_scales.{il}",
                d_inv[il].tolist(),
                gguf.GGUFValueType.ARRAY,
                sub_type=gguf.GGUFValueType.FLOAT32,
            )

    # Register tensor infos
    for t, action, _il, target_q in plan:
        if action == "copy":
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        else:
            _dst_type_id, dst_qtype, blck_elems, blck_bytes = TYPE_INFO[target_q]
            in_dim, out_dim, n_exp = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
            row_bytes = (in_dim // blck_elems) * blck_bytes
            nbytes = n_exp * out_dim * row_bytes
            # When tensor_dtype is np.uint8, gguf.add_tensor_info converts byte-shape (n_exp, out_dim, row_bytes)
            # into logical tensor shape via quant_shape_from_byte_shape(..., raw_dtype).
            np_byte_shape = (n_exp, out_dim, row_bytes)
            w.add_tensor_info(t.name, np_byte_shape, np.dtype(np.uint8), nbytes, dst_qtype)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()

    n_quant = 0
    n_copy = 0
    total_bytes = 0
    t_q0 = time.perf_counter()

    for t, action, il, target_q in plan:
        if action == "copy":
            w.write_tensor_data(t.data, tensor_endianess=r.endianess)
            total_bytes += int(t.data.nbytes)
            n_copy += 1
        else:
            dst_type_id, _dst_qtype, blck_elems, blck_bytes = TYPE_INFO[target_q]
            in_dim, out_dim, n_exp = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
            row_bytes = (in_dim // blck_elems) * blck_bytes
            nbytes = n_exp * out_dim * row_bytes
            dst_buf = np.empty(nbytes, dtype=np.uint8)
            src_raw = np.ascontiguousarray(t.data.view(np.uint8))
            imp_pair = imat_map.get(t.name)
            imp_exp = np.ascontiguousarray(imp_pair[0], dtype=np.float32) if imp_pair is not None else None
            dv = d_fwd[il] if (action == "quant_had" and il is not None) else None
            hb = args.had_block if action == "quant_had" else 0
            written = lib.ablate_quantize_q8_experts(
                u8ptr(src_raw), u8ptr(dst_buf),
                n_exp, out_dim, in_dim,
                dst_type_id, hb, fptr(dv), fptr(imp_exp),
            )
            assert int(written) == nbytes, f"size mismatch: {written} != {nbytes}"
            w.write_tensor_data(dst_buf, tensor_endianess=r.endianess)
            total_bytes += nbytes
            n_quant += 1
            if n_quant % 12 == 0 or n_quant == 1 or n_quant == total_to_quant:
                elapsed = time.perf_counter() - t_q0
                print(
                    f"  [{n_quant:3d}/{total_to_quant}] {t.name:34s} ({action:9s} -> {target_q.upper():6s}) "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )
            del dst_buf, src_raw

    w.close()
    os.replace(tmp_dst, args.dst)

    shard2_dst = ""
    if args.ple_shard2:
        shard2_dst = args.dst.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
        if shard2_dst != args.dst:
            if os.path.exists(shard2_dst):
                os.unlink(shard2_dst)
            os.link(args.ple_shard2, shard2_dst)
            print(f"Hardlinked PLE Shard 2 -> {shard2_dst}", flush=True)

    elapsed_all = time.perf_counter() - t_start
    out_bytes = os.path.getsize(args.dst)
    summary = {
        "mode": eff_mode,
        "quant": f"DP:{dp_budget_key}" if dp_map is not None else uniform_qname.upper(),
        "dp_plan": args.dp_plan if dp_map is not None else None,
        "dp_budget": dp_budget_key if dp_map is not None else None,
        "dp_budget_id": dp_budget_obj.get("budget_id") if dp_budget_obj is not None else None,
        "had_block": args.had_block if (use_had and folded_names) else 0,
        "alpha": args.alpha if (use_had and folded_names) else 0.0,
        "beta": args.beta if (use_had and folded_names) else 0.0,
        "folded_tensors": len(folded_names),
        "folded_by_type": folded_by_type,
        "routed_type_counts": routed_type_counts,
        "all_tensor_type_counts": all_type_counts,
        "routed_q8_passthrough": routed_q8_passthrough,
        "quantized_tensors": n_quant,
        "copied_tensors": n_copy,
        "shard1_path": args.dst,
        "shard1_bytes": out_bytes,
        "shard1_gib": round(out_bytes / (1024 ** 3), 3),
        "shard2_path": shard2_dst,
        "elapsed_s": round(elapsed_all, 2),
    }
    print(f"DONE in {elapsed_all:.1f}s -> {args.dst} ({summary['shard1_gib']} GiB)", flush=True)
    if args.meta_out:
        Path(args.meta_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

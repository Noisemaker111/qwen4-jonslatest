#!/usr/bin/env python3
"""Physics-first GGUF memory, VRAM/RAM fit, and throughput budget calculator.

Reads real GGUF tensor headers (single-file or multi-shard) so hardware decisions
never rely on mental arithmetic (such as counting an unpinned 20.3 GiB PLE n-gram
table as pinned RAM, or underestimating VRAM reclaimed by dropping MTP under DFlash2).

Usage:
  python tools/memory_budget.py <model.gguf> [--vram-gib 8.0] [--ram-usable-gib 48.0] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Approximate bits-per-weight for GGML quant types (used when computing tensor byte sizes).
try:
    import gguf  # type: ignore
except ImportError as exc:
    raise SystemExit(f"gguf python package required: {exc}")


def _shard_paths(path: Path) -> list[Path]:
    """Return all GGUF shards if `path` is shard 1 of N, else `[path]`."""
    name = path.name
    if "-00001-of-" in name:
        prefix, suffix = name.split("-00001-of-", 1)
        total_str = suffix.split(".", 1)[0]
        if total_str.isdigit():
            total = int(total_str)
            found = [
                path.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf"
                for i in range(1, total + 1)
            ]
            existing = [p for p in found if p.is_file()]
            if existing:
                return existing
    return [path]


def _classify_tensor(name: str) -> str:
    if "per_layer_token_embd" in name or "per_layer_model_proj" in name and "embd" in name:
        return "ple"
    if name.startswith("blk.40.") or ".mtp." in name or name.startswith("mtp."):
        return "mtp"
    if "_exps." in name or "ffn_gate_exps" in name or "ffn_up_exps" in name or "ffn_down_exps" in name:
        return "routed_moe"
    return "dense"


def analyze_gguf(
    model_path: Path,
    *,
    vram_gib: float = 8.0,
    vram_reserve_gib: float = 1.35,
    ram_usable_gib: float = 48.0,
    ddr_bw_gbs: float = 45.0,
    vram_bw_gbs: float = 448.0,
    active_experts: int = 8,
    total_experts: int = 256,
) -> dict[str, Any]:
    shards = _shard_paths(model_path)
    cat_bytes: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()
    moe_qtypes: Counter[str] = Counter()
    ple_qtypes: Counter[str] = Counter()

    for sp in shards:
        reader = gguf.GGUFReader(str(sp), mode="r")
        for t in reader.tensors:
            nbytes = int(t.n_bytes)
            cat = _classify_tensor(t.name)
            cat_bytes[cat] += nbytes
            cat_counts[cat] += 1
            qname = t.tensor_type.name if hasattr(t.tensor_type, "name") else str(t.tensor_type)
            if cat == "routed_moe":
                moe_qtypes[qname] += 1
            elif cat == "ple":
                ple_qtypes[qname] += 1

    gib = 1024 ** 3
    dense_g = cat_bytes["dense"] / gib
    mtp_g = cat_bytes["mtp"] / gib
    moe_g = cat_bytes["routed_moe"] / gib
    ple_g = cat_bytes["ple"] / gib
    core_no_ple_g = dense_g + mtp_g + moe_g
    total_g = core_no_ple_g + ple_g

    # Active routed MoE bytes per token (top-k of total_experts)
    active_moe_g = moe_g * (active_experts / float(total_experts))

    def _vram_model(include_mtp: bool, dflash2_gib: float = 0.0) -> dict[str, Any]:
        # Dense weights + KV/workspace reserve + optional MTP or DFlash2
        # Note: PolyStrata pins attention/dense/shexp (~dense_g) on GPU; if dense_g > usable VRAM, experts drop to 0.
        usable_vram = max(0.0, vram_gib - vram_reserve_gib - (mtp_g if include_mtp else 0.0) - dflash2_gib)
        # On Qwen4-35B-A3B, embeddings (token_embd ~0.6-1.0G) can stay in RAM/CPU while active dense layers (~2.2G) live on GPU.
        # Approximate resident GPU dense footprint as min(dense_g, 2.35 GiB) when embeddings stay on CPU.
        gpu_dense_g = min(dense_g, 2.35)
        avail_for_experts_g = max(0.0, usable_vram - gpu_dense_g)
        moe_vram_frac = min(1.0, avail_for_experts_g / moe_g) if moe_g > 0 else 1.0
        # Because routing is Zipf-skewed, hot expert cache hit rate exceeds raw fraction (~sqrt or empirical +15-20pp).
        # Report both uniform fraction and conservative Zipf hit estimate.
        zipf_hit = min(0.95, moe_vram_frac ** 0.65) if moe_vram_frac > 0 else 0.0
        cpu_miss_frac = 1.0 - zipf_hit
        cpu_bytes_per_tok_gb = (active_moe_g * (1024 ** 3) / 1e9) * cpu_miss_frac
        vram_bytes_per_tok_gb = ((gpu_dense_g + active_moe_g * zipf_hit) * (1024 ** 3) / 1e9)

        # Single-token DDR4 ceiling vs GPU ceiling
        t_cpu_b1 = cpu_bytes_per_tok_gb / ddr_bw_gbs if cpu_bytes_per_tok_gb > 0 else 0.0
        t_gpu_b1 = vram_bytes_per_tok_gb / vram_bw_gbs
        # Overlapped CPU/GPU ceiling (bounded by max + small sync overhead)
        ceil_b1 = 1.0 / max(t_cpu_b1, t_gpu_b1, 1e-4)

        # Batch-8 speculative verification (DFlash2 ~5.57 accepted tokens per step):
        # 8 draft tokens touch more unique experts (~3.2x union factor at top-8/256), read once from RAM,
        # amortized over 5.57 accepted tokens (~1.74x fewer RAM bytes per accepted token vs batch-1, plus overlap).
        union_factor = 3.2
        accepted_per_step = 5.57
        t_cpu_b8 = (cpu_bytes_per_tok_gb * union_factor) / ddr_bw_gbs if cpu_bytes_per_tok_gb > 0 else 0.0
        t_gpu_b8 = (vram_bytes_per_tok_gb * 1.45) / vram_bw_gbs + 0.004  # ~4ms DFlash2 draft + kernel launch
        ceil_b8 = accepted_per_step / max(t_cpu_b8, t_gpu_b8, 1e-4)

        return {
            "include_mtp": include_mtp,
            "dflash2_gib": round(dflash2_gib, 3),
            "avail_for_experts_gib": round(avail_for_experts_g, 2),
            "moe_uniform_vram_pct": round(moe_vram_frac * 100.0, 1),
            "est_zipf_hit_pct": round(zipf_hit * 100.0, 1),
            "cpu_miss_gb_per_tok": round(cpu_bytes_per_tok_gb, 3),
            "physics_ceil_b1_tok_s": round(ceil_b1, 1),
            "physics_ceil_dflash2_w8_tok_s": round(ceil_b8, 1),
        }

    ram_modes = {
        "ple_pinned": {
            "ram_needed_gib": round(total_g, 2),
            "ram_headroom_gib": round(ram_usable_gib - total_g, 2),
            "fits_in_ram": total_g <= ram_usable_gib,
        },
        "ple_unpinned_zipf_1g": {
            "ram_needed_gib": round(core_no_ple_g + 1.0, 2),
            "ram_headroom_gib": round(ram_usable_gib - (core_no_ple_g + 1.0), 2),
            "fits_in_ram": (core_no_ple_g + 1.0) <= ram_usable_gib,
        },
        "ple_iq4_nl_10g": {
            "ram_needed_gib": round(core_no_ple_g + min(ple_g, 10.2), 2),
            "ram_headroom_gib": round(ram_usable_gib - (core_no_ple_g + min(ple_g, 10.2)), 2),
            "fits_in_ram": (core_no_ple_g + min(ple_g, 10.2)) <= ram_usable_gib,
        },
    }

    return {
        "model": str(model_path),
        "shards": [s.name for s in shards],
        "bytes_gib": {
            "dense": round(dense_g, 3),
            "mtp": round(mtp_g, 3),
            "routed_moe": round(moe_g, 3),
            "ple": round(ple_g, 3),
            "core_no_ple": round(core_no_ple_g, 3),
            "total": round(total_g, 3),
        },
        "tensor_counts": dict(cat_counts),
        "moe_qtypes": dict(moe_qtypes),
        "ple_qtypes": dict(ple_qtypes),
        "ram_fit": ram_modes,
        "vram_with_mtp": _vram_model(include_mtp=True, dflash2_gib=0.0),
        "vram_dflash2_drop_mtp": _vram_model(include_mtp=False, dflash2_gib=0.24),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="GGUF physics memory & throughput budget calculator.")
    p.add_argument("model", type=Path, help="Path to .gguf (or shard 1 of N)")
    p.add_argument("--vram-gib", type=float, default=8.0)
    p.add_argument("--ram-usable-gib", type=float, default=48.0)
    p.add_argument("--json", action="store_true", help="Emit JSON")
    args = p.parse_args(argv)

    res = analyze_gguf(args.model, vram_gib=args.vram_gib, ram_usable_gib=args.ram_usable_gib)
    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    b = res["bytes_gib"]
    print(f"Model: {Path(res['model']).name} ({len(res['shards'])} shard(s))")
    print(f"  Core (no PLE): {b['core_no_ple']:.2f} GiB  [dense={b['dense']:.2f}, moe={b['routed_moe']:.2f}, mtp={b['mtp']:.2f}]")
    print(f"  PLE table:     {b['ple']:.2f} GiB  {res['ple_qtypes']}")
    print(f"  MoE quants:    {res['moe_qtypes']}")
    print("  RAM fit (48 GiB usable on 64 GB PC):")
    for mode, info in res["ram_fit"].items():
        status = "FITS" if info["fits_in_ram"] else "SPILLS TO SSD"
        print(f"    {mode:22s}: {info['ram_needed_gib']:5.2f} GiB needed | {info['ram_headroom_gib']:+6.2f} GiB headroom -> {status}")
    v1 = res["vram_with_mtp"]
    v2 = res["vram_dflash2_drop_mtp"]
    print(f"  RTX 3070 (with MTP):          {v1['avail_for_experts_gib']:.2f} GiB experts ({v1['moe_uniform_vram_pct']}% raw / ~{v1['est_zipf_hit_pct']}% Zipf) | b=1 ceil ~{v1['physics_ceil_b1_tok_s']} tok/s")
    print(f"  RTX 3070 (DFlash2, drop MTP): {v2['avail_for_experts_gib']:.2f} GiB experts ({v2['moe_uniform_vram_pct']}% raw / ~{v2['est_zipf_hit_pct']}% Zipf) | w=8 ceil ~{v2['physics_ceil_dflash2_w8_tok_s']} tok/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

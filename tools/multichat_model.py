"""Theoretical many-chat decode throughput for latest on this PC (RTX 3070 8 GB + Ryzen 9 3900X + DDR4-3200).

Reads the model's own tensor sizes from the GGUF and the real per-expert use counts from the expert profile, then
for N concurrent chats (one decode step = one row per chat, or 1 + guesses rows with speculation) computes:

  * union of routed experts per layer across the step's rows (expected, rows independent, from the profile's
    marginal popularity), split into the VRAM-cached part and the RAM part for the expert cache that fits beside
    N slots' state;
  * bytes each memory system must move per step: GPU = dense weights once + cached-expert union + each chat's GDN
    state (read + write) and attention rows; host DDR4 = RAM-expert union;
  * compute per step (GPU int8 MACs, CPU MACs of the RAM experts);
  * the step time if CPU and GPU overlap perfectly (max) and if they take turns (sum), plus today's measured fixed
    host cost per step (router waits + launches) as a separate "today" column.

    python tools/multichat_model.py                     # table for N = 1 2 4 8 16, markdown
    python tools/multichat_model.py --json              # same as JSON
    python tools/multichat_model.py --spec mtp          # each chat checks one MTP guess per step
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
EPROF = ROOT / "tools/qwen4-gateway/obl-iq4.eprof"

GIB = 1024**3
MIB = 1024**2

# Hardware (peaks from the parts' specs; "eff" = share of peak a streaming kernel reaches)
GPU_BW = 448e9          # RTX 3070: 14 Gbps GDDR6 x 256 bit (nvidia-smi: 7001 MHz memory clock)
GPU_BW_EFF = 0.88
GPU_MAC_DP4A = 46 * 64 * 4 * 1.9e9      # 46 SMs x 64 INT32 lanes x 4 int8 MACs (dp4a) x ~1.9 GHz boost
GPU_MAC_TC = 81.3e12                    # int8 tensor-core MACs/s, dense (162.6 TOPS)
DDR_BW = 51.2e9          # 2 x DDR4-3200 channels (Win32_PhysicalMemory: 2 x 32 GiB at 3200)
DDR_BW_EFF = 0.88        # Zen 2 dual channel read: ~45 GB/s
CPU_MAC_TODAY = 218e9    # measured: moe_uses_bench, 8 tokens/expert, 12 threads, IQ4_XS (d52ce14): 115.5 us/expert
CPU_MAC_PEAK = 12 * 3.9e9 * 2 * 32 * 0.5   # 12 cores x 2 x 256-bit int8 madd/clk, half lost to unpacking
PCIE_BW = 25e9           # PCIe 4.0 x16 (nvidia-smi: gen 4, x16), practical
VRAM_USABLE = 6.8 * GIB  # WDDM process budget measured on this card (docs/POLYSTRATA_MAP.md)
TODAY_FIXED_STEP_S = 6.9e-3
CACHE_AT_BATCH3 = 1100               # experts the engine keeps in VRAM at --batch 3 (engine log, 1 GiB left free)
MEASURED_HIT = 0.73                  # share of a decode token's expert picks found in VRAM (latest, one chat)          # host round trips per step today: 13.2 ms token, GPU busy ~48% (CUPTI)

# Per-chat state (from the GGUF hyperparameters; see gdn_state_bytes())
KV_VRAM_PER_SLOT = 50.2 * MIB        # BasinKV resident slab per slot (docs/LOG.md, dynamic multi-chat)
ATTN_BYTES_PER_CHAT_STEP = 50e6      # BasinKV resident rows + index reads at ~16K context (estimate)


def gguf_shape(path: Path) -> dict:
    import gguf  # repo copy via qwen4_gguf_py.pth

    shards = sorted(path.parent.glob(path.name.replace("00001-of", "0000*-of")))
    r0 = gguf.GGUFReader(str(path))

    def meta(key: str):
        f = r0.fields[key]
        return f.parts[f.data[0]].tolist()[0]

    arch = "qwen4exp"
    out = {
        "n_layer": int(meta(f"{arch}.block_count")) - 1,          # last block is the MTP head
        "n_expert": int(meta(f"{arch}.expert_count")),
        "n_used": int(meta(f"{arch}.expert_used_count")),
        "n_embd": int(meta(f"{arch}.embedding_length")),
        "n_ff_exp": int(meta(f"{arch}.expert_feed_forward_length")),
        "full_attn_every": int(meta(f"{arch}.full_attention_interval")),
        "ssm_inner": int(meta(f"{arch}.ssm.inner_size")),
        "ssm_state": int(meta(f"{arch}.ssm.state_size")),
        "ssm_groups": int(meta(f"{arch}.ssm.group_count")),
        "ssm_vheads": int(meta(f"{arch}.ssm.time_step_rank")),
        "ssm_conv": int(meta(f"{arch}.ssm.conv_kernel")),
    }
    dense = routed = 0
    exp_bytes = defaultdict(int)
    for s in shards:
        r = r0 if s == path else gguf.GGUFReader(str(s))
        for t in r.tensors:
            n, b = t.name, int(t.n_bytes)
            if n.startswith(f"blk.{out['n_layer']}."):
                continue                                           # MTP head: counted with speculation only
            if "_exps" in n:
                routed += b
                if n.startswith("blk.0."):
                    exp_bytes[n] = b
            elif n in ("token_embd.weight", "per_layer_token_embd.weight"):
                continue                                           # a row per token, not read whole
            else:
                dense += b
    out["dense_bytes"] = dense
    out["routed_bytes"] = routed
    out["expert_bytes"] = sum(exp_bytes.values()) // out["n_expert"]
    return out


def gdn_state_bytes(s: dict) -> int:
    v_dim = s["ssm_inner"] // s["ssm_vheads"]
    rec = s["ssm_vheads"] * s["ssm_state"] * v_dim * 4                          # fp32 recurrent state
    conv = (s["ssm_conv"] - 1) * (s["ssm_inner"] + 2 * s["ssm_groups"] * s["ssm_state"]) * 4
    n_rec = s["n_layer"] - s["n_layer"] // s["full_attn_every"]
    return n_rec * (rec + conv)


def load_profile(path: Path, n_layer: int, n_expert: int) -> list[list[float]]:
    counts = [[0.0] * n_expert for _ in range(n_layer)]
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        il, e, c = int(parts[0]), int(parts[1]), float(parts[2])
        if il < n_layer:
            counts[il][e] += c
    return counts


def pick_probs(counts: list[list[float]], n_used: int) -> list[list[float]]:
    """P(a row picks expert e) per layer: n_used picks per row, shared by the profile's popularity."""
    out = []
    for row in counts:
        total = sum(row) or 1.0
        out.append([min(1.0, n_used * c / total) for c in row])
    return out


def cache_set(q: list[list[float]], k: int) -> set[tuple[int, int]]:
    flat = sorted(((p, il, e) for il, row in enumerate(q) for e, p in enumerate(row)), reverse=True)
    return {(il, e) for _, il, e in flat[:k]}


def expected_union(q: list[list[float]], rows: int, cached: set) -> tuple[float, float, float, float]:
    """(union in VRAM, union in RAM, picks in VRAM, picks in RAM) summed over layers, for `rows` independent rows."""
    uv = ur = pv = pr = 0.0
    for il, row in enumerate(q):
        for e, p in enumerate(row):
            if p <= 0:
                continue
            u = 1.0 - (1.0 - p) ** rows
            if (il, e) in cached:
                uv += u
                pv += p * rows
            else:
                ur += u
                pr += p * rows
    return uv, ur, pv, pr


def model(n_chats: list[int], spec: str, slots_for: str, locality_mode: str = "diluted") -> dict:
    s = gguf_shape(MODEL)
    counts = load_profile(EPROF, s["n_layer"], s["n_expert"])
    q = pick_probs(counts, s["n_used"])
    E = s["expert_bytes"]
    D = s["dense_bytes"]
    state = gdn_state_bytes(s)
    slot_vram = state + KV_VRAM_PER_SLOT
    exp_mac = 3 * s["n_embd"] * s["n_ff_exp"]
    dense_mac = D   # dense weights are mostly Q8_0/Q5_K/Q6_K: about one weight (one MAC per row) a byte
    rows_per_chat, tok_per_chat = {"none": (1, 1.0), "mtp": (2, 1.80), "dflash2": (8, 3.29)}[spec]

    # The cache the engine keeps at --batch 3 (4 sequences) after its 1 GiB free-VRAM margin: 1,097-1,106 experts
    # (bench/logs/polystrata-engine.log).  Each more sequence takes slot_vram from it.
    # Measured hit at that size is 73% of picks; the profile's static popularity gives only ~37% there, so the
    # engine's expert swaps (follow()) buy a chat's own working set: an effective cache LOCALITY x larger.  With N
    # chats the working sets share the cache, so the multiplier is assumed to fall as 1 + (LOCALITY - 1) / N.
    static = sorted((p for row in q for p in row), reverse=True)
    total_p = sum(static)

    def static_hit(k: int) -> float:
        return sum(static[:k]) / total_p

    k_eff = next(i for i in range(1, len(static)) if static_hit(i) >= MEASURED_HIT)
    locality = k_eff / CACHE_AT_BATCH3

    chat_bytes = 2 * state + ATTN_BYTES_PER_CHAT_STEP

    def engine_step(rows: int, n: int, cached: set, *, union_gpu: bool, halves: bool, cpu_rows: int,
                    cpu_bw: float, cpu_mac: float, fixed: float) -> float:
        """One step's seconds in the engine's shape: GPU and CPU per layer, in turns or (two halves) overlapped."""
        uv, ur, pv, pr = expected_union(q, rows, cached)
        gpu_bytes = D + (uv if union_gpu else pv) * E + n * chat_bytes
        t_gpu = max(gpu_bytes / (GPU_BW * GPU_BW_EFF), (rows * dense_mac + pv * exp_mac) / (GPU_MAC_DP4A * 0.6))
        split = halves and rows >= 4
        parts = [rows // 2, rows - rows // 2] if split else [rows]
        ram = 0.0
        for part in parts:                     # each half (or the whole step) in calls of cpu_rows rows
            for at in range(0, part, cpu_rows):
                ram += expected_union(q, min(cpu_rows, part - at), cached)[1]
        t_cpu = max(ram * E / cpu_bw, pr * exp_mac / cpu_mac)
        return (max(t_gpu, t_cpu) if split else t_gpu + t_cpu) + fixed

    today = dict(union_gpu=False, halves=True, cpu_rows=8, cpu_bw=27e9, cpu_mac=CPU_MAC_TODAY,
                 fixed=TODAY_FIXED_STEP_S)
    levers = {
        "today": {},
        "gpu_union": dict(union_gpu=True),                                   # native_mmvq_groups (3f1471e)
        "one_ram_union": dict(halves=False, cpu_rows=16),                    # halves off + 16-row CPU calls
        "cpu_at_ddr4": dict(cpu_bw=DDR_BW * DDR_BW_EFF, cpu_mac=CPU_MAC_PEAK),   # CPU experts at DDR4 speed
        "fixed_1ms": dict(fixed=1e-3),                                       # card-side routing, slot tables
    }

    rows_out = []
    for n in n_chats:
        seqs = n + 1 if slots_for == "n" else max(n, 3) + 1       # --batch n keeps sequence 0 too
        cache_k = max(0, int(CACHE_AT_BATCH3 - (seqs - 4) * slot_vram / E))
        mult = locality if locality_mode == "shared" else 1 + (locality - 1) / n
        cached = cache_set(q, int(cache_k * mult))
        rows = n * rows_per_chat
        uv, ur, pv, pr = expected_union(q, rows, cached)
        hit = pv / (pv + pr)
        gpu_bytes = D + uv * E + n * chat_bytes
        t_gpu_mem = gpu_bytes / (GPU_BW * GPU_BW_EFF)
        t_gpu_dp4a = (rows * dense_mac + pv * exp_mac) / (GPU_MAC_DP4A * 0.6)
        t_gpu = max(t_gpu_mem, t_gpu_dp4a)
        host_bytes = ur * E
        t_cpu_mem = host_bytes / (DDR_BW * DDR_BW_EFF)
        t_cpu_mac = pr * exp_mac / CPU_MAC_PEAK
        t_cpu = max(t_cpu_mem, t_cpu_mac)
        tok = n * tok_per_chat
        bound = "GPU memory" if t_gpu_mem >= max(t_cpu, t_gpu_dp4a) else (
            "GPU int8 compute" if t_gpu_dp4a >= t_cpu else ("DDR4" if t_cpu_mem >= t_cpu_mac else "CPU compute"))
        lever_tps = {}
        for name, change in levers.items():
            lever_tps[name] = round(tok / engine_step(rows, n, cached, **{**today, **change}), 1)
        every = {k: v for ch in levers.values() for k, v in ch.items()}
        lever_tps["all"] = round(max(tok / engine_step(rows, n, cached, **{**today, **every, "halves": h})
                                     for h in (True, False)), 1)
        rows_out.append({
            "chats": n, "rows": rows, "expert_cache": cache_k, "hit_pct": round(100 * hit, 1),
            "union_vram_per_layer": round(uv / s["n_layer"], 1), "union_ram_per_layer": round(ur / s["n_layer"], 1),
            "picks_per_layer": round((pv + pr) / s["n_layer"], 1),
            "gpu_gb": round(gpu_bytes / 1e9, 2), "ddr_gb": round(host_bytes / 1e9, 2),
            "t_gpu_ms": round(1e3 * t_gpu, 2), "t_cpu_ms": round(1e3 * t_cpu, 2),
            "total_tok_s_overlap": round(tok / max(t_gpu, t_cpu), 1),
            "per_chat_overlap": round(tok_per_chat / max(t_gpu, t_cpu), 1),
            "total_tok_s_turns": round(tok / (t_gpu + t_cpu), 1),
            "levers_tok_s": lever_tps,
            "bound": bound,
        })
    return {
        "model": MODEL.name, "profile": EPROF.name, "spec": spec, "locality": locality_mode,
        "dense_gib": round(D / GIB, 2), "expert_mib": round(E / MIB, 3), "gdn_state_mib_per_chat": round(state / MIB, 1),
        "slot_vram_mib": round(slot_vram / MIB, 1), "locality_multiplier": round(locality, 2),
        "static_hit_at_cache": round(100 * static_hit(CACHE_AT_BATCH3), 1), "rows": rows_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chats", default="1,2,4,8,16")
    ap.add_argument("--spec", choices=["none", "mtp", "dflash2"], default="none")
    ap.add_argument("--slots", choices=["n", "latest"], default="n", help="--batch N per row, or latest's 3")
    ap.add_argument("--locality", choices=["diluted", "shared"], default="diluted",
                    help="diluted: N unrelated chats share the cache's locality; shared: chats on the same work keep it")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    res = model([int(x) for x in a.chats.split(",")], a.spec, a.slots, a.locality)
    if a.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"{res['model']} | dense {res['dense_gib']} GiB | expert {res['expert_mib']} MiB | "
          f"GDN state {res['gdn_state_mib_per_chat']} MiB/chat | slot {res['slot_vram_mib']} MiB | spec {res['spec']} | "
          f"locality {res['locality']}")
    print("| N | cache | hit% | union/layer VRAM+RAM (picks) | GPU GB | DDR GB | GPU ms | CPU ms | "
          "best total tok/s | per chat | bound |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res["rows"]:
        print(f"| {r['chats']} | {r['expert_cache']} | {r['hit_pct']} | "
              f"{r['union_vram_per_layer']}+{r['union_ram_per_layer']} ({r['picks_per_layer']}) | {r['gpu_gb']} | "
              f"{r['ddr_gb']} | {r['t_gpu_ms']} | {r['t_cpu_ms']} | {r['total_tok_s_overlap']} | "
              f"{r['per_chat_overlap']} | {r['bound']} |")
    names = list(res["rows"][0]["levers_tok_s"])
    print("\nEngine-shape total tok/s, each lever alone on today's shape, then all of them:")
    print("| N | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")
    for r in res["rows"]:
        lv = r["levers_tok_s"]
        base = lv["today"]
        print(f"| {r['chats']} | " + " | ".join(
            f"{v}" if k == "today" else f"{v} ({100 * (v / base - 1):+.0f}%)" for k, v in lv.items()) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())

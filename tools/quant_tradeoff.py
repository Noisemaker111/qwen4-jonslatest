#!/usr/bin/env python3
"""Predict pinned-gate KLD and RTX 3070 decode tok/s for a quant at a core size, from measured anchors only.

Answers "what does a BUDGET_GIB EvoPress/GPTQv2 GGUF (or an EXL3 at N bits) buy before we spend a GPU on it".
Every constant below is a measurement from docs/LOG.md; change one only with a new measurement.

  python tools/quant_tradeoff.py                       # default budgets, live and full-RAM bandwidth
  python tools/quant_tradeoff.py --budgets 24,26 --bw 26.9,39 --json

Model (all Q8_0-dense builds, so the VRAM left for experts is DP-Q6Q8-29G's):
  experts in VRAM = VRAM_EXPERT_MIB / expert size; hit rate = A * (share of experts in VRAM)^B, fitted to Track D's
  two measured points; RAM bytes per token = 320 expert uses x size x (1 - hit); ms per token = RAM bytes / CPU
  bandwidth + the rest of DP-29G's token. KLD: log-linear in expert bits between two measured builds per family.
"""
from __future__ import annotations

import argparse
import json
import math

GIB, MIB = 1024 ** 3, 1024 ** 2
FIXED_GIB = 2.869          # non-expert, non-MTP bytes of a Q8_0-dense shard 1 (GGUF headers, Q8_0 and DP-29G)
MTP_GIB = 0.852            # blk.40.* MTP layer at Q8_0, spliced in on the VPS (not in BUDGET_GIB)
EXPERT_TENSORS = 120       # layers 0-39 x gate/up/down, each 256 experts x 512 x 2048 weights
GIB_PER_BIT = EXPERT_TENSORS * 2 ** 28 / 8 / GIB   # 3.75 GiB of experts per bit per weight
N_EXPERTS = 40 * 256
USES_PER_TOKEN = 40 * 8
# Track D decode profile, LOG 2026-12-07 19:40 (latest's flags, 14.8K prompt, 128 tokens)
VRAM_EXPERT_MIB = 1110 * 2.57   # DP-29G: 1,110 VRAM experts of 2.57 MiB (layers 0-39 average)
HIT_POINTS = ((2084, 0.513), (1110, 0.402))  # (VRAM experts, hit rate): IQ4 latest, DP-29G
REST_MS = 7.8              # DP-29G ms per token outside the CPU experts (26.9 - 19.1)
LIVE_BW_GBS = 26.9         # DP-29G CPU experts in decode today
FULL_BW_GBS = 39.0         # moe_uses_bench Q6_K/Q8_0 alone (38-39 GB/s), DDR4 read ceiling 41.5-42.3
IQ4_LATEST_TOKS = 61.1     # same profile run, the speed to beat
# Pinned 32 x 512 gate vs OBLITERATED-Q8_0, (expert bits per weight, mean KLD)
KLD_ANCHORS = {
    'gguf': ((4.572, 0.0425), (6.877, 0.0223)),   # DP-4bit-20G, DP-Q6Q8-29G (llama.cpp 3070, imatrix, 2026-12-05)
    'exl3': ((4.59, 0.0342), (6.0, 0.0224)),      # EXL3 mul1 4.59 bpw, mazinb EXL3 6.0 bpw (PolyStrata scorer)
}
# Same-backend CPU llama.cpp measurements on pinned Q8_0 CPU base 8de2f9b6797d (PPL 2.7195, 2026-12-09):
# (label, core_no_mtp_gib, expert_bpw, mean_kld, same_top_p_pct, receipt_or_log)
MEASURED_CPU_DP = (
    ('budget_a (DP-4bit-20G)', 20.0164, 4.573, 0.045058, 93.591, 'bench/logs/cpu_kld/dp_plain_ab.json'),
    ('budget_b (DP-24G)',      23.4031, 5.476, 0.033230, 94.877, 'bench/logs/cpu_kld/dp_plain_ab.json'),
    ('DP-Q6Q8-29G (smart)',    28.57,   6.854, 0.024007, 95.588, 'docs/LOG.md 2026-12-09 03:05'),
)
# GPTQd1 / imatrix KLD at 20G (0.0411/0.0425) and 29G (0.0215/0.0223), T4 run;
# GPTQv2+EBSS at 20 GiB and 24 GiB is NOT YET MEASURED on GPU (2026-12-09 closeout).
GPTQ_FACTOR = 0.965
# EXL3 vs GGUF decode at near-equal bytes with drafts after 14.8K: 68.5 vs 92.3 tok/s (LOG 2026-12-06 15:40)
EXL3_SPEED_FACTOR = 68.5 / 92.3
BAR = 0.025


def _hit_fit():
    (n1, h1), (n2, h2) = HIT_POINTS
    b = math.log(h1 / h2) / math.log(n1 / n2)
    a = h1 / (n1 / N_EXPERTS) ** b
    return a, b


def kld(family: str, bits: float, gptq: bool = False) -> float:
    (b1, k1), (b2, k2) = KLD_ANCHORS[family]
    k = k1 * (k2 / k1) ** ((bits - b1) / (b2 - b1))
    return k * (GPTQ_FACTOR if gptq else 1.0)


def bits_for(family: str, target: float, gptq: bool = False) -> float:
    (b1, k1), (b2, k2) = KLD_ANCHORS[family]
    t = target / (GPTQ_FACTOR if gptq else 1.0)
    return b1 + (b2 - b1) * math.log(t / k1) / math.log(k2 / k1)


def speed(bits: float, bw_gbs: float, family: str = 'gguf') -> dict:
    a, b = _hit_fit()
    size_mib = bits * 3 * 512 * 2048 / 8 / MIB
    n_vram = min(N_EXPERTS, VRAM_EXPERT_MIB / size_mib)
    hit = min(1.0, a * (n_vram / N_EXPERTS) ** b)
    ram_mb = USES_PER_TOKEN * size_mib * MIB / 1e6 * (1 - hit)
    toks = 1000.0 / (ram_mb / bw_gbs + REST_MS)
    if family == 'exl3':
        toks *= EXL3_SPEED_FACTOR
    return {'expert_mib': round(size_mib, 3), 'vram_experts': int(n_vram), 'hit_pct': round(100 * hit, 1),
            'ram_mb_per_token': round(ram_mb), 'tok_s': round(toks, 1)}


def row(family: str, bits: float, bws) -> dict:
    core = FIXED_GIB + bits * GIB_PER_BIT
    out = {'family': family, 'expert_bpw': round(bits, 3), 'core_gib': round(core, 2),
           'core_with_mtp_gib': round(core + MTP_GIB, 2), 'kld': round(kld(family, bits), 4),
           'kld_gptq': round(kld(family, bits, gptq=True), 4)}
    for bw in bws:
        s = speed(bits, bw, family)
        out.update({f'{k}@{bw:g}': v for k, v in s.items() if k in ('ram_mb_per_token', 'tok_s')})
        out.setdefault('vram_experts', s['vram_experts'])
        out.setdefault('hit_pct', s['hit_pct'])
    return out


def table(budgets, exl3_bits, bws) -> list[dict]:
    rows = [row('gguf', (b - FIXED_GIB) / GIB_PER_BIT, bws) | {'label': f'GGUF budget {b:g} GiB'} for b in budgets]
    rows += [row('exl3', x, bws) | {'label': f'EXL3 {x:g} bpw'} for x in exl3_bits]
    for fam, gptq in (('gguf', False), ('gguf', True), ('exl3', False)):
        rows.append(row(fam, bits_for(fam, BAR, gptq), bws)
                    | {'label': f'{fam.upper()} at KLD {BAR}' + (' with GPTQ' if gptq else '')})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--budgets', default='22.5,24,26,27', help='GGUF shard-1 budgets in GiB (no MTP)')
    ap.add_argument('--exl3-bits', default='4.59,5.2,5.5')
    ap.add_argument('--bw', default=f'{LIVE_BW_GBS:g},{FULL_BW_GBS:g}', help='CPU expert GB/s to model')
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args(argv)
    bws = [float(x) for x in a.bw.split(',')]
    rows = table([float(x) for x in a.budgets.split(',')], [float(x) for x in a.exl3_bits.split(',')], bws)
    if a.json:
        print(json.dumps(rows, indent=2))
        return 0
    print(f'bar KLD <= {BAR}; IQ4 latest decodes {IQ4_LATEST_TOKS} tok/s on the same profile; '
          f'tok/s at CPU expert bandwidth {" / ".join(f"{b:g}" for b in bws)} GB/s')
    for r in rows:
        sp = ' / '.join(f"{r[f'tok_s@{b:g}']}" for b in bws)
        mb = r[f'ram_mb_per_token@{bws[0]:g}']
        print(f"{r['label']:<28} {r['expert_bpw']:5.2f} bpw  core {r['core_gib']:5.2f} GiB (+MTP {r['core_with_mtp_gib']:5.2f})"
              f"  KLD {r['kld']:.4f} (GPTQ {r['kld_gptq']:.4f})  {r['vram_experts']:4d} VRAM experts {r['hit_pct']:4.1f}% hit"
              f"  {mb:4d} MB/token  {sp} tok/s")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

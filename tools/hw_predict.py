"""Turn strata-poly's per-token work counters into a predicted time on any machine (default: Jon's 3070 + 3900X).

  python tools/hw_predict.py <engine log | counters .json> [--spec tools/hw_specs/rtx3070_3900x.json] [--json]
  python tools/hw_predict.py --match <run A log/json> <run B log/json>     # are two runs' counts the same work?

The engine prints one `strata counters: {...}` line at READY (the load) and one per request when run with
STRATA_COUNTERS=1 (engine/src/poly/work_counters.cpp): bytes from VRAM (dense weights, routed experts, KV/GDN state,
activations), PCIe each way, host RAM the CPU experts read, disk, kernel launches eager and in replayed graphs, host
syncs, tensor-core and other FLOPs, per phase (load, prefill, decode, verify, draft).  Those counts are the same on any
card when the experts sit in the same places (pin them with STRATA_GPU_EXPERTS=N, --expert-swaps 0, --cpu-share 0),
so a cloud run predicts the 3070.

Each phase's time is built from the spec file's numbers, measured ones first (bench/hw_consts.py --write):
  GPU        max(VRAM bytes / bandwidth, TC FLOPs / int8-mma rate + other FLOPs / dp4a rate) + graph nodes x node cost
  issue      eager launches x launch cost + graph replays x replay cost + copies x copy-issue cost
  sync       host waits x launch-and-sync round trip
  CPU        expert bytes the CPU reads / RAM read bandwidth
  PCIe       bytes each way / pinned copy bandwidth
  disk       bytes the OS read for the process / disk bandwidth
and combined as the engine runs them: a decode layer's dense part (card, while the host issues) then a sync, then the
CPU experts beside the card's cached experts and the uploads:
  t = max(GPU dense, issue) + sync + max(CPU, GPU experts, PCIe) + disk
The phase is labeled by its largest term.  `efficiency` in the spec (fractions of each peak a real kernel reaches)
come from calibrating on the 3070 (docs/HW_COUNTERS.md); without them the peaks are used as they are.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPEC = ROOT / "tools" / "hw_specs" / "rtx3070_3900x.json"
LINE = re.compile(r"strata counters: (\{.*\})\s*$")
PHASES = ("load", "prefill", "decode", "verify", "draft", "idle")
FIELDS = ("vram_read_dense", "vram_read_expert", "vram_read_state", "vram_read_act", "vram_write", "pcie_h2d",
          "pcie_d2h", "d2d", "h2d_calls", "d2h_calls", "host_read_cpu_experts", "cpu_flops", "disk_read", "launches",
          "graph_replays", "graph_kernels", "syncs", "event_queries", "memsets", "flops_tc", "flops_non_tc", "rows",
          "calls", "pin_bytes", "dev_alloc_bytes", "cpu_expert_calls", "gpu_expert_calls")
# counts that describe the work itself (same on every card when placement matches); the rest are environment
WORK_FIELDS = ("vram_read_dense", "vram_read_expert", "vram_read_state", "vram_read_act", "vram_write", "pcie_h2d",
               "pcie_d2h", "host_read_cpu_experts", "cpu_flops", "launches", "graph_replays", "graph_kernels", "syncs",
               "flops_tc", "flops_non_tc", "rows", "calls", "cpu_expert_calls", "gpu_expert_calls")


def parse_counters(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        m = LINE.search(line)
        if m:
            out.append(json.loads(m.group(1)))
    return out


def load_events(path: Path) -> list[dict]:
    """Counter events from an engine log, a saved list, or a poly_bench JSON result (its "counters")."""
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return parse_counters(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "counters" in data:
        return data["counters"]
    if isinstance(data, dict) and "event" in data:
        return [data]
    raise SystemExit(f"{path}: no counters in it")


def _spec_value(spec: dict, key: str, default: float | None = None) -> float:
    m = spec.get("measured", {})
    gpu = m.get("gpu", {})
    if key in gpu:
        return float(gpu[key])
    if key == "ram_read_gbs" and m.get("ram_read_gbs"):
        r = m["ram_read_gbs"]
        return float(r.get("12") or max(r.values()))
    ds = spec.get("datasheet", {})
    aliases = {"vram_read_gbs": "vram_bw_gbs", "h2d_pinned_gbs": "pcie_gbs", "d2h_pinned_gbs": "pcie_gbs",
               "int8_mma_tops": "int8_mma_tops", "dp4a_tops": "dp4a_tops", "ram_read_gbs": "ram_bw_gbs"}
    for k in (key, aliases.get(key, key)):
        if k in ds:
            return float(ds[k])
    if default is None:
        raise KeyError(key)
    return default


def hw(spec: dict) -> dict:
    eff = spec.get("efficiency", {})
    return {
        "vram_gbs": _spec_value(spec, "vram_read_gbs") * eff.get("vram", 1.0),
        "tc_tops": _spec_value(spec, "int8_mma_tops") * eff.get("tc", 1.0),
        "ntc_tops": _spec_value(spec, "dp4a_tops") * eff.get("non_tc", 1.0),
        "h2d_gbs": _spec_value(spec, "h2d_pinned_gbs"),
        "d2h_gbs": _spec_value(spec, "d2h_pinned_gbs"),
        "ram_gbs": _spec_value(spec, "ram_read_gbs") * eff.get("cpu_experts", 1.0),
        "disk_gbs": float(spec.get("datasheet", {}).get("disk_gbs", 2.0)),
        "launch_s": _spec_value(spec, "launch_host_us") * 1e-6,
        "replay_s": _spec_value(spec, "graph_replay_host_us") * 1e-6,
        "node_s": _spec_value(spec, "graph_node_dev_us") * 1e-6,
        "copy_issue_s": _spec_value(spec, "copy_issue_us") * 1e-6,
        "sync_s": _spec_value(spec, "sync_roundtrip_us") * 1e-6,
        "query_s": _spec_value(spec, "event_query_us", 0.1) * 1e-6,
        "kernel_floor_s": float(eff.get("kernel_floor_us", 0.0)) * 1e-6,
    }


def phase_terms(c: dict, h: dict) -> dict:
    g = lambda k: float(c.get(k, 0))  # noqa: E731
    dense_b = g("vram_read_dense") + g("vram_read_state") + g("vram_read_act") + g("vram_write")
    expert_b = g("vram_read_expert")
    kernels = g("launches") + g("graph_kernels")
    t_dense = max(dense_b / (h["vram_gbs"] * 1e9),
                  g("flops_tc") / (h["tc_tops"] * 1e12) + g("flops_non_tc") / (h["ntc_tops"] * 1e12))
    t_dense += g("graph_kernels") * h["node_s"] + kernels * h["kernel_floor_s"]
    t_exp = expert_b / (h["vram_gbs"] * 1e9)
    t_issue = (g("launches") + g("memsets")) * h["launch_s"] + g("graph_replays") * h["replay_s"] + \
              (g("h2d_calls") + g("d2h_calls")) * h["copy_issue_s"] + g("event_queries") * h["query_s"]
    t_sync = g("syncs") * h["sync_s"]
    t_cpu = g("host_read_cpu_experts") / (h["ram_gbs"] * 1e9)
    t_pcie = g("pcie_h2d") / (h["h2d_gbs"] * 1e9) + g("pcie_d2h") / (h["d2h_gbs"] * 1e9)
    t_disk = g("disk_read") / (h["disk_gbs"] * 1e9)
    return {"gpu_dense": t_dense, "gpu_experts": t_exp, "issue": t_issue, "sync": t_sync, "cpu_experts": t_cpu,
            "pcie": t_pcie, "disk": t_disk}


def combine(t: dict) -> tuple[float, str]:
    front = max(t["gpu_dense"], t["issue"])
    back = max(t["cpu_experts"], t["gpu_experts"], t["pcie"])
    total = front + t["sync"] + back + t["disk"]
    labels = {"VRAM/compute (dense)": t["gpu_dense"], "host launches": t["issue"], "host syncs": t["sync"],
              "DDR4 (CPU experts)": t["cpu_experts"], "VRAM (experts)": t["gpu_experts"], "PCIe": t["pcie"],
              "disk": t["disk"]}
    return total, max(labels, key=labels.get)


def predict_event(ev: dict, spec: dict) -> dict:
    h = hw(spec)
    out = {"event": ev.get("event"), "phases": {}}
    for ph, c in ev.get("phases", {}).items():
        if ph == "idle":
            continue
        terms = phase_terms(c, h)
        total, bound = combine(terms)
        out["phases"][ph] = {"s": round(total, 4), "bound": bound,
                             "terms_ms": {k: round(v * 1e3, 2) for k, v in terms.items()}}
    if ev.get("event") == "request":
        ph = out["phases"]
        pre = ph.get("prefill", {}).get("s", 0.0)
        dec = sum(ph.get(k, {}).get("s", 0.0) for k in ("decode", "verify", "draft"))
        gen = int(ev.get("generated") or 0)
        read = int(ev.get("read") or 0)
        out["predicted"] = {"prefill_s": round(pre, 3), "decode_s": round(dec, 3),
                            "prefill_tok_s": round(read / pre, 1) if pre > 0 else None,
                            "decode_tok_s": round(gen / dec, 1) if dec > 0 else None}
        out["measured"] = {"prefill_s": round(float(ev.get("prompt_ms", 0)) / 1e3, 3),
                           "decode_s": round(float(ev.get("decode_ms", 0)) / 1e3, 3),
                           "prefill_tok_s": round(read / (ev["prompt_ms"] / 1e3), 1) if ev.get("prompt_ms") else None,
                           "decode_tok_s": round(gen / (ev["decode_ms"] / 1e3), 1) if ev.get("decode_ms") else None}
        out["per_token"] = per_token(ev)
    elif ev.get("event") == "load":
        out["predicted"] = {"load_s": round(sum(p["s"] for p in out["phases"].values()), 3)}
        out["measured"] = {"load_s": ev.get("wall_s")}
    return out


def per_token(ev: dict) -> dict:
    """Counts per prompt token (prefill) and per generated token (decode + verify + draft together)."""
    ph = ev.get("phases", {})
    read = max(1, int(ev.get("read") or 0))
    gen = max(1, int(ev.get("generated") or 0))
    out = {"prefill": {k: round(float(v) / read, 2) for k, v in ph.get("prefill", {}).items()}}
    dec: dict[str, float] = {}
    for k in ("decode", "verify", "draft"):
        for f, v in ph.get(k, {}).items():
            dec[f] = dec.get(f, 0.0) + float(v)
    out["decode"] = {k: round(v / gen, 2) for k, v in dec.items()}
    if ev.get("drafts_offered"):
        steps = float(ph.get("verify", {}).get("calls", 0)) or 1.0
        out["decode"]["accepted_per_verify_step"] = round(float(ev.get("drafts_accepted", 0)) / steps, 3)
    return out


def bytes_by_tier(pt: dict) -> dict:
    """Bytes a token, by memory tier (the dashboard's bars)."""
    def tiers(c: dict) -> dict:
        return {"vram_weights": c.get("vram_read_dense", 0) + c.get("vram_read_expert", 0),
                "vram_state_act": c.get("vram_read_state", 0) + c.get("vram_read_act", 0) + c.get("vram_write", 0),
                "pcie": c.get("pcie_h2d", 0) + c.get("pcie_d2h", 0),
                "host_ram": c.get("host_read_cpu_experts", 0), "disk": c.get("disk_read", 0)}
    return {k: tiers(v) for k, v in pt.items()}


def match(a: list[dict], b: list[dict], tol: float = 0.01) -> dict:
    """Two runs' requests, pairwise: every work count per token, and the largest relative difference."""
    ra = [e for e in a if e.get("event") == "request"]
    rb = [e for e in b if e.get("event") == "request"]
    rows = []
    worst = 0.0
    for i, (x, y) in enumerate(zip(ra, rb)):
        for ph in ("prefill", "decode", "verify", "draft"):
            cx, cy = x.get("phases", {}).get(ph, {}), y.get("phases", {}).get(ph, {})
            for f in WORK_FIELDS:
                vx, vy = float(cx.get(f, 0)), float(cy.get(f, 0))
                if vx == 0 and vy == 0:
                    continue
                rel = abs(vx - vy) / max(vx, vy)
                worst = max(worst, rel)
                rows.append({"request": i, "phase": ph, "field": f, "a": vx, "b": vy, "rel_diff": round(rel, 5)})
    return {"requests": min(len(ra), len(rb)), "worst_rel_diff": round(worst, 5),
            "same_within_tol": worst <= tol, "tol": tol,
            "differs": [r for r in rows if r["rel_diff"] > tol]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    ap.add_argument("--match", action="store_true", help="compare the counts of two runs (inputs: A B)")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.match:
        if len(a.inputs) != 2:
            raise SystemExit("--match takes two runs")
        r = match(load_events(a.inputs[0]), load_events(a.inputs[1]), a.tol)
        print(json.dumps(r, indent=1))
        return 0 if r["same_within_tol"] else 1
    spec = json.loads(a.spec.read_text(encoding="utf-8"))
    res = [predict_event(ev, spec) for p in a.inputs for ev in load_events(p)]
    if a.json:
        print(json.dumps(res, indent=1))
        return 0
    print(f"spec: {spec.get('name', a.spec.name)}")
    for r in res:
        if r["event"] == "load":
            print(f"load: predicted {r['predicted']['load_s']} s, measured {r['measured']['load_s']} s")
        elif r["event"] == "request":
            p, m = r["predicted"], r["measured"]
            print(f"request: prefill predicted {p['prefill_s']} s vs {m['prefill_s']} s measured; "
                  f"decode {p['decode_tok_s']} vs {m['decode_tok_s']} tok/s")
        for ph, v in r["phases"].items():
            print(f"  {ph:8s} {v['s']:8.3f} s  bound: {v['bound']:22s} {v['terms_ms']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

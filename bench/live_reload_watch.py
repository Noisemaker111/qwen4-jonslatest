"""The live first-chat-after-a-reload case, measured where it happens (bench/reload_first_chat.py could not make it
slow without an ARK client before it, 2026-12-09 2:39 AM): waits for the live gateway to reload the model after
another tenant left (its "card free -> ... ready" line), then sends the 14.8K xhigh fixture through the gateway at
+`first` s and again at +`second` s on the same engine process, sampling the card, PCIe throughput, our engine's
dedicated/shared VRAM, the busiest processes and the disk every 250 ms from the reload on. Uses no lease: it is two
chats on Jon's live model per cycle, and a cycle is skipped while a chat is in flight.

  python bench/live_reload_watch.py [--cycles 2] [--first 5] [--second 150] [--hours 3]

Writes bench/logs/live_reload_watch/<stamp>.json + .samples.jsonl."""
import argparse
import json
import re
import sys
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import psutil  # noqa: E402
from first_tool_probe import TOOLS, probe_request, stream  # noqa: E402
from reload_first_chat import Sampler  # noqa: E402

GW = "http://127.0.0.1:11435"
GW_LOG = ROOT / "bench/logs/gateway.log"
ENGINE_LOG = ROOT / "bench/logs/polystrata-engine.log"
OUT = ROOT / "bench/logs/live_reload_watch"
READY = re.compile(r"card free -> (\S+) ready in ([\d.]+) s \(the card was held by (.*) for (\d+) s\)")


def status():
    with urllib.request.urlopen(f"{GW}/admin/status", timeout=5) as r:
        return json.loads(r.read())


def next_reload(log_pos: int, deadline: float):
    """the gateway's next reload after a tenant (its log line), read as the log grows"""
    while time.time() < deadline:
        with GW_LOG.open("rb") as f:
            f.seek(log_pos)
            chunk = f.read()
        if chunk:
            text = chunk.decode("utf-8", errors="replace")
            cut = text.rfind("\n") + 1
            log_pos += len(text[:cut].encode("utf-8"))
            for line in text[:cut].splitlines():
                m = READY.search(line)
                if m:
                    return log_pos, {"line_at": line[:19], "cid": m.group(1), "ready_s": float(m.group(2)),
                                     "holder": m.group(3), "held_s": int(m.group(4))}
        time.sleep(0.2)
    return log_pos, None


def engine_pids():
    return {p.pid for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower().startswith("strata-poly")}


def chat(nonce: str):
    """the fixture through the gateway, nothing reusable before it (a nonce opens the first message), so both chats
    of a cycle read the whole prompt"""
    body, msgs = probe_request()
    msgs[0] = {**msgs[0], "content": f"[{nonce}]\n" + msgs[0]["content"]}
    return stream({**body, "model": "qwen4-jonslatest", "messages": msgs, "tools": TOOLS, "stream": True,
                   "max_tokens": 256, "temperature": 0, "stream_options": {"include_usage": True}}, port=11435)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--first", type=float, default=5.0)
    ap.add_argument("--second", type=float, default=150.0)
    ap.add_argument("--hours", type=float, default=3.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    sampler = Sampler(OUT / f"{stamp}.samples.jsonl")
    out = {"at": stamp, "cycles": []}
    pos, deadline = GW_LOG.stat().st_size, time.time() + a.hours * 3600
    try:
        while len(out["cycles"]) < a.cycles:
            sampler.mark = "waiting"
            pos, ev = next_reload(pos, deadline)
            if ev is None:
                break
            t_ready = time.monotonic()
            eng_pos = ENGINE_LOG.stat().st_size
            sampler.pids = engine_pids()
            cyc = {"reload": ev, "chats": []}
            print(f"reload at {ev['line_at']} after {ev['holder'][:80]} (held {ev['held_s']} s)", flush=True)
            for k, at in (("first", a.first), ("second", a.second)):
                sampler.mark = f"c{len(out['cycles'])} wait {k}"
                time.sleep(max(0.0, at - (time.monotonic() - t_ready)))   # the variable: chat time after ready
                st = status()
                if st.get("active_requests") or (st.get("card") or {}).get("state") != "loaded":
                    cyc["chats"].append({"at_s": at, "skipped": f"active {st.get('active_requests')}, card "
                                                                f"{(st.get('card') or {}).get('state')}"})
                    break
                sampler.mark = f"c{len(out['cycles'])} chat {k}"
                r = chat(uuid.uuid4().hex[:8])
                cyc["chats"].append({"at_s": at, **{x: r.get(x) for x in ("first_reasoning_s", "wall_s", "timings", "usage")}})
                print(f"  +{at:.0f} s: first reasoning {r.get('first_reasoning_s')} s, timings {r.get('timings')}", flush=True)
            sampler.mark = f"c{len(out['cycles'])} done"
            with ENGINE_LOG.open("rb") as f:
                f.seek(eng_pos)
                cyc["engine_log"] = [ln for ln in f.read().decode("utf-8", errors="replace").splitlines()
                                     if " tokens in " in ln or "strata serve: prompt" in ln or "warm start" in ln]
            out["cycles"].append(cyc)
            (OUT / f"{stamp}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    finally:
        sampler.close()
        (OUT / f"{stamp}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"wrote {OUT / (stamp + '.json')}", flush=True)


if __name__ == "__main__":
    main()

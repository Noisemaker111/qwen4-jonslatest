"""End-to-end first-reasoning / first-tool probe through PolyStrata's own server.py (the path OpenCode takes behind
gateway.py), cold: starts server.py on a private port with a given strata-poly binary and latest config, sends
the 14.8K xhigh fixture with two tools as one streaming OpenAI request, and times every stage from the client side.

  python bench/first_tool_probe.py --binary <strata-poly.exe> --tag base [--turns 2] [--parallel 3]
         [--set basinkv=false --extra "--kv q8_0 --kv-vram-rows 32768" --env STRATA_QSA_TC=1]   (Native QSA arm)

Writes bench/logs/first_tool_probe/<tag>-<time>.json.  On the 3070 it runs inside `compute run --need rtx3070` (bench/engine_proc.py).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools/venv/Lib/site-packages"))
sys.path.insert(0, str(ROOT / "tools"))
from engine_proc import Peaks, require_rtx3070, rtx3070_lease, stop_server  # noqa: E402
import latest_engine  # noqa: E402

LOGS = ROOT / "bench/logs"
OUT = LOGS / "first_tool_probe"
PORT = 8197
TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read a file from the workspace.",
     "parameters": {"type": "object", "properties": {"filePath": {"type": "string", "description": "Absolute path"}},
                    "required": ["filePath"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "description": {"type": "string"}},
                    "required": ["command", "description"]}}},
]
ASK = ("Before answering anything, use the read tool on C:/work/src/llama-adapter.cpp so you have the current file, "
       "then tell me what llama_adapter_cvec::apply does.")


def probe_request():
    """the 14.8K xhigh fixture with the read-a-file ask: (request body, its messages)"""
    fixture = json.loads((LOGS / "obl-iq4-prefill-request.json").read_text(encoding="utf-8"))
    body = dict(fixture["body"])
    msgs = [dict(m) for m in body["messages"]]
    msgs[-1]["content"] = msgs[-1]["content"] + "\n\n" + ASK
    return body, msgs


def server_setup(binary, tag, sets=(), extra="", envs=(), out=None, port=PORT, terminal=None):
    """server.py on `port` with latest's config on `binary` (as the gateway serves it): (cmd, env, file stem).
    `terminal`: another PolyStrata checkout's terminal/ (a server.py change), default the main checkout's"""
    out = out or OUT
    cfg = json.loads(json.dumps(latest_engine.config()))
    cfg["exe"] = binary
    for kv in sets:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    cfg["args"] = latest_engine.override(cfg["args"], extra.split())
    cfg["log"] = str(out / f"{tag}-engine.log")
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}-{time.strftime('%Y%m%d-%H%M%S')}"
    # the engine writes its expert uses back into --expert-profile on exit: a copy of the gateway's per run (it was the
    # live one until 2026-12-09, so every probe moved the placement live chats get); <stem>.eprof.start beside it, so
    # the two differ by this run's routing
    live = latest_engine.flag_value(cfg["args"], "--expert-profile")
    if live and Path(live).is_file():
        import shutil
        shutil.copyfile(live, out / f"{stem}.eprof.start")
        shutil.copyfile(live, out / f"{stem}.eprof")
        cfg["args"] = latest_engine.override(cfg["args"], ["--expert-profile", str(out / f"{stem}.eprof")])
    cfg_path = out / f"{stem}.config.json"
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    env = os.environ.copy()
    cu13 = ROOT / "tools/polystrata-v0.2.20-poly.10/deps/nvidia/cu13/bin/x86_64"
    env["PATH"] = f"{cu13}{os.pathsep}{env.get('PATH', '')}"
    poly_term = Path(terminal) if terminal else ROOT / "research/external/PolyStrata/terminal"
    env["PYTHONPATH"] = os.pathsep.join([str(poly_term), str(ROOT / "tools/venv/Lib/site-packages")])
    env.update(latest_engine.env())
    for kv in envs:
        k, v = kv.split("=", 1)
        env[k] = v
    cmd = [sys.executable, str(poly_term / "serve/server.py"), "--engine", "strata", "--config", str(cfg_path),
           "--port", str(port), "--offline", "--no-api-key"]
    return cmd, env, stem


def stream(body, port=PORT):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        return read_sse(r, t0)


def read_sse(lines, t0: float) -> dict:
    """A chat completion's SSE lines (bytes) as stream() reports them; reload_first_chat --dry feeds it a stand-in's."""
    st = {}
    reasoning, content, calls = [], [], {}
    if True:
        for line in lines:
            now = round(perf_counter() - t0, 4)
            st.setdefault("first_byte_s", now)
            if not line.startswith(b"data: {"):
                continue
            ev = json.loads(line[6:])
            st.setdefault("first_data_s", now)
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                # server.py keys a chunk's logprobs by its delta's key: a thinking token's are "reasoning_content"
                lp = next((v for v in (ch.get("logprobs") or {}).values() if isinstance(v, list) and v), [])
                if lp and "first_top" not in st:   # the first answer token's alternatives: [token, logprob] pairs
                    st["first_top"] = [[t.get("token"), t.get("logprob")] for t in lp[0].get("top_logprobs") or []]
                if d.get("reasoning_content") or d.get("content") or d.get("tool_calls"):
                    # the longest wait between two pieces of the answer after its first (another chat's work between)
                    if "last_piece_s" in st:
                        st["max_gap_s"] = round(max(st.get("max_gap_s", 0.0), now - st["last_piece_s"]), 4)
                        st["max_gap_at_s"] = now if st["max_gap_s"] == round(now - st["last_piece_s"], 4) else st.get("max_gap_at_s")
                    st["last_piece_s"] = now
                if d.get("reasoning_content"):
                    st.setdefault("first_reasoning_s", now)
                    reasoning.append(d["reasoning_content"])
                if d.get("content"):
                    st.setdefault("first_content_s", now)
                    content.append(d["content"])
                for tc in d.get("tool_calls") or []:
                    st.setdefault("first_tool_s", now)
                    c = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    f = tc.get("function", {})
                    c["name"] += f.get("name") or ""
                    c["arguments"] += f.get("arguments") or ""
                if ch.get("finish_reason"):
                    st["finish"] = ch["finish_reason"]
                    st["tool_done_s"] = now
            if ev.get("usage"):
                st["usage"] = ev["usage"]
            if ev.get("timings"):
                st["timings"] = ev["timings"]
    st["wall_s"] = round(perf_counter() - t0, 4)
    st["reasoning_chars"] = len("".join(reasoning))
    st["content"] = "".join(content)[:400]
    st["tool_calls"] = list(calls.values())
    # the whole answer's text (thinking, content, calls): equal hashes = the same tokens (same-text checks)
    st["answer"] = "".join(reasoning) + "\x00" + "".join(content)   # thinking, NUL, content: where two answers fork
    st["text_sha12"] = hashlib.sha256(json.dumps(["".join(reasoning), "".join(content), st["tool_calls"]])
                                      .encode()).hexdigest()[:12]
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--turns", type=int, default=1)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--extra", default="", help="engine flags replacing latest's value of the same flag, e.g. \"--window 4\"")
    ap.add_argument("--set", action="append", default=[],
                    help="KEY=JSON: one key of latest's server config, e.g. basinkv=false (server.py derives flags from it)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--cold", action="store_true",
                    help="drop the model's files from Windows' file cache before the start (bench/cold_start.py's way; "
                         "nothing may map them: the gateway unloaded)")
    ap.add_argument("--parallel", type=int, default=0,
                    help="then N chats at once on the same server (the --batch slots), each its own question")
    a = ap.parse_args()
    body, msgs = probe_request()
    cmd, env, stem = server_setup(a.binary, a.tag, a.set, a.extra, a.env, OUT)
    cfg = json.loads(Path(cmd[cmd.index("--config") + 1]).read_text(encoding="utf-8"))
    require_rtx3070("first_tool_probe")
    if a.cold:
        from cold_start import drop_from_file_cache
        model = Path(latest_engine.flag_value(cfg["args"], "--model"))
        for shard in sorted(model.parent.glob(model.name.replace("00001-of", "*-of"))):
            drop_from_file_cache(shard.resolve())
    rec = {"tag": a.tag, "binary": a.binary, "cache": "cold" if a.cold else "as found", "env": a.env, "turns": []}
    logp = OUT / f"{stem}.server.log"
    t0 = perf_counter()
    with logp.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        wd = Peaks(proc)
        eng = {"peak_ws_gib": 0.0, "peak_private_gib": 0.0}   # the engine (server.py's child), not server.py
        eng_stop = threading.Event()

        def eng_sample():
            import psutil
            while not eng_stop.wait(1.0):
                try:
                    for c in psutil.Process(proc.pid).children(recursive=True):
                        if c.name().lower().startswith("strata-poly"):
                            mi = c.memory_info()
                            eng["peak_ws_gib"] = max(eng["peak_ws_gib"], getattr(mi, "peak_wset", mi.rss) / 2**30)
                            eng["peak_private_gib"] = max(eng["peak_private_gib"], getattr(mi, "private", 0) / 2**30)
                except Exception:
                    pass
        threading.Thread(target=eng_sample, daemon=True).start()
        try:
            while True:   # health comes before the model is loaded: the first request pays the load, as a cold chat
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    if proc.poll() is not None:
                        raise RuntimeError("server.py exited")
                    time.sleep(0.2)
            rec["server_health_s"] = round(perf_counter() - t0, 3)
            req = {**body, "messages": msgs, "tools": TOOLS, "stream": True, "max_tokens": a.max_tokens,
                   "temperature": 0, "stream_options": {"include_usage": True}}
            for turn in range(a.turns):
                st = stream(req)
                st["turn"] = turn + 1
                rec["turns"].append(st)
                print(f"[{a.tag}] turn {turn + 1}: first reasoning {st.get('first_reasoning_s')} s, first tool "
                      f"{st.get('first_tool_s')} s, done {st.get('tool_done_s')} s, finish {st.get('finish')}, "
                      f"calls {[c['name'] for c in st['tool_calls']]}, timings {st.get('timings')}", flush=True)
                if not st["tool_calls"]:
                    break
                call = st["tool_calls"][0]
                req = {**req, "messages": req["messages"] + [
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "call_0", "type": "function", "function": call}]},
                    {"role": "tool", "tool_call_id": "call_0",
                     "content": "llama_adapter_cvec::apply(...) checks n_embd and layer range, then copies the "
                                "control vector rows into the per-layer tensors (412 lines)."}]}
            if a.parallel > 0:
                import concurrent.futures
                def one(i):
                    m = [dict(x) for x in msgs]
                    m[-1]["content"] += f"\n\n(Chat {i + 1} of {a.parallel}: start from line {100 * (i + 1)}.)"
                    return stream({**body, "messages": m, "tools": TOOLS, "stream": True, "max_tokens": 256,
                                   "temperature": 0, "stream_options": {"include_usage": True}})
                with concurrent.futures.ThreadPoolExecutor(a.parallel) as ex:
                    rec["parallel"] = list(ex.map(one, range(a.parallel)))
                for i, st in enumerate(rec["parallel"]):
                    print(f"[{a.tag}] parallel {i + 1}/{a.parallel}: first reasoning {st.get('first_reasoning_s')} s, "
                          f"done {st.get('wall_s')} s, finish {st.get('finish')}, timings {st.get('timings')}", flush=True)
        except Exception as e:
            rec["error"] = wd.reason or str(e)
            print(f"[{a.tag}] ERROR {rec['error']}", flush=True)
        finally:
            eng_stop.set()
            wd.stop()
            stop_server(proc)
            rec["engine_peak_ws_gib"] = round(eng["peak_ws_gib"], 2)
            rec["engine_peak_private_gib"] = round(eng["peak_private_gib"], 2)
            rec["min_free_ram_gib"] = round(wd.min_free_ram_gib, 2) if wd.min_free_ram_gib != float("inf") else None
            rec["wddm_peak"] = wd.wddm_peak
    (OUT / f"{stem}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"[{a.tag}] wrote {OUT / (stem + '.json')}")


if __name__ == "__main__":
    with rtx3070_lease(os.environ.get("GPU_LOCK_OWNER", "first_tool_probe")):
        main()

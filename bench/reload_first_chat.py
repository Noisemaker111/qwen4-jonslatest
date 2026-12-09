"""Is a chat that comes right after the engine starts slower than one a minute later, and why? (Lead 2026-12-09: a 20K
xhigh chat 5 s after a reload read at 347 tok/s, the same chat 2.5 min later at 2,219.) Each run starts latest's
server.py process-cold exactly as the gateway does (its warm-start file included), `gap` seconds after the previous
engine on the card exited, loads it, waits `after` seconds past ready, then sends the 14.8K xhigh fixture. Every 250 ms
it samples the card (clocks, P-state, PCIe link, power, utilization), our engine's dedicated and shared GPU memory and
its copy-engine load (Windows PDH: bus traffic), system CPU and free RAM.

  compute run --need rtx3070 -- python bench/reload_first_chat.py --runs 2:5,60:5,2:90,2:5:churn15,2:5:read
     (each run gap:after in seconds, optionally :churnN or :read before the start)

A real OpenCode first chat (Lead 04:34: 42.3 s to first reasoning at 04:32 against 6.5 s on this bench): the chat that
starts the engine reaches it at ready (after 0), so it stops the warm start; its prompt is ~19K tokens, two passes:

  compute run --need rtx3070 -- python bench/reload_first_chat.py --shape 19k --follow [--title] --runs 2:0,2:5,2:0

--shape 19k pads the fixture with project docs to ~19,000 tokens; --title sends OpenCode's ~176-token title chat beside
it; --follow sends the next turn after the answer (a read tool call and ~3.9K tokens of its result).

Writes bench/logs/reload_first_chat/<stamp>.json (+ .samples.jsonl, engine and server logs)."""
import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/qwen4-gateway"))
import psutil  # noqa: E402
from engine_proc import require_rtx3070, rtx3070_lease, stop_server  # noqa: E402
from first_tool_probe import PORT, TOOLS, probe_request, read_sse, server_setup, stream  # noqa: E402
import gpu_tenants  # noqa: E402

OUT = ROOT / "bench/logs/reload_first_chat"
MODEL = ROOT / "models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
GATEWAY_WARM = ROOT / "tools/qwen4-gateway/polystrata-obliterated-iq4.warm-start"
START = GATEWAY_WARM   # --start: the kept start gw19k's chat is built from (one client's system turn and tools)
SMI = ("timestamp,pstate,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current,utilization.gpu,"
       "power.draw,memory.used,temperature.gpu,clocks_event_reasons.active")


MEM_COUNTERS = {"zero_free_mib": r"\Memory\Free & Zero Page List Bytes", "standby_mib": r"\Memory\Standby Cache Normal Priority Bytes",
                "modified_mib": r"\Memory\Modified Page List Bytes", "demand_zero_s": r"\Memory\Demand Zero Faults/sec",
                "transition_s": r"\Memory\Transition Faults/sec", "page_reads_s": r"\Memory\Page Reads/sec"}


def mem_value(pdh, h) -> float:
    import ctypes
    v = gpu_tenants._Value()
    if pdh._pdh.PdhGetFormattedCounterValue(h, 0x200 | 0x8000, None, ctypes.byref(v)):
        return -1.0
    return v.doubleValue / 2**20 if v.doubleValue > 1e6 else v.doubleValue


class Sampler:
    """250 ms rows: nvidia-smi's card line, and for the engine pids PDH dedicated/shared MiB and engine loads."""

    def __init__(self, path: Path):
        self.f = path.open("a", encoding="utf-8")
        self.t0 = perf_counter()
        self.mark = ""
        self.pids: set[int] = set()
        self.stop_ev = threading.Event()
        self.card = {}
        self.smi = subprocess.Popen(["nvidia-smi", f"--query-gpu={SMI}", "--format=csv,noheader,nounits", "-lms", "250"],
                                    stdout=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
        self.pcie = {}
        self.dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "t", "-d", "1"], stdout=subprocess.PIPE, text=True,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
        self.top, self.disk = [], {}
        threading.Thread(target=self._smi, daemon=True).start()
        threading.Thread(target=self._dmon, daemon=True).start()
        threading.Thread(target=self._procs, daemon=True).start()
        threading.Thread(target=self._run, daemon=True).start()

    def _dmon(self):
        for line in self.dmon.stdout:   # gpu rxpci txpci (MB/s, 1 s)
            parts = line.split()
            if len(parts) == 3 and parts[0].isdigit():
                self.pcie = {"rx_mbs": float(parts[1]), "tx_mbs": float(parts[2])}

    def _procs(self):
        """every second: the 4 busiest processes (CPU %, one core = 100) and the disk's MB/s"""
        last, d0, t0 = {}, psutil.disk_io_counters(), perf_counter()
        while not self.stop_ev.wait(1.0):
            now = {}
            for p in psutil.process_iter(["name"]):
                try:
                    now[p.pid] = (p.info["name"], sum(p.cpu_times()[:2]))
                except psutil.Error:
                    pass
            dt = perf_counter() - t0
            busy = sorted(((v[1] - last[pid][1]) / dt * 100, v[0], pid) for pid, v in now.items() if pid in last)[-4:]
            self.top = [[n, pid, round(c)] for c, n, pid in reversed(busy) if c >= 5]
            d = psutil.disk_io_counters()
            self.disk = {"read_mbs": round((d.read_bytes - d0.read_bytes) / dt / 1e6),
                         "write_mbs": round((d.write_bytes - d0.write_bytes) / dt / 1e6)}
            last, d0, t0 = now, d, perf_counter()

    def _smi(self):
        keys = SMI.split(",")
        for line in self.smi.stdout:
            vals = [v.strip() for v in line.split(",")]
            if len(vals) == len(keys):
                self.card = dict(zip(keys, vals))

    def _run(self):
        pdh = gpu_tenants.reader()
        shared = None
        if pdh:
            import ctypes
            from ctypes import wintypes
            shared = wintypes.HANDLE()
            pdh._pdh.PdhAddEnglishCounterW(pdh._q, r"\GPU Process Memory(*)\Shared Usage", None, ctypes.byref(shared))
            mem = {}   # Windows' memory manager: is it zeroing, freeing or paging while the engine waits?
            for key, path in MEM_COUNTERS.items():
                h = wintypes.HANDLE()
                if not pdh._pdh.PdhAddEnglishCounterW(pdh._q, path, None, ctypes.byref(h)):
                    mem[key] = h
        psutil.cpu_percent()
        n = 0
        while not self.stop_ev.wait(0.25):
            n += 1
            if self.mark == "waiting" and n % 8:   # between events, one row every 2 s
                continue
            row = {"t": round(perf_counter() - self.t0, 3), "mark": self.mark, "card": self.card, "pcie": self.pcie,
                   "top": self.top, "disk": self.disk,
                   "cpu_pct": psutil.cpu_percent(), "avail_gib": round(psutil.virtual_memory().available / 2**30, 2)}
            if pdh:
                snap = pdh.sample()
                sh = {}
                for name, v in pdh._array(shared):
                    m = gpu_tenants._INST.match(name or "")
                    if m:
                        sh[int(m.group(1))] = sh.get(int(m.group(1)), 0.0) + v / 2**20
                ours = {p: snap.get(p, {}) for p in self.pids}
                row["engine"] = {str(p): {"dedicated_mib": round(s.get("vram_mib", 0.0)), "shared_mib": round(sh.get(p, 0.0)),
                                          "engines": {k: round(v, 1) for k, v in s.get("engines", {}).items() if v >= 0.5}}
                                 for p, s in ours.items()}
                row["mem"] = {k: round(mem_value(pdh, h)) for k, h in mem.items()}
                others = sorted(((s.get("vram_mib", 0.0), p) for p, s in snap.items() if p not in self.pids), reverse=True)[:2]
                row["others_mib"] = {str(p): round(v) for v, p in others}
            self.f.write(json.dumps(row) + "\n")
        self.f.flush()

    def close(self):
        self.stop_ev.set()
        time.sleep(0.3)
        self.smi.terminate()
        self.dmon.terminate()
        self.f.close()


def engine_pids(proc) -> set[int]:
    try:
        return {c.pid for c in psutil.Process(proc.pid).children(recursive=True) if c.name().lower().startswith("strata-poly")}
    except psutil.Error:
        return set()


def wait_ready(logp: Path, proc, timeout_s=300.0):
    """server.py's own "ready:" line (it loads the model, then starts the warm start behind it, as live)"""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError("server.py exited")
        if "\nready: http" in logp.read_text(encoding="utf-8", errors="replace"):
            return
        time.sleep(0.05)
    raise TimeoutError(f"no ready line in {logp}")


CHURN = ("import sys, time\n"
         "b = bytearray(int(sys.argv[1]) << 30)\n"
         "for i in range(0, len(b), 4096): b[i] = 1\n")


@contextlib.contextmanager
def disk_priority(level):
    """this process's disk (I/O) priority set to `level` (0 very low, 1 low, 2 normal) while a child is started: the child
    inherits it. None: unchanged."""
    if level is None or os.name != "nt":
        yield
        return
    import ctypes
    nt = ctypes.WinDLL("ntdll")
    was, ret, want = ctypes.c_ulong(2), ctypes.c_ulong(0), ctypes.c_ulong(level)
    nt.NtQueryInformationProcess(ctypes.c_void_p(-1), 33, ctypes.byref(was), 4, ctypes.byref(ret))
    nt.NtSetInformationProcess(ctypes.c_void_p(-1), 33, ctypes.byref(want), 4)
    try:
        yield
    finally:
        nt.NtSetInformationProcess(ctypes.c_void_p(-1), 33, ctypes.byref(was), 4)


def before_start(pre: str, sampler: Sampler):
    """what the PC does as the engine starts. churnN: a program fills N GB of RAM and exits just before (an ARK client,
    a RAM bench); read: the cached model shard is read alongside the start (the gateway's first full warm read, 3:15 AM)"""
    if pre.startswith("churn"):
        sampler.mark = f"pre {pre}"
        subprocess.run([sys.executable, "-c", CHURN, pre[5:]], check=True)
    elif pre == "read":
        sampler.mark = "pre read"
        threading.Thread(target=full_read, args=(MODEL,), daemon=True).start()
    elif pre.startswith("plecold"):   # the PLE table (shard 2) alone out of the file cache: layer 1 of the first read
        from cold_start import drop_from_file_cache   # faults its ~94K random pages in (20-34 s at Low disk priority)
        sampler.mark = f"pre {pre}"
        drop_from_file_cache(Path(str(MODEL).replace("-00001-of-", "-00002-of-")).resolve())
    elif pre.startswith("evict"):   # both shards out of the file cache, as a tenant's RAM use leaves them
        from cold_start import drop_from_file_cache
        sampler.mark = f"pre {pre}"
        for shard in sorted(MODEL.parent.glob(MODEL.name.replace("00001-of", "*-of"))):
            drop_from_file_cache(shard.resolve())
    if pre == "evictwarm":   # what the gateway does now: shard 1's evicted chunks read back beside the load
        sys.path.insert(0, str(ROOT / "tools/qwen4-gateway"))
        import file_warm
        box = {}
        t = threading.Thread(target=lambda: box.update(file_warm.warm([str(MODEL)], threads=12)), daemon=True)
        t.start()
        return t, box
    return None, None


def full_read(path, threads=12, chunk=8 << 20):
    """every byte of `path` read once by `threads` readers (cached: a memcpy of the whole file)"""
    size = os.path.getsize(path)
    offs = iter(range(0, size, chunk))
    lock = threading.Lock()

    def r():
        view = memoryview(bytearray(chunk))
        with open(path, "rb", buffering=0) as f:
            while True:
                with lock:
                    off = next(offs, None)
                if off is None:
                    return
                f.seek(off)
                f.readinto(view)
    ts = [threading.Thread(target=r, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


PAD_DOC = ROOT / "docs/POLYSTRATA_MAP.md"   # project text, no customer data
FOLLOW_SRC = [ROOT / "research/external/PolyStrata/engine/src/poly/runtime.hpp",
              ROOT / "research/external/PolyStrata/engine/src/poly/spill.hpp"]


SYS_DOCS = [ROOT / "research/external/PolyStrata/AGENTS.md", ROOT / "AGENTS.md", ROOT / "README.md"]
OC_WARM = OUT / "oc19k.warm-start"   # the start server.py kept from this shape's last chat (as the gateway's file)


def with_prefix(body, msgs, text: str):
    """(body, messages) with `text` before the first user message's content: the prompt then leaves any other chat
    right after the client's start (its system turn and tools), the place the engine pins"""
    if not text:
        return body, msgs
    msgs = [dict(m) for m in msgs]
    first = next(m for m in msgs if m["role"] == "user")
    first["content"] = text + first["content"]
    return body, msgs


def first_request(shape: str):
    """(body, messages) of the first turn: the 14.8K fixture, or it padded to ~19K tokens (3.5 characters a token
    in the fixture) as OpenCode's first prompt with its instructions files was at 04:32 (18,993 tokens)"""
    body, msgs = probe_request()
    if shape == "19k":
        pad = PAD_DOC.read_text(encoding="utf-8")[:14_600]
        last = msgs[-1]["content"]
        cut = last.rfind("\n\n")   # the instructions go before the ask
        msgs[-1]["content"] = last[:cut] + "\n\nInstructions from: docs/POLYSTRATA_MAP.md\n" + pad + last[cut:]
    elif shape == "gw19k":   # the gateway's own warm start: its kept prompt start is "Reasoning effort is set to
        # xhigh." and OpenCode's tools (decoded from tools/qwen4-gateway/*.warm-start), so a request with those tools
        # and no system message begins with exactly those 3,802 tokens, as OpenCode's did at 04:32
        last = msgs[-1]["content"]
        cut = last.rfind("\n\n")
        pad = PAD_DOC.read_text(encoding="utf-8")[:1_000]
        msgs = [{**msgs[-1], "content": last[:cut] + "\n\nInstructions from: docs/POLYSTRATA_MAP.md\n" + pad + last[cut:]}]
        body = {**body, "tools": gateway_tools()}
    elif shape == "oc19k":   # OpenCode's own shape: a ~3.7K-token system turn with the tools (what server.py keeps
        # for its warm start, as the gateway's file has OpenCode's), then the ~15.3K-token first message
        sys_text = "\n\n".join(p.read_text(encoding="utf-8") for p in SYS_DOCS)[:12_400]
        last = msgs[-1]["content"]
        cut = last.rfind("\n\n")
        pad = PAD_DOC.read_text(encoding="utf-8")[:1_700]
        msgs = [{"role": "system", "content": "You are opencode, an interactive CLI agent.\n\n" + sys_text},
                {**msgs[-1], "content": last[:cut] + "\n\nInstructions from: docs/POLYSTRATA_MAP.md\n" + pad + last[cut:]}]
    return body, msgs


def gateway_tools() -> list:
    """OpenCode's tools as the gateway's warm-start file holds them (its system turn, decoded)"""
    import tokenizers
    tk = tokenizers.Tokenizer.from_file(str(ROOT / "models/exl3/mazinb-6.0bpw/tokenizer.json"))   # Qwen4's vocabulary
    text = tk.decode(json.loads(START.read_text(encoding="utf-8")), skip_special_tokens=False)
    inner = text.split("<tools>\n", 1)[1].split("\n</tools>", 1)[0]
    return [json.loads(line) for line in inner.splitlines() if line.strip()]


def follow_messages(msgs: list) -> list:
    """the second turn: the model's read call and ~3.9K tokens of the file it read (13.6K characters of code)"""
    text = "".join(p.read_text(encoding="utf-8") for p in FOLLOW_SRC)[:13_600]
    call = {"id": "call_read_0", "type": "function",
            "function": {"name": "read", "arguments": json.dumps({"filePath": "C:/work/src/llama-adapter.cpp"})}}
    return msgs + [{"role": "assistant", "content": "", "tool_calls": [call]},
                   {"role": "tool", "tool_call_id": "call_read_0", "content": text}]


TITLE = [{"role": "system", "content": "You are a title generator. You output ONLY a thread title. Nothing else.\n\n"
          "Generate a brief title that would help the user find this conversation later. Rules: a single line, "
          "50 characters or fewer, no explanations, keep exact technical terms, numbers and filenames, remove "
          "filler words such as the, this, my, a, an, never use tools, never answer the question itself."},
         {"role": "user", "content": "Generate a title for this conversation:\n"}]


def title_chat(first_msgs: list, port: int, box: dict):
    """OpenCode's title request, sent with the first chat (~176 tokens; no thinking, 32 tokens)"""
    ask = first_msgs[-1]["content"][-300:]
    msgs = [TITLE[0], {"role": "user", "content": TITLE[1]["content"] + ask}]
    try:
        box.update(stream({"messages": msgs, "stream": True, "max_tokens": 32, "temperature": 0,
                           "reasoning_effort": "none", "stream_options": {"include_usage": True}}, port=port))
    except Exception as e:   # (the bench records it; the first chat is what is timed)
        box["error"] = str(e)


def one_run(gap_s: float, after_s: float, a, sampler: Sampler, last_exit: float, stamp: str, pre: str = "") -> dict:
    wait = gap_s - (time.monotonic() - last_exit)
    if wait > 0:   # the independent variable: how long the card has been free when the engine starts
        sampler.mark = f"gap {gap_s:.0f}s"
        time.sleep(wait)
    warm_t, warm_box = before_start(pre, sampler) if pre else (None, None)
    tag = f"g{gap_s:.0f}-a{after_s:.0f}" + (f"-{pre}" if pre else "")
    sets = ([f"pin_dir={json.dumps(str(a.pin_dir))}"] if a.pin_dir else []) + list(a.set)   # --pin-dir, --set
    cmd, env, stem = server_setup(a.binary, tag, sets=sets, out=OUT, terminal=a.terminal, extra=a.extra, envs=a.env)
    if a.dry:   # --dry: no card, no engine: a stand-in server (dry_server) and stream (DryStream) on the same path
        cmd = [sys.executable, "-c", DRY_SERVER, "--config", cmd[cmd.index("--config") + 1]]
    cfg_path = Path(cmd[cmd.index("--config") + 1])
    warm_file = cfg_path.with_name(cfg_path.stem + ".warm-start")
    if a.keep is not None:   # --keep: these clients' starts, the first as the last kept, all in the server's list
        keep = [Path(f) for f in a.keep.split(",") if f]
        if keep:
            shutil.copyfile(keep[0], warm_file)
            warm_file.with_name(warm_file.name + "s").write_text(json.dumps(
                [{"ids": json.loads(f.read_text(encoding="utf-8")), "uses": len(keep) - i, "last": time.time() - i}
                 for i, f in enumerate(keep)]), encoding="utf-8")
        else:
            warm_file.unlink(missing_ok=True)
            warm_file.with_name(warm_file.name + "s").unlink(missing_ok=True)
    elif a.shape != "oc19k":
        shutil.copyfile(GATEWAY_WARM, warm_file)   # as the gateway starts it
    elif OC_WARM.exists():                         # this shape's own start, kept by its last run
        shutil.copyfile(OC_WARM, warm_file)
    rec = {"gap_s": gap_s, "after_s": after_s, "pre": pre, "card_free_s": round(time.monotonic() - last_exit, 2),
           "warm_file": warm_file.exists()}
    logp = OUT / f"{stem}.server.log"
    elog = Path(json.loads(cfg_path.read_text(encoding="utf-8"))["log"])   # the engine's own lines (one file a tag)
    e0 = elog.stat().st_size if elog.exists() else 0
    with logp.open("w", encoding="utf-8") as lf:
        t0 = perf_counter()
        sampler.mark = f"{tag} start"
        # pre ...low: the server (and the engine it starts) at Low disk priority, as Task Scheduler starts the gateway
        rec["launch_io"] = 1 if pre.endswith("low") else None
        with disk_priority(rec["launch_io"]):
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            wait_ready(logp, proc)   # server.py loads at start; its "ready:" line is when the gateway calls it ready,
            rec["engine_ready_s"] = round(perf_counter() - t0, 2)
            if warm_t:               # ...and the gateway's, now, only once the read-back is done
                warm_t.join()
                rec["read_back"] = warm_box
            rec["ready_s"] = round(perf_counter() - t0, 2)
            if a.dry:
                stream.elog = elog
            sampler.pids = engine_pids(proc)
            sampler.mark = f"{tag} ready"
            time.sleep(after_s)   # the independent variable: when the chat comes after ready
            plain = first_request(a.shape)                 # --again builds on this, not on --prefix's
            body, msgs = with_prefix(*plain, a.prefix)
            sampler.mark = f"{tag} chat"
            keys = ("first_reasoning_s", "first_tool_s", "first_content_s", "wall_s", "finish", "timings", "usage",
                    "reasoning_chars", "content", "tool_calls", "text_sha12", "max_gap_s", "max_gap_at_s", "answer", "first_top")
            title, tt = {}, None
            if a.title:
                tt = threading.Thread(target=title_chat, args=(msgs, PORT, title), daemon=True)
                tt.start()
            req = {**body, "messages": msgs, "tools": body.get("tools") or TOOLS, "stream": True, "max_tokens": a.max_tokens,
                   "temperature": 0, "stream_options": {"include_usage": True}}
            if a.logprobs:   # the first answer token's top alternatives (batch slots give them for max_tokens 1)
                req.update(logprobs=True, top_logprobs=a.logprobs)
            second, sb = {}, None
            if a.second:   # --second D: a short chat of another client D s after this one (who waits behind its read)
                def go_second(box=second):
                    time.sleep(a.second)
                    box.update(stream({"messages": [{"role": "user", "content": "Say hello in five words."}],
                                       "stream": True, "max_tokens": 32, "temperature": 0,
                                       "stream_options": {"include_usage": True}}))
                sb = threading.Thread(target=go_second, daemon=True)
                sb.start()
            st = stream(req)
            rec["chat"] = {k: st.get(k) for k in keys}
            # one send per chat: a dict built as {k: stream(...).get(k) for k in keys} sent it once per key (8:52 AM:
            # 14 sends of each hello and again chat, each field from a different send)
            pick = lambda x: {k: x.get(k) for k in keys}
            if a.hello:   # --hello: then another client's short chat (no tools): the engine goes on to another start
                rec["hello"] = pick(stream({"messages": [{"role": "user", "content": "Say hello in five words."}],
                                            "stream": True, "max_tokens": 32, "temperature": 0,
                                            "stream_options": {"include_usage": True}}))
            if a.again:   # --again A|B: per text, the shape's request (without --prefix) with the text before its first
                # user message (shares only the start); "-": the shape's request as it is (8:31 AM: built on the
                # prefixed one, "-" sent the first chat again)
                rec["again"] = [pick(stream({**req, "messages": with_prefix(*plain, "" if t == "-" else t)[1]}))
                                for t in a.again.split("|")]
            if sb:
                sb.join()
                rec["second"] = {"after_s": a.second, **{k: second.get(k) for k in keys}}
            if tt:
                tt.join()
                rec["title"] = {k: title.get(k) for k in (*keys, "error")}
            if a.follow:
                sampler.mark = f"{tag} follow"
                fo = stream({**req, "messages": follow_messages(msgs)})
                rec["follow"] = {k: fo.get(k) for k in keys}
            if a.pin_dir:   # a start pinned by this chat is written to --pin-dir on a thread: let it land first
                rec["pin_save_wait_s"] = wait_pin_save(elog, e0, 1 + bool(a.second) + bool(a.hello) + len([t for t in a.again.split("|") if t]) + bool(a.title) + bool(a.follow))
            sampler.mark = f"{tag} done"
            print(f"[{tag}] card free {rec['card_free_s']} s at start, ready {rec['ready_s']} s, chat +{after_s:.0f} s: "
                  f"first reasoning {st.get('first_reasoning_s')} s, timings {st.get('timings')}"
                  + (f"; title {title.get('wall_s')} s" if a.title else "")
                  + (f"; follow-up first reasoning {rec['follow'].get('first_reasoning_s')} s, timings "
                     f"{rec['follow'].get('timings')}" if a.follow else ""), flush=True)
        finally:
            stop_server(proc)
            if a.shape == "oc19k" and warm_file.exists():
                shutil.copyfile(warm_file, OC_WARM)
    with elog.open("rb") if elog.exists() else open(os.devnull, "rb") as ef:
        ef.seek(e0)
        engine_text = ef.read().decode("utf-8", errors="replace")
    rec["engine_log"] = [ln.strip() for ln in (logp.read_text(encoding="utf-8", errors="replace") + "\n" +
                                               engine_text).splitlines()
                         if "read " in ln and " tokens in " in ln or "warm start" in ln or "strata serve: prompt" in ln
                         or "read's wall" in ln or "VRAM pressure guard" in ln or "expert cache" in ln
                         or "reading the prompt" in ln or "routed experts in VRAM" in ln or "pinned" in ln
                         or "lazy slot" in ln or "slot " in ln and "made" in ln or "pin-dir" in ln or "auto pin" in ln or "engine started" in ln]
    # did the chat meet the warm start mid-read (the real first chat's case) or after it? a race of ~0.5 s either way
    warm = [ln for ln in rec["engine_log"] if "[strata] warm start: " in ln and ("stopped" in ln or " read " in ln)]
    rec["warm_start"] = ("stopped" if "stopped" in warm[-1] else "read") if warm else "none"
    return rec


# --dry: server.py's stand-in.  It says ready as server.py does and writes the engine's start lines from the config it
# was given (the flags the run composed), then waits to be stopped.
DRY_SERVER = r"""
import json, sys, time
cfg = json.load(open(sys.argv[2], encoding="utf-8"))
with open(cfg["log"], "a", encoding="utf-8") as f:
    f.write("[strata] dry engine started: " + cfg["exe"] + " --serve " + " ".join(cfg["args"]) + "\n")
    f.write("strata-poly: loaded in 1.0 s; 800 of 10240 routed experts in VRAM (1.3 GiB), 12 CPU threads\n")
print("dry server: loading", flush=True)
print("ready: http://127.0.0.1:0", flush=True)
time.sleep(3600)
"""


class DryStream:
    """--dry: stream()'s stand-in.  Its answer is a function of the request's messages and tools alone, so two runs that
    send the same chat get the same text and logprobs; prompt tokens are the request's JSON length / 4.  A chat after
    one with the same tools in this run is "taken up" at 3,802 tokens."""

    def __init__(self):
        self.seen = set()

    def __call__(self, body, port=PORT):
        import hashlib as _h
        key = json.dumps([body.get("messages"), body.get("tools")], sort_keys=True)
        h = _h.sha256(key.encode()).hexdigest()
        n = len(key) // 4
        tools = json.dumps(body.get("tools"), sort_keys=True)
        reused = 3802 if body.get("tools") and tools in self.seen else 0
        self.seen.add(tools)
        if reused and os.environ.get("DRY_FORK"):   # DRY_FORK=1: a taken-up start answers differently (the fork the
            h = _h.sha256((key + "fork").encode()).hexdigest()   # proof must catch)
        answer = "dry " + h[:16]
        # server.py's chunk shape, through stream()'s own parser: the reasoning token first, its logprobs keyed by
        # the delta's key ("reasoning_content"), then usage and timings
        lp = None
        if body.get("logprobs"):
            top = [{"token": f"t{i // 2}{h[i:i + 2]}", "logprob": -0.1 * (i + 1) - int(h[i], 16) / 100}
                   for i in range(0, 2 * body["top_logprobs"], 2)]
            lp = {"reasoning_content": [{"token": top[0]["token"], "logprob": top[0]["logprob"], "top_logprobs": top}]}
        chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
                  {"choices": [{"index": 0, "delta": {"reasoning_content": answer}, **({"logprobs": lp} if lp else {})}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
                  {"choices": [], "usage": {"prompt_tokens": n, "completion_tokens": 1,
                                            "prompt_tokens_details": {"cached_tokens": reused}},
                   "timings": {"cache_n": reused, "prompt_n": n - reused}}]
        st = read_sse([b"data: " + json.dumps(c).encode() + b"\n" for c in chunks] + [b"data: [DONE]\n"], perf_counter())
        with self.elog.open("a", encoding="utf-8") as f:   # where the engine's own serve line goes
            f.write(f"strata serve: prompt {n} tokens = {reused} reused + {n - reused} read in 1 ms (1.0 tok/s), "
                    f"1 generated in 1 ms (1.0 tok/s)\n")
        return st

    elog: Path = Path(os.devnull)


def wait_pin_save(elog: Path, e0: int, chats: int = 1, most_s: float = 30.0) -> float | None:
    """When the engine pinned a new prompt start after this run's chats ("auto-pinned shared prefix", printed just
    after each chat's "strata serve: prompt" line), the seconds until it says the start's file in --pin-dir was
    written ("auto pin ... saved" / "not saved"); None when it pinned nothing new.  A chat's lines reach the log
    after its answer did: this waits for its serve line, then up to 2 s for a pin line after it."""
    t0 = time.monotonic()
    served = None
    while elog.exists() and time.monotonic() - t0 < most_s:
        with elog.open("rb") as f:
            f.seek(e0)
            text = f.read().decode("utf-8", errors="replace")
        if "saved to --pin-dir" in text or "not saved" in text:
            return round(time.monotonic() - t0, 2)
        if text.count("strata serve: prompt") >= chats:
            served = served or time.monotonic()
            if "auto-pinned shared prefix" not in text and time.monotonic() - served > 2.0:
                return None
        time.sleep(0.05)
    return round(time.monotonic() - t0, 2) if elog.exists() else None


def stop_gateway_engine():
    """POST /admin/stop on the live gateway (it parks on this lease and reloads when it ends) and wait for its engine"""
    import urllib.request
    req = urllib.request.Request("http://127.0.0.1:11435/admin/stop", data=json.dumps({"force": True}).encode(),
                                 method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        print("gateway:", r.read().decode(), flush=True)
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower().startswith("strata-poly"):
            try:
                p.wait(60)
            except psutil.Error:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=None, help="strata-poly.exe (default: latest's)")
    ap.add_argument("--runs", default="2:5,60:5,2:90",
                    help="gap:after[:pre] per run, comma separated; pre = churnN (N GB filled and freed just before), read, "
                         "evict (both shards dropped from the file cache), evictwarm (dropped, then read back as the "
                         "gateway does, ready after it), plecold (the PLE table, shard 2, dropped) or plecoldlow (dropped, "
                         "and the server started at Low disk priority as Task Scheduler starts the gateway)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--shape", choices=("14k", "19k", "oc19k", "gw19k"), default="14k",
                    help="the first prompt: 19k = the fixture padded to OpenCode's 18,993 tokens at 04:32; oc19k = the "
                         "same size in OpenCode's shape (a ~3.7K-token system turn with tools, which server.py keeps as "
                         "this shape's warm start for the next run); gw19k = the gateway's warm-start start (OpenCode's tools) "
                         "+ the fixture, ~19K")
    ap.add_argument("--terminal", default=None, help="another PolyStrata checkout's terminal/ (a server.py change)")
    ap.add_argument("--extra", default="", help="engine flags replacing latest's (a config arm)")
    ap.add_argument("--tag", default="", help="written into the result file's name: <time>-<tag>.json")
    ap.add_argument("--start", default=None, help="gw19k: the kept start (a .warm-start file) its chat is built from "
                    "(default the gateway's): one client's system turn and tools")
    ap.add_argument("--keep", default=None, help="comma-separated .warm-start files: the starts the server has kept "
                    "(first = the last kept; all in its .warm-starts list); empty: none kept")
    ap.add_argument("--second", type=float, default=0.0, help="a short chat of another client this many s after the "
                    "first chat: its first output says how long it waited behind the first chat's read")
    ap.add_argument("--pin-dir", default=None, help="the server's \"pin_dir\": the folder the engine saves each client's "
                    "prompt start in after its first chat and pins them from when it starts (PolyStrata fix/first-chat-read)")
    ap.add_argument("--env", action="append", default=[], help="K=V for the server and its engine (repeatable)")
    ap.add_argument("--prefix", default="", help="text put before the first chat's first user message")
    ap.add_argument("--again", default="", help="after the first chat, per |-separated text the same request with it "
                    "before its first user message: chats that share only the start (rec['again'], a list)")
    ap.add_argument("--set", action="append", default=[], help="k=<json> in the server's config (e.g. basinkv=false)")
    ap.add_argument("--logprobs", type=int, default=0, help="the chats ask for the first token's top N logprobs")
    ap.add_argument("--dry", action="store_true", help="off the card: a stand-in server and engine answering as a "
                    "function of each prompt, to check what the runs send before a lease")
    ap.add_argument("--hello", action="store_true", help="after the first chat, a short chat without tools (before --again)")
    ap.add_argument("--title", action="store_true", help="OpenCode's ~176-token title chat beside the first chat")
    ap.add_argument("--follow", action="store_true", help="the next turn: a read call and ~3.9K tokens of its result")
    a = ap.parse_args()
    if a.start:
        global START
        START = Path(a.start)
    import latest_engine
    a.binary = a.binary or latest_engine.config()["exe"]
    if a.dry:
        global stream
        stream = DryStream()
    else:
        require_rtx3070("reload_first_chat")
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + (f"-{a.tag}" if a.tag else "")
    sampler = Sampler(OUT / f"{stamp}.samples.jsonl")
    out = {"at": stamp, "binary": a.binary, "runs": []}
    if any(spec.count(":") > 1 and ("evict" in spec or "plecold" in spec) for spec in a.runs.split(",")):
        stop_gateway_engine()   # nothing may map the files when they are dropped from the cache
    last_exit = time.monotonic()   # the gateway's engine left when the lease began
    try:
        for spec in a.runs.split(","):
            parts = spec.split(":")
            gap, after, pre = float(parts[0]), float(parts[1]), (parts[2] if len(parts) > 2 else "")
            try:
                out["runs"].append(one_run(gap, after, a, sampler, last_exit, stamp, pre))
            except Exception as e:
                out["runs"].append({"gap_s": gap, "after_s": after, "error": str(e)})
                print(f"[g{gap:.0f}-a{after:.0f}] ERROR {e}", flush=True)
            last_exit = time.monotonic()
    finally:
        sampler.close()
        (OUT / f"{stamp}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"wrote {OUT / (stamp + '.json')}")


if __name__ == "__main__":
    if "--dry" in sys.argv:
        main()
    else:
        with rtx3070_lease("reload_first_chat"):
            main()

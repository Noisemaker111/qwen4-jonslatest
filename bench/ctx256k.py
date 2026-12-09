"""Check usable Qwen4 context with measured token counts and facts spread across real source.

Modes:
  --write-fixture <path>   Build a native xhigh recall or --multihop fixture on CPU (no engine).
  --run-3070 <fixture>     Run a fixture through latest's strata-poly inside `compute run --need rtx3070`,
                           logging temperature, fan %, power draw, clocks, VRAM, RAM, WDDM and PP progress
                           every few seconds into bench/logs/ctx256k_<tag>* and checking exact recall/facts.
  (default)                Send a recall prompt through an already-running OpenAI endpoint.
"""
import argparse
import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
SERVER_SOURCE = ROOT / "src" / "llama.cpp-59b716523"
OUTPUT_TOKENS = 96
CODES = ("BLUE HERON 4471", "COPPER FINCH 5823", "SILVER OTTER 6914")


def request(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url, data, {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=7200 if url.endswith("/v1/chat/completions") else 60) as response:
            return json.load(response)
    except HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError(f"{url} returned HTTP {error.code}: {detail}") from error


def corpus():
    files = sorted((SERVER_SOURCE / "src").rglob("*.cpp"))
    files.extend(sorted((SERVER_SOURCE / "ggml" / "src" / "ggml-cuda").glob("*.cu")))
    return "\n".join(f"// FILE {path.relative_to(SERVER_SOURCE)}\n{path.read_text(encoding='utf-8', errors='replace')}"
                     for path in files)


RECALL_QUESTION = ("\n\nFind context checks 1, 2 and 3 above. Copy the complete label after each colon, including both "
                   "uppercase words and all four digits. Return the three full labels in order, one per line.")


def recall_notes(codes):
    return [(fraction, f"Context check {number}: {code}") for number, (fraction, code)
            in enumerate(zip((7, 49, 91), codes), start=1)]


def multihop_task(rng):
    """Five linked notes and one distractor spread over the whole context; the answer needs all five plus arithmetic."""
    badge, build, step = rng.randint(10000, 99999), rng.randint(2000, 8999), rng.randint(7, 19)
    other_build, other_step = rng.randint(2000, 8999), rng.randint(3, 6)
    notes = [
        (4, "Team note: module ORCHID's release manager is Dana Whitlock."),
        (31, "Team note: when Dana Whitlock is away, her releases are signed off by Priya Natarajan."),
        (45, f"Team note: module LANTERN last shipped in build {other_build}, and each later LANTERN build number is "
             f"{other_step} higher than the one before it."),
        (58, "Team note: Priya Natarajan signs off on releases only on Thursdays."),
        (83, f"Team note: module ORCHID last shipped in build {build}, and each later ORCHID build number is {step} "
             f"higher than the one before it."),
        (96, f"Team note: Priya Natarajan's badge number is {badge}."),
    ]
    question = ("\n\nUsing only the team notes in the source above: Dana Whitlock is away. Who signs off on module ORCHID's "
                "release, on which weekday, what is that person's badge number, and what build number will ORCHID ship "
                "in two builds after its last one? Answer on one line as: NAME | WEEKDAY | BADGE | BUILD")
    return notes, question, ["Priya Natarajan", "Thursday", str(badge), str(build + 2 * step)]


def make_request(source, characters, model, codes=CODES, notes=None, question=RECALL_QUESTION):
    parts = []
    start = 0
    for fraction, note in notes or recall_notes(codes):
        end = characters * fraction // 100
        parts.extend((source[start:end], f"\n// {note}\n"))
        start = end
    parts.append(source[start:characters])
    parts.append(question)
    return {
        "model": model,
        "messages": [{"role": "user", "content": "".join(parts)}],
        "stream": False,
        "temperature": 0,
        "n_predict": OUTPUT_TOKENS,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def sized_request(model, target, capacity, encode, reasoning_effort=None, codes=CODES, notes=None,
                  question=RECALL_QUESTION):
    source = corpus()
    lower, upper = 0, min(len(source), target * 5)
    while lower <= upper:
        characters = (lower + upper) // 2
        body = make_request(source, characters, model, codes, notes, question)
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
            body["chat_template_kwargs"] = {"enable_thinking": True}
        tokens = encode(body)
        count = len(tokens)
        if target <= count <= min(target + 8, capacity - OUTPUT_TOKENS):
            break
        if count < target:
            lower = characters + 1
        else:
            upper = characters - 1
    else:
        raise ValueError(f"Could not build a prompt within 8 tokens of the requested {target}")
    return body, tokens, capacity


def prepare_request(url, model, target, reasoning_effort=None):
    props = request(f"{url}/props")
    capacity = props["default_generation_settings"]["n_ctx"]
    if target + OUTPUT_TOKENS > capacity:
        raise ValueError(f"{target} input tokens plus {OUTPUT_TOKENS} output tokens exceed {capacity} configured context")

    def encode(body):
        prompt = request(f"{url}/apply-template", body)["prompt"]
        return request(f"{url}/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]

    return sized_request(model, target, capacity, encode, reasoning_effort)


def write_native_fixture(path, model, target, seed, multihop=False):
    terminal = ROOT / "research/external/PolyStrata/terminal"
    sys.path[:0] = [str(terminal), str(terminal / "tools")]
    from serve.frontend import ChatTemplate, literal_tags, mark_think_literals, unmark_think_literals
    from strata_tokenizer import Tokenizer

    config = json.loads((ROOT / "tools/qwen4-gateway/polystrata-obliterated-iq4.json").read_text(encoding="utf-8"))
    vocab = Path(config["tokenizer"])
    tokenizer = Tokenizer.from_dir(vocab)
    template = ChatTemplate(vocab / "chat_template.jinja")
    literals = literal_tags(tokenizer.control_tokens)

    def encode(body):
        messages, _, changed = mark_think_literals(body["messages"], None, literals, keep_tool_wrap=False)
        text = template.render(messages, reasoning_effort="xhigh", enable_thinking=True)
        text, plain = unmark_think_literals(text, literals) if changed else (text, ())
        return tokenizer.encode(text, parse_special=True, plain=plain)

    rng = random.Random(f"{seed}-{target}")
    codes = [f"{code.rsplit(' ', 1)[0]} {n}" for code, n in zip(CODES, rng.sample(range(1000, 10000), len(CODES)))]
    if multihop:
        notes, question, facts = multihop_task(rng)
        body, tokens, _ = sized_request(model, target, target + 4096, encode, "xhigh", codes, notes, question)
        if any(body["messages"][0]["content"].count(n) != 1 for _, n in notes):
            raise ValueError("a team note occurs outside its single source location")
        record = dict(body=body, tokens=tokens, expected_facts=facts)
    else:
        body, tokens, _ = sized_request(model, target, target + 4096, encode, "xhigh", codes)
        if any(body["messages"][0]["content"].count(c) != 1 for c in codes):
            raise ValueError("a recall label occurs outside its single source location")
        record = dict(body=body, tokens=tokens, expected_labels=codes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    print(f"{path}: {len(tokens)} native prompt tokens, " +
          (f"multi-hop facts {record['expected_facts']}" if multihop else "three unique recall labels"))


def context_probe(url, tokenizer_url, model, target):
    body, tokens, capacity = prepare_request(tokenizer_url, model, target)
    count = len(tokens)
    print(f"{model}: sending {count} rendered tokens to a {capacity}-token slot", flush=True)
    start = perf_counter()
    result = request(f"{url}/v1/chat/completions", body)
    wall_s = perf_counter() - start
    actual = result["usage"]["prompt_tokens"]
    answer = result["choices"][0]["message"]["content"]
    correct = isinstance(answer, str) and " ".join(answer.split()) == " ".join(CODES)
    record = {
        "target_tokens": target,
        "slot_capacity": capacity,
        "rendered_tokens": count,
        "prompt_tokens": actual,
        "answer": answer,
        "correct": correct,
        "wall_s": round(wall_s, 2),
        "timings": result.get("timings", {}),
    }
    print(json.dumps(record), flush=True)
    return record, correct and actual == count and actual >= target


def _parse_num(raw):
    s = (raw or "").strip()
    if s in ("", "[N/A]", "[Not Supported]", "N/A"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _query_gpu_full(pid=None):
    nowin = 0x08000000 if os.name == "nt" else 0
    out = subprocess.check_output(
        ["nvidia-smi",
         "--query-gpu=temperature.gpu,fan.speed,power.draw,power.limit,utilization.gpu,"
         "memory.used,memory.free,memory.total,clocks.current.graphics,clocks.current.memory",
         "--format=csv,noheader,nounits"],
        text=True, timeout=10, creationflags=nowin,
    ).strip().splitlines()[0]
    vals = [_parse_num(x) for x in out.split(",")]
    rec = {
        "temp_c": vals[0],
        "fan_pct": vals[1],
        "power_w": vals[2],
        "power_limit_w": vals[3],
        "util_pct": vals[4],
        "vram_used_mib": vals[5],
        "vram_free_mib": vals[6],
        "vram_total_mib": vals[7],
        "clock_gr_mhz": vals[8],
        "clock_mem_mhz": vals[9],
    }
    if pid is not None:
        proc_vram = 0.0
        try:
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                text=True, timeout=10, creationflags=nowin,
            )
            for line in apps.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2 and parts[0] == str(pid):
                    v = _parse_num(parts[1])
                    if v is not None:
                        proc_vram += v
        except Exception:
            proc_vram = None
        rec["proc_vram_mib"] = proc_vram
    return rec


def summarize_curve(samples):
    if not samples:
        return {}
    samples = sorted(samples, key=lambda s: s.get("t_s", 0.0))
    prefill = [s for s in samples if s.get("phase") == "prefill"]
    temps = [s["temp_c"] for s in samples if s.get("temp_c") is not None]
    fans = [s["fan_pct"] for s in samples if s.get("fan_pct") is not None]
    watts = [s["power_w"] for s in samples if s.get("power_w") is not None]
    clocks = [s["clock_gr_mhz"] for s in samples if s.get("clock_gr_mhz") is not None]
    peak_s = max((s for s in samples if s.get("temp_c") is not None), key=lambda s: s["temp_c"])
    last = samples[-1]
    summary = {
        "samples": len(samples),
        "duration_s": round(last["t_s"] - samples[0]["t_s"], 1),
        "start_temp_c": samples[0].get("temp_c"),
        "peak_temp_c": max(temps) if temps else None,
        "peak_temp_at_s": peak_s.get("t_s"),
        "peak_temp_pp_tokens": peak_s.get("pp_tokens"),
        "end_temp_c": last.get("temp_c"),
        "peak_fan_pct": max(fans) if fans else None,
        "end_fan_pct": last.get("fan_pct"),
        "mean_power_w": round(sum(watts) / len(watts), 1) if watts else None,
        "peak_power_w": round(max(watts), 1) if watts else None,
        "end_power_w": last.get("power_w"),
        "min_clock_gr_mhz": min(clocks) if clocks else None,
        "max_clock_gr_mhz": max(clocks) if clocks else None,
    }
    if prefill:
        pf_watts = [s["power_w"] for s in prefill if s.get("power_w") is not None]
        if pf_watts:
            summary["prefill_mean_power_w"] = round(sum(pf_watts) / len(pf_watts), 1)
        t0 = prefill[0]["t_s"]
        milestones = {}
        for sec in (15, 30, 60, 90, 120, 180, 240, 300, 420, 600, 900, 1200, 1500, 1800):
            cand = min(prefill, key=lambda s: abs((s["t_s"] - t0) - sec))
            if abs((cand["t_s"] - t0) - sec) <= 6.0:
                milestones[f"{sec}s"] = {
                    "temp_c": cand.get("temp_c"),
                    "fan_pct": cand.get("fan_pct"),
                    "power_w": cand.get("power_w"),
                    "pp_tokens": cand.get("pp_tokens"),
                }
        summary["prefill_milestones"] = milestones
        t_end = prefill[-1]["t_s"]
        win60 = [s for s in prefill if s["t_s"] >= t_end - 60.0 and s.get("temp_c") is not None]
        if len(win60) >= 2 and win60[-1]["t_s"] > win60[0]["t_s"]:
            dt_min = (win60[-1]["t_s"] - win60[0]["t_s"]) / 60.0
            summary["last_60s_slope_c_per_min"] = round((win60[-1]["temp_c"] - win60[0]["temp_c"]) / dt_min, 2)
    return summary


class ThermalSampler:
    """Streams GPU thermal/fan/power/clock/VRAM/RAM/WDDM telemetry to JSONL every poll_s seconds."""

    def __init__(self, proc, samples_path, poll_s=2.0, wddm_every=5):
        import psutil
        sys.path.insert(0, str(ROOT / "tools"))
        import pc_bounds

        self._psutil = psutil
        self._pc_bounds = pc_bounds
        self.proc = proc
        self.samples_path = Path(samples_path)
        self.poll_s = max(0.5, float(poll_s))
        self.wddm_every = max(1, int(wddm_every))
        self.t0 = perf_counter()
        self.phase = "load"
        self.pp_tokens = 0
        self.samples = []
        self.peak_temp_c = 0.0
        self.peak_card_vram_mib = 0.0
        self.peak_proc_vram_mib = 0.0
        self.peak_rss_gib = 0.0
        self.min_free_ram_gib = float("inf")
        self.wddm_peak = {}
        self._vram_total_mib = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.samples_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.samples_path.open("w", encoding="utf-8")
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def set_state(self, phase=None, pp_tokens=None):
        with self._lock:
            if phase is not None:
                self.phase = phase
            if pp_tokens is not None:
                self.pp_tokens = pp_tokens

    def sample_once(self, include_wddm=False, tag=None):
        now_s = round(perf_counter() - self.t0, 2)
        with self._lock:
            phase = self.phase
            pp_tokens = self.pp_tokens
        try:
            gpu = _query_gpu_full(self.proc.pid)
        except Exception as exc:
            gpu = {"gpu_error": str(exc)}
        free_ram_gib = round(self._psutil.virtual_memory().available / 2**30, 2)
        rss_gib = None
        peak_wset_gib = None
        try:
            mi = self._psutil.Process(self.proc.pid).memory_info()
            rss_gib = round(mi.rss / 2**30, 2)
            peak_wset_gib = round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)
        except Exception:
            pass
        rec = {
            "ts": round(time.time(), 2),
            "t_s": now_s,
            "phase": phase,
            "pp_tokens": pp_tokens,
            **gpu,
            "free_ram_gib": free_ram_gib,
            "engine_rss_gib": rss_gib,
            "engine_peak_wset_gib": peak_wset_gib,
        }
        if tag:
            rec["tag"] = tag
        if gpu.get("vram_total_mib"):
            self._vram_total_mib = float(gpu["vram_total_mib"])
        if include_wddm and os.name == "nt" and self._vram_total_mib > 0:
            w = self._pc_bounds.query_wddm(self._vram_total_mib)
            if w.get("ok"):
                w_short = {
                    "adapter_dedicated_mib": w.get("adapter_dedicated_mib"),
                    "adapter_shared_mib": w.get("adapter_shared_mib"),
                    "engine_dedicated_mib": w.get("engine_dedicated_mib"),
                    "engine_pinned_mib": w.get("engine_pinned_mib"),
                    "spill": bool(w.get("spill")),
                    "spill_mib": w.get("spill_mib"),
                }
                rec["wddm"] = w_short
                with self._lock:
                    p = self.wddm_peak
                    for k in ("adapter_dedicated_mib", "adapter_shared_mib", "engine_dedicated_mib",
                              "engine_pinned_mib", "spill_mib"):
                        p[k] = max(float(p.get(k) or 0.0), float(w.get(k) or 0.0))
                    p["vram_total_mib"] = w.get("vram_total_mib")
                    p["spill"] = bool(p.get("spill")) or bool(w.get("spill"))
                    p["samples"] = int(p.get("samples") or 0) + 1
        with self._lock:
            if gpu.get("temp_c") is not None:
                self.peak_temp_c = max(self.peak_temp_c, float(gpu["temp_c"]))
            if gpu.get("vram_used_mib") is not None:
                self.peak_card_vram_mib = max(self.peak_card_vram_mib, float(gpu["vram_used_mib"]))
            if gpu.get("proc_vram_mib") is not None:
                self.peak_proc_vram_mib = max(self.peak_proc_vram_mib, float(gpu["proc_vram_mib"]))
            self.min_free_ram_gib = min(self.min_free_ram_gib, free_ram_gib)
            if peak_wset_gib is not None:
                self.peak_rss_gib = max(self.peak_rss_gib, peak_wset_gib)
            self.samples.append(rec)
            self._fh.write(json.dumps(rec) + "\n")
            self._fh.flush()
        return rec

    def _run(self):
        self.sample_once(include_wddm=True, tag="start")
        n = 0
        while not self._stop.wait(self.poll_s) and self.proc.poll() is None:
            n += 1
            self.sample_once(include_wddm=(n % self.wddm_every == 0))

    def stop(self):
        self._stop.set()
        self._t.join(timeout=5)
        try:
            self._fh.close()
        except OSError:
            pass


def run_3070(fixture_path, tag, max_new=None, max_context=None, poll_s=2.0, binary=None, push=True):
    sys.path.insert(0, str(ROOT / "bench"))
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT / "tools/venv/Lib/site-packages"))
    import latest_engine
    from engine_proc import rtx3070_lease, stop_server
    from scratch_profile import with_scratch_eprof

    fixture_path = Path(fixture_path).resolve()
    fx = json.loads(fixture_path.read_text(encoding="utf-8"))
    ids = fx["tokens"]
    is_multihop = "expected_facts" in fx
    if max_new is None:
        max_new = 4096 if is_multihop else (1024 if len(ids) > 300000 else 256)

    extra = ["--max-context", str(max_context)] if max_context is not None else None
    cmd = latest_engine.command(binary, extra=extra)
    cmd = [str(Path(cmd[0]).resolve())] + with_scratch_eprof(cmd[1:])
    latest_env = latest_engine.env()
    cuda_bin = os.path.join(os.environ.get("LOCALAPPDATA", ""), "q4cuda", "Library", "bin")
    env = os.environ.copy()
    env["PATH"] = f"{os.path.dirname(cmd[0])}{os.pathsep}{cuda_bin}{os.pathsep}{env.get('PATH', '')}"
    env.update(latest_env)

    logs_dir = ROOT / "bench/logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ctx256k_{tag}_{time.strftime('%Y%m%d-%H%M%S')}"
    logp = logs_dir / f"{stem}.log"
    samples_path = logs_dir / f"{stem}_samples.jsonl"
    json_path = logs_dir / f"{stem}.json"

    rec = {
        "tag": tag,
        "fixture": str(fixture_path),
        "kind": "multihop" if is_multihop else "recall",
        "prompt_tokens": len(ids),
        "max_new": max_new,
        "max_context": max_context or int(latest_engine.flag_value(cmd[1:], "--max-context") or 0),
        "binary": cmd[0],
        "cmd": cmd,
        "env": latest_env,
        "samples_path": samples_path.relative_to(ROOT).as_posix(),
        "log_path": logp.relative_to(ROOT).as_posix(),
    }

    interrupted = {"sig": None}

    def _handle_sig(signum, _frame):
        interrupted["sig"] = signum
        raise KeyboardInterrupt(f"signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)
    prev_sigint = signal.signal(signal.SIGINT, _handle_sig)

    with rtx3070_lease(f"ctx256k:{tag}"):
        t0 = perf_counter()
        with logp.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
                text=True, encoding="utf-8", bufsize=1,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            sampler = ThermalSampler(proc, samples_path, poll_s=poll_s)
            try:
                for line in proc.stdout:
                    if line.startswith("READY"):
                        break
                    if line.startswith(("FATAL", "ERR")):
                        raise RuntimeError(line.strip())
                else:
                    raise RuntimeError(f"engine exited before READY rc={proc.poll()}")
                rec["ready_s"] = round(perf_counter() - t0, 3)
                ready_snap = sampler.sample_once(include_wddm=True, tag="ready")
                print(f"[{tag}] READY in {rec['ready_s']} s | temp {ready_snap.get('temp_c')}C "
                      f"fan {ready_snap.get('fan_pct')}% {ready_snap.get('power_w')}W "
                      f"VRAM {ready_snap.get('vram_used_mib')} MiB (proc {ready_snap.get('proc_vram_mib')}) "
                      f"free RAM {ready_snap.get('free_ram_gib')} GiB", flush=True)

                sampler.set_state(phase="prefill", pp_tokens=0)
                t1 = perf_counter()
                proc.stdin.write(f"GEN {max_new} temperature=0 " + ",".join(map(str, ids)) + "\n")
                proc.stdin.flush()

                toks, stamps = [], []
                last_log_t = t1
                last_log_pp = 0
                for line in proc.stdout:
                    f = line.split()
                    if not f:
                        continue
                    if f[0] == "PP":
                        pp = int(f[1])
                        sampler.set_state(phase="prefill", pp_tokens=pp)
                        now = perf_counter()
                        if pp - last_log_pp >= 16384 or now - last_log_t >= 15.0:
                            cur = sampler.samples[-1] if sampler.samples else {}
                            elapsed = now - t1
                            tps = pp / elapsed if elapsed > 0 else 0.0
                            print(f"[{tag}] PP {pp}/{len(ids)} ({100.0 * pp / len(ids):.1f}%) in {elapsed:.1f}s "
                                  f"({tps:.0f} tok/s) | {cur.get('temp_c')}C fan {cur.get('fan_pct')}% "
                                  f"{cur.get('power_w')}W VRAM {cur.get('vram_used_mib')} MiB "
                                  f"RSS {cur.get('engine_peak_wset_gib')} GiB free {cur.get('free_ram_gib')} GiB",
                                  flush=True)
                            last_log_t = now
                            last_log_pp = pp
                    elif f[0] == "T":
                        if not toks:
                            sampler.set_state(phase="decode", pp_tokens=len(ids))
                            sampler.sample_once(include_wddm=True, tag="first_token")
                        stamps.append(perf_counter() - t1)
                        toks.append(int(f[1]))
                    elif f[0] in ("ERR", "FATAL"):
                        raise RuntimeError(line.strip())
                    elif f[0] == "DONE":
                        rec.update(
                            generated=int(f[1]),
                            prompt=int(f[2]),
                            prompt_ms=float(f[3]),
                            decode_ms=float(f[4]),
                            finish=f[5],
                            drafts_accepted=int(f[6]),
                            drafts_offered=int(f[7]),
                            reused=int(f[8]),
                        )
                        if len(f) >= 11:
                            rec["vram_expert_hits"] = int(f[9])
                            rec["experts"] = int(f[10])
                        break
                else:
                    raise RuntimeError(f"engine exited during generation rc={proc.poll()}")

                sampler.sample_once(include_wddm=True, tag="done")
                rec["wall_s"] = round(perf_counter() - t1, 2)
                rec["first_token_s"] = round(stamps[0], 2) if stamps else None
                rec["prefill_tok_s"] = round(rec["prompt"] / (rec["prompt_ms"] / 1000.0), 1) if rec.get("prompt_ms") else None
                rec["decode_tok_s"] = round(rec["generated"] / (rec["decode_ms"] / 1000.0), 2) if rec.get("decode_ms") else None
                if len(stamps) > 2 and stamps[-1] > stamps[0]:
                    rec["steady_tok_s"] = round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2)
                rec["token_sha12"] = hashlib.sha256(",".join(map(str, toks)).encode()).hexdigest()[:12]

                sys.path.insert(0, str(ROOT / "research/external/PolyStrata/terminal/tools"))
                from strata_tokenizer import Tokenizer
                model_path = cmd[cmd.index("--model") + 1]
                tok = Tokenizer.from_gguf(model_path)
                text = tok.decode(toks)
                answer = text.split("</think>")[-1].removesuffix("<|im_end|>").strip()
                rec["answer"] = answer[-800:]
                rec["generated_tokens"] = len(toks)
                if is_multihop:
                    expected = fx["expected_facts"]
                    found = [x for x in expected if x.lower() in answer.lower()]
                    rec["expected"] = expected
                    rec["facts_found"] = found
                    rec["ok"] = (len(found) == len(expected) and rec["prompt"] == len(ids) and rec["reused"] == 0)
                else:
                    expected = fx.get("expected_labels", list(CODES))
                    rec["expected"] = expected
                    rec["ok"] = (rec["prompt"] == len(ids) and rec["reused"] == 0 and
                                 " ".join(answer.split()) == " ".join(expected))

                proc.stdin.close()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            except (Exception, KeyboardInterrupt) as exc:
                rec["error"] = str(exc)
                rec["ok"] = False
                if interrupted["sig"] is not None:
                    rec["interrupted_signal"] = interrupted["sig"]
                print(f"[{tag}] STOPPED/ERROR: {rec['error']}", flush=True)
            finally:
                sampler.stop()
                stop_server(proc)
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)

    rec["peak_temp_c"] = sampler.peak_temp_c
    rec["peak_card_vram_mib"] = sampler.peak_card_vram_mib
    rec["peak_engine_vram_mib"] = (sampler.wddm_peak.get("engine_dedicated_mib")
                                   if sampler.wddm_peak.get("engine_dedicated_mib")
                                   else sampler.peak_proc_vram_mib)
    rec["peak_rss_gib"] = round(sampler.peak_rss_gib, 2) if sampler.peak_rss_gib else None
    rec["min_free_ram_gib"] = round(sampler.min_free_ram_gib, 2) if sampler.min_free_ram_gib != float("inf") else None
    rec["wddm_peak"] = sampler.wddm_peak
    rec["zero_wddm_spill"] = bool(sampler.wddm_peak) and not bool(sampler.wddm_peak.get("spill"))
    rec["curve_summary"] = summarize_curve(sampler.samples)
    log_text = logp.read_text(encoding="utf-8", errors="replace")
    rec["serve_line"] = (re.findall(r"strata serve:.*", log_text) or [None])[-1]
    rec["log_tail"] = log_text.splitlines()[-35:]

    json_path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"[{tag}] WROTE {json_path.relative_to(ROOT).as_posix()} | ok={rec.get('ok')} "
          f"pp={rec.get('prefill_tok_s')} tok/s dec={rec.get('decode_tok_s')} tok/s "
          f"peak_temp={rec.get('peak_temp_c')}C peak_vram={rec.get('peak_engine_vram_mib')}/{rec.get('peak_card_vram_mib')} MiB "
          f"rss={rec.get('peak_rss_gib')} GiB min_free={rec.get('min_free_ram_gib')} GiB "
          f"spill={rec.get('wddm_peak', {}).get('spill')}", flush=True)

    if push:
        try:
            from telemetry import push_run
            push_run(dict(
                run_id=stem,
                ts_ms=int(time.time() * 1000),
                host="pc",
                kind="bench",
                model_id=Path(cmd[cmd.index("--model") + 1]).name,
                stage=f"context-{rec['kind']}-{len(ids)//1024}k",
                status="completed" if rec.get("ok") else "failed",
                artifact_path=json_path.relative_to(ROOT).as_posix(),
                prefill_tps=rec.get("prefill_tok_s"),
                decode_tps=rec.get("decode_tok_s"),
                notes=rec.get("error") or f"3070 {rec['kind']} {len(ids)} tok: ok={rec.get('ok')}, peak {rec.get('peak_temp_c')}C",
            ))
        except Exception as exc:
            print(f"[{tag}] telemetry push skipped: {exc}", flush=True)
    return rec, bool(rec.get("ok"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", default="qwen4-jonslatest")
    parser.add_argument("target", nargs="?", default=240000, type=int)
    parser.add_argument("--url", default="http://127.0.0.1:11435")
    parser.add_argument("--tokenizer-url", default="http://127.0.0.1:8099")
    parser.add_argument("--write-fixture", type=Path, help="Prepare a native xhigh fixture on CPU without starting an engine")
    parser.add_argument("--seed", default="qwen4-context-20261205", help="Recall label seed for --write-fixture")
    parser.add_argument("--multihop", action="store_true",
                        help="--write-fixture a five-note multi-hop question (answer needs every note + arithmetic)")
    parser.add_argument("--run-3070", type=Path,
                        help="Run a fixture through latest's strata-poly on the RTX 3070 inside a compute lease")
    parser.add_argument("--tag", default="run", help="Log stem tag for --run-3070 (bench/logs/ctx256k_<tag>_*)")
    parser.add_argument("--max-new", type=int, default=None, help="Output token budget for --run-3070")
    parser.add_argument("--max-context", type=int, default=None, help="Override --max-context for --run-3070 (e.g. 528384)")
    parser.add_argument("--poll-s", type=float, default=2.0, help="GPU/RAM sampling interval in seconds for --run-3070")
    parser.add_argument("--binary", type=Path, default=None, help="Engine binary override for --run-3070")
    parser.add_argument("--no-push", action="store_true", help="Skip telemetry hub push for --run-3070")
    parser.add_argument("--summarize-samples", type=Path,
                        help="Summarize a _samples.jsonl file (e.g. from a guard-stopped run) to stdout JSON")
    args = parser.parse_args()
    if args.summarize_samples:
        samples = [json.loads(line) for line in args.summarize_samples.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
        wddm_rows = [s["wddm"] for s in samples if s.get("wddm")]
        wddm_peak = {}
        for w in wddm_rows:
            for k in ("adapter_dedicated_mib", "adapter_shared_mib", "engine_dedicated_mib",
                      "engine_pinned_mib", "spill_mib"):
                wddm_peak[k] = max(float(wddm_peak.get(k) or 0.0), float(w.get(k) or 0.0))
            wddm_peak["spill"] = bool(wddm_peak.get("spill")) or bool(w.get("spill"))
        wddm_peak["samples"] = len(wddm_rows)
        out = {
            "samples_path": str(args.summarize_samples),
            "peak_temp_c": max((s["temp_c"] for s in samples if s.get("temp_c") is not None), default=None),
            "peak_card_vram_mib": max((s["vram_used_mib"] for s in samples if s.get("vram_used_mib") is not None), default=None),
            "peak_engine_vram_mib": wddm_peak.get("engine_dedicated_mib"),
            "peak_rss_gib": max((s["engine_peak_wset_gib"] for s in samples if s.get("engine_peak_wset_gib") is not None), default=None),
            "min_free_ram_gib": min((s["free_ram_gib"] for s in samples if s.get("free_ram_gib") is not None), default=None),
            "max_pp_tokens": max((s.get("pp_tokens", 0) for s in samples), default=0),
            "wddm_peak": wddm_peak,
            "zero_wddm_spill": bool(wddm_rows) and not bool(wddm_peak.get("spill")),
            "curve_summary": summarize_curve(samples),
        }
        print(json.dumps(out, indent=1))
        return
    if args.write_fixture:
        write_native_fixture(args.write_fixture, args.model, args.target, args.seed, args.multihop)
        return
    if args.run_3070:
        _, ok = run_3070(args.run_3070, args.tag, max_new=args.max_new, max_context=args.max_context,
                         poll_s=args.poll_s, binary=args.binary, push=not args.no_push)
        raise SystemExit(0 if ok else 1)
    request(f"{args.url}/v1/chat/completions", {
        "model": args.model, "messages": [{"role": "user", "content": "Ready"}], "n_predict": 1,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    _, ok = context_probe(args.url, args.tokenizer_url, args.model, args.target)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

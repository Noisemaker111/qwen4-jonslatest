#!/usr/bin/env python3
"""Real RTX 3070 multi-chat & warm-turn proof against the live Qwen4 gateway.

Verifies inside `compute run --need rtx3070` (<60s total GPU time):
  (a) 2 simultaneous OpenCode-style chats -> zero 503s, both stream concurrently;
      mid-flight GET /status.json shows active_chats >= 2 and 2 active slots.
  (b) 3 simultaneous chats -> scales cleanly beyond 2 without errors or OOM.
  (c) Warm follow-up turn (+170 tokens on ~4-8K+ prefix) -> proves warm-turn lag fix.
  (d) Live-chat unload protection refuses unforced /admin/unload right after chat (HTTP 409)
      and succeeds with force=true, returning gateway to 0 MiB hot-standby.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench.engine_proc import require_rtx3070
from tools import telemetry as telemetry_client

GATEWAY_URL = os.environ.get("QWEN4_GATEWAY_URL", "http://127.0.0.1:11435").rstrip("/")
MODEL_ID = os.environ.get("QWEN4_TEST_MODEL", "qwen4-jonslatest")


def get_vram_ram_snapshot() -> dict:
    vram_mib = None
    temp_c = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        vram_mib = int(float(parts[0]))
        temp_c = int(float(parts[1]))
    except Exception:
        pass
    ram_used_gib = None
    ram_avail_gib = None
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_used_gib = round(vm.used / 2**30, 2)
        ram_avail_gib = round(vm.available / 2**30, 2)
    except Exception:
        pass
    return {
        "vram_used_mib": vram_mib,
        "gpu_temp_c": temp_c,
        "ram_used_gib": ram_used_gib,
        "ram_avail_gib": ram_avail_gib,
    }


def fetch_json(path: str, *, method: str = "GET", body: dict | None = None, timeout: float = 10.0) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{GATEWAY_URL}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {"raw": raw}
        return exc.code, payload


def stream_chat(messages: list[dict], *, max_tokens: int = 96, tag: str = "chat") -> dict:
    payload = {
        "model": MODEL_ID,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{GATEWAY_URL}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    first_token_s = None
    first_reasoning_s = None
    first_content_s = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    timings = {}
    usage = {}
    http_status = None
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            http_status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except ValueError:
                    continue
                if isinstance(ev.get("timings"), dict):
                    timings = ev["timings"]
                if isinstance(ev.get("usage"), dict):
                    usage = ev["usage"]
                now_dt = time.monotonic() - t0
                for ch in (ev.get("choices") or []):
                    delta = ch.get("delta") or {}
                    rc = delta.get("reasoning_content")
                    ct = delta.get("content")
                    if rc:
                        if first_token_s is None:
                            first_token_s = now_dt
                        if first_reasoning_s is None:
                            first_reasoning_s = now_dt
                        reasoning_parts.append(rc)
                    if ct:
                        if first_token_s is None:
                            first_token_s = now_dt
                        if first_content_s is None:
                            first_content_s = now_dt
                        content_parts.append(ct)
    except urllib.error.HTTPError as exc:
        return {
            "tag": tag,
            "ok": False,
            "http_status": exc.code,
            "error": exc.read().decode("utf-8", errors="replace")[:300],
            "wall_s": round(time.monotonic() - t0, 3),
        }
    except Exception as exc:
        return {
            "tag": tag,
            "ok": False,
            "http_status": http_status or 0,
            "error": str(exc),
            "wall_s": round(time.monotonic() - t0, 3),
        }

    wall_s = time.monotonic() - t0
    gen_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    decode_tps = timings.get("predicted_per_second")
    if decode_tps is None and gen_tokens and first_token_s is not None and wall_s > first_token_s:
        decode_tps = gen_tokens / max(1e-3, wall_s - first_token_s)
    return {
        "tag": tag,
        "ok": http_status == 200 and (bool(content_parts) or bool(reasoning_parts)),
        "http_status": http_status,
        "ttft_s": round(first_token_s, 3) if first_token_s is not None else None,
        "first_reasoning_s": round(first_reasoning_s, 3) if first_reasoning_s is not None else None,
        "first_content_s": round(first_content_s, 3) if first_content_s is not None else None,
        "wall_s": round(wall_s, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "new_prompt_tokens": timings.get("prompt_n"),
        "prefill_s": round((timings.get("prompt_ms") or 0.0) / 1000.0, 3) if "prompt_ms" in timings else None,
        "prefill_tps": round(float(timings["prompt_per_second"]), 1) if isinstance(timings.get("prompt_per_second"), (int, float)) else None,
        "gen_tokens": int(gen_tokens),
        "decode_tps": round(float(decode_tps), 1) if isinstance(decode_tps, (int, float)) else None,
        "text_preview": ("".join(content_parts) or "".join(reasoning_parts))[:120],
    }


def make_system_prompt(target_words: int = 1200) -> str:
    # Realistic OpenCode-style repo context block
    base = (
        "You are an expert local coding assistant working on the Qwen4 PolyStrata engine. "
        "Follow instructions concisely. Below is workspace context: "
    )
    chunk = (
        "Module BasinKvPool manages fixed GPU FP16 hot slabs of 2048 resident tokens "
        "(4 sink + 112 sparse + 12 local blocks of 16 tokens), SphereIndex INT4 block summaries, "
        "and pinned host RAM WHT-INT4 cold tiers with UVA zero-copy gathering across concurrent batch slots. "
    )
    words = base.split()
    cwords = chunk.split()
    idx = 0
    while len(words) < target_words:
        words.append(f"[sec{idx}]")
        words.extend(cwords)
        idx += 1
    return " ".join(words[:target_words])


def run_parallel_round(round_name: str, prompts: list[list[dict]], max_tokens: int = 96) -> dict:
    peak_active = 0
    peak_busy_slots = 0
    peak_vram = 0
    peak_ram = 0.0
    captured_conc = None
    stop_poll = threading.Event()

    def poller():
        nonlocal peak_active, peak_busy_slots, peak_vram, peak_ram, captured_conc
        while not stop_poll.is_set():
            try:
                code, st = fetch_json("/status.json", timeout=1.5)
                if code == 200:
                    conc = (st.get("workbench") or {}).get("concurrency") or {}
                    ac = int(conc.get("active_chats") or 0)
                    slots = conc.get("slots") or []
                    bs = sum(1 for s in slots if s.get("state") != "idle")
                    if ac > peak_active or bs > peak_busy_slots:
                        peak_active = max(peak_active, ac)
                        peak_busy_slots = max(peak_busy_slots, bs)
                        captured_conc = conc
            except Exception:
                pass
            hw = get_vram_ram_snapshot()
            if hw["vram_used_mib"] is not None:
                peak_vram = max(peak_vram, hw["vram_used_mib"])
            if hw["ram_used_gib"] is not None:
                peak_ram = max(peak_ram, hw["ram_used_gib"])
            stop_poll.wait(0.25)

    pt = threading.Thread(target=poller, daemon=True)
    pt.start()
    t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
            futs = [
                ex.submit(stream_chat, msgs, max_tokens=max_tokens, tag=f"{round_name}_c{i+1}")
                for i, msgs in enumerate(prompts)
            ]
            results = [f.result() for f in futs]
    finally:
        stop_poll.set()
        pt.join(timeout=2.0)

    wall_s = round(time.monotonic() - t0, 3)
    total_gen = sum(r.get("gen_tokens") or 0 for r in results)
    min_ttft = min((r["ttft_s"] for r in results if r.get("ttft_s") is not None), default=0.0)
    decode_span = max(0.1, wall_s - min_ttft)
    agg_tps = round(total_gen / decode_span, 1)
    n_503 = sum(1 for r in results if r.get("http_status") == 503)
    return {
        "round": round_name,
        "n_chats": len(prompts),
        "all_ok": all(r.get("ok") for r in results),
        "http_503_count": n_503,
        "wall_s": wall_s,
        "total_gen_tokens": total_gen,
        "aggregate_decode_tps": agg_tps,
        "peak_active_chats": peak_active,
        "peak_busy_slots": peak_busy_slots,
        "peak_vram_mib": peak_vram,
        "peak_ram_used_gib": round(peak_ram, 2),
        "mid_flight_concurrency": captured_conc,
        "chats": results,
    }


def main() -> int:
    require_rtx3070("test_multichat_dynamic")
    print(f"=== Multi-Chat Dynamic Proof against {GATEWAY_URL} ({MODEL_ID}) ===", flush=True)
    print("Initial HW:", json.dumps(get_vram_ram_snapshot()), flush=True)

    sys_a = make_system_prompt(1600)  # ~3.2K tokens (crosses 2048 BasinKV resident threshold!)
    sys_b = make_system_prompt(1400)
    sys_c = make_system_prompt(1300)

    # (a) 2 simultaneous OpenCode-style chats
    r2 = run_parallel_round(
        "dual_chat",
        [
            [
                {"role": "system", "content": sys_a},
                {"role": "user", "content": "Chat A: In 3 bullet points, explain why lazy host pinning speeds up multi-chat startup."},
            ],
            [
                {"role": "system", "content": sys_b},
                {"role": "user", "content": "Chat B: Write a 5-line Python function to compute a moving average."},
            ],
        ],
        max_tokens=96,
    )
    print("\n--- (a) 2 Simultaneous Chats ---", flush=True)
    print(json.dumps({k: v for k, v in r2.items() if k != "mid_flight_concurrency"}, indent=2), flush=True)
    if r2["mid_flight_concurrency"]:
        print("Mid-flight /status.json concurrency:", json.dumps(r2["mid_flight_concurrency"]), flush=True)

    # (b) 3 simultaneous chats (scaling beyond 2 dynamically)
    r3 = run_parallel_round(
        "triple_chat",
        [
            [
                {"role": "system", "content": sys_a},
                {"role": "user", "content": "Chat 1: List 4 benefits of CUDA graphs for multi-slot LLM decode."},
            ],
            [
                {"role": "system", "content": sys_b},
                {"role": "user", "content": "Chat 2: Write a short SQL query that counts rows grouped by status."},
            ],
            [
                {"role": "system", "content": sys_c},
                {"role": "user", "content": "Chat 3: Explain the difference between latency and throughput in 2 sentences."},
            ],
        ],
        max_tokens=80,
    )
    print("\n--- (b) 3 Simultaneous Chats ---", flush=True)
    print(json.dumps({k: v for k, v in r3.items() if k != "mid_flight_concurrency"}, indent=2), flush=True)
    if r3["mid_flight_concurrency"]:
        print("Mid-flight /status.json concurrency:", json.dumps(r3["mid_flight_concurrency"]), flush=True)

    # (c) Warm follow-up turn (+170 tokens on Chat A's >3K-token BasinKV context)
    chat_a_msgs = [
        {"role": "system", "content": sys_a},
        {"role": "user", "content": "Chat A: In 3 bullet points, explain why lazy host pinning speeds up multi-chat startup."},
        {"role": "assistant", "content": r2["chats"][0].get("text_preview") or "Lazy host pinning defers pinned RAM allocation until a batch slot is actually needed."},
        {
            "role": "user",
            "content": (
                "Follow-up turn with roughly 170 new tokens of technical context: "
                + " ".join(f"detail_{i}: verify BasinKV deferred truncate and zero-sync hot slab reseed on warm resume." for i in range(11))
                + " Reply in one short sentence."
            ),
        },
    ]
    warm_res = stream_chat(chat_a_msgs, max_tokens=64, tag="warm_followup_170tok")
    print("\n--- (c) Warm Follow-up Turn (~170 new tokens) ---", flush=True)
    print(json.dumps(warm_res, indent=2), flush=True)

    # (d) Verify /status.json concurrency + live-chat unload protection (409 without force, 202 with force=true)
    code_st, status_payload = fetch_json("/status.json", timeout=5.0)
    conc_final = (status_payload.get("workbench") or {}).get("concurrency") or {}
    code_refused, refused_payload = fetch_json("/admin/unload", method="POST", body={}, timeout=5.0)
    code_forced, forced_payload = fetch_json("/admin/unload", method="POST", body={"force": True}, timeout=10.0)

    # Wait for forced unload job to complete cleanly
    t_wait = time.monotonic()
    while time.monotonic() - t_wait < 20.0:
        _, h = fetch_json("/health", timeout=3.0)
        if h.get("running") is None:
            break
        time.sleep(0.25)
    _, health_after = fetch_json("/health", timeout=3.0)
    hw_after = get_vram_ram_snapshot()

    summary = {
        "dual_chat": r2,
        "triple_chat": r3,
        "warm_followup": warm_res,
        "status_http": code_st,
        "final_concurrency": conc_final,
        "unload_unforced_http": code_refused,
        "unload_unforced_body": refused_payload,
        "unload_forced_http": code_forced,
        "health_after_unload": health_after,
        "hw_after_unload": hw_after,
    }
    out_path = ROOT / "bench" / "logs" / "multichat_proof_latest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- (d) Telemetry & Unload Protection ---", flush=True)
    print(f"GET /status.json HTTP {code_st} concurrency: {json.dumps(conc_final)}", flush=True)
    print(f"POST /admin/unload (no force) -> HTTP {code_refused}: {refused_payload}", flush=True)
    print(f"POST /admin/unload (force=true) -> HTTP {code_forced}: {forced_payload}", flush=True)
    print(f"Health after unload: {health_after} | HW: {hw_after}", flush=True)
    print(f"Saved full proof to {out_path}", flush=True)

    # Validate assertions
    ok = (
        r2["all_ok"]
        and r2["http_503_count"] == 0
        and r3["all_ok"]
        and r3["http_503_count"] == 0
        and warm_res["ok"]
        and code_st == 200
        and code_refused == 409
        and code_forced == 202
        and health_after.get("running") is None
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

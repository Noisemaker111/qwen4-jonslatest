#!/usr/bin/env python3
"""SparkModelBench / RigMark runner for the local Qwen4 latest (qwen4-jonslatest).

Wires Enntity/sparkmodelbench (staggered multi-chat C2/C4, 16K-128K 2-hop needles,
prompt-logprob fidelity, and RigMark Quality 12 tasks) against the local Qwen4
gateway (default http://127.0.0.1:11435/v1, model qwen4-jonslatest), wrapped in
the gateway's engine guard (tools/qwen4-gateway/engine_guard.py) inside `compute run --need rtx3070`, and piped directly into tools/telemetry.py + bench/logs/sparkmodelbench/.

Examples:
    python bench/run_sparkmodelbench.py --dry-run
    python bench/run_sparkmodelbench.py --self-test
    python bench/run_sparkmodelbench.py --lanes staggered --streams 2 --stagger-rounds 1 --stagger-warmup 0
    python bench/run_sparkmodelbench.py --lanes staggered --streams 2 4
    python bench/run_sparkmodelbench.py --lanes needles --needles-depths 16384 32768
    python bench/run_sparkmodelbench.py --lanes fidelity
    python bench/run_sparkmodelbench.py --lanes quality --quality-allow-no-docker
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime
import hashlib
import json
import os
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SPARK_ROOT = REPO_ROOT / "research" / "external" / "sparkmodelbench"
QUALITY_ROOT = SPARK_ROOT / "upstream" / "rigmark-quality"
DEFAULT_OUT_DIR = REPO_ROOT / "bench" / "logs" / "sparkmodelbench"
DEFAULT_BASE_URL = "http://127.0.0.1:11435/v1"
DEFAULT_MODEL = "qwen4-jonslatest"
DEFAULT_CONTEXT_LIMIT = 266240
DEFAULT_QUALITY_IMAGE = "rigmark-quality-runtime:0.4"

DOCKER_QUALITY_TASKS = frozenset({
    "python-expiry",
    "node-idempotency",
    "go-worker-pool",
    "go-transfer-ledger",
    "statement-redact",
    "arkade-add",
})

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if SPARK_ROOT.is_dir() and str(SPARK_ROOT) not in sys.path:
    sys.path.insert(0, str(SPARK_ROOT))

sys.path.insert(0, str(REPO_ROOT / "tools" / "qwen4-gateway"))
import engine_guard  # noqa: E402  (the gateway's own guard: this bench drives the gateway)
from bench.engine_proc import rtx3070_lease  # noqa: E402
from tools import telemetry as telemetry_client  # noqa: E402


# ---------------------------------------------------------------------------
# URL, protocol & hardware helpers
# ---------------------------------------------------------------------------


def normalize_base_url(raw_url: str) -> tuple[str, str]:
    """Return (root_url_without_v1, v1_url) from either '...:11435' or '...:11435/v1'."""
    cleaned = (raw_url or DEFAULT_BASE_URL).strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid --base-url: {raw_url!r}")
    if cleaned.endswith("/v1"):
        root = cleaned[:-3].rstrip("/")
    else:
        root = cleaned
    return root, f"{root}/v1"


def is_local_url(root_url: str) -> bool:
    host = (urllib.parse.urlparse(root_url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def load_protocol() -> dict[str, Any]:
    proto_path = SPARK_ROOT / "protocol.json"
    if not proto_path.is_file():
        raise FileNotFoundError(
            f"Missing SparkModelBench checkout at {SPARK_ROOT}. "
            "Clone https://github.com/Enntity/sparkmodelbench into research/external/sparkmodelbench."
        )
    return json.loads(proto_path.read_text(encoding="utf-8"))


def git_head(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def _http_get_json(url: str, timeout: float = 4.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"raw": raw}


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 10.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"raw": raw}


def check_local_gateway_idle(root_url: str) -> dict[str, Any]:
    """Query local gateway /status.json or /health to verify no live requests are active."""
    info: dict[str, Any] = {"reachable": False, "busy": False}
    try:
        code, st = _http_get_json(f"{root_url}/status.json", timeout=3.0)
        if code == 200 and isinstance(st, dict) and "workbench" in st:
            wb = st.get("workbench") or {}
            conc = wb.get("concurrency") or {}
            active_req = int(wb.get("active_requests") or 0)
            active_chats = int(conc.get("active_chats") or 0)
            running = wb.get("running")
            standby = wb.get("standby")
            loading = wb.get("loading")
            busy = bool(active_req > 0 or active_chats > 0 or loading is not None or running is not None)
            info.update({
                "reachable": True,
                "source": "status.json",
                "running": running,
                "standby": standby,
                "loading": loading,
                "active_requests": active_req,
                "active_chats": active_chats,
                "busy": busy,
            })
            return info
    except Exception:
        pass
    try:
        code, h = _http_get_json(f"{root_url}/health", timeout=3.0)
        if code == 200 and isinstance(h, dict):
            active_req = int(h.get("active_requests") or 0)
            running = h.get("running")
            loading = h.get("loading")
            busy = bool(active_req > 0 or loading is not None or running is not None)
            info.update({
                "reachable": True,
                "source": "health",
                "running": running,
                "standby": h.get("standby"),
                "loading": loading,
                "active_requests": active_req,
                "busy": busy,
            })
            return info
    except Exception:
        pass
    return info


def preflight_guard(root_url: str, *, allow_warm_gateway: bool = False) -> dict[str, Any]:
    """Enforce the gateway engine guard's launch limits (<=80C, >=8 GiB RAM, no games, idle GPU/gateway)."""
    gw = check_local_gateway_idle(root_url) if is_local_url(root_url) else {"reachable": False, "busy": False}
    if gw.get("reachable"):
        if int(gw.get("active_requests") or 0) > 0 or int(gw.get("active_chats") or 0) > 0 or gw.get("loading"):
            raise engine_guard.GuardError(
                f"local gateway busy (active_requests={gw.get('active_requests')}, "
                f"active_chats={gw.get('active_chats')}, loading={gw.get('loading')})"
            )
        if gw.get("running") is not None and not allow_warm_gateway:
            raise engine_guard.GuardError(
                f"local gateway already running model {gw.get('running')!r}; wait for idle or pass --allow-warm-gateway"
            )

    try:
        temp_c = engine_guard.check(before_launch=True)
    except engine_guard.GuardError as exc:
        msg = str(exc)
        # Allow the gateway's own idle hot-standby engine only if GPU is idle, RAM >= launch floor,
        # no games are running, and gateway confirms zero active requests.
        is_standby_only = (
            "overlapping engine process running" in msg
            and is_local_url(root_url)
            and gw.get("reachable")
            and not gw.get("busy")
            and gw.get("standby") is not None
        )
        is_warm_allowed = (
            allow_warm_gateway
            and is_local_url(root_url)
            and gw.get("reachable")
            and int(gw.get("active_requests") or 0) == 0
            and int(gw.get("active_chats") or 0) == 0
            and ("overlapping engine process running" in msg or "GPU already busy" in msg)
        )
        if not (is_standby_only or is_warm_allowed):
            raise
        temp_c = engine_guard.check(before_launch=False)
        import psutil
        avail_gib = psutil.virtual_memory().available / 2**30
        if avail_gib < engine_guard.MIN_FREE_RAM_GIB:
            raise engine_guard.GuardError(
                f"only {avail_gib:.1f} GiB RAM free (need {engine_guard.MIN_FREE_RAM_GIB:.1f})"
            ) from exc
        if is_standby_only:
            _, util, mem, _ = engine_guard.gpu_stats()
            if util >= 35 or mem >= 3000:
                raise engine_guard.GuardError(
                    f"GPU already busy (util {util}%, {mem} MiB used)"
                ) from exc

    t_c, util, vram_mib, power_w = engine_guard.gpu_stats()
    import psutil
    avail_gib = round(psutil.virtual_memory().available / 2**30, 2)
    return {
        "gpu_temp_c": t_c,
        "gpu_util_pct": util,
        "vram_used_mib": vram_mib,
        "gpu_power_w": round(power_w, 1),
        "ram_avail_gib": avail_gib,
        "gateway": gw,
        "checked_temp_c": temp_c,
    }


class LiveGuardMonitor:
    """Polls the gateway engine guard every 5s during a live run (thermal <=80C, >=4 GiB RAM, game yield)."""

    def __init__(self, poll_interval_s: float = 5.0):
        self.poll_interval_s = poll_interval_s
        self.tripped = threading.Event()
        self._stop = threading.Event()
        self.reason: str | None = None
        self.peak_temp_c: int = 0
        self.peak_vram_mib: int = 0
        self.min_ram_avail_gib: float | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="sparkmodelbench-guard", daemon=True)
        self._thread.start()

    def _sample_once(self) -> None:
        temp = engine_guard.check(before_launch=False)
        self.peak_temp_c = max(self.peak_temp_c, temp)
        try:
            _, _, mem, _ = engine_guard.gpu_stats()
            self.peak_vram_mib = max(self.peak_vram_mib, mem)
        except Exception:
            pass
        try:
            import psutil
            avail = round(psutil.virtual_memory().available / 2**30, 2)
            if self.min_ram_avail_gib is None or avail < self.min_ram_avail_gib:
                self.min_ram_avail_gib = avail
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_interval_s):
            try:
                self._sample_once()
            except engine_guard.GuardError as exc:
                self.reason = str(exc)
                self.tripped.set()
                return
            except Exception:
                pass

    def check_now(self) -> None:
        if self.tripped.is_set():
            raise engine_guard.GuardError(self.reason or "live hardware guard tripped")
        try:
            self._sample_once()
        except engine_guard.GuardError as exc:
            self.reason = str(exc)
            self.tripped.set()
            raise

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return {
            "tripped": self.tripped.is_set(),
            "reason": self.reason,
            "peak_temp_c": self.peak_temp_c or None,
            "peak_vram_mib": self.peak_vram_mib or None,
            "min_ram_avail_gib": self.min_ram_avail_gib,
        }


def unload_local_gateway(root_url: str) -> dict[str, Any]:
    """Force-unload the local gateway after a benchmark so the 3070 returns to 0 MiB standby."""
    if not is_local_url(root_url):
        return {"skipped": "non-local endpoint"}
    code, body = _http_post_json(f"{root_url}/admin/unload", {"force": True}, timeout=10.0)
    deadline = time.monotonic() + 25.0
    health: dict[str, Any] = {}
    while time.monotonic() < deadline:
        try:
            _, health = _http_get_json(f"{root_url}/health", timeout=3.0)
            if health.get("running") is None:
                break
        except Exception:
            break
        time.sleep(0.25)
    return {"http_status": code, "response": body, "health_after": health}


# ---------------------------------------------------------------------------
# Lane 1: Staggered Multi-Chat Concurrency (C2 / C4)
# ---------------------------------------------------------------------------


def _sleep_until_monotonic(target_mono: float) -> None:
    """Windows-safe monotonic sleep guaranteeing time.monotonic() >= target_mono."""
    while True:
        rem = target_mono - time.monotonic()
        if rem <= 0:
            return
        time.sleep(min(rem, 0.01) if rem > 0.002 else 0)


def _staggered_topic(index: int) -> str:
    import field_guide  # upstream module in research/external/sparkmodelbench
    topics = field_guide.TOPICS
    return topics[index % len(topics)]


def capture_staggered_round(
    root_url: str,
    model: str,
    api_key: str,
    salt: str,
    *,
    streams: int,
    depth: int,
    output_tokens: int,
    interval_s: float,
    portable: bool,
    effort: str | None = None,
    after_first_visible: bool = False,
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Run N staggered field-guide streams arriving `interval_s` apart.

    Matches upstream SparkModelBench `field_guide.capture` prompt & SSE semantics,
    generalized to arbitrary N streams (C2, C4, etc.) with extra decode/stall metrics.
    """
    if streams < 1:
        raise ValueError("streams must be >= 1")
    epoch: list[float] = []
    barrier = threading.Barrier(streams, action=lambda: epoch.append(time.monotonic()))
    first_visible = concurrent.futures.Future()

    def _run_stream(index: int) -> dict[str, Any]:
        topic = _staggered_topic(index)
        facts = "\n".join(
            f"context-{index}-{i}: alpha beta gamma delta"
            for i in range(max(1, depth // 12))
        )
        prompt = (
            f"Benchmark salt: {salt}\nRead the unique reference context below before "
            f"answering the final request.\n{facts}\n\nFinal request:\n"
            f"Write a dense numbered field guide containing concise facts about {topic}. "
            "Start immediately with item 1. Use one short item per line, no introduction, "
            "no conclusion, and continue until the response limit."
        )
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": 0,
            "top_p": 1,
            "max_tokens": output_tokens,
        }
        if not portable:
            body["ignore_eos"] = True
            if effort in (None, "default"):
                body["chat_template_kwargs"] = {"enable_thinking": False}
        if effort and effort != "default":
            body["reasoning_effort"] = effort
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            f"{root_url}/v1/chat/completions",
            json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        barrier.wait()
        zero = epoch[0]
        scheduled_s = index * interval_s
        if after_first_visible and index:
            scheduled_s += first_visible.result() - zero
        _sleep_until_monotonic(zero + scheduled_s)
        start_s = time.monotonic() - zero
        row: dict[str, Any] = {
            "stream": index,
            "topic": topic,
            "scheduled_s": round(scheduled_s, 4),
            "start_s": round(start_s, 4),
            "events": [],
            "usage": {},
            "done": False,
            "http_status": None,
            "finish_reason": None,
            "error": None,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as response:
                row["http_status"] = int(response.status)
                for raw in response:
                    if not raw.startswith(b"data:"):
                        continue
                    value = raw[5:].strip()
                    if value == b"[DONE]":
                        row["done"] = True
                        break
                    chunk = json.loads(value.decode("utf-8", errors="replace"))
                    if chunk.get("error"):
                        raise ValueError(str(chunk["error"]))
                    if chunk.get("usage"):
                        row["usage"] = chunk["usage"]
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta") or {}
                        content_piece = delta.get("content")
                        reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning")
                        if content_piece or reasoning_piece:
                            now = time.monotonic()
                            if after_first_visible and index == 0 and content_piece and not first_visible.done():
                                first_visible.set_result(now)
                            row["events"].append({
                                "s": now - zero,
                                "visible": bool(content_piece),
                            })
                        if choice.get("finish_reason"):
                            row["finish_reason"] = choice["finish_reason"]
        except urllib.error.HTTPError as exc:
            row["http_status"] = int(exc.code)
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200].strip()
            except OSError:
                pass
            row["error"] = f"HTTP {exc.code}: {detail or exc.reason}"
        except (OSError, ValueError) as exc:
            row["error"] = str(exc)
        finally:
            if after_first_visible and index == 0 and not first_visible.done():
                first_visible.set_exception(RuntimeError(
                    f"first stream ended before visible output: {row['error'] or row['finish_reason']}"
                ))

        end_s = time.monotonic() - zero
        row["end_s"] = round(end_s, 4)
        times = [e["s"] for e in row["events"]]
        visible = [e["s"] for e in row["events"] if e["visible"]]
        row["event_count"] = len(times)
        row["visible_event_count"] = len(visible)
        row["ttft_s"] = round(times[0] - start_s, 4) if times else None
        row["first_event_at_s"] = times[0] if times else None
        row["first_visible_s"] = round(visible[0] - start_s, 4) if visible else None
        row["max_visible_gap_s"] = (
            round(max((b - a for a, b in zip(visible, visible[1:])), default=0.0), 4)
            if len(visible) >= 2
            else None
        )
        row["max_any_gap_s"] = (
            round(max((b - a for a, b in zip(times, times[1:])), default=0.0), 4)
            if len(times) >= 2
            else None
        )
        if len(visible) >= 2:
            worst = max(zip(visible, visible[1:]), key=lambda pair: pair[1] - pair[0])
            row["worst_visible_interval_s"] = [round(t, 4) for t in worst]
        prompt_tokens = row["usage"].get("prompt_tokens")
        completion_tokens = row["usage"].get("completion_tokens")
        if completion_tokens is None and times:
            completion_tokens = len(times)
        row["prompt_tokens"] = prompt_tokens
        row["completion_tokens"] = completion_tokens
        decode_window = (times[-1] - times[0]) if len(times) >= 2 else (end_s - (start_s + (row["ttft_s"] or 0.0)))
        if completion_tokens and completion_tokens > 0 and decode_window and decode_window > 0:
            row["decode_s"] = round(decode_window, 4)
            row["decode_tps"] = round(completion_tokens / decode_window, 2)
        else:
            row["decode_s"] = None
            row["decode_tps"] = None

        row["ok"] = bool(
            row["done"]
            and not row.get("error")
            and times
            and row.get("finish_reason") in ("stop", "length", None)
        )
        # Strict SparkModelBench completion check: visible output + exact output cap when non-portable
        exact_cap_ok = (
            (row["usage"].get("completion_tokens") == output_tokens)
            if not portable
            else bool((row["usage"].get("completion_tokens") or 0) > 0)
        )
        row["complete"] = bool(
            row["done"]
            and visible
            and not row.get("error")
            and (row["usage"].get("prompt_tokens") or 0) > 0
            and row.get("finish_reason") in ("stop", "length")
            and exact_cap_ok
        )
        row.pop("events")
        row["_visible_times"] = visible
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as pool:
        rows = list(pool.map(_run_stream, range(streams)))

    wall_s = round(max(r["end_s"] for r in rows) - min(r["start_s"] for r in rows), 4)
    total_prompt = sum(int(r.get("prompt_tokens") or 0) for r in rows)
    total_comp = sum(int(r.get("completion_tokens") or 0) for r in rows)
    ttfts = [r["ttft_s"] for r in rows if r.get("ttft_s") is not None]
    vis_gaps = [r["max_visible_gap_s"] for r in rows if r.get("max_visible_gap_s") is not None]
    any_gaps = [r["max_any_gap_s"] for r in rows if r.get("max_any_gap_s") is not None]
    stream_tps_vals = [r["decode_tps"] for r in rows if r.get("decode_tps") is not None]
    http_503 = sum(1 for r in rows if r.get("http_status") == 503)
    errors = [f"s{r['stream']}: {r['error']}" for r in rows if r.get("error")]

    first_events = [r["first_event_at_s"] for r in rows if r["first_event_at_s"] is not None]
    decode_span = max(r["end_s"] for r in rows) - min(first_events) if first_events else 0.0
    lead_visible = rows[0]["_visible_times"]
    for follower in rows[1:]:
        arrival, first = follower["start_s"], follower["first_event_at_s"]
        gaps = [(b - a) for a, b in zip(lead_visible, lead_visible[1:])
                if first is not None and a < first and b > arrival]
        follower["max_lead_visible_gap_while_waiting_s"] = round(max(gaps), 4) if gaps else None
        follower["arrived_during_lead_visible_output"] = bool(lead_visible and lead_visible[0] <= arrival < lead_visible[-1])
    for row in rows:
        del row["_visible_times"]
    agg_tok_s = round(total_comp / max(wall_s, 1e-6), 2) if total_comp else 0.0
    agg_decode_tps = round(total_comp / decode_span, 2) if total_comp and decode_span > 0 else 0.0

    return {
        "streams": streams,
        "salt": salt,
        "portable": portable,
        "complete": all(r["complete"] for r in rows),
        "all_ok": all(r["ok"] for r in rows),
        "complete_streams": sum(1 for r in rows if r["complete"]),
        "ok_streams": sum(1 for r in rows if r["ok"]),
        "http_503_count": http_503,
        "errors": errors,
        "wall_s": wall_s,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "aggregate_tok_s": agg_tok_s,
        "aggregate_decode_tps": agg_decode_tps,
        "median_stream_decode_tps": round(median(stream_tps_vals), 2) if stream_tps_vals else None,
        "median_ttft_s": round(median(ttfts), 4) if ttfts else None,
        "max_ttft_s": round(max(ttfts), 4) if ttfts else None,
        "max_visible_gap_s": round(max(vis_gaps), 4) if vis_gaps else None,
        "max_any_gap_s": round(max(any_gaps), 4) if any_gaps else None,
        "requests": rows,
    }


def summarize_staggered_level(level_rounds: list[dict[str, Any]], streams: int) -> dict[str, Any]:
    """Aggregate measured rounds for a single concurrency level (e.g. C2 or C4)."""
    measured = [r for r in level_rounds if not r.get("is_warmup")]
    if not measured:
        measured = list(level_rounds)
    walls = [r["wall_s"] for r in measured]
    agg_tps = [r["aggregate_tok_s"] for r in measured]
    agg_dec = [r["aggregate_decode_tps"] for r in measured]
    stream_dec = [r["median_stream_decode_tps"] for r in measured if r.get("median_stream_decode_tps") is not None]
    ttfts = [r["median_ttft_s"] for r in measured if r.get("median_ttft_s") is not None]
    vis_gaps = [r["max_visible_gap_s"] for r in measured if r.get("max_visible_gap_s") is not None]
    any_gaps = [r["max_any_gap_s"] for r in measured if r.get("max_any_gap_s") is not None]
    total_streams = sum(r["streams"] for r in measured)
    ok_streams = sum(r["ok_streams"] for r in measured)
    complete_streams = sum(r["complete_streams"] for r in measured)
    http_503 = sum(r["http_503_count"] for r in measured)
    total_prompt = sum(r["total_prompt_tokens"] for r in measured)
    total_comp = sum(r["total_completion_tokens"] for r in measured)
    return {
        "streams": streams,
        "measured_rounds": len(measured),
        "warmup_rounds": sum(1 for r in level_rounds if r.get("is_warmup")),
        "complete_rounds": sum(1 for r in measured if r["complete"]),
        "ok_rounds": sum(1 for r in measured if r["all_ok"]),
        "complete_streams": complete_streams,
        "ok_streams": ok_streams,
        "total_streams": total_streams,
        "all_complete": bool(measured) and all(r["complete"] for r in measured),
        "all_ok": bool(measured) and all(r["all_ok"] for r in measured),
        "http_503_count": http_503,
        "median_wall_s": round(median(walls), 3) if walls else None,
        "median_aggregate_tok_s": round(median(agg_tps), 2) if agg_tps else None,
        "median_aggregate_decode_tps": round(median(agg_dec), 2) if agg_dec else None,
        "median_stream_decode_tps": round(median(stream_dec), 2) if stream_dec else None,
        "median_ttft_s": round(median(ttfts), 3) if ttfts else None,
        "worst_visible_gap_s": round(max(vis_gaps), 3) if vis_gaps else None,
        "worst_any_gap_s": round(max(any_gaps), 3) if any_gaps else None,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
    }


def run_staggered_lane(
    root_url: str,
    model: str,
    api_key: str,
    *,
    streams_list: list[int],
    depth: int,
    output_tokens: int,
    interval_s: float,
    rounds: int,
    warmup: int,
    portable: bool,
    effort: str | None,
    trial: str,
    guard: LiveGuardMonitor | None = None,
    after_first_visible: bool = False,
) -> dict[str, Any]:
    levels: dict[str, Any] = {}
    for n_streams in streams_list:
        level_key = f"c{n_streams}"
        level_rounds: list[dict[str, Any]] = []
        total_iters = warmup + rounds
        for idx in range(total_iters):
            if guard is not None:
                guard.check_now()
            is_warmup = idx < warmup
            tag = f"warmup-{idx + 1}" if is_warmup else str(idx - warmup + 1)
            salt = f"{trial}-{level_key}-{tag}"
            rec = capture_staggered_round(
                root_url,
                model,
                api_key,
                salt,
                streams=n_streams,
                depth=depth,
                output_tokens=output_tokens,
                interval_s=interval_s,
                portable=portable,
                effort=effort,
                after_first_visible=after_first_visible,
            )
            rec["round"] = tag
            rec["is_warmup"] = is_warmup
            level_rounds.append(rec)
        levels[level_key] = {
            "summary": summarize_staggered_level(level_rounds, n_streams),
            "rounds": level_rounds,
        }
    return {
        "lane": "staggered",
        "settings": {
            "streams": streams_list,
            "depth": depth,
            "output_tokens": output_tokens,
            "interval_s": interval_s,
            "after_first_visible": after_first_visible,
            "rounds": rounds,
            "warmup": warmup,
            "portable": portable,
            "effort": effort,
        },
        "levels": levels,
    }


# ---------------------------------------------------------------------------
# Lane 2: Needles (16K-128K 2-hop long-context retrieval)
# ---------------------------------------------------------------------------


def run_needles_lane(
    root_url: str,
    model: str,
    api_key: str,
    *,
    context_limit: int,
    effort: str,
    protocol: dict[str, Any],
    depths_filter: list[int] | None = None,
    tables_override: int | None = None,
    queries_override: int | None = None,
    guard: LiveGuardMonitor | None = None,
) -> dict[str, Any]:
    import needles  # upstream module

    base_cfg = dict(protocol["needles"])
    depths = list(base_cfg["depths"])
    if depths_filter:
        wanted = set(depths_filter)
        depths = [d for d in depths if int(d["depth"]) in wanted]
        if not depths:
            raise ValueError(f"no protocol needle depths match {depths_filter}")
    tables_per_depth = int(tables_override if tables_override is not None else base_cfg["tables_per_depth"])
    queries_per_table = int(queries_override if queries_override is not None else base_cfg["queries_per_table"])

    all_cases: list[dict[str, Any]] = []
    depth_summary: dict[str, Any] = {}
    total_passed = 0
    total_cases = 0
    total_wall = 0.0

    # Run one depth at a time through upstream needles.run_needles so LiveGuardMonitor
    # can check temperature/RAM/games between long-context depths cleanly.
    for spec in depths:
        if guard is not None:
            guard.check_now()
        step_settings = dict(base_cfg)
        step_settings["depths"] = [spec]
        step_settings["tables_per_depth"] = tables_per_depth
        step_settings["queries_per_table"] = queries_per_table
        summary_step, raw_step = needles.run_needles(
            root_url, model, api_key, context_limit, effort, step_settings
        )
        depth_summary.update(summary_step["depths"])
        all_cases.extend(raw_step["cases"])
        total_passed += int(summary_step["passed"])
        total_cases += int(summary_step["total"])
        total_wall += float(summary_step["wall_s"])

    summary = {
        "passed": total_passed,
        "total": total_cases,
        "pass_rate": round(total_passed / total_cases, 4) if total_cases else None,
        "pass_pct": round(100.0 * total_passed / total_cases, 2) if total_cases else None,
        "wall_s": round(total_wall, 2),
        "depths": depth_summary,
    }
    return {
        "lane": "needles",
        "settings": {
            "seed": base_cfg["seed"],
            "depths": [int(d["depth"]) for d in depths],
            "tables_per_depth": tables_per_depth,
            "queries_per_table": queries_per_table,
            "effort": effort,
            "context_limit": context_limit,
        },
        "summary": summary,
        "cases": all_cases,
    }


# ---------------------------------------------------------------------------
# Lane 3: Fidelity (teacher-forced NLL via /v1/completions prompt logprobs)
# ---------------------------------------------------------------------------


def run_fidelity_lane(
    root_url: str,
    model: str,
    api_key: str,
    *,
    context_limit: int,
    portable: bool,
    protocol: dict[str, Any],
    guard: LiveGuardMonitor | None = None,
) -> dict[str, Any]:
    import fidelity  # upstream module

    if guard is not None:
        guard.check_now()
    plan = dict(protocol["fidelity"])
    corpus_path = SPARK_ROOT / plan["corpus"]
    summary, raw = fidelity.measure_fidelity(
        root_url, model, api_key, corpus_path, context_limit, portable, plan
    )
    return {
        "lane": "fidelity",
        "settings": {
            "corpus": plan["corpus"],
            "skip_tokens": plan.get("skip_tokens", 32),
            "portable": portable,
            "context_limit": context_limit,
        },
        "summary": summary,
        "raw": raw,
    }


# ---------------------------------------------------------------------------
# Lane 4: RigMark Quality (12 tasks)
# ---------------------------------------------------------------------------


def docker_image_ready(image: str) -> tuple[bool, str]:
    if not shutil.which("docker"):
        return False, "docker CLI not found in PATH"
    try:
        out = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return True, out.stdout.strip()
        err = (out.stderr or out.stdout or "image not found").strip().splitlines()[0]
        return False, f"docker image {image!r} unavailable: {err}"
    except Exception as exc:
        return False, f"docker check failed: {exc}"


def parse_quality_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    events = receipt.get("events") or []
    usage_rows = [e.get("usage") or {} for e in events]
    tokens = (
        sum(u["completion_tokens"] for u in usage_rows)
        if usage_rows and all(isinstance(u.get("completion_tokens"), int) for u in usage_rows)
        else (receipt.get("usage") or {}).get("completion_tokens")
    )
    return {
        "task": receipt.get("task"),
        "passed": bool(receipt.get("artefact_passed")),
        "strict_passed": bool(receipt.get("passed")),
        "finished": bool(receipt.get("conversation_finished")),
        "wall_s": receipt.get("elapsed_seconds"),
        "failure": receipt.get("failure"),
        "checks": receipt.get("checks") or {},
        "tokens": tokens,
        "steps": receipt.get("steps"),
    }


def run_quality_lane(
    root_url: str,
    model: str,
    api_key: str,
    *,
    protocol: dict[str, Any],
    tasks_filter: list[str] | None = None,
    seconds: int | None = None,
    max_output_tokens: int | None = None,
    effort: str = "low",
    image: str = DEFAULT_QUALITY_IMAGE,
    allow_no_docker: bool = False,
    receipt_dir: Path | None = None,
    guard: LiveGuardMonitor | None = None,
) -> dict[str, Any]:
    selected = list(tasks_filter) if tasks_filter else list(protocol["quality_tasks"])
    task_seconds = int(seconds if seconds is not None else protocol["task_seconds"])
    task_cap = int(max_output_tokens if max_output_tokens is not None else protocol["task_output_cap"])
    needs_docker = [t for t in selected if t in DOCKER_QUALITY_TASKS]
    has_docker, docker_info = docker_image_ready(image)

    if needs_docker and not has_docker and not allow_no_docker:
        return {
            "lane": "quality",
            "status": "skipped",
            "reason": (
                f"{docker_info}. Build {image} or pass --quality-allow-no-docker "
                "to run the 7 non-Docker RigMark Quality tasks."
            ),
            "settings": {
                "tasks": selected,
                "seconds": task_seconds,
                "max_output_tokens": task_cap,
                "effort": effort,
                "image": image,
                "docker_ready": False,
            },
            "summary": {
                "passed": 0,
                "executed": 0,
                "skipped": len(selected),
                "total": len(selected),
                "pass_pct": None,
                "wall_s": 0.0,
            },
            "tasks": {t: {"skipped": docker_info} for t in selected},
        }

    out_dir = receipt_dir or Path(tempfile.mkdtemp(prefix="sparkmodelbench-quality-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    task_results: dict[str, Any] = {}
    env = os.environ.copy()
    api_key_env: str | None = None
    if api_key:
        env["OPENAI_API_KEY"] = api_key
        api_key_env = "OPENAI_API_KEY"

    if has_docker:
        for task_id in selected:
            if guard is not None:
                guard.check_now()
            cmd = [
                sys.executable,
                str(QUALITY_ROOT / "rigmark"),
                "quality",
                "run",
                "--model",
                model,
                "--endpoint",
                f"{root_url}/v1",
                "--output",
                str(out_dir),
                "--seconds",
                str(task_seconds),
                "--max-output-tokens",
                str(task_cap),
                "--image",
                image,
                "--task",
                task_id,
            ]
            if effort and effort != "default":
                cmd.extend(["--reasoning-effort", effort])
            if api_key_env:
                cmd.extend(["--api-key-env", api_key_env])
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            receipt_path = out_dir / f"{model.replace('/', '-')}-{task_id}.json"
            if proc.returncode == 0 and receipt_path.is_file():
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                task_results[task_id] = parse_quality_receipt(receipt)
            else:
                task_results[task_id] = {
                    "task": task_id,
                    "passed": False,
                    "finished": False,
                    "wall_s": 0.0,
                    "failure": (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:300],
                }
    else:
        # Non-Docker host fallback: run pure-Python typed-tool tasks in-process, skip Docker coding tasks.
        if str(QUALITY_ROOT) not in sys.path:
            sys.path.insert(0, str(QUALITY_ROOT))
        from quality_suite import cli as qcli  # type: ignore
        from quality_suite import runtime as qruntime  # type: ignore

        orig_image_id = qruntime.image_id
        qruntime.image_id = lambda _img: "host-no-docker"
        try:
            for task_id in selected:
                if task_id in DOCKER_QUALITY_TASKS:
                    task_results[task_id] = {"skipped": docker_info}
                    continue
                if guard is not None:
                    guard.check_now()
                with tempfile.TemporaryDirectory(prefix="rigmark-quality-") as tmp:
                    receipt = qcli.run_task(
                        task_id,
                        model,
                        Path(tmp),
                        Path("/home/ubuntu/arkade-source"),
                        image,
                        f"{root_url}/v1",
                        "none",
                        0,
                        task_seconds,
                        None if effort == "default" else effort,
                        "default",
                        task_cap,
                        api_key_env,
                    )
                receipt_path = out_dir / f"{model.replace('/', '-')}-{task_id}.json"
                receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
                task_results[task_id] = parse_quality_receipt(receipt)
        finally:
            qruntime.image_id = orig_image_id

    executed = [v for v in task_results.values() if not v.get("skipped")]
    passed = sum(1 for v in executed if v.get("passed"))
    skipped = sum(1 for v in task_results.values() if v.get("skipped"))
    wall_s = round(sum(float(v.get("wall_s") or 0.0) for v in executed), 2)
    return {
        "lane": "quality",
        "status": "completed" if executed else "skipped",
        "settings": {
            "tasks": selected,
            "seconds": task_seconds,
            "max_output_tokens": task_cap,
            "effort": effort,
            "image": image,
            "docker_ready": has_docker,
        },
        "summary": {
            "passed": passed,
            "executed": len(executed),
            "skipped": skipped,
            "total": len(selected),
            "pass_pct": round(100.0 * passed / len(executed), 2) if executed else None,
            "wall_s": wall_s,
        },
        "tasks": task_results,
    }


# ---------------------------------------------------------------------------
# Telemetry formatting & artifact persistence
# ---------------------------------------------------------------------------


def _compact_json(obj: Any, max_chars: int = 3400) -> str:
    text = json.dumps(obj, separators=(",", ":"), default=str)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def build_telemetry_runs(
    report: dict[str, Any],
    *,
    artifact_path: Path | None = None,
    artifact_sha256: str | None = None,
    host: str = "pc",
) -> list[dict[str, Any]]:
    """Build structured D1 agent_runs records for tools/telemetry.py push_run."""
    ts_ms = int(report.get("ts_ms") or time.time() * 1000)
    base_run_id = str(report["run_id"])
    model_id = str(report.get("model") or DEFAULT_MODEL)
    rel_artifact: str | None = None
    if artifact_path is not None:
        try:
            rel_artifact = artifact_path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel_artifact = str(artifact_path)

    records: list[dict[str, Any]] = []
    lanes = report.get("lanes") or {}
    errors = report.get("errors") or {}
    hw_guard = report.get("guard") or {}

    if "staggered" in lanes:
        st = lanes["staggered"]
        levels = st.get("levels") or {}
        for level_key, level_data in levels.items():
            s = level_data.get("summary") or {}
            total_s = int(s.get("total_streams") or 0)
            ok_s = int(s.get("ok_streams") or 0)
            comp_s = int(s.get("complete_streams") or 0)
            score_pct = round(100.0 * ok_s / total_s, 2) if total_s else 0.0
            n_503 = int(s.get("http_503_count") or 0)
            if hw_guard.get("tripped"):
                status = "guard_aborted"
            elif s.get("all_ok") and n_503 == 0:
                status = "completed"
            elif ok_s > 0:
                status = "partial"
            else:
                status = "failed"
            note_bits = [
                f"{level_key.upper()}: {s.get('median_aggregate_decode_tps')} agg dec tok/s",
                f"({s.get('median_aggregate_tok_s')} e2e tok/s, {s.get('median_stream_decode_tps')}/stream)",
                f"wall {s.get('median_wall_s')}s",
                f"ttft {s.get('median_ttft_s')}s",
                f"max_gap {s.get('worst_visible_gap_s') if s.get('worst_visible_gap_s') is not None else s.get('worst_any_gap_s')}s",
                f"ok {ok_s}/{total_s} (strict {comp_s}/{total_s})",
                f"503={n_503}",
            ]
            # Approximate effective prefill tok/s if prompt_tokens & median_ttft_s present
            prefill_tps = None
            measured_rounds = max(1, int(s.get("measured_rounds") or 1))
            avg_round_prompt = (s.get("total_prompt_tokens") or 0) / measured_rounds
            if avg_round_prompt > 0 and s.get("median_ttft_s") and s["median_ttft_s"] > 0:
                prefill_tps = round(avg_round_prompt / s["median_ttft_s"], 1)
            records.append({
                "run_id": f"{base_run_id}-staggered-{level_key}",
                "ts_ms": ts_ms,
                "host": host,
                "kind": "sparkmodelbench",
                "model_id": model_id,
                "stage": f"sparkmodelbench-staggered-{level_key}",
                "status": status,
                "score_pct": score_pct,
                "kld_mean": None,
                "same_top_p": None,
                "decode_tps": s.get("median_aggregate_decode_tps"),
                "prefill_tps": prefill_tps,
                "cu_used": 0.0,
                "artifact_path": rel_artifact,
                "artifact_sha256": artifact_sha256,
                "notes": ", ".join(note_bits),
                "payload_json": _compact_json({
                    "lane": "staggered",
                    "level": level_key,
                    "settings": st.get("settings"),
                    "summary": s,
                    "guard": hw_guard,
                }),
            })

    if "needles" in lanes:
        nd = lanes["needles"]
        s = nd.get("summary") or {}
        depths = nd.get("settings", {}).get("depths") or []
        d_label = f"{min(depths)//1024}k-{max(depths)//1024}k" if depths else "all"
        status = "guard_aborted" if hw_guard.get("tripped") else ("completed" if s.get("total") else "failed")
        records.append({
            "run_id": f"{base_run_id}-needles",
            "ts_ms": ts_ms,
            "host": host,
            "kind": "sparkmodelbench",
            "model_id": model_id,
            "stage": f"sparkmodelbench-needles-{d_label}",
            "status": status,
            "score_pct": s.get("pass_pct"),
            "kld_mean": None,
            "same_top_p": None,
            "decode_tps": None,
            "prefill_tps": None,
            "cu_used": 0.0,
            "artifact_path": rel_artifact,
            "artifact_sha256": artifact_sha256,
            "notes": f"Needles {d_label}: {s.get('passed')}/{s.get('total')} ({s.get('pass_pct')}%), wall {s.get('wall_s')}s",
            "payload_json": _compact_json({
                "lane": "needles",
                "settings": nd.get("settings"),
                "summary": s,
                "guard": hw_guard,
            }),
        })

    if "fidelity" in lanes:
        fd = lanes["fidelity"]
        s = fd.get("summary") or {}
        supported = bool(s.get("supported"))
        overall = s.get("overall") or {}
        short = s.get("short") or {}
        long32 = s.get("long_32k") or {}
        if supported:
            note = (
                f"Fidelity ({s.get('api_mode')}): overall NLL={overall.get('mean_nll')} "
                f"(ppl={overall.get('ppl')}), short NLL={short.get('mean_nll')}, "
                f"long32k NLL={long32.get('mean_nll')}, non_finite={overall.get('non_finite')}"
            )
            status = "completed"
        else:
            note = f"Fidelity unsupported: {s.get('reason')}"
            status = "unsupported"
        records.append({
            "run_id": f"{base_run_id}-fidelity",
            "ts_ms": ts_ms,
            "host": host,
            "kind": "sparkmodelbench",
            "model_id": model_id,
            "stage": "sparkmodelbench-fidelity",
            "status": status,
            "score_pct": None,
            "kld_mean": None,
            "same_top_p": None,
            "decode_tps": None,
            "prefill_tps": None,
            "cu_used": 0.0,
            "artifact_path": rel_artifact,
            "artifact_sha256": artifact_sha256,
            "notes": note,
            "payload_json": _compact_json({
                "lane": "fidelity",
                "settings": fd.get("settings"),
                "summary": s,
                "guard": hw_guard,
            }),
        })

    if "quality" in lanes:
        ql = lanes["quality"]
        s = ql.get("summary") or {}
        status = str(ql.get("status") or ("completed" if s.get("executed") else "skipped"))
        if hw_guard.get("tripped"):
            status = "guard_aborted"
        note = (
            f"RigMark Quality: {s.get('passed')}/{s.get('executed')} passed "
            f"({s.get('skipped')} skipped of {s.get('total')}), wall {s.get('wall_s')}s"
        )
        if ql.get("reason"):
            note = f"{note}; {ql['reason']}"
        records.append({
            "run_id": f"{base_run_id}-quality",
            "ts_ms": ts_ms,
            "host": host,
            "kind": "sparkmodelbench",
            "model_id": model_id,
            "stage": f"sparkmodelbench-quality-{s.get('total', 12)}",
            "status": status,
            "score_pct": s.get("pass_pct"),
            "kld_mean": None,
            "same_top_p": None,
            "decode_tps": None,
            "prefill_tps": None,
            "cu_used": 0.0,
            "artifact_path": rel_artifact,
            "artifact_sha256": artifact_sha256,
            "notes": note[:600],
            "payload_json": _compact_json({
                "lane": "quality",
                "settings": ql.get("settings"),
                "summary": s,
                "guard": hw_guard,
            }),
        })

    for lane_name, err_msg in errors.items():
        if lane_name not in lanes:
            records.append({
                "run_id": f"{base_run_id}-{lane_name}-error",
                "ts_ms": ts_ms,
                "host": host,
                "kind": "sparkmodelbench",
                "model_id": model_id,
                "stage": f"sparkmodelbench-{lane_name}",
                "status": "failed",
                "score_pct": None,
                "kld_mean": None,
                "same_top_p": None,
                "decode_tps": None,
                "prefill_tps": None,
                "cu_used": 0.0,
                "artifact_path": rel_artifact,
                "artifact_sha256": artifact_sha256,
                "notes": f"{lane_name} failed: {err_msg}"[:600],
                "payload_json": _compact_json({"lane": lane_name, "error": err_msg, "guard": hw_guard}),
            })

    return records


def save_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / f"{report['run_id']}.json"
    raw = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    artifact_path.write_bytes(raw)
    sha256 = hashlib.sha256(raw).hexdigest()

    history_line = {
        "run_id": report["run_id"],
        "ts_ms": report["ts_ms"],
        "timestamp_utc": report["timestamp_utc"],
        "model": report["model"],
        "base_url": report["base_url"],
        "lanes": report["requested_lanes"],
        "artifact": artifact_path.name,
        "artifact_sha256": sha256,
        "telemetry_records": [
            {
                "run_id": r["run_id"],
                "stage": r["stage"],
                "status": r["status"],
                "score_pct": r["score_pct"],
                "decode_tps": r["decode_tps"],
                "prefill_tps": r["prefill_tps"],
                "notes": r["notes"],
            }
            for r in report.get("telemetry_runs", [])
        ],
        "errors": report.get("errors") or {},
    }
    history_path = out_dir / "history.jsonl"
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(history_line, separators=(",", ":")) + "\n")
    return artifact_path, sha256


# ---------------------------------------------------------------------------
# Upstream test_protocol.py runner + built-in unit tests + --dry-run
# ---------------------------------------------------------------------------


def run_upstream_protocol_tests() -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "-v", "test_protocol.py"],
        cwd=str(SPARK_ROOT),
        capture_output=True,
        text=True,
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, output.strip()


class SparkModelBenchWrapperTests(unittest.TestCase):
    def test_normalize_base_url(self) -> None:
        self.assertEqual(
            normalize_base_url("http://127.0.0.1:11435/v1"),
            ("http://127.0.0.1:11435", "http://127.0.0.1:11435/v1"),
        )
        self.assertEqual(
            normalize_base_url("http://127.0.0.1:11435/v1/"),
            ("http://127.0.0.1:11435", "http://127.0.0.1:11435/v1"),
        )
        self.assertEqual(
            normalize_base_url("http://127.0.0.1:11435"),
            ("http://127.0.0.1:11435", "http://127.0.0.1:11435/v1"),
        )
        with self.assertRaises(ValueError):
            normalize_base_url("not-a-url")

    def test_staggered_c2_and_c4_capture_and_telemetry(self) -> None:
        sent = []

        class MockChatServer(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                sent.append(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for token in (b"1. Alpha", b" fact.", b"\n2. Beta."):
                    chunk = {"choices": [{"delta": {"content": token.decode()}}]}
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.025)
                footer = {
                    "choices": [{"delta": {}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 128, "completion_tokens": body["max_tokens"]},
                }
                self.wfile.write(b"data: " + json.dumps(footer).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, *args: Any) -> None:
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), MockChatServer) as srv:
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                root_url = f"http://127.0.0.1:{srv.server_port}"
                st = run_staggered_lane(
                    root_url,
                    "qwen4-jonslatest",
                    "",
                    streams_list=[2, 4],
                    depth=24,
                    output_tokens=32,
                    interval_s=0.02,
                    rounds=1,
                    warmup=1,
                    portable=True,
                    effort="low",
                    trial="unit-test",
                    after_first_visible=True,
                )
                for effort in (None, "xhigh"):
                    capture_staggered_round(root_url, "qwen4-jonslatest", "", "template-test",
                                            streams=1, depth=24, output_tokens=32, interval_s=0,
                                            portable=False, effort=effort)
            finally:
                srv.shutdown()
                t.join()

        self.assertIn("c2", st["levels"])
        self.assertIn("c4", st["levels"])
        c2s = st["levels"]["c2"]["summary"]
        c4s = st["levels"]["c4"]["summary"]
        self.assertTrue(c2s["all_complete"])
        self.assertTrue(c4s["all_complete"])
        self.assertEqual(c2s["measured_rounds"], 1)
        self.assertEqual(c2s["warmup_rounds"], 1)
        self.assertEqual(c2s["ok_streams"], 2)
        self.assertEqual(c4s["ok_streams"], 4)
        self.assertEqual(c2s["http_503_count"], 0)
        self.assertGreater(c2s["median_aggregate_decode_tps"], 0)
        self.assertIsNotNone(c2s["worst_visible_gap_s"])
        requests = st["levels"]["c2"]["rounds"][-1]["requests"]
        self.assertGreaterEqual(requests[1]["start_s"] - requests[0]["first_event_at_s"], 0.019)
        self.assertFalse(sent[-2]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(sent[-1]["reasoning_effort"], "xhigh")
        self.assertNotIn("chat_template_kwargs", sent[-1])

        report = {
            "run_id": "smb-unit-test",
            "ts_ms": 1796509000000,
            "model": "qwen4-jonslatest",
            "lanes": {"staggered": st},
            "errors": {},
            "guard": {"tripped": False},
        }
        runs = build_telemetry_runs(report, artifact_sha256="deadbeef")
        self.assertEqual(len(runs), 2)
        stages = {r["stage"] for r in runs}
        self.assertEqual(stages, {"sparkmodelbench-staggered-c2", "sparkmodelbench-staggered-c4"})
        for r in runs:
            self.assertEqual(r["kind"], "sparkmodelbench")
            self.assertEqual(r["status"], "completed")
            self.assertEqual(r["score_pct"], 100.0)
            self.assertGreater(r["decode_tps"], 0)
            self.assertEqual(r["artifact_sha256"], "deadbeef")
            self.assertLessEqual(len(r["payload_json"]), 3400)

    def test_staggered_503_and_error_accounting(self) -> None:
        class FlakyServer(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = body["messages"][0]["content"]
                if "solar system" in prompt:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"error":"overloaded"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
                self.wfile.write(
                    b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
                    b'"usage":{"prompt_tokens":32,"completion_tokens":16}}\n\ndata: [DONE]\n\n'
                )

            def log_message(self, *args: Any) -> None:
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), FlakyServer) as srv:
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                rec = capture_staggered_round(
                    f"http://127.0.0.1:{srv.server_port}",
                    "qwen4-jonslatest",
                    "",
                    "salt-503",
                    streams=2,
                    depth=24,
                    output_tokens=16,
                    interval_s=0.01,
                    portable=True,
                )
            finally:
                srv.shutdown()
                t.join()
        self.assertEqual(rec["http_503_count"], 1)
        self.assertEqual(rec["ok_streams"], 1)
        self.assertFalse(rec["all_ok"])

    def test_needles_fidelity_and_quality_telemetry_formatting(self) -> None:
        report = {
            "run_id": "smb-multi-unit",
            "ts_ms": 1796509001000,
            "model": "qwen4-jonslatest",
            "lanes": {
                "needles": {
                    "settings": {"depths": [16384, 32768]},
                    "summary": {"passed": 11, "total": 12, "pass_rate": 0.9167, "pass_pct": 91.67, "wall_s": 44.5, "depths": {}},
                },
                "fidelity": {
                    "settings": {"corpus": "fidelity_corpus.json"},
                    "summary": {"supported": False, "reason": "HTTP 404: /v1/completions unsupported"},
                },
                "quality": {
                    "status": "completed",
                    "settings": {"tasks": ["stock-transfer", "ticket-routing"]},
                    "summary": {"passed": 2, "executed": 2, "skipped": 0, "total": 2, "pass_pct": 100.0, "wall_s": 18.2},
                },
            },
            "errors": {},
            "guard": {"tripped": False},
        }
        runs = build_telemetry_runs(report)
        by_stage = {r["stage"]: r for r in runs}
        self.assertEqual(by_stage["sparkmodelbench-needles-16k-32k"]["score_pct"], 91.67)
        self.assertEqual(by_stage["sparkmodelbench-needles-16k-32k"]["status"], "completed")
        self.assertEqual(by_stage["sparkmodelbench-fidelity"]["status"], "unsupported")
        self.assertEqual(by_stage["sparkmodelbench-quality-2"]["score_pct"], 100.0)

    def test_save_report_writes_artifact_and_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = {
                "run_id": "smb-save-check",
                "ts_ms": 1796509002000,
                "timestamp_utc": "2026-12-05T22:00:00Z",
                "model": "qwen4-jonslatest",
                "base_url": "http://127.0.0.1:11435/v1",
                "requested_lanes": ["staggered"],
                "lanes": {},
                "telemetry_runs": [],
                "errors": {},
            }
            path, sha = save_report(report, out)
            self.assertTrue(path.is_file())
            self.assertEqual(len(sha), 64)
            history = (out / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(history), 1)
            self.assertEqual(json.loads(history[0])["artifact_sha256"], sha)


def run_self_tests(*, include_upstream: bool = True) -> dict[str, Any]:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SparkModelBenchWrapperTests)
    result = unittest.TestResult()
    suite.run(result)
    wrapper_ok = result.wasSuccessful()
    wrapper_summary = {
        "ok": wrapper_ok,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "details": [
            f"{t}: {tb}" for t, tb in list(result.failures) + list(result.errors)
        ],
    }
    upstream_summary: dict[str, Any] = {"skipped": True}
    if include_upstream:
        up_ok, up_out = run_upstream_protocol_tests()
        upstream_summary = {"ok": up_ok, "output": up_out}
    overall_ok = wrapper_ok and (upstream_summary.get("ok", True))
    return {"ok": overall_ok, "wrapper_tests": wrapper_summary, "upstream_protocol_tests": upstream_summary}


def _free_port() -> int:
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def own_gateway(binary: Path, out_dir: Path):
    """A private gateway, started under this process's GPU lock, whose latest runs `binary`.

    The shared gateway cannot start an engine while this bench holds the lock (it is not the holder's child), and it
    always runs the installed build.  This one is a child, so it inherits the lease, and its checkpoints file points
    latest at `binary` with latest's own model, flags and env, so two builds compare on one command line."""
    gw_dir = REPO_ROOT / "tools" / "qwen4-gateway"
    cfg = json.loads((gw_dir / "checkpoints.json").read_text(encoding="utf-8"))
    latest = next(c for c in cfg["checkpoints"] if c.get("latest"))
    exe = Path(binary).resolve()
    if not exe.is_file():
        raise FileNotFoundError(f"--binary not found: {exe}")
    tmp = Path(tempfile.mkdtemp(prefix="smb-gw-", dir=str(out_dir)))
    poly = json.loads((REPO_ROOT / latest["config"]).read_text(encoding="utf-8"))
    poly["exe"] = exe.as_posix()
    poly_path = tmp / "polystrata.json"
    poly_path.write_text(json.dumps(poly, indent=1), encoding="utf-8")
    latest = dict(latest, binary=os.path.relpath(exe, REPO_ROOT), config=os.path.relpath(poly_path, REPO_ROOT))
    ckpt_path = tmp / "checkpoints.json"
    ckpt_path.write_text(json.dumps(dict(cfg, checkpoints=[latest]), indent=1), encoding="utf-8")
    port = _free_port()
    env = dict(os.environ, QWEN4_GATEWAY_CHECKPOINTS=str(ckpt_path), QWEN4_GATEWAY_PORT=str(port),
               QWEN4_GATEWAY_CHILD_PORT=str(_free_port()), QWEN4_DASHBOARD_REDIRECT_PORT="0",
               QWEN4_DASHBOARD_PUSH_DISABLED="1")
    with open(tmp / "gateway.out", "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen([sys.executable, str(gw_dir / "gateway.py")], cwd=str(REPO_ROOT), env=env,
                                stdout=log_f, stderr=subprocess.STDOUT)
    root_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60.0
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"private gateway exited rc={proc.returncode}; see {tmp / 'gateway.out'}")
            try:
                code, _ = _http_get_json(f"{root_url}/health", timeout=1.0)
                if code == 200:
                    break
            except Exception:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"private gateway not healthy in 60 s; see {tmp / 'gateway.out'}")
            time.sleep(0.2)
        yield root_url, {"binary": exe.as_posix(), "port": port, "dir": str(tmp)}
    finally:
        with contextlib.suppress(Exception):
            unload_local_gateway(root_url)
        proc.terminate()
        with contextlib.suppress(Exception):
            proc.wait(timeout=30)
        if proc.poll() is None:
            proc.kill()


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run SparkModelBench / RigMark lanes against the local Qwen4 latest (qwen4-jonslatest) with the engine guard + telemetry."
    )
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"OpenAI base URL (default: {DEFAULT_BASE_URL})")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Model ID (default: {DEFAULT_MODEL})")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="Optional bearer key")
    p.add_argument(
        "--lanes",
        nargs="+",
        choices=["staggered", "needles", "fidelity", "quality"],
        default=["staggered"],
        help="Lanes to execute (default: staggered)",
    )
    # Staggered (C2/C4) controls
    p.add_argument(
        "--streams",
        nargs="+",
        type=int,
        default=[2, 4],
        help="Stream counts for staggered lane (default: 2 4)",
    )
    p.add_argument("--stagger-interval", type=float, default=1.0, help="Stagger arrival interval in seconds (default: 1.0)")
    p.add_argument("--stagger-after-first-visible", action="store_true",
                   help="Schedule the remaining arrivals from the first visible output of stream 0")
    p.add_argument("--stagger-depth", type=int, default=None, help="Prompt token depth (default: protocol.json 16384)")
    p.add_argument("--stagger-output", type=int, default=None, help="Output token budget (default: protocol.json 400)")
    p.add_argument("--stagger-rounds", type=int, default=None, help="Measured rounds (default: protocol.json 3)")
    p.add_argument("--stagger-warmup", type=int, default=1, help="Warmup rounds discarded before measured rounds (default: 1)")
    p.add_argument("--stagger-effort", choices=["low", "medium", "xhigh", "default"], default=None, help="Optional reasoning_effort override for staggered lane (default: omitted, matching upstream field_guide.py)")
    p.add_argument("--portable", action="store_true", help="Use chat-only portable fields (no ignore_eos / chat_template_kwargs)")
    p.add_argument("--effort", choices=["low", "medium", "xhigh", "default"], default="low", help="Reasoning effort (default: low)")
    p.add_argument("--context-limit", type=int, default=DEFAULT_CONTEXT_LIMIT, help=f"Model context limit (default: {DEFAULT_CONTEXT_LIMIT})")
    # Needles controls
    p.add_argument("--needles-depths", nargs="+", type=int, default=None, help="Subset of needle depths (16384 32768 65536 131072)")
    p.add_argument("--needles-tables", type=int, default=None, help="Override tables per depth (default: 2)")
    p.add_argument("--needles-queries", type=int, default=None, help="Override queries per table (default: 3)")
    # Quality controls
    p.add_argument("--quality-tasks", nargs="+", default=None, help="Subset of RigMark Quality tasks (default: all 12)")
    p.add_argument("--quality-seconds", type=int, default=None, help="Per-task deadline in seconds (default: 300)")
    p.add_argument("--quality-max-tokens", type=int, default=None, help="Per-turn max output tokens (default: 8192)")
    p.add_argument("--quality-image", default=DEFAULT_QUALITY_IMAGE, help=f"Docker image for coding tasks (default: {DEFAULT_QUALITY_IMAGE})")
    p.add_argument("--quality-allow-no-docker", action="store_true", help="Run the 7 non-Docker quality tasks when Docker is absent")
    # Guard, persistence & testing
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help=f"Artifact log dir (default: {DEFAULT_OUT_DIR})")
    p.add_argument("--run-id", default=None, help="Custom run ID")
    p.add_argument("--allow-warm-gateway", action="store_true", help="Allow live run if gateway already has a warm idle model loaded")
    p.add_argument("--binary", type=Path, default=None,
                   help="Run latest's model and flags on this strata-poly.exe through a private gateway (A/B two builds)")
    p.add_argument("--unload-after", action="store_true", help="Force-unload local gateway after run to leave GPU at 0 MiB")
    p.add_argument("--no-telemetry", action="store_true", help="Do not push results to tools/telemetry.py")
    p.add_argument("--dry-run", action="store_true", help="Validate plan, guard, and run mock + upstream protocol tests with zero live GPU traffic")
    p.add_argument("--self-test", action="store_true", help="Run wrapper unit tests and upstream test_protocol.py")
    p.add_argument("--skip-upstream-tests", action="store_true", help="Skip upstream test_protocol.py during --dry-run / --self-test")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    protocol = load_protocol()
    root_url, v1_url = normalize_base_url(args.base_url)

    if args.self_test:
        res = run_self_tests(include_upstream=not args.skip_upstream_tests)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    stagger_depth = int(args.stagger_depth if args.stagger_depth is not None else protocol["c4"]["depth"])
    stagger_output = int(args.stagger_output if args.stagger_output is not None else protocol["c4"]["output"])
    stagger_rounds = int(args.stagger_rounds if args.stagger_rounds is not None else protocol["c4"]["repetitions"])

    if args.dry_run:
        gw_state = check_local_gateway_idle(root_url) if is_local_url(root_url) else {"reachable": False}
        hw_snapshot: dict[str, Any] = {}
        try:
            t_c, util, mem, pwr = engine_guard.gpu_stats()
            import psutil
            hw_snapshot = {
                "gpu_temp_c": t_c,
                "gpu_util_pct": util,
                "vram_used_mib": mem,
                "gpu_power_w": round(pwr, 1),
                "ram_avail_gib": round(psutil.virtual_memory().available / 2**30, 2),
                "limits": {
                    "max_temp_c": engine_guard.MAX_TEMP_C,
                    "min_launch_ram_gib": engine_guard.MIN_FREE_RAM_GIB,
                    "min_running_ram_gib": engine_guard.MIN_RUNNING_RAM_GIB,
                },
            }
        except Exception as exc:
            hw_snapshot = {"error": str(exc)}

        docker_ok, docker_msg = docker_image_ready(args.quality_image)
        test_res = run_self_tests(include_upstream=not args.skip_upstream_tests)
        plan = {
            "dry_run": True,
            "sparkmodelbench_root": str(SPARK_ROOT),
            "sparkmodelbench_head": git_head(SPARK_ROOT),
            "protocol_version": protocol.get("version"),
            "base_url": v1_url,
            "model": args.model,
            "lanes": args.lanes,
            "staggered": {
                "streams": args.streams,
                "interval_s": args.stagger_interval,
                "after_first_visible": args.stagger_after_first_visible,
                "depth": stagger_depth,
                "output_tokens": stagger_output,
                "rounds": stagger_rounds,
                "warmup": args.stagger_warmup,
                "portable": args.portable,
                "effort": args.stagger_effort,
            },
            "needles": {
                "depths": args.needles_depths or [int(d["depth"]) for d in protocol["needles"]["depths"]],
                "tables_per_depth": args.needles_tables or protocol["needles"]["tables_per_depth"],
                "queries_per_table": args.needles_queries or protocol["needles"]["queries_per_table"],
            },
            "fidelity": {
                "corpus": protocol["fidelity"]["corpus"],
                "portable": args.portable,
            },
            "quality": {
                "tasks": args.quality_tasks or protocol["quality_tasks"],
                "docker_ready": docker_ok,
                "docker_status": docker_msg,
                "allow_no_docker": args.quality_allow_no_docker,
            },
            "gateway_state": gw_state,
            "hardware": hw_snapshot,
            "telemetry_url": telemetry_client.resolve_dashboard_url(),
            "out_dir": str(args.out_dir),
            "tests": test_res,
        }
        print(json.dumps(plan, indent=2))
        return 0 if test_res["ok"] else 1

    # Live execution path: inside a compute rtx3070 lease, guarded by tools/qwen4-gateway/engine_guard.py
    ts_ms = int(time.time() * 1000)
    ts_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_slug = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lane_slug = "-".join(args.lanes)
    run_id = args.run_id or f"smb-{lane_slug}-{ts_slug}-{uuid.uuid4().hex[:6]}"
    trial = uuid.uuid4().hex[:12]

    lock_stack = contextlib.ExitStack()
    if is_local_url(root_url):
        lock_stack.enter_context(rtx3070_lease(f"sparkmodelbench:{lane_slug}"))
    try:
        if args.binary is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            root_url, own_gw = lock_stack.enter_context(own_gateway(args.binary, args.out_dir))
            v1_url = f"{root_url}/v1"
        else:
            own_gw = None
        preflight = preflight_guard(root_url, allow_warm_gateway=args.allow_warm_gateway)
        guard = LiveGuardMonitor(poll_interval_s=5.0)
        guard.start()
    except Exception:
        lock_stack.close()
        raise

    report: dict[str, Any] = {
        "run_id": run_id,
        "ts_ms": ts_ms,
        "timestamp_utc": ts_utc,
        "sparkmodelbench_head": git_head(SPARK_ROOT),
        "protocol_version": protocol.get("version"),
        "base_url": v1_url,
        "model": args.model,
        "requested_lanes": list(args.lanes),
        "preflight": preflight,
        "own_gateway": own_gw,
        "lanes": {},
        "errors": {},
    }

    try:
        for lane in args.lanes:
            guard.check_now()
            print(f"[sparkmodelbench] Starting lane: {lane} against {v1_url} ({args.model})", flush=True)
            try:
                if lane == "staggered":
                    report["lanes"]["staggered"] = run_staggered_lane(
                        root_url,
                        args.model,
                        args.api_key,
                        streams_list=list(args.streams),
                        depth=stagger_depth,
                        output_tokens=stagger_output,
                        interval_s=args.stagger_interval,
                        after_first_visible=args.stagger_after_first_visible,
                        rounds=stagger_rounds,
                        warmup=args.stagger_warmup,
                        portable=args.portable,
                        effort=args.stagger_effort,
                        trial=trial,
                        guard=guard,
                    )
                elif lane == "needles":
                    report["lanes"]["needles"] = run_needles_lane(
                        root_url,
                        args.model,
                        args.api_key,
                        context_limit=args.context_limit,
                        effort=args.effort,
                        protocol=protocol,
                        depths_filter=args.needles_depths,
                        tables_override=args.needles_tables,
                        queries_override=args.needles_queries,
                        guard=guard,
                    )
                elif lane == "fidelity":
                    report["lanes"]["fidelity"] = run_fidelity_lane(
                        root_url,
                        args.model,
                        args.api_key,
                        context_limit=args.context_limit,
                        portable=args.portable,
                        protocol=protocol,
                        guard=guard,
                    )
                elif lane == "quality":
                    report["lanes"]["quality"] = run_quality_lane(
                        root_url,
                        args.model,
                        args.api_key,
                        protocol=protocol,
                        tasks_filter=args.quality_tasks,
                        seconds=args.quality_seconds,
                        max_output_tokens=args.quality_max_tokens,
                        effort=args.effort,
                        image=args.quality_image,
                        allow_no_docker=args.quality_allow_no_docker,
                        receipt_dir=args.out_dir / f"{run_id}-quality",
                        guard=guard,
                    )
            except engine_guard.GuardError as exc:
                report["errors"][lane] = f"engine guard aborted: {exc}"
                print(f"[sparkmodelbench] {lane} aborted by the engine guard: {exc}", file=sys.stderr, flush=True)
                break
            except Exception as exc:
                report["errors"][lane] = str(exc)
                print(f"[sparkmodelbench] {lane} failed: {exc}", file=sys.stderr, flush=True)
    finally:
        report["guard"] = guard.stop()
        if args.unload_after:
            report["unload_after"] = unload_local_gateway(root_url)
        lock_stack.close()

    # First write artifact so we get its exact path & SHA-256 for telemetry
    provisional_runs = build_telemetry_runs(report)
    report["telemetry_runs"] = provisional_runs
    artifact_path, artifact_sha = save_report(report, args.out_dir)

    # Rebuild telemetry runs with final artifact_path & sha256
    telemetry_runs = build_telemetry_runs(
        report,
        artifact_path=artifact_path,
        artifact_sha256=artifact_sha,
    )
    telemetry_ack: dict[str, Any] = {"skipped": args.no_telemetry}
    if not args.no_telemetry and telemetry_runs:
        try:
            telemetry_ack = telemetry_client.push_run(telemetry_runs)
        except Exception as exc:
            telemetry_ack = {"ok": False, "error": str(exc)}
            print(f"[sparkmodelbench] telemetry push failed: {exc}", file=sys.stderr, flush=True)

    summary_out = {
        "run_id": run_id,
        "artifact": str(artifact_path),
        "artifact_sha256": artifact_sha,
        "guard": report["guard"],
        "telemetry": telemetry_ack,
        "runs": [
            {
                "run_id": r["run_id"],
                "stage": r["stage"],
                "status": r["status"],
                "score_pct": r["score_pct"],
                "decode_tps": r["decode_tps"],
                "prefill_tps": r["prefill_tps"],
                "notes": r["notes"],
            }
            for r in telemetry_runs
        ],
        "errors": report["errors"],
    }
    print(json.dumps(summary_out, indent=2))
    return 1 if (report["errors"] or report["guard"].get("tripped")) else 0


if __name__ == "__main__":
    raise SystemExit(main())

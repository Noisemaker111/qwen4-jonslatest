#!/usr/bin/env python3
"""Zero-dependency telemetry client & history backfill helper for the Qwen4 Cloudflare hub.

Reads dashboard/.ingest-token and posts/queries https://<your-dashboard>.workers.dev
(overridable via QWEN4_DASHBOARD_URL). Safe for any agent or script to import in one line:

    from tools.telemetry import push_inference, push_run, query_hub, backfill_history
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DASHBOARD_URL = "https://<your-dashboard>.workers.dev"
DEFAULT_TOKEN_FILE = REPO_ROOT / "dashboard" / ".ingest-token"
DEFAULT_RESULTS_JSONL = REPO_ROOT / "bench" / "results.jsonl"
DEFAULT_RUNS_JSONL = REPO_ROOT / "bench" / "runs.jsonl"
USER_AGENT = "qwen4-telemetry/1.0"


def resolve_dashboard_url(url: str | None = None) -> str:
    candidate = (url or os.environ.get("QWEN4_DASHBOARD_URL") or DEFAULT_DASHBOARD_URL).strip()
    return (candidate or DEFAULT_DASHBOARD_URL).rstrip("/")


def resolve_ingest_token(token: str = "", token_file: Path | None = None) -> str:
    """Resolve ingest bearer token without ever echoing it."""
    candidates = [
        token,
        os.environ.get("DASHBOARD_INGEST_TOKEN", ""),
        os.environ.get("QWEN4_DASHBOARD_TOKEN", ""),
        os.environ.get("INGEST_TOKEN", ""),
    ]
    for candidate in candidates:
        trimmed = candidate.strip()
        if trimmed:
            return trimmed
    path = token_file or DEFAULT_TOKEN_FILE
    if path.is_file():
        try:
            from_file = path.read_text(encoding="utf-8").strip()
            if from_file:
                return from_file
        except OSError:
            pass
    return ""


def _post_json(
    path: str,
    payload: Any,
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
    require_token: bool = True,
) -> dict[str, Any]:
    resolved_token = resolve_ingest_token(token or "")
    if require_token and not resolved_token:
        raise RuntimeError(
            "Missing ingest token: create dashboard/.ingest-token or set DASHBOARD_INGEST_TOKEN"
        )
    base = resolve_dashboard_url(url)
    endpoint = f"{base}{path if path.startswith('/') else '/' + path}"
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "User-Agent": USER_AGENT,
    }
    if resolved_token:
        headers["Authorization"] = f"Bearer {resolved_token}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def push_inference(
    event_or_events: dict[str, Any] | list[dict[str, Any]],
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Push one or many inference_events records to POST /api/inference."""
    payload: Any = {"events": event_or_events} if isinstance(event_or_events, list) else event_or_events
    return _post_json("/api/inference", payload, url=url, token=token, timeout=timeout)


def push_run(
    run_or_runs: dict[str, Any] | list[dict[str, Any]],
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Upsert one or many agent_runs records to POST /api/runs."""
    payload: Any = {"runs": run_or_runs} if isinstance(run_or_runs, list) else run_or_runs
    return _post_json("/api/runs", payload, url=url, token=token, timeout=timeout)


def push_snapshot(
    payload: dict[str, Any],
    *,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
    require_token: bool = True,
) -> dict[str, Any]:
    """Push a full telemetry snapshot to POST /api/snapshot."""
    return _post_json(
        "/api/snapshot",
        payload,
        url=url,
        token=token,
        timeout=timeout,
        require_token=require_token,
    )


def query_hub(
    endpoint: str,
    *,
    params: dict[str, Any] | None = None,
    url: str | None = None,
    timeout: float = 15.0,
) -> Any:
    """Query any public GET endpoint on the Qwen4 Cloudflare telemetry hub."""
    base = resolve_dashboard_url(url)
    clean = endpoint.strip()
    if clean.startswith("/api/"):
        path = clean
    elif clean.startswith("api/"):
        path = "/" + clean
    else:
        path = "/api/" + clean.lstrip("/")
    full_url = f"{base}{path}"
    if params:
        qs = urllib.parse.urlencode(
            {k: str(v) for k, v in params.items() if v is not None and v != ""}
        )
        if qs:
            sep = "&" if "?" in full_url else "?"
            full_url = f"{full_url}{sep}{qs}"
    req = urllib.request.Request(
        full_url,
        headers={
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if f == f and f not in (float("inf"), float("-inf")) else None
    if isinstance(val, str):
        try:
            f = float(val.strip())
            return f if f == f and f not in (float("inf"), float("-inf")) else None
        except ValueError:
            return None
    return None


def _as_int(val: Any) -> int | None:
    f = _as_float(val)
    return int(round(f)) if f is not None else None


def _parse_ts_ms(val: Any) -> int | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if f <= 0:
            return None
        return int(round(f * 1000)) if f < 1e12 else int(round(f))
    if isinstance(val, str) and val.strip():
        raw = val.strip()
        try:
            f = float(raw)
            if f > 0:
                return int(round(f * 1000)) if f < 1e12 else int(round(f))
        except ValueError:
            pass
        try:
            iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            dt = datetime.datetime.fromisoformat(iso)
            return int(round(dt.timestamp() * 1000))
        except ValueError:
            return None
    return None


def _compact_payload_json(row: dict[str, Any], max_chars: int = 3500) -> str:
    """Keep a compact JSON summary without multi-megabyte per-task dumps."""
    compact: dict[str, Any] = {}
    for k, v in row.items():
        if k == "eval" and isinstance(v, dict):
            compact["eval"] = {ek: ev for ek, ev in v.items() if ek not in ("tasks", "results", "per_task")}
        else:
            compact[k] = v
    text = json.dumps(compact, separators=(",", ":"), default=str)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def read_chat_timings(
    results_path: Path = DEFAULT_RESULTS_JSONL,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Read structured chat_timing records from bench/results.jsonl."""
    path = Path(results_path)
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                ct = row.get("chat_timing")
                if not isinstance(ct, dict):
                    continue
                prefill_s = ct.get("prefill_s")
                new_toks = ct.get("new_prompt_tokens")
                prefill_tps = (
                    round(float(new_toks) / float(prefill_s), 1)
                    if isinstance(prefill_s, (int, float))
                    and prefill_s > 0
                    and isinstance(new_toks, (int, float))
                    and new_toks > 0
                    else None
                )
                at_val = ct.get("at")
                at_ms = int(float(at_val) * 1000) if isinstance(at_val, (int, float)) else None
                records.append(
                    {
                        "n": line_no - 1,
                        "model": str(row.get("model") or "unknown"),
                        "load": str(ct.get("load") or "unknown"),
                        "outcome": str(ct.get("outcome") or "completed"),
                        "error": ct.get("error"),
                        "http_status": ct.get("http_status"),
                        "active_chats": ct.get("active_chats"),
                        "retry_count": ct.get("retry_count"),
                        "retry_wait_s": ct.get("retry_wait_s"),
                        "user_perceived_first_reasoning_s": ct.get("user_perceived_first_reasoning_s"),
                        "user_perceived_wall_s": ct.get("user_perceived_wall_s"),
                        "reasoning_effort": ct.get("reasoning_effort"),
                        "ready_s": ct.get("ready_s"),
                        "prefill_s": prefill_s,
                        "first_reasoning_s": ct.get("first_reasoning_s"),
                        "first_answer_or_tool_s": ct.get("first_answer_or_tool_s"),
                        "wall_s": ct.get("wall_s"),
                        "prompt_tokens": ct.get("prompt_tokens"),
                        "new_prompt_tokens": new_toks,
                        "completion_tokens": ct.get("completion_tokens"),
                        "decode_tps": ct.get("decode_tps"),
                        "prefill_tps": prefill_tps,
                        "at_ms": at_ms,
                        "source_ref": f"bench/results.jsonl#L{line_no}",
                    }
                )
    except OSError:
        return []
    return records[-limit:] if limit is not None else records


def chat_timing_to_inference_event(
    model_id: str,
    ct: dict[str, Any],
    *,
    event_id: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Convert a gateway ChatTiming stats dict into a D1 inference_events record."""
    ts_ms = _parse_ts_ms(ct.get("at_ms") or ct.get("at")) or int(time.time() * 1000)
    load_s = _as_float(ct.get("ready_s"))
    prefill_s = _as_float(ct.get("prefill_s"))
    first_reasoning_s = _as_float(ct.get("first_reasoning_s"))
    first_tool_s = _as_float(ct.get("first_tool_s"))
    if first_tool_s is None:
        first_tool_s = _as_float(ct.get("first_answer_or_tool_s"))
    wall_s = _as_float(ct.get("wall_s"))
    decode_tps = _as_float(ct.get("decode_tps"))
    new_prompt_tokens = _as_int(ct.get("new_prompt_tokens"))
    prompt_tokens = _as_int(ct.get("prompt_tokens"))
    gen_tokens = _as_int(ct.get("completion_tokens") or ct.get("gen_tokens"))
    prefill_tps = _as_float(ct.get("prefill_tps"))
    if prefill_tps is None and prefill_s and prefill_s > 0 and new_prompt_tokens and new_prompt_tokens > 0:
        prefill_tps = round(new_prompt_tokens / prefill_s, 1)
    decode_ms = _as_float(ct.get("decode_ms"))
    if decode_ms is None and gen_tokens and gen_tokens > 0 and decode_tps and decode_tps > 0:
        decode_ms = round((gen_tokens / decode_tps) * 1000.0, 1)
    retry_wait_s = _as_float(ct.get("retry_wait_s"))
    up_first_reasoning_s = _as_float(ct.get("user_perceived_first_reasoning_s"))
    up_wall_s = _as_float(ct.get("user_perceived_wall_s"))
    load_label = str(ct.get("load") or "chat")
    rec: dict[str, Any] = {
        "ts_ms": ts_ms,
        "model_id": str(model_id or "qwen4-jonslatest"),
        "source": source or f"gateway-{load_label}",
        "status": str(ct.get("outcome") or "completed"),
        "prompt_tokens": prompt_tokens if prompt_tokens is not None else new_prompt_tokens,
        "gen_tokens": gen_tokens,
        "load_ms": round(load_s * 1000.0, 1) if load_s is not None else None,
        "prefill_ms": round(prefill_s * 1000.0, 1) if prefill_s is not None else None,
        "first_reasoning_ms": round(first_reasoning_s * 1000.0, 1) if first_reasoning_s is not None else None,
        "first_tool_ms": round(first_tool_s * 1000.0, 1) if first_tool_s is not None else None,
        "decode_ms": round(decode_ms, 1) if decode_ms is not None else None,
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "prefill_tps": round(prefill_tps, 1) if prefill_tps is not None else None,
        "mtp_accepted": _as_int(ct.get("mtp_accepted") or ct.get("draft_n_accepted")),
        "mtp_drafted": _as_int(ct.get("mtp_drafted") or ct.get("draft_n")),
        "wall_ms": round(wall_s * 1000.0, 1) if wall_s is not None else None,
        "error": str(ct["error"]) if ct.get("error") else None,
        "http_status": _as_int(ct.get("http_status")),
        "active_chats": _as_int(ct.get("active_chats")),
        "retry_count": _as_int(ct.get("retry_count")),
        "retry_wait_ms": round(retry_wait_s * 1000.0, 1) if retry_wait_s is not None else None,
        "user_perceived_first_reasoning_ms": (
            round(up_first_reasoning_s * 1000.0, 1) if up_first_reasoning_s is not None else None
        ),
        "user_perceived_wall_ms": round(up_wall_s * 1000.0, 1) if up_wall_s is not None else None,
    }
    if event_id:
        rec["id"] = event_id
    return rec


def collect_backfill_records(
    *,
    results_path: Path | None = None,
    runs_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read bench/results.jsonl + optional bench/runs.jsonl into (inference_events, agent_runs)."""
    res_file = results_path or DEFAULT_RESULTS_JSONL
    runs_file = runs_path or DEFAULT_RUNS_JSONL

    inference_events: list[dict[str, Any]] = []
    raw_bench_entries: list[tuple[int, dict[str, Any], int | None]] = []

    if res_file.is_file():
        with res_file.open("r", encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                ct = row.get("chat_timing")
                if isinstance(ct, dict):
                    inference_events.append(
                        chat_timing_to_inference_event(
                            str(row.get("model") or "qwen4-jonslatest"),
                            ct,
                            event_id=f"results-L{line_no}",
                        )
                    )
                else:
                    raw_bench_entries.append((line_no, row, _parse_ts_ms(row.get("ts"))))

    # Backfill monotonic timestamps for early bench rows that lacked an explicit `ts`
    first_ts_idx: int | None = None
    first_ts_val: int | None = None
    for idx, (_line_no, _row, ts_ms) in enumerate(raw_bench_entries):
        if ts_ms is not None:
            first_ts_idx = idx
            first_ts_val = ts_ms
            break
    if first_ts_val is None:
        first_ts_val = int(time.time() * 1000)
        first_ts_idx = len(raw_bench_entries)

    agent_runs: list[dict[str, Any]] = []
    last_ts = first_ts_val - max(1, first_ts_idx or 1) * 60_000
    for idx, (line_no, row, ts_ms) in enumerate(raw_bench_entries):
        if ts_ms is None:
            if first_ts_idx is not None and idx < first_ts_idx:
                ts_ms = first_ts_val - (first_ts_idx - idx) * 60_000
            else:
                ts_ms = last_ts + 1000
        last_ts = ts_ms

        eval_obj = row.get("eval") if isinstance(row.get("eval"), dict) else None
        ctx_probes = row.get("context_probes") if isinstance(row.get("context_probes"), list) else None
        if eval_obj is not None:
            kind = "eval"
            score_pct = _as_float(eval_obj.get("combined_pct"))
            decode_tps = _as_float(eval_obj.get("avg_decode_tps"))
            prefill_tps = _as_float(eval_obj.get("avg_prefill_tps"))
            he_p, he_t = eval_obj.get("humaneval_pass"), eval_obj.get("humaneval_total")
            gs_p, gs_t = eval_obj.get("gsm8k_pass"), eval_obj.get("gsm8k_total")
            notes_parts = []
            if he_p is not None and he_t is not None:
                notes_parts.append(f"HE {he_p}/{he_t}")
            if gs_p is not None and gs_t is not None:
                notes_parts.append(f"GSM8K {gs_p}/{gs_t}")
            notes = ", ".join(notes_parts) or None
            status = str(eval_obj.get("status") or ("completed" if not row.get("error") else "failed")).lower()
        elif ctx_probes is not None:
            kind = "context_probe"
            passed = row.get("passed")
            score_pct = 100.0 if passed is True else (0.0 if passed is False else None)
            decode_tps = None
            prefill_tps = None
            notes = f"{len(ctx_probes)} context probe(s), passed={passed}"
            status = "completed" if passed else "failed"
        elif row.get("mean_kld") is not None or row.get("kld") is not None:
            kind = "kld"
            score_pct = None
            decode_tps = _as_float(row.get("micro_decode_tps"))
            prefill_tps = _as_float(row.get("micro_prefill_tps"))
            notes = row.get("notes") if isinstance(row.get("notes"), str) else None
            status = "failed" if row.get("error") else "completed"
        else:
            kind = "bench"
            score_pct = 100.0 if row.get("correct") is True else (0.0 if row.get("correct") is False else None)
            decode_tps = _as_float(row.get("micro_decode_tps") or row.get("code_tps") or row.get("tps"))
            prefill_tps = _as_float(row.get("micro_prefill_tps") or row.get("prefill"))
            if prefill_tps is None:
                in_toks = _as_float(row.get("actual_input_tokens") or row.get("input_tokens"))
                pp_ms = _as_float(row.get("prefill_ms"))
                if in_toks and pp_ms and pp_ms > 0:
                    prefill_tps = round(in_toks / (pp_ms / 1000.0), 1)
            notes_bits = []
            if row.get("load_s") is not None:
                notes_bits.append(f"load {row['load_s']}s")
            if row.get("vram_used_mib") is not None:
                notes_bits.append(f"vram {row['vram_used_mib']} MiB")
            if row.get("micro_draft_accept_pct") is not None:
                notes_bits.append(f"accept {row['micro_draft_accept_pct']}%")
            notes = ", ".join(notes_bits) or None
            status = "failed" if row.get("error") else "completed"

        agent_runs.append(
            {
                "run_id": f"results-L{line_no}",
                "ts_ms": ts_ms,
                "host": str(row.get("host") or "pc"),
                "kind": kind,
                "model_id": str(row["model"]) if row.get("model") else None,
                "stage": str(row.get("label") or f"run-{line_no}"),
                "status": status,
                "score_pct": score_pct,
                "kld_mean": _as_float(row.get("mean_kld") if row.get("mean_kld") is not None else row.get("kld")),
                "same_top_p": _as_float(row.get("same_top_p")),
                "decode_tps": decode_tps,
                "prefill_tps": prefill_tps,
                "cu_used": _as_float(row.get("cu_used")),
                "artifact_path": str(row["artifact_path"]) if row.get("artifact_path") else None,
                "artifact_sha256": str(row["artifact_sha256"]) if row.get("artifact_sha256") else None,
                "notes": notes,
                "payload_json": _compact_payload_json(row),
            }
        )

    if runs_file.is_file():
        with runs_file.open("r", encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                run_id = str(row.get("run_id") or row.get("id") or f"runs-L{line_no}")
                ts_ms = (
                    _parse_ts_ms(row.get("ts_ms") or row.get("ts") or row.get("started_at") or row.get("at"))
                    or int(time.time() * 1000)
                )
                agent_runs.append(
                    {
                        "run_id": run_id,
                        "ts_ms": ts_ms,
                        "host": str(row.get("host") or "colab"),
                        "kind": str(row.get("kind") or "job"),
                        "model_id": str(row["model_id"]) if row.get("model_id") else (str(row["model"]) if row.get("model") else None),
                        "stage": str(row.get("stage") or row.get("job_name") or row.get("label") or run_id),
                        "status": str(row.get("status") or "completed"),
                        "score_pct": _as_float(row.get("score_pct")),
                        "kld_mean": _as_float(row.get("kld_mean") if row.get("kld_mean") is not None else row.get("kld")),
                        "same_top_p": _as_float(row.get("same_top_p")),
                        "decode_tps": _as_float(row.get("decode_tps")),
                        "prefill_tps": _as_float(row.get("prefill_tps")),
                        "cu_used": _as_float(row.get("cu_used")),
                        "artifact_path": str(row["artifact_path"]) if row.get("artifact_path") else None,
                        "artifact_sha256": str(row["artifact_sha256"]) if row.get("artifact_sha256") else None,
                        "notes": str(row["notes"]) if row.get("notes") else None,
                        "payload_json": _compact_payload_json(row),
                    }
                )

    return inference_events, agent_runs


def backfill_history(
    *,
    results_path: Path | None = None,
    runs_path: Path | None = None,
    url: str | None = None,
    token: str | None = None,
    batch_size: int = 50,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Idempotently backfill bench/results.jsonl + bench/runs.jsonl into Cloudflare D1."""
    inference_events, agent_runs = collect_backfill_records(
        results_path=results_path,
        runs_path=runs_path,
    )
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "url": resolve_dashboard_url(url),
            "inference_count": len(inference_events),
            "runs_count": len(agent_runs),
        }

    size = max(1, min(batch_size, 100))
    inf_pushed = 0
    for i in range(0, len(inference_events), size):
        batch = inference_events[i : i + size]
        ack = push_inference(batch, url=url, token=token, timeout=20.0)
        inf_pushed += int(ack.get("count", len(batch)))

    runs_pushed = 0
    for i in range(0, len(agent_runs), size):
        batch = agent_runs[i : i + size]
        ack = push_run(batch, url=url, token=token, timeout=20.0)
        runs_pushed += int(ack.get("count", len(batch)))

    return {
        "ok": True,
        "dry_run": False,
        "url": resolve_dashboard_url(url),
        "inference_count": inf_pushed,
        "runs_count": runs_pushed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qwen4 central telemetry hub CLI.")
    parser.add_argument("--url", default=None, help="Override dashboard base URL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bf = sub.add_parser("backfill", help="Backfill bench/results.jsonl + bench/runs.jsonl into D1")
    p_bf.add_argument("--dry-run", action="store_true")
    p_bf.add_argument("--batch-size", type=int, default=50)

    p_q = sub.add_parser("query", help="Query a GET /api/* endpoint on the hub")
    p_q.add_argument("endpoint", help="Endpoint name (e.g. health, status, history, inference, runs)")
    p_q.add_argument("--param", action="append", default=[], help="Query parameter k=v (repeatable)")

    p_pr = sub.add_parser("push-run", help="Upsert a single JSON run object to POST /api/runs")
    p_pr.add_argument("--json", required=True, dest="payload")

    p_pi = sub.add_parser("push-inference", help="Push a single JSON inference event to POST /api/inference")
    p_pi.add_argument("--json", required=True, dest="payload")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "backfill":
            res = backfill_history(url=args.url, batch_size=args.batch_size, dry_run=args.dry_run)
        elif args.cmd == "query":
            params: dict[str, str] = {}
            for kv in args.param:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    params[k] = v
            res = query_hub(args.endpoint, params=params or None, url=args.url)
        elif args.cmd == "push-run":
            res = push_run(json.loads(args.payload), url=args.url)
        elif args.cmd == "push-inference":
            res = push_inference(json.loads(args.payload), url=args.url)
        else:
            return 2
        print(json.dumps(res))
        return 0
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        print(f"HTTP {exc.code}: {body}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

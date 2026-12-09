#!/usr/bin/env python3
"""Push local Qwen4 telemetry snapshots to the Cloudflare Workers Ratstack dashboard.

Reads http://127.0.0.1:11435/status.json (without touching the local GPU), attaches
fresh STATE.md, measured chat_timing records from bench/results.jsonl, and PolyStrata
git metadata, and POSTs to POST <worker>/api/snapshot with Bearer authentication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.dashboard.dashboard import collect_polystrata_git
from tools.telemetry import push_snapshot, read_chat_timings, resolve_ingest_token

STATE_MD_PATH = REPO_ROOT / "STATE.md"
RESULTS_JSONL_PATH = REPO_ROOT / "bench" / "results.jsonl"
FACTS_JSON_PATH = REPO_ROOT / "research" / "dashboard_facts.json"


def build_payload(gateway_url: str) -> dict:
    raw: dict = {}
    url = f"{gateway_url.rstrip('/')}/status.json"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raw = {"pc": {"error": f"gateway unreachable: {exc}"}}

    pc = raw.get("pc")
    if not isinstance(pc, dict):
        pc = {}
        raw["pc"] = pc
    chat_timings = read_chat_timings(RESULTS_JSONL_PATH, limit=2000)
    if chat_timings:
        pc["chat_timings"] = chat_timings

    project = raw.get("project")
    if not isinstance(project, dict):
        project = {}
        raw["project"] = project

    if "facts" not in project and FACTS_JSON_PATH.is_file():
        try:
            project["facts"] = json.loads(FACTS_JSON_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass

    git_meta = collect_polystrata_git()
    if git_meta["commits"]:
        project.update(git_meta)

    state_md = STATE_MD_PATH.read_text(encoding="utf-8", errors="replace") if STATE_MD_PATH.is_file() else ""
    return {
        "raw": raw,
        "stateMd": state_md,
        "pushedAtMs": int(time.time() * 1000),
        "source": "push_status.py",
    }


def _payload_digest(payload: dict) -> str:
    stable = {
        "raw": payload.get("raw"),
        "stateMd": payload.get("stateMd"),
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def push_once(target_url: str, gateway_url: str, token: str, dry_run: bool) -> dict:
    payload = build_payload(gateway_url)
    if dry_run:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return {
            "ok": True,
            "dry_run": True,
            "auth_configured": bool(token),
            "bytes": len(encoded),
            "runs": len(payload.get("raw", {}).get("pc", {}).get("runs", [])),
            "chat_timings": len(payload.get("raw", {}).get("pc", {}).get("chat_timings", [])),
            "commits": len(payload.get("raw", {}).get("project", {}).get("commits", [])),
            "state_md_chars": len(payload.get("stateMd", "")),
        }
    return push_snapshot(payload, url=target_url, token=token, timeout=15.0, require_token=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Push Qwen4 gateway telemetry to the Cloudflare dashboard.")
    parser.add_argument(
        "--url",
        default=os.environ.get("QWEN4_DASHBOARD_URL", "http://127.0.0.1:4173"),
        help="Target dashboard base URL (default: $QWEN4_DASHBOARD_URL or http://127.0.0.1:4173)",
    )
    parser.add_argument(
        "--gateway",
        default=os.environ.get("QWEN4_GATEWAY_URL", "http://127.0.0.1:11435"),
        help="Local gateway base URL (default: http://127.0.0.1:11435)",
    )
    parser.add_argument(
        "--token",
        default="",
        help="Bearer token matching Worker INGEST_TOKEN (falls back to $DASHBOARD_INGEST_TOKEN or dashboard/.ingest-token)",
    )
    parser.add_argument("--interval", type=float, default=15.0, help="Seconds between checks in loop mode")
    parser.add_argument("--heartbeat", type=float, default=60.0, help="Max seconds between loop pushes when unchanged")
    parser.add_argument("--once", action="store_true", help="Push a single snapshot and exit")
    parser.add_argument("--dry-run", action="store_true", help="Build and verify payload without sending HTTP POST")
    args = parser.parse_args()

    token = resolve_ingest_token(args.token)
    last_digest = ""
    last_push_monotonic = 0.0

    while True:
        try:
            if args.once or args.dry_run:
                ack = push_once(args.url, args.gateway, token, args.dry_run)
                print(json.dumps(ack))
                sys.stdout.flush()
                return 0

            payload = build_payload(args.gateway)
            digest = _payload_digest(payload)
            now_mono = time.monotonic()
            if digest != last_digest or (now_mono - last_push_monotonic) >= max(15.0, args.heartbeat):
                ack = push_snapshot(payload, url=args.url, token=token, timeout=15.0, require_token=False)
                last_digest = digest
                last_push_monotonic = now_mono
                print(json.dumps(ack))
                sys.stdout.flush()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:200]
            print(f"HTTP {exc.code}: {body}", file=sys.stderr)
            if args.once:
                return 1
        except Exception as exc:
            print(f"push error: {exc}", file=sys.stderr)
            if args.once:
                return 1
        time.sleep(max(2.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Download, verify, PLE-hardlink, and push telemetry for Colab GPTQ + DFlash2 artifacts."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

COLAB_EXE = ROOT / "tools" / "venv" / "Scripts" / "colab.exe"
LOCAL_PLE_SHARD = ROOT / "models" / "qwen4-obliterated" / "Q8_0-Q8PLE" / "Qwen4-35B-A3B-OBLITERATED-Q8_0-Q8PLE-00002-of-00002.gguf"


def colab_download(session: str, remote_path: str, local_path: Path, timeout: int = 3600) -> Path:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(COLAB_EXE), "download", "-s", session, remote_path, str(local_path)]
    print(f"[dl] {remote_path} -> {local_path}", flush=True)
    r = subprocess.run(cmd, timeout=timeout)
    if r.returncode != 0 or not local_path.is_file() or local_path.stat().st_size == 0:
        raise RuntimeError(f"Download failed ({r.returncode}): {remote_path} -> {local_path}")
    print(f"[dl] OK {local_path.name} ({local_path.stat().st_size / (1024**3):.2f} GiB)", flush=True)
    return local_path


def colab_stream_download(
    session: str,
    remote_path: str,
    local_path: Path,
    *,
    expected_bytes: int | None = None,
    chunk_mb: int = 8,
    max_retries: int = 12,
) -> Path:
    """Stream large binary files via Jupyter /files/ endpoint with Range resume & automatic proxy token refresh."""
    import requests
    from urllib.parse import quote
    from colab_cli.common import State

    local_path.parent.mkdir(parents=True, exist_ok=True)
    rel = remote_path.lstrip("/")
    if rel.startswith("content/"):
        # Jupyter root on Colab is `/` or `/content`; probe `/files/content/...` then `/files/...`
        candidates = [rel, rel[len("content/"):]]
    else:
        candidates = [rel]

    def get_session_creds():
        st = State()
        s = st.store.get(session)
        if s is None:
            raise RuntimeError(f"Colab session '{session}' not found in colab-cli store")
        # Refresh token from live assignments if close to expiry or on retry
        try:
            for a in st.client.list_assignments():
                if a.endpoint == s.endpoint and a.runtime_proxy_info:
                    s.token = a.runtime_proxy_info.token
                    s.url = a.runtime_proxy_info.url
                    s.token_expires_at = a.runtime_proxy_info.expires_at()
                    st.store.add(s)
                    break
        except Exception:
            pass
        return s.url.rstrip("/"), s.token

    base_url, token = get_session_creds()
    chosen_rel = None
    total_size = expected_bytes

    for cand in candidates:
        url = f"{base_url}/files/{quote(cand, safe='/')}"
        r = requests.head(
            url,
            params={"authuser": "0", "colab-runtime-proxy-token": token},
            timeout=(30, 30),
        )
        if r.status_code == 200:
            chosen_rel = cand
            cl = r.headers.get("Content-Length")
            if cl and cl.isdigit():
                total_size = int(cl)
            break
    if chosen_rel is None:
        raise FileNotFoundError(f"Remote file not found via /files/: {remote_path} (tried {candidates})")

    chunk_bytes = chunk_mb * 1024 * 1024
    t0 = time.time()
    last_log = 0.0

    for attempt in range(1, max_retries + 1):
        have = local_path.stat().st_size if local_path.is_file() else 0
        if total_size is not None and have == total_size and total_size > 0:
            print(f"[stream] Already complete: {local_path.name} ({have / (1024**3):.2f} GiB)", flush=True)
            return local_path
        if total_size is not None and have > total_size:
            local_path.unlink()
            have = 0

        if attempt > 1:
            base_url, token = get_session_creds()
            print(f"[stream] Retry {attempt}/{max_retries} for {local_path.name} from byte {have:,}", flush=True)

        url = f"{base_url}/files/{quote(chosen_rel, safe='/')}"
        headers = {"Range": f"bytes={have}-"} if have > 0 else {}
        try:
            with requests.get(
                url,
                params={"authuser": "0", "colab-runtime-proxy-token": token},
                headers=headers,
                stream=True,
                timeout=(30, 120),
            ) as resp:
                if resp.status_code == 416 and total_size is not None and have == total_size:
                    return local_path
                resp.raise_for_status()
                if have > 0 and resp.status_code == 200:
                    # Server ignored Range; restart from 0
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have > 0 else "wb"
                if total_size is None and resp.headers.get("Content-Length", "").isdigit():
                    total_size = have + int(resp.headers["Content-Length"])

                with open(local_path, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=chunk_bytes):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        have += len(chunk)
                        now = time.time()
                        if now - last_log >= 15.0:
                            mb_s = (have / (1024**2)) / max(now - t0, 1e-3)
                            pct = f"{100.0 * have / total_size:.1f}%" if total_size else "?"
                            print(
                                f"[stream] {local_path.name}: {have / (1024**3):.2f} / "
                                f"{(total_size or 0) / (1024**3):.2f} GiB ({pct}) @ {mb_s:.1f} MB/s",
                                flush=True,
                            )
                            last_log = now
            if total_size is None or have == total_size:
                el = time.time() - t0
                print(
                    f"[stream] DONE {local_path.name}: {have / (1024**3):.2f} GiB in {el:.1f}s "
                    f"({(have / (1024**2)) / max(el, 1e-3):.1f} MB/s)",
                    flush=True,
                )
                return local_path
        except Exception as exc:
            print(f"[stream] Interrupted at {have:,} bytes: {exc}", flush=True)
            if attempt == max_retries:
                raise
            time.sleep(min(5 * attempt, 30))

    raise RuntimeError(f"Incomplete stream download for {local_path}")


def hardlink_ple_and_verify(shard1_path: Path, ple_shard: Path = LOCAL_PLE_SHARD) -> dict:
    if not shard1_path.name.endswith("-00001-of-00002.gguf"):
        raise ValueError(f"Expected -00001-of-00002.gguf, got {shard1_path.name}")
    if not ple_shard.is_file():
        raise FileNotFoundError(f"Local PLE shard missing: {ple_shard}")
    shard2_path = shard1_path.with_name(shard1_path.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))
    if not shard2_path.exists():
        os.link(ple_shard, shard2_path)
        print(f"[ple] Hardlinked {ple_shard.name} -> {shard2_path}", flush=True)
    pkg_json = Path(str(shard1_path) + ".package.json")
    if pkg_json.is_file():
        from tools.strip_ple_shard import verify_package_manifest
        res = verify_package_manifest(str(pkg_json), ple_shard=str(shard2_path))
        print(f"[ple] Verified package: {json.dumps(res)}", flush=True)
        return res
    return {"ok": True, "shard2_path": str(shard2_path)}


def parse_kld_lines(lines: list[str]) -> list[dict]:
    parsed = []
    # Example: obl_iq4xs_denseq8_gptqd1 | Mean KLD: 0.0123 +/- 0.0012 | Same top-p: 96.50 +/- 0.40 % | kld_sha256: ...
    pat = re.compile(
        r"^(?P<label>\S+)\s*\|\s*Mean KLD:\s*(?P<kld>[0-9.eE+-]+).*?\|\s*Same top-p:\s*(?P<stp>[0-9.]+)",
    )
    for ln in lines:
        m = pat.match(ln.strip())
        if m:
            parsed.append({
                "label": m.group("label"),
                "kld_mean": float(m.group("kld")),
                "same_top_p": float(m.group("stp")),
                "raw": ln.strip(),
            })
    return parsed


def push_gptq_telemetry(manifest: dict, *, run_id: str, hardware: str, cu_used: float | None, artifact_dir: Path) -> list[dict]:
    from tools.telemetry import push_run
    ts_ms = int(time.time() * 1000)
    rows = parse_kld_lines(manifest.get("results") or [])
    pushed = []
    for row in rows:
        rec = {
            "run_id": f"{run_id}-{row['label']}",
            "ts_ms": ts_ms,
            "host": "colab",
            "kind": "kld",
            "model_id": row["label"],
            "stage": f"pole1_gptq_{hardware}",
            "status": "completed",
            "kld_mean": row["kld_mean"],
            "same_top_p": row["same_top_p"],
            "cu_used": cu_used,
            "artifact_path": str(artifact_dir),
            "notes": f"{hardware} {manifest.get('moe_flags', '')} | {row['raw']}",
            "payload_json": json.dumps({
                "run_id": run_id,
                "hardware": hardware,
                "kld_corpus_sha256": manifest.get("kld_corpus_sha256"),
                "llama_cpp_commit": manifest.get("llama_cpp_commit"),
                "result": row,
            }),
        }
        ack = push_run(rec)
        pushed.append({"record": rec, "ack": ack})
    return pushed


def push_dflash_telemetry(results: dict, *, run_id: str, hardware: str, cu_used: float | None, out_dir: Path) -> dict:
    from tools.telemetry import push_run
    base_al = (results.get("baseline_metrics") or {}).get("mean_al")
    best_al = (results.get("best_metrics") or {}).get("mean_al")
    pos1 = (results.get("best_metrics") or {}).get("pos1_acc")
    rec = {
        "run_id": run_id,
        "ts_ms": int(time.time() * 1000),
        "host": "colab",
        "kind": "train",
        "model_id": "dflash2-obl",
        "stage": f"dflash2_recal_{hardware}",
        "status": "completed",
        "score_pct": round(float(pos1) * 100.0, 2) if pos1 is not None else None,
        "cu_used": cu_used,
        "artifact_path": str(out_dir),
        "notes": f"{hardware} DFlash2 AL {base_al} -> {best_al} (gain {results.get('al_gain')})",
        "payload_json": json.dumps(results),
    }
    ack = push_run(rec)
    return {"record": rec, "ack": ack}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("verify-ple")
    p1.add_argument("shard1", type=Path)

    p2 = sub.add_parser("push-gptq")
    p2.add_argument("manifest", type=Path)
    p2.add_argument("--run-id", required=True)
    p2.add_argument("--hardware", default="T4")
    p2.add_argument("--cu-used", type=float, default=None)
    p2.add_argument("--artifact-dir", type=Path, required=True)

    p3 = sub.add_parser("push-dflash")
    p3.add_argument("results", type=Path)
    p3.add_argument("--run-id", required=True)
    p3.add_argument("--hardware", default="T4")
    p3.add_argument("--cu-used", type=float, default=None)
    p3.add_argument("--out-dir", type=Path, required=True)

    p4 = sub.add_parser("stream-download")
    p4.add_argument("session")
    p4.add_argument("remote_path")
    p4.add_argument("local_path", type=Path)
    p4.add_argument("--expected-bytes", type=int, default=None)

    args = ap.parse_args()
    if args.cmd == "verify-ple":
        print(json.dumps(hardlink_ple_and_verify(args.shard1), indent=2))
    elif args.cmd == "push-gptq":
        m = json.loads(args.manifest.read_text(encoding="utf-8"))
        print(json.dumps(push_gptq_telemetry(m, run_id=args.run_id, hardware=args.hardware, cu_used=args.cu_used, artifact_dir=args.artifact_dir), indent=2))
    elif args.cmd == "push-dflash":
        r = json.loads(args.results.read_text(encoding="utf-8"))
        print(json.dumps(push_dflash_telemetry(r, run_id=args.run_id, hardware=args.hardware, cu_used=args.cu_used, out_dir=args.out_dir), indent=2))
    elif args.cmd == "stream-download":
        colab_stream_download(args.session, args.remote_path, args.local_path, expected_bytes=args.expected_bytes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

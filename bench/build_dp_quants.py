#!/usr/bin/env python3
"""Build, verify, KLD-prove, and PolyStrata-smoke the OBLITERATUS exact-DP mixed-precision quants locally.

Materializes directly from the verified local 2-shard OBLITERATED-Q8_0 reference on CPU (0 MiB VRAM):
  - budget_a                  -> models/qwen4-obliterated/DP-4bit-20G/
  - budget_c_isobyte_q6_97plus -> models/qwen4-obliterated/DP-Q6Q8-29G/

Replaces Shard 2 with an NTFS hardlink to the verified local Q8_0 PLE shard immediately after each quant,
verifies every tensor type & all 30 blk.40.* MTP tensors, measures 32-chunk KLD vs OBLITERATED-Q8_0 on
the pinned corpus (57bd512a...), runs a guarded PolyStrata 14.8K smoke proof, and pushes all results to
tools/telemetry.py.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "src" / "llama.cpp-59b716523" / "gguf-py"))
sys.path.insert(0, str(ROOT / "tools" / "venv" / "Lib" / "site-packages"))
sys.path.insert(0, str(ROOT / "tools"))
import latest_engine  # noqa: E402

PLAN_PATH = ROOT / "research" / "obliterated_dp_quant_plan.json"
SRC_SHARD1 = ROOT / "models" / "qwen4-obliterated" / "Q8_0-Q8PLE" / "Qwen4-35B-A3B-OBLITERATED-Q8_0-Q8PLE-00001-of-00002.gguf"
SRC_SHARD2 = ROOT / "models" / "qwen4-obliterated" / "Q8_0-Q8PLE" / "Qwen4-35B-A3B-OBLITERATED-Q8_0-Q8PLE-00002-of-00002.gguf"
IMATRIX_PATH = ROOT / "models" / "imatrix_unsloth.gguf"
LLAMA_BIN = ROOT / "src" / "llama.cpp-59b716523" / "build" / "bin"
LLAMA_QUANTIZE = LLAMA_BIN / "llama-quantize.exe"
LLAMA_PERPLEXITY = LLAMA_BIN / "llama-perplexity.exe"
CUDA_BIN = Path(os.environ.get("LOCALAPPDATA", "")) / "q4cuda" / "Library" / "bin"
KLD_CORPUS = ROOT / "bench" / "kld_corpus.txt"
EXPECTED_KLD_CORPUS_SHA256 = "57bd512a0efeb29f65499a0a9f16e8edcc365058a9ea515af9f30217336c4f63"
LOGS_DIR = ROOT / "bench" / "logs"
Q8_BASE_KLD = LOGS_DIR / "q8_base_local.kld"
RESULTS_JSON = LOGS_DIR / "dp_quants_results.json"

TARGETS: dict[str, dict[str, str]] = {
    "DP-4bit-20G": {
        "plan_key": "budget_a",
        "dir_name": "DP-4bit-20G",
        "stem": "Qwen4-35B-A3B-OBLITERATED-DP-4bit-20G",
        "model_id": "OBLITERATED-DP-4bit-20G",
    },
    "DP-Q6Q8-29G": {
        "plan_key": "budget_c_isobyte_q6_97plus",
        "dir_name": "DP-Q6Q8-29G",
        "stem": "Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G",
        "model_id": "OBLITERATED-DP-Q6Q8-29G",
    },
}

BASELINES = {
    "Q4-HQ": {"same_top_p_pct": 91.99, "mean_kld": None},
    "Q6-HQ": {"same_top_p_pct": 95.23, "mean_kld": None},
    "Q6-97Plus": {"same_top_p_pct": 95.40, "mean_kld": 0.021466},
}


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_plan() -> dict[str, Any]:
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def target_paths(name: str) -> tuple[Path, Path, Path]:
    cfg = TARGETS[name]
    out_dir = ROOT / "models" / "qwen4-obliterated" / cfg["dir_name"]
    prefix = out_dir / cfg["stem"]
    s1 = out_dir / f"{cfg['stem']}-00001-of-00002.gguf"
    s2 = out_dir / f"{cfg['stem']}-00002-of-00002.gguf"
    return prefix, s1, s2


def llama_env(*, cpu_only: bool) -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{LLAMA_BIN}{os.pathsep}{CUDA_BIN}{os.pathsep}{env.get('PATH', '')}"
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    return env


def _close_reader(reader: Any) -> None:
    if reader is None:
        return
    mm = getattr(getattr(reader, "data", None), "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def hardlink_ple(dst_s2: Path) -> None:
    """Replace generated Shard 2 with an NTFS hardlink to the canonical local Q8_0 PLE shard."""
    import gguf

    if dst_s2.exists() and os.path.samefile(dst_s2, SRC_SHARD2):
        print(f"  [PLE] Already hardlinked to {SRC_SHARD2.name}", flush=True)
        return

    if dst_s2.exists():
        # Sanity check PLE tensor metadata before deleting newly copied 20.27 GiB shard
        r_new = gguf.GGUFReader(str(dst_s2))
        r_ref = gguf.GGUFReader(str(SRC_SHARD2))
        try:
            t_new = [t for t in r_new.tensors if t.name == "per_layer_token_embd.weight"]
            t_ref = [t for t in r_ref.tensors if t.name == "per_layer_token_embd.weight"]
            if len(t_new) != 1 or len(t_ref) != 1:
                raise RuntimeError(f"Unexpected PLE tensor count: new={len(t_new)}, ref={len(t_ref)}")
            a, b = t_new[0], t_ref[0]
            if (int(a.tensor_type), list(a.data.shape), int(a.data.nbytes)) != (
                int(b.tensor_type), list(b.data.shape), int(b.data.nbytes)
            ):
                raise RuntimeError("Generated Shard 2 PLE descriptor does not match canonical Q8_0 PLE shard!")
        finally:
            _close_reader(r_new)
            _close_reader(r_ref)
            del r_new, r_ref
            gc.collect()
        dst_s2.unlink()

    os.link(SRC_SHARD2, dst_s2)
    if not os.path.samefile(dst_s2, SRC_SHARD2):
        raise RuntimeError(f"Failed to verify NTFS hardlink: {dst_s2} -> {SRC_SHARD2}")
    print(f"  [PLE] Hardlinked {dst_s2.name} -> {SRC_SHARD2.name} (20.27 GiB deduplicated)", flush=True)


def quantize_target(name: str, threads: int = 12, force: bool = False) -> dict[str, Any]:
    plan = load_plan()
    cfg = TARGETS[name]
    p = plan["plans"][cfg["plan_key"]]
    prefix, s1, s2 = target_paths(name)
    s1.parent.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if s1.is_file() and s2.is_file() and not force:
        print(f"[quantize] {name}: already exists at {s1} ({s1.stat().st_size / 2**30:.3f} GiB); skipping (use --force to rebuild)", flush=True)
        hardlink_ple(s2)
        return {"skipped": True, "shard1": str(s1), "shard2": str(s2)}

    if not IMATRIX_PATH.is_file() or IMATRIX_PATH.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty imatrix: {IMATRIX_PATH}")
    if not LLAMA_QUANTIZE.is_file():
        raise FileNotFoundError(f"Missing llama-quantize binary: {LLAMA_QUANTIZE}")

    # Clean partial outputs if rebuilding
    for f in (s1, s2):
        if f.exists():
            f.unlink()

    tt_flags: list[str] = list(p["llama_quantize"]["tensor_type_flags"])
    cmd = [
        str(LLAMA_QUANTIZE),
        "--keep-split",
        "--override-kv", "split.tensors.count=int:912",
        "--allow-requantize",
        "--imatrix", str(IMATRIX_PATH),
        *tt_flags,
        str(SRC_SHARD1),
        str(prefix),
        "Q8_0",
        str(threads),
    ]
    log_path = LOGS_DIR / f"quant_{name}.log"
    print(f"[quantize] Building {name} ({p['label']}) on {threads} CPU threads (CUDA disabled)...", flush=True)
    print(f"  Log: {log_path}", flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=llama_env(cpu_only=True),
            stdout=lf,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed_s = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        raise RuntimeError(f"llama-quantize failed for {name} (exit {proc.returncode}):\n{tail}")

    if not s1.is_file() or not s2.is_file():
        raise RuntimeError(f"Expected split outputs not found: s1={s1.exists()}, s2={s2.exists()}")

    hardlink_ple(s2)
    s1_bytes = s1.stat().st_size
    print(f"[quantize] {name} DONE in {elapsed_s:.1f}s -> {s1.name} ({s1_bytes / 2**30:.4f} GiB)", flush=True)
    return {
        "skipped": False,
        "elapsed_s": elapsed_s,
        "shard1": str(s1),
        "shard2": str(s2),
        "shard1_bytes": s1_bytes,
        "shard1_gib": round(s1_bytes / 2**30, 4),
        "log": str(log_path),
    }


def verify_target(name: str, compute_sha: bool = True) -> dict[str, Any]:
    import gguf

    plan = load_plan()
    cfg = TARGETS[name]
    p = plan["plans"][cfg["plan_key"]]
    _, s1, s2 = target_paths(name)

    if not s1.is_file() or not s2.is_file():
        raise FileNotFoundError(f"Missing shard(s) for {name}: s1={s1.exists()}, s2={s2.exists()}")

    ple_hardlinked = os.path.samefile(s2, SRC_SHARD2)
    if not ple_hardlinked:
        raise RuntimeError(f"{name}: Shard 2 is NOT hardlinked to {SRC_SHARD2}")

    # Build expected routed-expert type map from plan
    expected_expert_types: dict[str, str] = {}
    for qtype, tnames in p["routed_experts_by_type"].items():
        for tname in tnames:
            expected_expert_types[tname] = qtype

    r_src = gguf.GGUFReader(str(SRC_SHARD1))
    r_out = gguf.GGUFReader(str(s1))
    try:
        src_by_name = {t.name: t for t in r_src.tensors}
        out_by_name = {t.name: t for t in r_out.tensors}

        errors: list[str] = []
        if len(out_by_name) != 911:
            errors.append(f"Expected 911 tensors in Shard 1, got {len(out_by_name)}")
        if "per_layer_token_embd.weight" in out_by_name:
            errors.append("per_layer_token_embd.weight unexpectedly present in Shard 1")

        # Split metadata
        split_no = r_out.fields["split.no"].contents() if "split.no" in r_out.fields else None
        split_cnt = r_out.fields["split.count"].contents() if "split.count" in r_out.fields else None
        split_tc = r_out.fields["split.tensors.count"].contents() if "split.tensors.count" in r_out.fields else None
        if split_no != 0 or split_cnt != 2 or split_tc != 912:
            errors.append(f"Unexpected split metadata: no={split_no}, count={split_cnt}, tensors.count={split_tc}")

        # MTP blk.40.* tensors
        mtp_tensors = [t for t in r_out.tensors if t.name.startswith("blk.40.")]
        if len(mtp_tensors) != 30:
            errors.append(f"Expected 30 blk.40.* MTP tensors, got {len(mtp_tensors)}")

        # Check every tensor against plan & source
        dense_q8_total = 0
        dense_q8_preserved = 0
        dense_mismatches: list[str] = []
        expert_mismatches: list[str] = []
        expert_type_counts: Counter = Counter()
        all_type_counts: Counter = Counter()
        total_tensor_bytes = 0

        for tname, st in src_by_name.items():
            ot = out_by_name.get(tname)
            if ot is None:
                errors.append(f"Missing tensor {tname}")
                continue
            st_type = gguf.GGMLQuantizationType(st.tensor_type).name
            ot_type = gguf.GGMLQuantizationType(ot.tensor_type).name
            all_type_counts[ot_type] += 1
            total_tensor_bytes += int(ot.data.nbytes)

            if tname in expected_expert_types:
                expert_type_counts[ot_type] += 1
                exp_t = expected_expert_types[tname]
                if ot_type != exp_t:
                    expert_mismatches.append(f"{tname}: got {ot_type}, expected {exp_t}")
            else:
                if st_type == "Q8_0":
                    dense_q8_total += 1
                    if ot_type == "Q8_0":
                        dense_q8_preserved += 1
                    else:
                        dense_mismatches.append(f"{tname}: got {ot_type}, expected Q8_0")
                elif ot_type != st_type:
                    dense_mismatches.append(f"{tname}: got {ot_type}, expected {st_type}")

        if dense_mismatches:
            errors.append(f"Dense tensor mismatches ({len(dense_mismatches)}): {dense_mismatches[:5]}")
        if expert_mismatches:
            errors.append(f"Expert tensor mismatches ({len(expert_mismatches)}): {expert_mismatches[:5]}")

        expected_tensor_bytes = int(p["total_tensor_bytes"])
        if total_tensor_bytes != expected_tensor_bytes:
            errors.append(
                f"Total tensor bytes mismatch: got {total_tensor_bytes}, expected {expected_tensor_bytes} "
                f"(delta={total_tensor_bytes - expected_tensor_bytes})"
            )

        s1_file_bytes = s1.stat().st_size
        overhead_bytes = s1_file_bytes - total_tensor_bytes
        if overhead_bytes < 0 or overhead_bytes > 64 * 1024 * 1024:
            errors.append(f"Unexpected GGUF header/padding overhead: {overhead_bytes} bytes")

    finally:
        _close_reader(r_src)
        _close_reader(r_out)
        del r_src, r_out
        gc.collect()

    s1_sha256 = sha256_file(s1) if compute_sha else None
    result = {
        "ok": len(errors) == 0,
        "name": name,
        "model_id": cfg["model_id"],
        "plan_key": cfg["plan_key"],
        "shard1_path": str(s1),
        "shard2_path": str(s2),
        "shard1_bytes": s1_file_bytes,
        "shard1_gib": round(s1_file_bytes / 2**30, 4),
        "total_tensor_bytes": total_tensor_bytes,
        "expected_tensor_bytes": expected_tensor_bytes,
        "header_overhead_mib": round(overhead_bytes / 2**20, 3),
        "shard1_sha256": s1_sha256,
        "ple_hardlinked": ple_hardlinked,
        "shard1_tensor_count": len(out_by_name),
        "mtp_blk40_count": len(mtp_tensors),
        "dense_q8_preserved": f"{dense_q8_preserved}/{dense_q8_total}",
        "routed_expert_type_counts": dict(sorted(expert_type_counts.items())),
        "expected_expert_type_counts": dict(sorted(p["routed_expert_type_counts"].items())),
        "all_tensor_type_counts": dict(sorted(all_type_counts.items())),
        "split_metadata": {"split.no": split_no, "split.count": split_cnt, "split.tensors.count": split_tc},
        "errors": errors,
    }
    manifest_path = Path(f"{s1}.dp_verify.json")
    manifest_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if errors:
        raise RuntimeError(f"Verification FAILED for {name}: {'; '.join(errors)}")
    print(
        f"[verify] {name} PASS: {s1_file_bytes / 2**30:.4f} GiB (exact tensor bytes={total_tensor_bytes}), "
        f"MTP={len(mtp_tensors)}/30, dense Q8_0={dense_q8_preserved}/{dense_q8_total}, "
        f"experts={dict(sorted(expert_type_counts.items()))}, PLE hardlinked=True"
        + (f", sha256={s1_sha256[:12]}" if s1_sha256 else ""),
        flush=True,
    )
    return result


def parse_kld_log(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pm = r"(?:±|\+/-|\ufffd)"
    for line in text.splitlines():
        m = re.search(rf"Mean\s+KLD\s*:\s*([+-]?[\d.]+)\s*{pm}\s*([\d.]+)", line)
        if m:
            out["mean_kld"] = float(m.group(1))
            out["mean_kld_err"] = float(m.group(2))
        m = re.search(r"Median\s+KLD\s*:\s*([+-]?[\d.]+)", line)
        if m:
            out["median_kld"] = float(m.group(1))
        m = re.search(r"99\.0%\s+KLD\s*:\s*([+-]?[\d.]+)", line)
        if m:
            out["p99_kld"] = float(m.group(1))
        m = re.search(rf"RMS\s+(?:Δp|delta\s*p|dp|[^\s:]+p)\s*:\s*([\d.]+)%?\s*{pm}\s*([\d.]+)\s*%", line)
        if m:
            out["rms_dp_pct"] = float(m.group(1))
            out["rms_dp_err_pct"] = float(m.group(2))
        m = re.search(rf"Same\s+top\s+p\s*:\s*([\d.]+)%?\s*{pm}\s*([\d.]+)\s*%", line)
        if m:
            out["same_top_p_pct"] = float(m.group(1))
            out["same_top_p_err_pct"] = float(m.group(2))
        m = re.search(rf"Mean\s+PPL\(Q\)\s*:\s*([\d.]+)\s*{pm}\s*([\d.]+)", line)
        if m:
            out["ppl_model"] = float(m.group(1))
            out["ppl_model_err"] = float(m.group(2))
        m = re.search(rf"Mean\s+PPL\(base\)\s*:\s*([\d.]+)\s*{pm}\s*([\d.]+)", line)
        if m:
            out["ppl_base"] = float(m.group(1))
            out["ppl_base_err"] = float(m.group(2))
        m = re.search(rf"Final\s+estimate:\s*PPL\s*=\s*([\d.]+)\s*{pm}\s*([\d.]+)", line)
        if m:
            out["ppl_final"] = float(m.group(1))
            out["ppl_final_err"] = float(m.group(2))
    return out


def _can_use_gpu() -> tuple[bool, str]:
    import engine_proc

    try:
        engine_proc.require_rtx3070("build_dp_quants perplexity")
        return True, "inside a compute rtx3070 lease"
    except engine_proc.GuardError as e:
        return False, str(e)


def run_perplexity_cmd(
    model_path: Path,
    extra_args: list[str],
    log_path: Path,
    *,
    device: str = "auto",
    threads: int = 12,
    override_split_count: bool = False,
) -> tuple[str, float, str]:
    import engine_proc

    use_gpu = False
    if device == "gpu":
        engine_proc.require_rtx3070("build_dp_quants perplexity")
        use_gpu = True
    elif device == "auto":
        ok, reason = _can_use_gpu()
        use_gpu = ok
        print(f"  [perplexity] device=auto -> {'GPU (-cmoe -ngl 99)' if use_gpu else f'CPU (-ngl 0; GPU skipped: {reason})'}", flush=True)
    else:
        use_gpu = False

    cmd = [
        str(LLAMA_PERPLEXITY),
        "-m", str(model_path),
        "-f", str(KLD_CORPUS),
        "-c", "512",
        "--chunks", "32",
        "-t", str(threads),
        "-fa", "on",
    ]
    if override_split_count:
        cmd += ["--override-kv", "split.tensors.count=int:912"]
    if use_gpu:
        cmd += ["-cmoe", "-ngl", "99"]
    else:
        cmd += ["-ngl", "0"]
    cmd += extra_args

    env = llama_env(cpu_only=not use_gpu)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        wd = engine_proc.Peaks(proc) if use_gpu else None
        try:
            rc = proc.wait()
        finally:
            if wd is not None:
                wd.stop()
            engine_proc.stop_server(proc)
    elapsed_s = round(time.perf_counter() - t0, 2)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if rc != 0:
        reason = f" (watchdog: {wd.reason})" if (wd and wd.reason) else ""
        tail = "\n".join(text.splitlines()[-30:])
        raise RuntimeError(f"llama-perplexity failed (exit {rc}{reason}):\n{tail}")
    return text, elapsed_s, ("gpu_cmoe" if use_gpu else "cpu")


def run_kld(names: list[str], device: str = "auto", threads: int = 12, force_base: bool = False) -> dict[str, Any]:
    corpus_sha = sha256_file(KLD_CORPUS)
    if corpus_sha != EXPECTED_KLD_CORPUS_SHA256:
        raise RuntimeError(f"Corpus SHA-256 mismatch: {corpus_sha} != {EXPECTED_KLD_CORPUS_SHA256}")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    # Important: use the exact same backend (gpu_cmoe vs cpu) for base and evals if possible,
    # or check whether base already exists with valid size (>10 MiB for 32 chunks * 512 * vocab? No, logits/top-p compressed).
    base_meta_path = Path(f"{Q8_BASE_KLD}.meta.json")
    base_info: dict[str, Any] = {}
    if not Q8_BASE_KLD.is_file() or Q8_BASE_KLD.stat().st_size == 0 or force_base:
        print(f"[kld] Computing Q8_0 baseline logits -> {Q8_BASE_KLD} (32 chunks, -c 512)...", flush=True)
        base_log = LOGS_DIR / "kld_q8_base_local.log"
        text, elapsed_s, backend = run_perplexity_cmd(
            SRC_SHARD1,
            ["--kl-divergence-base", str(Q8_BASE_KLD)],
            base_log,
            device=device,
            threads=threads,
            override_split_count=True,
        )
        parsed = parse_kld_log(text)
        base_info = {
            "path": str(Q8_BASE_KLD),
            "bytes": Q8_BASE_KLD.stat().st_size,
            "elapsed_s": elapsed_s,
            "backend": backend,
            "corpus_sha256": corpus_sha,
            "log": str(base_log),
            **parsed,
        }
        base_meta_path.write_text(json.dumps(base_info, indent=2) + "\n", encoding="utf-8")
        print(f"[kld] Q8_0 baseline DONE in {elapsed_s:.1f}s ({backend}), PPL={parsed.get('ppl_final')}, size={Q8_BASE_KLD.stat().st_size / 2**20:.1f} MiB", flush=True)
    else:
        if base_meta_path.is_file():
            base_info = json.loads(base_meta_path.read_text(encoding="utf-8"))
        else:
            base_info = {"path": str(Q8_BASE_KLD), "bytes": Q8_BASE_KLD.stat().st_size, "corpus_sha256": corpus_sha}
        print(f"[kld] Reusing cached Q8_0 baseline {Q8_BASE_KLD} ({Q8_BASE_KLD.stat().st_size / 2**20:.1f} MiB)", flush=True)

    results: dict[str, Any] = {"base": base_info, "evals": {}}
    for name in names:
        _, s1, _ = target_paths(name)
        eval_log = LOGS_DIR / f"kld_{name}_local.log"
        parsed: dict[str, Any] = {}
        elapsed_s: float | None = None
        backend = base_info.get("backend", "gpu_cmoe")
        if eval_log.is_file() and not force_base:
            existing_text = eval_log.read_text(encoding="utf-8", errors="replace")
            existing_parsed = parse_kld_log(existing_text)
            if "mean_kld" in existing_parsed and "same_top_p_pct" in existing_parsed:
                parsed = existing_parsed
                print(f"[kld] Reusing completed log {eval_log} for {name}", flush=True)
        if not parsed:
            print(f"[kld] Evaluating {name} vs Q8_0 baseline (32 chunks, -c 512)...", flush=True)
            text, elapsed_s, backend = run_perplexity_cmd(
                s1,
                ["--kl-divergence-base", str(Q8_BASE_KLD), "--kl-divergence"],
                eval_log,
                device=device,
                threads=threads,
                override_split_count=False,
            )
            parsed = parse_kld_log(text)
            if "mean_kld" not in parsed or "same_top_p_pct" not in parsed:
                raise RuntimeError(f"Failed to parse KLD metrics from {eval_log}:\n{text[-1500:]}")
        entry = {
            "name": name,
            "model_id": TARGETS[name]["model_id"],
            "shard1_path": str(s1),
            "elapsed_s": elapsed_s,
            "backend": backend,
            "corpus_sha256": corpus_sha,
            "log": str(eval_log),
            **parsed,
            "delta_vs_q6_97plus_same_top_p_pp": round(parsed["same_top_p_pct"] - BASELINES["Q6-97Plus"]["same_top_p_pct"], 3),
            "delta_vs_q6_hq_same_top_p_pp": round(parsed["same_top_p_pct"] - BASELINES["Q6-HQ"]["same_top_p_pct"], 3),
            "delta_vs_q4_hq_same_top_p_pp": round(parsed["same_top_p_pct"] - BASELINES["Q4-HQ"]["same_top_p_pct"], 3),
        }
        results["evals"][name] = entry
        el_str = f"in {elapsed_s:.1f}s, {backend}" if elapsed_s is not None else f"from cached log, {backend}"
        print(
            f"[kld] {name}: Mean KLD={parsed.get('mean_kld'):.6f} +/- {parsed.get('mean_kld_err')}, "
            f"Median KLD={parsed.get('median_kld')}, RMS dp={parsed.get('rms_dp_pct')}%, "
            f"Same top-p={parsed.get('same_top_p_pct'):.3f}% +/- {parsed.get('same_top_p_err_pct')}% "
            f"({el_str})",
            flush=True,
        )
    return results


def poly_smoke_cmd(model: Path, ram_experts_mib: int) -> list[str]:
    """Latest's exact launch (tools/latest_engine.py) on this quant, one request at a time, its own expert RAM budget."""
    import ab_unified_poly as ab
    from scratch_profile import scratch_eprof
    return latest_engine.command(ab.POLY_EXE, model=model, expert_profile=scratch_eprof(ab.DEFAULT_EPROF), solo=True,
                                 extra=["--ram-experts-mib", str(ram_experts_mib)])


SMOKE_ENV = {"STRATA_LOAD_PROFILE": "1", **latest_engine.env(), "STRATA_POLY_STAGE_RING": "1"}


def run_poly_smoke(name: str, ram_experts_mib: int | None = None) -> dict[str, Any]:
    """Run a guarded PolyStrata 14.8K cold load + prefill + decode smoke proof."""
    import ab_unified_poly as ab
    import engine_proc
    import psutil
    from compare_prefill import LOGS, poly_chat
    from time import perf_counter

    _, s1, _ = target_paths(name)
    if not s1.is_file():
        raise FileNotFoundError(f"Missing model shard 1: {s1}")

    # Pick safe --ram-experts-mib so we stay well above 4 GiB running floor on 64 GB RAM
    if ram_experts_mib is None:
        s1_gib = s1.stat().st_size / 2**30
        avail_gib = psutil.virtual_memory().available / 2**30
        # PLE (20.3 GiB) is demand-paged, experts are pinned up to ram_experts_mib
        # For DP-4bit-20G (20.5 GiB), -1 (all ~17.6 GiB experts) leaves >20 GiB free.
        # For DP-Q6Q8-29G (29.4 GiB), pin up to max(0, avail - 14 GiB) or 16384 MiB.
        if s1_gib <= 22.0 and avail_gib >= 32.0:
            ram_experts_mib = -1
        else:
            safe_mib = max(0, int((avail_gib - 16.0) * 1024))
            ram_experts_mib = min(16384, safe_mib)

    fixture = LOGS / "obl-iq4-prefill-request.json"
    prompt = json.loads(fixture.read_text(encoding="utf-8"))
    body, tokens = prompt["body"], prompt["tokens"]

    cmd = poly_smoke_cmd(s1, ram_experts_mib)
    env = os.environ.copy()
    env["PATH"] = f"{os.path.dirname(ab.POLY_EXE)}{os.pathsep}{ab.CUDA_BIN}{os.pathsep}{env.get('PATH', '')}"
    env.update(SMOKE_ENV)

    engine_proc.require_rtx3070("build_dp_quants")
    log_dir = LOGS / "dp_smoke"
    log_dir.mkdir(parents=True, exist_ok=True)
    run_id = ab.make_run_id()
    logp = log_dir / f"{name}-{run_id}.log"
    print(f"[smoke] Running PolyStrata 14.8K smoke on {name} (--ram-experts-mib {ram_experts_mib})...", flush=True)
    t0 = perf_counter()
    with logp.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=lf,
            text=True,
            encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        wd = engine_proc.Peaks(proc)
        try:
            res = poly_chat(proc, tokens, s1, body["chat_template_kwargs"]["enable_thinking"])
            res["ready_s"] = round(perf_counter() - t0 - res["wall_s"], 3)
        except Exception as e:
            res = {"error": wd.reason or str(e), "correct": False}
        finally:
            wd.stop()
            engine_proc.stop_server(proc)

    log_text = logp.read_text(encoding="utf-8", errors="replace")
    lp = ab.parse_load_profile(log_text)
    serve = ab.parse_serve_stats(log_text)
    out = ab.normalize_arm_record(
        {
            "name": name,
            "model_id": TARGETS[name]["model_id"],
            "model": str(s1),
            "run_id": run_id,
            "ram_experts_mib": ram_experts_mib,
            "log": str(logp),
            "load_profile_ms": lp,
            **{k: v for k, v in res.items() if k != "answer"},
        },
        log_text=log_text,
    )
    if serve.get("prefill_tps") is not None:
        out["prefill_tps"] = serve["prefill_tps"]
    elif out.get("actual_input_tokens") and out.get("prefill_ms"):
        out["prefill_tps"] = round(out["actual_input_tokens"] / (out["prefill_ms"] / 1000.0), 1)
    out["serve_stats"] = serve
    (log_dir / f"{name}-{run_id}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if out.get("error"):
        raise RuntimeError(f"PolyStrata smoke FAILED for {name}: {out['error']}")
    print(
        f"[smoke] {name} PASS: load={out.get('ready_s')}s (engine={out.get('engine_load_s')}s), "
        f"prefill={out.get('prefill_s')}s ({out.get('prefill_tps')} tok/s), "
        f"decode={out.get('decode_tps')} tok/s, accept={out.get('draft_accept_rate')}%, "
        f"correct={out.get('correct')}",
        flush=True,
    )
    return out


def push_results_to_telemetry(summary: dict[str, Any]) -> list[dict[str, Any]]:
    sys.path.insert(0, str(ROOT))
    from tools.telemetry import push_run

    now_ms = int(time.time() * 1000)
    runs: list[dict[str, Any]] = []
    verifications = summary.get("verify", {})
    kld_evals = summary.get("kld", {}).get("evals", {})
    smokes = summary.get("smoke", {})

    for name, cfg in TARGETS.items():
        v = verifications.get(name, {})
        k = kld_evals.get(name)
        s = smokes.get(name)
        if k:
            runs.append({
                "run_id": f"dp-local-kld-{name.lower()}",
                "ts_ms": now_ms,
                "host": "pc",
                "kind": "kld",
                "model_id": cfg["model_id"],
                "stage": f"kld-32chunk-{name}",
                "status": "completed",
                "kld_mean": k.get("mean_kld"),
                "same_top_p": k.get("same_top_p_pct"),
                "decode_tps": s.get("decode_tps") if s else None,
                "prefill_tps": s.get("prefill_tps") if s else None,
                "artifact_path": str(v.get("shard1_path") or k.get("shard1_path") or ""),
                "artifact_sha256": v.get("shard1_sha256"),
                "notes": (
                    f"OBLITERATUS DP exact-knapsack {name}: "
                    f"Mean KLD {k.get('mean_kld'):.6f}, Median {k.get('median_kld')}, "
                    f"RMS dp {k.get('rms_dp_pct')}%, Same top-p {k.get('same_top_p_pct'):.3f}% "
                    f"(vs Q6-97Plus 95.40%, Q6-HQ 95.23%, Q4-HQ 91.99%)"
                ),
                "payload_json": json.dumps({"kld": k, "verify": v}, separators=(",", ":")),
            })
        if s and not s.get("error"):
            runs.append({
                "run_id": f"dp-local-smoke-{name.lower()}",
                "ts_ms": now_ms + 1,
                "host": "pc",
                "kind": "bench",
                "model_id": cfg["model_id"],
                "stage": f"polystrata-smoke-14.8k-{name}",
                "status": "completed" if s.get("correct") else "failed",
                "score_pct": 100.0 if s.get("correct") else 0.0,
                "kld_mean": k.get("mean_kld") if k else None,
                "same_top_p": k.get("same_top_p_pct") if k else None,
                "decode_tps": s.get("decode_tps"),
                "prefill_tps": s.get("prefill_tps"),
                "artifact_path": str(v.get("shard1_path") or s.get("model") or ""),
                "artifact_sha256": v.get("shard1_sha256"),
                "notes": (
                    f"PolyStrata 14.8K smoke {name}: load {s.get('ready_s')}s, "
                    f"prefill {s.get('prefill_s')}s ({s.get('prefill_tps')} tok/s), "
                    f"decode {s.get('decode_tps')} tok/s, MTP accept {s.get('draft_accept_rate')}%, "
                    f"correct={s.get('correct')}"
                ),
                "payload_json": json.dumps(
                    {k2: v2 for k2, v2 in s.items() if k2 != "generated_token_ids"},
                    separators=(",", ":"),
                ),
            })

    acks = []
    if runs:
        ack = push_run(runs)
        acks.append(ack)
        print(f"[telemetry] Pushed {len(runs)} run(s) -> {ack}", flush=True)
    return acks


def load_summary() -> dict[str, Any]:
    if RESULTS_JSON.is_file():
        try:
            return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"quantize": {}, "verify": {}, "kld": {}, "smoke": {}}


def save_summary(summary: dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["quantize", "verify", "kld", "smoke", "push", "all"])
    ap.add_argument("--models", nargs="+", choices=list(TARGETS), default=list(TARGETS))
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-sha", action="store_true")
    ap.add_argument("--ram-experts-mib", type=int, default=None)
    args = ap.parse_args(argv)

    summary = load_summary()

    if args.cmd in ("quantize", "all"):
        for name in args.models:
            summary.setdefault("quantize", {})[name] = quantize_target(name, threads=args.threads, force=args.force)
            save_summary(summary)

    if args.cmd in ("verify", "all"):
        for name in args.models:
            summary.setdefault("verify", {})[name] = verify_target(name, compute_sha=not args.no_sha)
            save_summary(summary)

    if args.cmd in ("kld", "all"):
        kld_res = run_kld(args.models, device=args.device, threads=args.threads, force_base=args.force)
        summary["kld"] = {
            "base": kld_res["base"],
            "evals": {**summary.get("kld", {}).get("evals", {}), **kld_res["evals"]},
        }
        save_summary(summary)

    if args.cmd in ("smoke", "all"):
        for name in args.models:
            # In 'all' mode, run DP-4bit-20G always, and DP-Q6Q8-29G if it beats 95.40% (or explicitly requested)
            if args.cmd == "all" and name == "DP-Q6Q8-29G":
                stp = summary.get("kld", {}).get("evals", {}).get(name, {}).get("same_top_p_pct")
                if stp is not None and stp <= 95.40:
                    print(f"[smoke] Skipping {name} smoke in 'all' mode (Same top-p {stp:.3f}% <= 95.40%)", flush=True)
                    continue
            summary.setdefault("smoke", {})[name] = run_poly_smoke(name, ram_experts_mib=args.ram_experts_mib)
            save_summary(summary)

    if args.cmd in ("push", "all"):
        summary["telemetry"] = push_results_to_telemetry(summary)
        save_summary(summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

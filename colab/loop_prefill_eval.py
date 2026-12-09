"""Colab GPU verdict runner for Looped-Qwen4 prefill-only (E7) on PolyStrata (adapts to T4/L4/A100/H100).

Stages (run in fail-fast value order):
  1. diag_15k: 14.8K prefill diagnostic on unmodified 34a6698 proving reads_by_layer() bug when
               !all_cached() && draft_==true, plus --no-draft / read_groups comparison.
  2. kld:      Pinned 32x512 KLD gate on poly_logits_dump (same-backend PolyStrata Q8_0 + base_t1 + PPL)
               for base_t1, loop_prefill_only (dense KV and BasinKV), loop_t2, loop_t2_cd015,
               plus 16K long-context 1-by-1 decode NLL/KLD.
  3. repro_direct: Dec 5 E7 40-task Direct reproduction (20 HE + 20 GSM8K, greedy, 512 max_tokens).
  4. repro_think:  Dec 5 E7 40-task <think> reproduction (20 HE + 20 GSM8K, greedy, 2048 max_tokens).
  5. daily8:       8 weakest daily-work tasks (0,1,6,10,14,19,22,23) through PolyStrata serve/server.py
                   (xhigh, temp=0.6, top_p=0.95, top_k=20) using patched binary if partial-cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

LP = Path(os.environ.get("LP", "/content/lp"))
OUT = Path(os.environ.get("VERDICT_OUT", "/content/pb/logs"))
EXE = Path(os.environ.get("STRATA_EXE") or LP / "bin/strata-poly")
EXE_PATCHED = LP / "bin/strata-poly-patched"
DUMP = LP / "bin/poly_logits_dump"
TERMINAL = LP / "src/terminal"
MODEL = Path(os.environ.get("LP_MODEL") or LP / "model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf")
Q8_MODEL = Path(os.environ.get("Q8_MODEL") or LP / "model_q8/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf")
LOOP_BIN = LP / "loop_t2_prefolded.bin"

sys.path.insert(0, str(LP))
sys.path.insert(0, str(TERMINAL / "tools"))
import latest_engine  # noqa: E402

LATEST = latest_engine.load_record(LP / "latest_launch.json")
LATEST_ENV = {**LATEST["env"], "STRATA_LOAD_PROFILE": "1"}
VOCAB = 248320
CODES = ("BLUE HERON 4471", "COPPER FINCH 5823", "SILVER OTTER 6914")


def hw_caps() -> tuple[int, int]:
    """Return (vram_mib, ram_gib) on this VM."""
    vram_mib = 15360
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()[0]
        vram_mib = int(q)
    except Exception:
        pass
    ram_gib = 12
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gib = max(1, int(line.split()[1]) // (1024 * 1024))
                break
    except Exception:
        pass
    return vram_mib, ram_gib


VRAM_MIB, RAM_GIB = hw_caps()
LOW_RAM = RAM_GIB < 24
ALL_CACHED_GPU = VRAM_MIB >= 22000


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "verdict.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def loop_env(mode: str) -> dict[str, str]:
    if mode == "base_t1":
        return {}
    if mode == "loop_prefill_only":
        return {
            "STRATA_Q4_LOOP_BIN": str(LOOP_BIN),
            "STRATA_Q4_LOOP_PASSES": "2",
            "STRATA_Q4_LOOP_PREFILL_ONLY": "1",
        }
    if mode == "loop_t2":
        return {
            "STRATA_Q4_LOOP_BIN": str(LOOP_BIN),
            "STRATA_Q4_LOOP_PASSES": "2",
        }
    if mode == "loop_t2_cd015":
        return {
            "STRATA_Q4_LOOP_BIN": str(LOOP_BIN),
            "STRATA_Q4_LOOP_PASSES": "2",
            "STRATA_Q4_LOOP_CD_W": "0.15",
        }
    raise ValueError(f"unknown mode {mode}")


def load_tokenizer():
    from strata_tokenizer import Tokenizer
    return Tokenizer.from_gguf(str(MODEL))


def format_qwen4_prompt(tokenizer, system: str, user: str, thinking: bool) -> list[int]:
    if thinking:
        text = (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n"
        )
    else:
        text = (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    return tokenizer.encode(text, parse_special=True)


def run_poly_gen(proc: subprocess.Popen, tokenizer, token_ids: list[int], max_tokens: int, thinking: bool) -> dict:
    t0 = time.perf_counter()
    proc.stdin.write(f"GEN {max_tokens} temperature=0 " + ",".join(map(str, token_ids)) + "\n")
    proc.stdin.flush()
    gen_ids: list[int] = []
    first_tok_s: float | None = None
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "T":
            if first_tok_s is None:
                first_tok_s = time.perf_counter() - t0
            gen_ids.append(int(fields[1]))
        elif fields[0] in ("ERR", "FATAL"):
            raise RuntimeError(f"PolyStrata {line.strip()}")
        elif fields[0] == "DONE":
            wall_s = time.perf_counter() - t0
            raw = tokenizer.decode(gen_ids)
            answer = raw.split("</think>", 1)[1] if (thinking and "</think>" in raw) else raw
            answer = answer.removesuffix("<|im_end|>").strip()
            gen_n = int(fields[1])
            prompt_n = int(fields[2])
            prefill_ms = float(fields[3])
            decode_ms = float(fields[4])
            drafts_acc = int(fields[6]) if len(fields) > 7 else 0
            drafts_off = int(fields[7]) if len(fields) > 7 else 0
            return {
                "token_ids": gen_ids,
                "sha12": hashlib.sha256(",".join(map(str, gen_ids)).encode()).hexdigest()[:12],
                "content": answer,
                "raw": raw,
                "gen_tokens": gen_n,
                "prompt_tokens": prompt_n,
                "prefill_ms": prefill_ms,
                "decode_ms": decode_ms,
                "first_tok_s": round(first_tok_s or 0.0, 3),
                "decode_tps": round(gen_n / (decode_ms / 1000.0), 2) if decode_ms > 0 else 0.0,
                "prefill_tps": round(prompt_n / (prefill_ms / 1000.0), 1) if prefill_ms > 0 else 0.0,
                "drafts_acc": drafts_acc,
                "drafts_off": drafts_off,
                "wall_s": round(wall_s, 3),
                "finish": fields[5] if len(fields) > 5 else "",
            }
    raise RuntimeError("PolyStrata exited unexpectedly during GEN")


def ram_safe_extras(extra: list[str]) -> list[str]:
    out = list(extra)
    if LOW_RAM:
        if "--ram-experts-mib" not in out:
            out += ["--ram-experts-mib", "1024"]
        if "--pin-cache-mib" not in out:
            out += ["--pin-cache-mib", "256"]
    return out


def start_poly(
    extra_args: list[str],
    env_extra: dict[str, str],
    stderr_path: Path,
    solo: bool = True,
    exe_path: Path | None = None,
    without: tuple[str, ...] = (),
) -> tuple[subprocess.Popen, float]:
    prof = LP / f"run_{stderr_path.stem}.eprof"
    shutil.copyfile(LP / "obl-iq4.eprof", prof)
    extra = ram_safe_extras(["--threads", str(min(12, os.cpu_count() or 2)), *extra_args])
    cmd = [str(exe_path or EXE)] + latest_engine.shape(
        LATEST["args"], model=MODEL, expert_profile=prof, solo=solo, without=without, extra=extra,
    )
    env = {**os.environ, **LATEST_ENV, **env_extra}
    t0 = time.perf_counter()
    lf = stderr_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf, text=True, bufsize=1, env=env)
    proc._lf = lf  # type: ignore[attr-defined]
    for line in proc.stdout:
        if line.startswith("READY "):
            return proc, round(time.perf_counter() - t0, 2)
        if line.startswith(("ERR", "FATAL")):
            raise RuntimeError(line.strip())
    raise RuntimeError(f"strata-poly exited before READY; see {stderr_path}")


def stop_poly(proc: subprocess.Popen) -> None:
    try:
        if proc.stdin:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.stdin.close()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
        proc.wait()
    lf = getattr(proc, "_lf", None)
    if lf:
        lf.close()


# ---- Stage 1: 14.8K Partial-Cache Bug Proof & Prefill Timing ----

def gpu_free_mib() -> int:
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()[0]
    return int(q)


def stage_diag_15k() -> dict:
    log(f"=== STAGE 1: 14.8K Prefill & Partial-Cache Bug Diagnostic (VRAM={VRAM_MIB}MiB RAM={RAM_GIB}GiB) ===")
    tok = load_tokenizer()
    fx15k = json.loads((LP / "obl-iq4-prefill-request.json").read_text(encoding="utf-8"))
    ids_15k = fx15k["tokens"]
    reserve_3070 = str(max(640, gpu_free_mib() - 6300))

    cases: list[tuple[str, Path, list[str], dict[str, str]]] = [
        ("unmod_34a6698_full_vram", EXE, ["--max-context", "32768", "--prompt-batch", "2048"], {}),
        ("patched_full_vram", EXE_PATCHED, ["--max-context", "32768", "--prompt-batch", "2048"], {}),
        ("unmod_34a6698_cap3070", EXE, ["--max-context", "32768", "--prompt-batch", "2048", "--vram-reserve-mib", reserve_3070], {}),
        ("patched_cap3070", EXE_PATCHED, ["--max-context", "32768", "--prompt-batch", "2048", "--vram-reserve-mib", reserve_3070], {}),
    ]

    diag: dict = {"reserve_3070_mib": int(reserve_3070)}
    # Warm OS page cache for PLE shard once before timed pairs
    try:
        p0, _ = start_poly(["--max-context", "32768", "--prompt-batch", "2048"], {}, OUT / "diag_warmup.stderr.log", solo=True, exe_path=EXE)
        try:
            run_poly_gen(p0, tok, ids_15k, 4, True)
        finally:
            stop_poly(p0)
        log("[diag warmup] 14.8K page-cache warmup done")
    except Exception as exc:
        log(f"[diag warmup ERROR] {exc}")

    for label, exe_p, extra, base_ev in cases:
        if not exe_p.exists():
            continue
        diag[label] = {}
        try:
            for arm in ("base_t1", "loop_prefill_only"):
                ev = {**base_ev, **loop_env(arm)}
                stderr_p = OUT / f"diag_{label}_{arm}.stderr.log"
                proc, load_s = start_poly(extra, ev, stderr_p, solo=True, exe_path=exe_p)
                try:
                    run_poly_gen(proc, tok, format_qwen4_prompt(tok, "Be concise.", "Say OK.", False), 4, False)
                    r = run_poly_gen(proc, tok, ids_15k, 256, True)
                finally:
                    stop_poly(proc)
                ok_codes = all(c in r["content"] for c in CODES)
                rec = {
                    "load_s": load_s,
                    "prompt_tokens": r["prompt_tokens"],
                    "prefill_ms": round(r["prefill_ms"], 1),
                    "prefill_s": round(r["prefill_ms"] / 1000.0, 3),
                    "prefill_tps": r["prefill_tps"],
                    "first_tok_s": r["first_tok_s"],
                    "gen_tokens": r["gen_tokens"],
                    "decode_ms": round(r["decode_ms"], 1),
                    "decode_tps": r["decode_tps"],
                    "drafts_acc": r["drafts_acc"],
                    "drafts_off": r["drafts_off"],
                    "mtp_pct": round(100.0 * r["drafts_acc"] / max(1, r["drafts_off"]), 1),
                    "sha12": r["sha12"],
                    "exact_3_codes": ok_codes,
                    "finish": r["finish"],
                }
                diag[label][arm] = rec
                log(f"[diag {label} {arm}] pp={rec['prefill_s']}s ({rec['prefill_tps']} t/s) first={rec['first_tok_s']}s "
                    f"dec={rec['decode_tps']} t/s ({rec['gen_tokens']} tok, mtp={rec['mtp_pct']}%) sha={rec['sha12']} ok={ok_codes}")
            b_rec, l_rec = diag[label]["base_t1"], diag[label]["loop_prefill_only"]
            diag[label]["outputs_differ"] = b_rec["sha12"] != l_rec["sha12"]
            diag[label]["prefill_delta_s"] = round(l_rec["prefill_s"] - b_rec["prefill_s"], 3)
            diag[label]["prefill_ratio"] = round(l_rec["prefill_s"] / max(b_rec["prefill_s"], 1e-6), 3)
            log(f"[diag {label} SUMMARY] differ={diag[label]['outputs_differ']} pp_delta=+{diag[label]['prefill_delta_s']}s ({diag[label]['prefill_ratio']}x)")
        except Exception as exc:
            diag[label]["error"] = str(exc)
            log(f"[diag {label} ERROR] {exc}")

    (OUT / "stage1_diag_15k.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    return diag


# ---- Stage 2: Pinned 32x512 KLD Gate + 16K 1-by-1 Decode NLL/KLD ----

def run_dump(model_path: Path, tokens_bin: Path, out_dir: Path, extra: list[str], env_extra: dict[str, str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(DUMP), str(model_path), "--tokens-bin", str(tokens_bin), "--format", "raw",
        "--vocab", str(VOCAB), "--freeze-experts", "--threads", str(min(12, os.cpu_count() or 2)),
        "--out", str(out_dir), *extra,
    ]
    env = {**os.environ, **LATEST_ENV, **env_extra}
    t0 = time.perf_counter()
    log_p = out_dir / "dump.log"
    with log_p.open("w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = round(time.perf_counter() - t0, 2)
    if p.returncode != 0:
        tail = log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise RuntimeError(f"poly_logits_dump failed ({p.returncode}) in {dt}s:\n" + "\n".join(tail))
    log(f"  dumped {out_dir.name} in {dt}s")
    return out_dir / "prompt_logits.f32"


def score_logits_pair(cand_path: Path, ref_path: Path | None, targets: np.ndarray, n_rows: int, batch: int = 64) -> dict:
    cand_mm = np.memmap(cand_path, np.float32, "r").reshape(n_rows, VOCAB)
    ref_mm = np.memmap(ref_path, np.float32, "r").reshape(n_rows, VOCAB) if ref_path else None
    nll_sum = nll_ref_sum = kld_sum = kld2_sum = p_diff2 = 0.0
    same_top = top1_acc = 0
    klds = np.empty(n_rows, np.float64) if ref_mm is not None else None

    for b0 in range(0, n_rows, batch):
        b1 = min(n_rows, b0 + batch)
        x = np.asarray(cand_mm[b0:b1], np.float32)
        mx = x.max(axis=1, keepdims=True)
        lse = np.log(np.exp(x - mx, dtype=np.float64).sum(axis=1, keepdims=True)).astype(np.float32)
        lp = x - mx - lse
        idx = np.arange(b1 - b0)
        tgt = targets[b0:b1]
        nll = -lp[idx, tgt].astype(np.float64)
        nll_sum += float(nll.sum())
        top1_acc += int((x.argmax(axis=1) == tgt).sum())

        if ref_mm is not None:
            r = np.asarray(ref_mm[b0:b1], np.float32)
            rmx = r.max(axis=1, keepdims=True)
            rlse = np.log(np.exp(r - rmx, dtype=np.float64).sum(axis=1, keepdims=True)).astype(np.float32)
            lpr = r - rmx - rlse
            keep = lpr > -16.0
            pr = np.where(keep, np.exp(lpr), 0.0)
            kl = (pr * np.where(keep, lpr - lp, 0.0)).sum(axis=1, dtype=np.float64)
            klds[b0:b1] = kl
            kld_sum += float(kl.sum())
            kld2_sum += float((kl * kl).sum())
            nll_r = -lpr[idx, tgt].astype(np.float64)
            nll_ref_sum += float(nll_r.sum())
            same_top += int((x.argmax(axis=1) == r.argmax(axis=1)).sum())
            p_diff2 += float(((np.exp(-nll) - np.exp(-nll_r)) ** 2).sum())

    res: dict = {
        "rows": n_rows,
        "nll": round(nll_sum / n_rows, 6),
        "ppl": round(math.exp(nll_sum / n_rows), 5),
        "top1_pct": round(100.0 * top1_acc / n_rows, 3),
    }
    if ref_mm is not None and klds is not None:
        mean = kld_sum / n_rows
        res.update({
            "kld": round(mean, 6),
            "kld_err": round(math.sqrt(max(0.0, kld2_sum / n_rows - mean * mean) / max(1, n_rows - 1)), 6),
            "kld_p99": round(float(np.percentile(klds, 99)), 5),
            "kld_max": round(float(klds.max()), 5),
            "same_top_pct": round(100.0 * same_top / n_rows, 3),
            "ppl_ref": round(math.exp(nll_ref_sum / n_rows), 5),
            "rms_dp_pct": round(100.0 * math.sqrt(p_diff2 / n_rows), 3),
        })
    return res


def stage_kld() -> dict:
    log("=== STAGE 2: Pinned 32x512 KLD Gate & 16K 1-by-1 Decode NLL/KLD ===")
    kld_dir = LP / "kld_work"
    kld_dir.mkdir(parents=True, exist_ok=True)
    tok_bin = LP / "kld_tokens_32x512.bin"
    tokens = np.fromfile(tok_bin, dtype=np.int32).reshape(32, 512)
    targets_32x255 = tokens[:, 257:].reshape(-1)
    n_rows = 32 * 255
    basinkv_args = latest_engine.basinkv_flags(a=LATEST["args"])

    iq4_gpu_exp = "10240" if VRAM_MIB >= 30000 else ("8000" if ALL_CACHED_GPU else "5500")
    iq4_ram_exp = "16384" if not LOW_RAM else "1024"
    q8_gpu_exp = "6000" if VRAM_MIB >= 36000 else ("3000" if ALL_CACHED_GPU else "1600")
    q8_ram_exp = "16384" if RAM_GIB >= 40 else ("12288" if not LOW_RAM else "0")

    q8_logits: Path | None = None
    if Q8_MODEL.exists():
        log(f"Running same-backend PolyStrata Q8_0 reference on 32x512 (gpu_exp={q8_gpu_exp}, ram_exp={q8_ram_exp})...")
        q8_logits = run_dump(
            Q8_MODEL, tok_bin, kld_dir / "q8_ref",
            ["--sequences", "32", "--eval-from", "256", "--eval-count", "255", "--max-context", "512",
             "--prompt-batch", "512", "--gpu-experts", q8_gpu_exp, "--ram-experts-mib", q8_ram_exp],
            {},
        )
        if os.environ.get("KEEP_Q8_MODEL") != "1":
            log("Removing 59 GB Q8_0 GGUF after dumping logits...")
            Q8_MODEL.unlink(missing_ok=True)
    else:
        log("WARNING: Q8_MODEL not present; scoring vs base_t1 + true-next-token PPL only.")

    arms_32x512 = [
        ("base_t1_dense", [], "base_t1"),
        ("loop_prefill_only_dense", [], "loop_prefill_only"),
        ("base_t1_basinkv", basinkv_args, "base_t1"),
        ("loop_prefill_only_basinkv", basinkv_args, "loop_prefill_only"),
        ("loop_t2_dense", [], "loop_t2"),
        ("loop_t2_cd015_dense", [], "loop_t2_cd015"),
    ]
    base_dense_path: Path | None = None
    base_basin_path: Path | None = None
    results_32x512: dict[str, dict] = {}
    for name, kv_flags, mode in arms_32x512:
        p = run_dump(
            MODEL, tok_bin, kld_dir / name,
            ["--sequences", "32", "--eval-from", "256", "--eval-count", "255", "--max-context", "512",
             "--prompt-batch", "512", "--gpu-experts", iq4_gpu_exp, "--ram-experts-mib", iq4_ram_exp, *kv_flags],
            loop_env(mode),
        )
        if name == "base_t1_dense":
            base_dense_path = p
        elif name == "base_t1_basinkv":
            base_basin_path = p

        rec: dict = {}
        if q8_logits is not None:
            rec["vs_q8"] = score_logits_pair(p, q8_logits, targets_32x255, n_rows)
        else:
            rec["self"] = score_logits_pair(p, None, targets_32x255, n_rows)

        ref_base = base_basin_path if "basinkv" in name else base_dense_path
        if ref_base is not None and ref_base != p:
            rec["vs_same_base_t1"] = score_logits_pair(p, ref_base, targets_32x255, n_rows)

        results_32x512[name] = rec
        if "vs_q8" in rec:
            q = rec["vs_q8"]
            b_str = f" | vs_base_t1 KLD={rec['vs_same_base_t1']['kld']:.6f} same={rec['vs_same_base_t1']['same_top_pct']:.2f}%" if "vs_same_base_t1" in rec else ""
            log(f"[32x512 {name}] vs_Q8: KLD={q['kld']:.6f}+-{q['kld_err']:.6f} SameTop={q['same_top_pct']:.3f}% "
                f"PPL={q['ppl']:.4f} (Q8 {q['ppl_ref']:.4f}){b_str}")
        else:
            log(f"[32x512 {name}] {json.dumps(rec)}")

        if p not in (base_dense_path, base_basin_path):
            p.unlink(missing_ok=True)

    for p in (q8_logits, base_dense_path, base_basin_path):
        if p:
            p.unlink(missing_ok=True)

    # 16K Long-Context 1-by-1 Decode NLL/KLD
    long_toks = tokens.reshape(-1)
    long_bin = kld_dir / "long_16k.bin"
    long_toks.tofile(long_bin)
    eval_from = 16384 - 256
    eval_count = 255
    long_targets = long_toks[eval_from + 1 : eval_from + 1 + eval_count]

    long_arms = [
        ("base_t1_basinkv", basinkv_args, "base_t1"),
        ("loop_prefill_only_basinkv", basinkv_args, "loop_prefill_only"),
        ("base_t1_dense", [], "base_t1"),
        ("loop_prefill_only_dense", [], "loop_prefill_only"),
    ]
    long_paths: dict[str, Path] = {}
    results_16k: dict[str, dict] = {}
    for name, kv_flags, mode in long_arms:
        p = run_dump(
            MODEL, long_bin, kld_dir / f"long_{name}",
            ["--eval-from", str(eval_from), "--eval-count", str(eval_count), "--chunk-size", "1",
             "--max-context", "16896", "--prompt-batch", "1024", "--gpu-experts", iq4_gpu_exp,
             "--ram-experts-mib", iq4_ram_exp, *kv_flags],
            loop_env(mode),
        )
        long_paths[name] = p
        ref_key = "base_t1_basinkv" if "basinkv" in name else "base_t1_dense"
        ref_p = long_paths.get(ref_key) if ref_key != name else None
        r = score_logits_pair(p, ref_p, long_targets, eval_count)
        results_16k[name] = r
        log(f"[16K 1-by-1 decode {name}] NLL={r['nll']:.5f} PPL={r['ppl']:.4f} top1={r['top1_pct']:.2f}%"
            + (f" | vs_{ref_key} KLD={r['kld']:.6f} same={r['same_top_pct']:.2f}%" if "kld" in r else ""))
    for p in long_paths.values():
        p.unlink(missing_ok=True)

    out = {"kld_32x512": results_32x512, "decode_16k_1by1": results_16k}
    (OUT / "stage2_kld.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---- Stages 3 & 4: Dec 5 E7 40-Task Direct & <think> Reproduction ----

def stage_repro_40(thinking: bool) -> list[dict]:
    from eval_suite import check_humaneval, extract_gsm8k_number

    mode_name = "think" if thinking else "direct"
    max_toks = 2048 if thinking else 512
    log(f"=== STAGE REPRO 40 ({mode_name}, max_tokens={max_toks}, exact Dec 5 setup) ===")
    tok = load_tokenizer()
    ds = json.loads((LP / "datasets.json").read_text(encoding="utf-8"))
    results = []
    for arm in ("base_t1", "loop_prefill_only"):
        stderr_p = OUT / f"repro_{arm}_{mode_name}.stderr.log"
        # Every prompt in datasets.json is <512 tok (n_calls=1), so unmodified 34a6698 runs loop even on T4
        proc, load_s = start_poly(["--max-context", "32768", "--prompt-batch", "1024"], loop_env(arm), stderr_p, solo=True)
        try:
            run_poly_gen(proc, tok, format_qwen4_prompt(tok, "Be concise.", "Say OK.", False), 8, False)
            he_pass = gsm_pass = tot_gen = tot_acc = tot_off = 0
            tot_dec_ms = tot_wall = 0.0
            he_fails: list[int] = []
            gsm_fails: list[int] = []

            for i, item in enumerate(ds["humaneval"][:20]):
                p = (
                    "Complete the following Python function. Return ONLY a single ```python code block "
                    "containing the complete function definition.\n\n"
                    f"```python\n{item['prompt']}```"
                )
                ids = format_qwen4_prompt(tok, "You are an expert Python programmer.", p, thinking)
                res = run_poly_gen(proc, tok, ids, max_toks, thinking)
                ok = check_humaneval(item["prompt"], item["test"], item["entry_point"], res["content"], allow_unsafe_local_exec=True)
                he_pass += int(ok)
                if not ok:
                    he_fails.append(i)
                tot_gen += res["gen_tokens"]
                tot_dec_ms += res["decode_ms"]
                tot_wall += res["wall_s"]
                tot_acc += res["drafts_acc"]
                tot_off += res["drafts_off"]

            for i, item in enumerate(ds["gsm8k"][:20]):
                p = (
                    f"{item['question']}\n\n"
                    "Solve step by step concisely, then end your response with: #### <final numeric answer>"
                )
                ids = format_qwen4_prompt(tok, "You are an expert math problem solver.", p, thinking)
                res = run_poly_gen(proc, tok, ids, max_toks, thinking)
                pred = extract_gsm8k_number(res["content"])
                try:
                    ok = pred is not None and abs(float(pred) - float(item["answer"])) < 1e-4
                except Exception:
                    ok = pred == item["answer"]
                gsm_pass += int(ok)
                if not ok:
                    gsm_fails.append(i)
                tot_gen += res["gen_tokens"]
                tot_dec_ms += res["decode_ms"]
                tot_wall += res["wall_s"]
                tot_acc += res["drafts_acc"]
                tot_off += res["drafts_off"]
        finally:
            stop_poly(proc)

        rec = {
            "arm": arm,
            "mode": mode_name,
            "load_s": load_s,
            "he_pass": he_pass,
            "he_total": 20,
            "he_fails": he_fails,
            "gsm_pass": gsm_pass,
            "gsm_total": 20,
            "gsm_fails": gsm_fails,
            "combined_pass": he_pass + gsm_pass,
            "combined_total": 40,
            "combined_pct": round(100.0 * (he_pass + gsm_pass) / 40.0, 1),
            "total_gen_tokens": tot_gen,
            "avg_decode_tps": round(tot_gen / max(tot_dec_ms / 1000.0, 1e-6), 2),
            "mtp_pct": round(100.0 * tot_acc / max(1, tot_off), 1),
            "total_wall_s": round(tot_wall, 1),
        }
        results.append(rec)
        log(f"[repro {arm} {mode_name}] {rec['combined_pass']}/40 (HE {he_pass}/20 fails={he_fails}, "
            f"GSM {gsm_pass}/20 fails={gsm_fails}) | dec={rec['avg_decode_tps']} t/s | tok={tot_gen} | mtp={rec['mtp_pct']}%")

    (OUT / f"stage_repro_{mode_name}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


# ---- Stage 5: 8 Weakest Daily-Work Tasks through PolyStrata Server ----

def stream_chat(url: str, system: str, prompt: str, max_tokens: int = 32768) -> dict:
    body = {
        "model": "qwen4-jonslatest",
        "stream": True,
        "max_tokens": max_tokens,
        "reasoning_effort": "xhigh",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_reason = first_answer = None
    content: list[str] = []
    reasoning: list[str] = []
    finish = None
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    if first_reason is None:
                        first_reason = time.perf_counter() - t0
                    reasoning.append(d["reasoning_content"])
                if d.get("content"):
                    if first_answer is None:
                        first_answer = time.perf_counter() - t0
                    content.append(d["content"])
                finish = ch.get("finish_reason") or finish
    total = time.perf_counter() - t0
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "finish": finish,
        "usage": usage,
        "first_reasoning_s": round(first_reason or 0.0, 2),
        "first_answer_s": round(first_answer or 0.0, 2),
        "total_s": round(total, 2),
    }


def stage_daily8() -> dict:
    log("=== STAGE 5: 8 Weakest Daily-Work Tasks (0,1,6,10,14,19,22,23) ===")
    tasks_path = LP / "daily_tasks_8.jsonl"
    if not tasks_path.exists():
        log("daily_tasks_8.jsonl not staged; skipping.")
        return {}
    tasks = [json.loads(l) for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # ALWAYS use patched binary for daily8 so >2K prompts actually execute Pass 2 during prefill
    # (on unmodified 34a6698, reads_by_layer()==true bypasses next_layer() even on A100 when take_prompt() borrows cache)
    use_exe = EXE_PATCHED if EXE_PATCHED.exists() else EXE
    log(f"[daily8] using engine: {use_exe.name} (all_cached={ALL_CACHED_GPU}, ram_gib={RAM_GIB})")
    all_runs: dict[str, list[dict]] = {}

    for arm in ("base_t1", "loop_prefill_only"):
        prof = LP / f"daily8_{arm}.eprof"
        shutil.copyfile(LP / "obl-iq4.eprof", prof)
        max_ctx = "65536" if LOW_RAM else "131072"
        extra = ram_safe_extras(["--max-context", max_ctx, "--batch", "1", "--threads", str(min(12, os.cpu_count() or 2))])
        args = latest_engine.shape(LATEST["args"], model=MODEL, expert_profile=prof, extra=extra)
        cfg = dict(LATEST["config"])
        cfg.update(
            exe=str(use_exe), cwd=str(LP), log=str(OUT / f"daily8_{arm}_engine.log"),
            tokenizer=str(LP / "tokenizer"), model_name="qwen4-jonslatest", warm_start=False, args=args,
        )
        cfg_path = LP / f"daily8_{arm}_cfg.json"
        cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        env = {**os.environ, **LATEST_ENV, **loop_env(arm), "PYTHONPATH": str(TERMINAL)}
        port = 8096
        srv_log = (OUT / f"daily8_{arm}_server.log").open("w", encoding="utf-8")
        srv = subprocess.Popen(
            [sys.executable, str(TERMINAL / "serve/server.py"), "--engine", "strata",
             "--config", str(cfg_path), "--port", str(port), "--offline", "--no-api-key"],
            cwd=str(LP), env=env, stdout=srv_log, stderr=subprocess.STDOUT,
        )
        url = f"http://127.0.0.1:{port}"
        arm_rows: list[dict] = []
        try:
            t0 = time.perf_counter()
            while True:
                if srv.poll() is not None:
                    raise RuntimeError(f"server exited rc={srv.returncode} for {arm}")
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=5) as h:
                        if h.status == 200:
                            break
                except OSError:
                    pass
                if time.perf_counter() - t0 > 600:
                    raise RuntimeError(f"server timeout for {arm}")
                time.sleep(2)
            log(f"[daily8 {arm}] server ready in {time.perf_counter() - t0:.1f}s")
            stream_chat(url, "", "hi", max_tokens=4)

            for t in tasks:
                log(f"[daily8 {arm}] task {t['id']:02d} ({t['name']}, {len(t['prompt']) // 1000}K chars)...")
                r = stream_chat(url, t["system"], t["prompt"], max_tokens=32768)
                u = r.get("usage") or {}
                rec = {"id": t["id"], "name": t["name"], **r}
                arm_rows.append(rec)
                log(f"  [daily8 {arm}] task {t['id']:02d}: first_reason={r['first_reasoning_s']}s total={r['total_s']}s "
                    f"in={u.get('prompt_tokens')} out={u.get('completion_tokens')} finish={r['finish']} "
                    f"content_len={len(r['content'])}")
                (OUT / f"daily8_{arm}.json").write_text(json.dumps(arm_rows, indent=1, ensure_ascii=False), encoding="utf-8")
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=30)
            except subprocess.TimeoutExpired:
                srv.kill()
            subprocess.run(["pkill", "-f", "strata-poly"], check=False)
            srv_log.close()
        all_runs[arm] = arm_rows

    return all_runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="diag_15k,kld,repro_direct,repro_think,daily8")
    a = ap.parse_args()
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {"vram_mib": VRAM_MIB, "ram_gib": RAM_GIB}
    if "diag_15k" in stages:
        summary["diag_15k"] = stage_diag_15k()
    if "kld" in stages:
        summary["kld"] = stage_kld()
    if "repro_direct" in stages:
        summary["repro_direct"] = stage_repro_40(thinking=False)
    if "repro_think" in stages:
        summary["repro_think"] = stage_repro_40(thinking=True)
    if "daily8" in stages:
        summary["daily8"] = {k: len(v) for k, v in stage_daily8().items()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("=== ALL STAGES COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

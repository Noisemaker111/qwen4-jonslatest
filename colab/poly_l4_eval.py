"""Build PolyStrata on Colab L4 + download 4-bit OBLITERATUS in parallel, then run E5/E7 40-task eval.

Every arm starts from latest's exact args and env: stage /content/latest_launch.json and /content/latest_engine.py with
`python tools/latest_engine.py --stage <dir>` and tools/latest_engine.py on the PC.
"""
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/content")
import latest_engine  # noqa: E402  (tools/latest_engine.py, staged in /content)

BASE = Path("/content")
POLY_DIR = BASE / "polystrata"
MODEL_DIR = BASE / "model_iq4"
LOOP_BIN = BASE / "loop_t2_prefolded.bin"
RESULTS_PATH = BASE / "poly_e5_l4_results.json"
LOG_PATH = BASE / "poly_e5_l4.log"
LATEST = latest_engine.load_record(BASE / "latest_launch.json")


def log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cmd(cmd, cwd=None, env=None):
    log(f"RUN: {' '.join(cmd)}")
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        log(f"ERR ({p.returncode}):\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
        raise RuntimeError(f"Command failed ({p.returncode}): {cmd[0]}")
    return p.stdout


def build_polystrata() -> Path:
    exe = POLY_DIR / "engine/build/strata-poly"
    if exe.exists():
        log(f"strata-poly already built: {exe}")
        return exe
    t0 = time.perf_counter()
    POLY_DIR.mkdir(parents=True, exist_ok=True)
    run_cmd(["tar", "-xzf", str(BASE / "polystrata_src.tar.gz"), "-C", str(POLY_DIR)])
    if (BASE / "polystrata_tb.tar.gz").exists():
        run_cmd(["tar", "-xzf", str(BASE / "polystrata_tb.tar.gz"), "-C", str(POLY_DIR)])
    run_cmd([
        "cmake", "-S", str(POLY_DIR / "engine"), "-B", str(POLY_DIR / "engine/build"),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_POLY=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_Q6K_EXPERTS=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=89",
    ])
    ncpu = os.cpu_count() or 8
    run_cmd(["cmake", "--build", str(POLY_DIR / "engine/build"), "--target", "strata-poly", "-j", str(ncpu)])
    log(f"Built strata-poly in {time.perf_counter() - t0:.1f}s -> {exe}")
    return exe


def download_model() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(MODEL_DIR.glob("*-00001-of-*.gguf"))
    if existing:
        log(f"Model already downloaded: {existing[0]}")
        return existing[0]
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "regex"], check=False)
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import HfApi, hf_hub_download

    repo = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED-GGUF"
    files = HfApi().list_repo_files(repo)
    targets = sorted([f for f in files if f.endswith(".gguf")])
    if not targets:
        raise RuntimeError(f"No GGUFs found in {repo}: {files[:20]}")
    log(f"Downloading {len(targets)} GGUF shards from {repo}: {targets}")

    def dl(fname):
        p = hf_hub_download(repo_id=repo, filename=fname, local_dir=str(MODEL_DIR))
        log(f"Downloaded {fname} -> {p}")
        return Path(p)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        paths = list(ex.map(dl, targets))
    shard1 = sorted([p for p in paths if "00001-of-" in p.name or len(paths) == 1])[0]
    log(f"Downloaded model in {time.perf_counter() - t0:.1f}s -> {shard1}")
    return shard1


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


def run_poly_gen(proc, tokenizer, token_ids: list[int], max_tokens: int, thinking: bool):
    t0 = time.perf_counter()
    proc.stdin.write(f"GEN {max_tokens} temperature=0 " + ",".join(map(str, token_ids)) + "\n")
    proc.stdin.flush()
    gen_ids = []
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "T":
            gen_ids.append(int(fields[1]))
        elif fields[0] == "ERR":
            raise RuntimeError(f"PolyStrata ERR: {line.strip()}")
        elif fields[0] == "DONE":
            wall_s = time.perf_counter() - t0
            raw = tokenizer.decode(gen_ids)
            if thinking and "</think>" in raw:
                answer = raw.split("</think>", 1)[1]
            else:
                answer = raw
            answer = answer.removesuffix("<|im_end|>").strip()
            gen_n = int(fields[1])
            prompt_n = int(fields[2])
            prefill_ms = float(fields[3])
            decode_ms = float(fields[4])
            # Extract MTP stats if present in DONE line or leave 0
            return {
                "content": answer,
                "raw_len": len(raw),
                "gen_tokens": gen_n,
                "prompt_tokens": prompt_n,
                "prefill_ms": prefill_ms,
                "decode_ms": decode_ms,
                "decode_tps": (gen_n / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0,
                "prefill_tps": (prompt_n / (prefill_ms / 1000.0)) if prefill_ms > 0 else 0.0,
                "wall_s": wall_s,
                "finish": fields[5] if len(fields) > 5 else "",
            }
    raise RuntimeError("PolyStrata exited unexpectedly during GEN")


def eval_arm(exe: Path, model_path: Path, tokenizer, ds: dict, arm_name: str, env_extra: dict, thinking: bool, max_tokens: int, n_he: int = 20, n_gsm: int = 20):
    from eval_suite import check_humaneval, extract_gsm8k_number

    # latest's exact launch (latest_launch.json), one request at a time, a 32K context, no expert profile staged
    cmd = [str(exe)] + latest_engine.shape(
        LATEST["args"], model=model_path, solo=True, without=("--expert-profile",),
        extra=["--max-context", "32768", "--threads", str(min(12, os.cpu_count() or 8)), "--prompt-batch", "1024"])
    env = os.environ.copy()
    env.update({**LATEST["env"], **env_extra})
    stderr_log = BASE / f"poly_{arm_name}_{'think' if thinking else 'direct'}.stderr.log"
    t_load0 = time.perf_counter()
    with stderr_log.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
            text=True, encoding="utf-8", env=env,
        )
        try:
            ready = False
            for line in proc.stdout:
                if line.startswith("READY "):
                    ready = True
                    break
            if not ready:
                raise RuntimeError(f"strata-poly failed to become READY; see {stderr_log}")
            load_s = round(time.perf_counter() - t_load0, 2)
            log(f"[{arm_name} {'think' if thinking else 'direct'}] READY in {load_s}s")

            # Warmup
            warm_ids = format_qwen4_prompt(tokenizer, "Be concise.", "Say OK.", False)
            run_poly_gen(proc, tokenizer, warm_ids, 8, False)

            # 15K prefill speed probe (only once per arm during direct mode)
            prefill_15k_ms = None
            if not thinking:
                base_toks = tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 20)
                toks_15k = (base_toks * ((14800 // len(base_toks)) + 1))[:14800]
                pr = run_poly_gen(proc, tokenizer, toks_15k, 1, False)
                prefill_15k_ms = round(pr["prefill_ms"], 1)
                log(f"[{arm_name}] 14.8K prefill: {prefill_15k_ms} ms ({pr['prefill_tps']:.1f} tok/s)")

            he_pass = 0
            gsm_pass = 0
            tot_gen = 0
            tot_decode_ms = 0.0
            tot_wall_s = 0.0

            he_items = ds["humaneval"][:n_he]
            for i, item in enumerate(he_items):
                p = (
                    "Complete the following Python function. Return ONLY a single ```python code block "
                    "containing the complete function definition.\n\n"
                    f"```python\n{item['prompt']}```"
                )
                ids = format_qwen4_prompt(tokenizer, "You are an expert Python programmer.", p, thinking)
                res = run_poly_gen(proc, tokenizer, ids, max_tokens, thinking)
                ok = check_humaneval(item["prompt"], item["test"], item["entry_point"], res["content"])
                he_pass += int(ok)
                tot_gen += res["gen_tokens"]
                tot_decode_ms += res["decode_ms"]
                tot_wall_s += res["wall_s"]
                if (i + 1) % 5 == 0 or i == len(he_items) - 1:
                    log(f"  [{arm_name} {'T' if thinking else 'D'}] HE {i+1}/{len(he_items)}: {he_pass}/{i+1} | last={res['gen_tokens']}tok @ {res['decode_tps']:.1f}t/s")

            gsm_items = ds["gsm8k"][:n_gsm]
            for i, item in enumerate(gsm_items):
                p = (
                    f"{item['question']}\n\n"
                    "Solve step by step concisely, then end your response with: #### <final numeric answer>"
                )
                ids = format_qwen4_prompt(tokenizer, "You are an expert math problem solver.", p, thinking)
                res = run_poly_gen(proc, tokenizer, ids, max_tokens, thinking)
                pred = extract_gsm8k_number(res["content"])
                try:
                    ok = pred is not None and abs(float(pred) - float(item["answer"])) < 1e-4
                except Exception:
                    ok = pred == item["answer"]
                gsm_pass += int(ok)
                tot_gen += res["gen_tokens"]
                tot_decode_ms += res["decode_ms"]
                tot_wall_s += res["wall_s"]
                if (i + 1) % 5 == 0 or i == len(gsm_items) - 1:
                    log(f"  [{arm_name} {'T' if thinking else 'D'}] GSM {i+1}/{len(gsm_items)}: {gsm_pass}/{i+1} | last={res['gen_tokens']}tok @ {res['decode_tps']:.1f}t/s")

            avg_decode_tps = round(tot_gen / max(tot_decode_ms / 1000.0, 1e-6), 2)
            # Parse MTP accept rate from stderr if present
            mtp_summary = ""
            try:
                proc.stdin.close()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            stderr_txt = stderr_log.read_text(encoding="utf-8", errors="ignore")
            for ln in reversed(stderr_txt.splitlines()):
                if "mtp" in ln.lower() or "accept" in ln.lower():
                    mtp_summary = ln.strip()
                    break

            return {
                "arm": arm_name,
                "mode": "think" if thinking else "direct",
                "load_s": load_s,
                "prefill_15k_ms": prefill_15k_ms,
                "he_pass": he_pass,
                "he_total": len(he_items),
                "gsm_pass": gsm_pass,
                "gsm_total": len(gsm_items),
                "combined_pass": he_pass + gsm_pass,
                "combined_total": len(he_items) + len(gsm_items),
                "combined_pct": round(100.0 * (he_pass + gsm_pass) / (len(he_items) + len(gsm_items)), 1),
                "total_gen_tokens": tot_gen,
                "avg_decode_tps": avg_decode_tps,
                "total_wall_s": round(tot_wall_s, 1),
                "mtp_line": mtp_summary,
            }
        finally:
            if proc.poll() is None:
                proc.kill()


def main():
    t_all = time.perf_counter()
    log("=== Starting PolyStrata E5/E7 Colab L4 Eval ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_build = ex.submit(build_polystrata)
        f_dl = ex.submit(download_model)
        exe = f_build.result()
        model_path = f_dl.result()

    from strata_tokenizer import Tokenizer
    tokenizer = Tokenizer.from_gguf(model_path)
    ds = json.loads((BASE / "datasets.json").read_text(encoding="utf-8"))

    arms = [
        ("base_t1", {}),
        ("loop_t2_cd015", {"STRATA_Q4_LOOP_BIN": str(LOOP_BIN), "STRATA_Q4_LOOP_PASSES": "2", "STRATA_Q4_LOOP_CD_W": "0.15"}),
        ("loop_prefill_only", {"STRATA_Q4_LOOP_BIN": str(LOOP_BIN), "STRATA_Q4_LOOP_PASSES": "2", "STRATA_Q4_LOOP_PREFILL_ONLY": "1"}),
        ("loop_decode_only_cd015", {"STRATA_Q4_LOOP_BIN": str(LOOP_BIN), "STRATA_Q4_LOOP_PASSES": "2", "STRATA_Q4_LOOP_DECODE_ONLY": "1", "STRATA_Q4_LOOP_CD_W": "0.15"}),
    ]

    results = []
    # Run Direct first (super fast, also measures 14.8K carry_at() prefill speedup), then <think> (2048 max_tokens)
    for thinking, max_toks in [(False, 512), (True, 2048)]:
        for arm_name, env_extra in arms:
            res = eval_arm(exe, model_path, tokenizer, ds, arm_name, env_extra, thinking, max_toks, n_he=20, n_gsm=20)
            results.append(res)
            RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
            log(f"RESULT: {json.dumps(res)}")

    log(f"=== ALL DONE in {time.perf_counter() - t_all:.1f}s ===")
    (BASE / "poly_e5_l4.done").write_text("OK\n", encoding="utf-8")


if __name__ == "__main__":
    main()

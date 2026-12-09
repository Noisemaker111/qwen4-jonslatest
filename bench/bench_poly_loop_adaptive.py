"""Adaptive Looped-Qwen4 threshold diagnostic & 40-task Direct + <think> sweep on PolyStrata.

Runs on the 3070 only inside `compute run --need rtx3070` (bench/engine_proc.py; inside `compute run --need rtx3070`, >=4 GiB while running,
game-yield, clean teardown) using the exact latest strata-poly.exe configuration.
Pipes every completed arm into tools/telemetry.py (push_run).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools" / "venv" / "Lib" / "site-packages"))
sys.path.insert(0, str(ROOT / "research" / "external" / "PolyStrata" / "terminal" / "tools"))

from compare_prefill import LOGS, poly_chat
from eval_suite import extract_gsm8k_number, run_humaneval_isolated
from engine_proc import Peaks, require_rtx3070, stop_server
from scratch_profile import scratch_eprof
from strata_tokenizer import Tokenizer
from tools import telemetry as telemetry_client
from tools import latest_engine

POLY_EXE = str(ROOT / "research/external/PolyStrata/engine/build/strata-poly.exe")
CUDA_BIN = os.path.join(os.environ.get("LOCALAPPDATA", ""), "q4cuda", "Library", "bin")
CU13_BIN = str(ROOT / "tools/polystrata-v0.2.20-poly.10/deps/nvidia/cu13/bin/x86_64")
MODEL = ROOT / "models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
LOOP_BIN = str(ROOT / "models/looped-qwen4/loop_t2_prefolded.bin")
DATASETS = ROOT / "bench/datasets.json"

LATEST_ENV = latest_engine.env()

ADAPTIVE_RE = re.compile(
    r"Qwen4 adaptive loop \[([^\]]+)\]: adaptive_loop_triggered/adaptive_loop_total=(\d+)/(\d+) \(([\d.]+)%\), "
    r"thresh=([\d.]+)(?:, drift min/mean/max=([\d.]+)/([\d.]+)/([\d.]+))?"
)
SERVE_RE = re.compile(
    r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)(?:, drafts accepted (\d+) of (\d+))?"
)


def build_prompt_text(system: str, user: str, thinking: bool, effort: str = "high") -> str:
    eff = effort if thinking else "off"
    tail = "<think>" if thinking else "<think></think>"
    return (
        f"<|im_start|>system\nReasoning effort is set to {eff}.<|im_end|>\n"
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{tail}"
    )


def build_cmd(prompt_batch: int = 2048) -> list[str]:
    """Latest's exact launch (tools/latest_engine.py), one request at a time, this arm's --prompt-batch."""
    return latest_engine.command(POLY_EXE, model=MODEL, expert_profile=scratch_eprof(latest_engine.flag_value(
        latest_engine.args(), "--expert-profile")), solo=True, extra=["--prompt-batch", str(prompt_batch)])


def poly_gen(proc: subprocess.Popen, tokens: list[int], max_new: int) -> dict:
    t0 = perf_counter()
    proc.stdin.write(f"GEN {max_new} temperature=0 " + ",".join(map(str, tokens)) + "\n")
    proc.stdin.flush()
    gen_ids: list[int] = []
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "T":
            gen_ids.append(int(fields[1]))
        elif fields[0] == "ERR":
            raise RuntimeError(line.strip())
        elif fields[0] == "DONE":
            return {
                "token_ids": gen_ids,
                "prompt_tokens": int(fields[2]),
                "prefill_ms": float(fields[3]),
                "decode_ms": float(fields[4]),
                "finish": fields[5],
                "reused": int(fields[8]),
                "wall_s": round(perf_counter() - t0, 3),
            }
    raise RuntimeError("strata-poly exited unexpectedly during GEN")


def parse_adaptive_log(log_text: str) -> dict:
    triggered = 0
    total = 0
    mins: list[float] = []
    maxs: list[float] = []
    weighted_mean = 0.0
    for m in ADAPTIVE_RE.finditer(log_text):
        tag = m.group(1)
        if tag == "TOTAL":
            continue
        tr = int(m.group(2))
        tot = int(m.group(3))
        triggered += tr
        total += tot
        if m.group(6) is not None:
            mins.append(float(m.group(6)))
            weighted_mean += float(m.group(7)) * tot
            maxs.append(float(m.group(8)))
    draft_acc = 0
    draft_off = 0
    for m in SERVE_RE.finditer(log_text):
        if m.group(9) is not None:
            draft_acc += int(m.group(9))
            draft_off += int(m.group(10))
    return {
        "adaptive_triggered": triggered,
        "adaptive_total": total,
        "adaptive_pct": round(100.0 * triggered / total, 2) if total > 0 else None,
        "drift_min": round(min(mins), 4) if mins else None,
        "drift_mean": round(weighted_mean / total, 4) if total > 0 and mins else None,
        "drift_max": round(max(maxs), 4) if maxs else None,
        "draft_accepted": draft_acc,
        "draft_offered": draft_off,
        "draft_accept_pct": round(100.0 * draft_acc / draft_off, 1) if draft_off > 0 else None,
    }


def run_arm(
    arm_name: str,
    env_extra: dict[str, str],
    n_he: int,
    n_gsm: int,
    modes: list[str],
    think_max_tokens: int = 2048,
    direct_max_tokens: int = 512,
    run_15k_probe: bool = True,
    push_telemetry: bool = True,
) -> dict:
    ds = json.loads(DATASETS.read_text(encoding="utf-8"))
    he_items = ds["humaneval"][:n_he]
    gsm_items = ds["gsm8k"][:n_gsm]
    tokenizer = Tokenizer.from_gguf(MODEL)
    fixture = json.loads((LOGS / "obl-iq4-prefill-request.json").read_text(encoding="utf-8"))
    prefill_tokens = fixture["tokens"]

    env = os.environ.copy()
    env["PATH"] = f"{os.path.dirname(POLY_EXE)}{os.pathsep}{CU13_BIN}{os.pathsep}{CUDA_BIN}{os.pathsep}{env.get('PATH', '')}"
    env.update(LATEST_ENV)
    env.update(env_extra)

    log_dir = LOGS / "frontier"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"adaptive-{arm_name}.log"

    require_rtx3070("bench_poly_loop_adaptive")
    t_start = perf_counter()
    mode_log_spans: dict[str, tuple[int, int]] = {}
    result: dict = {
        "arm": arm_name,
        "env": env_extra,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            build_cmd(2048),
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=lf,
            text=True,
            encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        wd = Peaks(proc)
        try:
            for line in proc.stdout:
                if line.startswith("READY "):
                    result["slot_capacity"] = int(line.split()[1])
                    break
            else:
                raise RuntimeError("strata-poly exited before READY")
            result["load_s"] = round(perf_counter() - t_start, 3)

            if run_15k_probe:
                lf.flush()
                off_15k = log_path.stat().st_size if log_path.exists() else 0
                p15 = poly_gen(proc, prefill_tokens, 256)
                pp_s = p15["prefill_ms"] / 1000.0
                dec_s = p15["decode_ms"] / 1000.0
                result["prefill_15k"] = {
                    "prompt_tokens": p15["prompt_tokens"],
                    "prefill_ms": round(p15["prefill_ms"], 1),
                    "prefill_s": round(pp_s, 3),
                    "prefill_tps": round(p15["prompt_tokens"] / pp_s, 1) if pp_s > 0 else 0.0,
                    "gen_tokens": len(p15["token_ids"]),
                    "decode_ms": round(p15["decode_ms"], 1),
                    "decode_tps": round(len(p15["token_ids"]) / dec_s, 2) if dec_s > 0 else 0.0,
                    "_log_off": off_15k,
                }
                print(
                    f"[{arm_name}] 14.8K prefill: {pp_s:.2f}s ({result['prefill_15k']['prefill_tps']:.1f} tok/s), "
                    f"decode {result['prefill_15k']['decode_tps']:.1f} tok/s ({len(p15['token_ids'])} tok)",
                    flush=True,
                )

            mode_results: dict = {}
            mode_log_spans: dict[str, tuple[int, int]] = {}
            for mode in modes:
                lf.flush()
                m_off0 = log_path.stat().st_size if log_path.exists() else 0
                thinking = mode == "think"
                max_new = think_max_tokens if thinking else direct_max_tokens
                he_pass = 0
                gsm_pass = 0
                total_gen = 0
                total_dec_ms = 0.0
                total_pp_ms = 0.0
                total_pp_toks = 0
                t_mode0 = perf_counter()

                for idx, item in enumerate(he_items):
                    user_p = (
                        "Complete the following Python function. Return ONLY a single ```python code block "
                        "containing the complete function definition.\n\n"
                        f"```python\n{item['prompt']}```"
                    )
                    text = build_prompt_text("You are an expert Python programmer.", user_p, thinking)
                    ids = tokenizer.encode(text, parse_special=True)
                    r = poly_gen(proc, ids, max_new)
                    raw_out = tokenizer.decode(r["token_ids"]).removesuffix("<|im_end|>")
                    ans = raw_out.split("</think>", 1)[-1] if "</think>" in raw_out else raw_out
                    ok, _ = run_humaneval_isolated(
                        item["prompt"], item["test"], item["entry_point"], ans, allow_unsafe_local_exec=True
                    )
                    he_pass += int(ok)
                    total_gen += len(r["token_ids"])
                    total_dec_ms += r["decode_ms"]
                    total_pp_ms += r["prefill_ms"]
                    total_pp_toks += r["prompt_tokens"]

                for idx, item in enumerate(gsm_items):
                    user_p = (
                        f"{item['question']}\n\n"
                        "Solve step by step concisely, then end your response with: #### <final numeric answer>"
                    )
                    text = build_prompt_text("You are an expert math problem solver.", user_p, thinking)
                    ids = tokenizer.encode(text, parse_special=True)
                    r = poly_gen(proc, ids, max_new)
                    raw_out = tokenizer.decode(r["token_ids"]).removesuffix("<|im_end|>")
                    ans = raw_out.split("</think>", 1)[-1] if "</think>" in raw_out else raw_out
                    pred = extract_gsm8k_number(ans)
                    try:
                        ok = pred is not None and abs(float(pred) - float(item["answer"])) < 1e-4
                    except Exception:
                        ok = pred == item["answer"]
                    gsm_pass += int(ok)
                    total_gen += len(r["token_ids"])
                    total_dec_ms += r["decode_ms"]
                    total_pp_ms += r["prefill_ms"]
                    total_pp_toks += r["prompt_tokens"]

                comb_pass = he_pass + gsm_pass
                comb_tot = len(he_items) + len(gsm_items)
                avg_dec_tps = round(total_gen / (total_dec_ms / 1000.0), 2) if total_dec_ms > 0 else 0.0
                avg_pp_tps = round(total_pp_toks / (total_pp_ms / 1000.0), 1) if total_pp_ms > 0 else 0.0
                mode_results[mode] = {
                    "he_pass": he_pass,
                    "he_total": len(he_items),
                    "gsm_pass": gsm_pass,
                    "gsm_total": len(gsm_items),
                    "combined_pass": comb_pass,
                    "combined_total": comb_tot,
                    "combined_pct": round(100.0 * comb_pass / max(comb_tot, 1), 1),
                    "total_gen_tokens": total_gen,
                    "avg_decode_tps": avg_dec_tps,
                    "avg_prefill_tps": avg_pp_tps,
                    "wall_s": round(perf_counter() - t_mode0, 2),
                }
                lf.flush()
                m_off1 = log_path.stat().st_size if log_path.exists() else m_off0
                mode_log_spans[mode] = (m_off0, m_off1)
                print(
                    f"[{arm_name}] {mode}: HE {he_pass}/{len(he_items)}, GSM {gsm_pass}/{len(gsm_items)}, "
                    f"Total {comb_pass}/{comb_tot} ({mode_results[mode]['combined_pct']}%), "
                    f"decode {avg_dec_tps} tok/s ({total_gen} tok in {mode_results[mode]['wall_s']}s)",
                    flush=True,
                )

            result["modes"] = mode_results
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except Exception:
                pass
        except Exception as exc:
            result["error"] = wd.reason or str(exc)
        finally:
            wd.stop()
            stop_server(proc)
            result["peak_gpu_temp_c"] = wd.peak_temp

    raw_bytes = log_path.read_bytes() if log_path.exists() else b""
    log_text = raw_bytes.decode("utf-8", errors="replace")
    result["adaptive_stats"] = parse_adaptive_log(log_text)
    for mode_name, (o0, o1) in mode_log_spans.items():
        if mode_name in (result.get("modes") or {}):
            # Include trailing flush up to next phase or EOF for the last mode
            seg_end = len(raw_bytes) if mode_name == modes[-1] else o1
            seg_text = raw_bytes[o0:seg_end].decode("utf-8", errors="replace")
            result["modes"][mode_name]["adaptive_stats"] = parse_adaptive_log(seg_text)
    if isinstance(result.get("prefill_15k"), dict):
        result["prefill_15k"].pop("_log_off", None)
    print(f"[{arm_name}] adaptive stats: {json.dumps(result['adaptive_stats'])}", flush=True)

    out_path = log_dir / f"adaptive-{arm_name}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if push_telemetry and "error" not in result:
        ts_ms = int(time.time() * 1000)
        p15_tps = (result.get("prefill_15k") or {}).get("prefill_tps")
        p15_s = (result.get("prefill_15k") or {}).get("prefill_s")
        ast = result["adaptive_stats"]
        for mode_name, mres in (result.get("modes") or {}).items():
            run_rec = {
                "run_id": f"adaptive-loop-{arm_name}-{mode_name}-{ts_ms}",
                "ts_ms": ts_ms,
                "host": "pc",
                "kind": "eval",
                "model_id": "qwen4-09-obl-iq4-poly-q8ple",
                "stage": f"adaptive-loop-{arm_name}-{mode_name}",
                "status": "completed",
                "score_pct": mres["combined_pct"],
                "decode_tps": mres["avg_decode_tps"],
                "prefill_tps": p15_tps or mres["avg_prefill_tps"],
                "notes": (
                    f"{mode_name} HE {mres['he_pass']}/{mres['he_total']} GSM {mres['gsm_pass']}/{mres['gsm_total']} "
                    f"15K_pp={p15_s}s loop%={ast.get('adaptive_pct')} thresh={env_extra.get('STRATA_Q4_LOOP_ADAPTIVE_THRESH', 'off')}"
                ),
                "payload_json": json.dumps(
                    {"arm": arm_name, "mode": mode_name, "env": env_extra, "prefill_15k": result.get("prefill_15k"),
                     "eval": mres, "adaptive_stats": ast},
                    separators=(",", ":"),
                ),
            }
            try:
                telemetry_client.push_run(run_rec)
            except Exception as exc:
                print(f"[telemetry] push_run failed for {arm_name}/{mode_name}: {exc}", flush=True)

    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["diag", "sweep"], default="diag")
    ap.add_argument("--thresholds", nargs="*", type=float, default=[])
    ap.add_argument("--include-base", action="store_true")
    ap.add_argument("--cd-w", type=float, default=0.15)
    ap.add_argument("--eval-modes", nargs="+", default=["direct", "think"], choices=["direct", "think"])
    ap.add_argument("--n-he", type=int, default=20)
    ap.add_argument("--n-gsm", type=int, default=20)
    ap.add_argument("--no-15k", action="store_true")
    ap.add_argument("--no-telemetry", action="store_true")
    args = ap.parse_args()

    results = []
    if args.mode == "diag":
        # Fast diagnostic: T=1 baseline vs adaptive probe (thresh=0.15) on 14.8K + 2 HE + 2 GSM direct & think
        arms = [
            ("diag_base_t1", {}),
            (
                "diag_probe_015",
                {
                    "STRATA_Q4_LOOP_BIN": LOOP_BIN,
                    "STRATA_Q4_LOOP_PASSES": "2",
                    "STRATA_Q4_LOOP_CD_W": str(args.cd_w),
                    "STRATA_Q4_LOOP_ADAPTIVE_THRESH": "0.15",
                },
            ),
        ]
        for name, env_extra in arms:
            results.append(
                run_arm(
                    name, env_extra, n_he=2, n_gsm=2, modes=["direct", "think"],
                    think_max_tokens=1024, run_15k_probe=True, push_telemetry=not args.no_telemetry,
                )
            )
    else:
        arms = []
        if args.include_base:
            arms.append(("base_t1", {}))
        for th in args.thresholds:
            tag = f"th_{str(th).replace('.', '_')}_cd{str(args.cd_w).replace('.', '_')}"
            arms.append(
                (
                    tag,
                    {
                        "STRATA_Q4_LOOP_BIN": LOOP_BIN,
                        "STRATA_Q4_LOOP_PASSES": "2",
                        "STRATA_Q4_LOOP_CD_W": str(args.cd_w),
                        "STRATA_Q4_LOOP_ADAPTIVE_THRESH": str(th),
                    },
                )
            )
        for name, env_extra in arms:
            results.append(
                run_arm(
                    name, env_extra, n_he=args.n_he, n_gsm=args.n_gsm, modes=args.eval_modes,
                    think_max_tokens=2048, run_15k_probe=not args.no_15k, push_telemetry=not args.no_telemetry,
                )
            )

    summary_path = LOGS / "frontier" / f"adaptive-{args.mode}-summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== SUMMARY WRITTEN TO", summary_path, "===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

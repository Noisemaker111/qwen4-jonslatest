"""Fast one-command guarded benchmark/profiler for any strata-poly.exe build.

A final RTX 3070 check: run it through `compute run --need rtx3070 -- python tools/poly_bench.py ...` (sweeps and
evals go to `compute run --need gpu`); outside that lease it refuses (bench/engine_proc.py). Verifies the
live gateway has no active chat (refusing to interrupt a user), launches the
target `strata-poly.exe` directly (peaks sampled by `engine_proc.Peaks`), measures cold
load (`STRATA_LOAD_PROFILE=1`), prompt prefill, first token, and decode tok/s,
and emits compact JSON, with the card's WDDM dedicated/shared use, the engine's pinned host memory and any spill
at READY, at the end and at peak (`wddm`, from tools/pc_bounds.py).

Examples:
  python tools/poly_bench.py
  python tools/poly_bench.py --bin research/external/PolyStrata/.worktrees/opus-fast-load/engine/build/strata-poly.exe --mode load
  python tools/poly_bench.py --bin ... --prompt-tokens 14800 --max-tokens 128 --env STRATA_POLY_HIT_TABLE=1
  python tools/poly_bench.py --chats 1,2,4,8            # many-chat sweep: solo 15K turn, then N chats at once
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools/venv/Lib/site-packages"))
sys.path.insert(0, str(ROOT / "tools"))

from ab_unified_poly import CUDA_BIN, DEFAULT_EPROF, DEFAULT_MODEL, POLY_EXE, parse_load_profile, parse_serve_stats
from engine_proc import GuardError, Peaks, gpu_stats, rtx3070_lease, stop_server
import mem_read_bw
import multichat_drive as md
from scratch_profile import scratch_eprof
sys.path.insert(0, str(ROOT / "tools"))
import latest_engine  # noqa: E402
import hw_predict
import pc_bounds

GATEWAY_URL = "http://127.0.0.1:11435"


def check_gateway_idle() -> dict | None:
    try:
        with urllib.request.urlopen(f"{GATEWAY_URL}/health", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    if data.get("busy") or int((data.get("concurrency") or {}).get("active_requests") or 0) > 0:
        raise GuardError("live gateway has an active chat; refusing to interrupt")
    if data.get("loaded"):
        req = urllib.request.Request(f"{GATEWAY_URL}/admin/unload", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                if resp.status >= 400:
                    raise GuardError(f"gateway refused idle unload (HTTP {resp.status})")
        except urllib.error.HTTPError as exc:
            raise GuardError(f"gateway refused idle unload (HTTP {exc.code}: recent live chat protected)") from exc
    return data


def build_strata_cmd(binary: Path, model: Path | None, eprof: Path | None, extra_args: list[str], *,
                     disable_batch: bool = False, batch: int | None = None, without: list[str] = ()) -> list[str]:
    """Latest's exact launch (tools/latest_engine.py) on `binary`, with this run's model, profile copy (None: no
    profile), --batch, `without` flags dropped and extra flags (each replaces latest's value of the same flag)."""
    over = (["--batch", "0"] if disable_batch else ["--batch", str(batch)] if batch is not None else []) + list(extra_args)
    drop = tuple(without) + (() if eprof is not None else ("--expert-profile",))
    return latest_engine.command(binary, model=model, expert_profile=eprof, without=drop, extra=over)


CHAT_TOPICS = ["a lock-free ring buffer", "B-tree page splits", "TCP congestion control", "a garbage collector",
               "Raft leader election", "a JIT compiler's register allocator", "GPU warp scheduling",
               "an LSM-tree compaction policy", "TLS 1.3 handshakes", "a regex engine", "virtual memory paging",
               "a CRDT text editor", "Bloom filters", "a ray tracer's BVH", "DNS resolution", "a WAL in Postgres"]


def make_prompt_tokens(model_path: Path, target_tokens: int, variant: int | None = None) -> list[int]:
    """The 15K-shape probe prompt; with `variant` a distinct chat (its own tags, filler and a question with a long
    answer), for --chats."""
    sys.path.insert(0, str(ROOT / "research/external/PolyStrata/terminal/tools"))
    from strata_tokenizer import Tokenizer

    tok = Tokenizer.from_gguf(str(model_path))
    header = (
        "<|im_start|>system\nYou are a terse systems engineer. Answer directly with no filler.<|im_end|>\n"
        "<|im_start|>user\nRemember these four tags: ALPHA-719, BRAVO-402, CHARLIE-885, DELTA-136.\n"
    )
    filler_unit = (
        "Log line: worker-pool checked cache eviction ring and confirmed zero NaN tiles across 40 layers.\n"
    )
    footer = (
        "\nRepeat the four tags in order and stop.<|im_end|>\n"
        "<|im_start|>assistant\n<|thought|>\n"
    )
    if variant is not None:
        topic = CHAT_TOPICS[variant % len(CHAT_TOPICS)]
        header = (
            "<|im_start|>system\nYou are a senior engineer helping a teammate.<|im_end|>\n"
            f"<|im_start|>user\nChat {variant}. Notes from the incident log follow.\n"
        )
        filler_unit = f"Note {variant}: shard {variant * 7 % 31} replayed its journal after a {topic} fault.\n"
        footer = (
            f"\nExplain in depth how {topic} works, step by step, with code.<|im_end|>\n"
            "<|im_start|>assistant\n<|thought|>\n"
        )
    head_ids = tok.encode(header)
    foot_ids = tok.encode(footer)
    unit_ids = tok.encode(filler_unit)
    need = max(0, target_tokens - len(head_ids) - len(foot_ids))
    reps = (need + len(unit_ids) - 1) // max(1, len(unit_ids))
    mid = (unit_ids * reps)[:need]
    return head_ids + mid + foot_ids


PINNED_ARGS = ["--expert-swaps", "0", "--cpu-share", "0"]
PINNED_ENV = {"STRATA_SPEC_FIXED": "1", "STRATA_SPEC_FIXED_TABLE": "14,16,18,20,22,24,26,28"}


def counter_setup(args: argparse.Namespace, env: dict[str, str], extra_args: list[str]) -> None:
    """--counters: the engine's per-token work counts (STRATA_COUNTERS=1); --pinned: expert placement that repeats on
    any GPU (no timing-placed swaps, fixed draft table, STRATA_GPU_EXPERTS=N when --gpu-experts is given)."""
    if getattr(args, "counters", False):
        env["STRATA_COUNTERS"] = "1"
    if getattr(args, "pinned", False):
        for flag, val in zip(PINNED_ARGS[::2], PINNED_ARGS[1::2]):
            if flag not in extra_args:
                extra_args += [flag, val]
        env.update({k: v for k, v in PINNED_ENV.items() if k not in env})
    if getattr(args, "gpu_experts", None) is not None:
        env["STRATA_GPU_EXPERTS"] = str(args.gpu_experts)


def counter_report(log_text: str, spec_path: str | None) -> dict:
    """The engine's counter lines and, beside its measured times, the predicted ones on the spec's machine."""
    events = hw_predict.parse_counters(log_text)
    if not events:
        return {}
    spec = json.loads(Path(spec_path or hw_predict.DEFAULT_SPEC).read_text(encoding="utf-8"))
    preds = [hw_predict.predict_event(ev, spec) for ev in events]
    m = re.search(r"cache set (\d+) experts fnv ([0-9a-f]+)", log_text)
    out = {"counters": events, "predicted": preds, "spec": spec.get("name"),
           "expert_set": {"n": int(m.group(1)), "fnv": m.group(2)} if m else None}
    for p in preds:
        if p["event"] == "request":
            print(f"[counters] measured prefill {p['measured']['prefill_s']} s, decode {p['measured']['decode_tok_s']} "
                  f"tok/s | predicted ({spec.get('name')}) prefill {p['predicted']['prefill_s']} s, decode "
                  f"{p['predicted']['decode_tok_s']} tok/s | bound: "
                  + ", ".join(f"{k} {v['bound']}" for k, v in p["phases"].items()), file=sys.stderr, flush=True)
    return out


def parse_env_pairs(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"--env expects KEY=VAL, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def run_probe(args: argparse.Namespace) -> dict:
    binary = Path(args.bin).resolve()
    if not binary.exists():
        raise FileNotFoundError(f"strata-poly binary not found: {binary}")
    model = Path(args.model).resolve()
    eprof = scratch_eprof(None if getattr(args, "no_eprof", False) else Path(args.eprof).resolve())
    prompt_tokens = 2048 if getattr(args, "fast", False) else args.prompt_tokens
    max_tokens = 128 if getattr(args, "fast", False) and args.max_tokens == 128 else args.max_tokens

    env = os.environ.copy()
    env["PATH"] = f"{CUDA_BIN};{env.get('PATH', '')}"
    for k, v in {"STRATA_LOAD_PROFILE": "1", **latest_engine.env()}.items():
        env.setdefault(k, v)
    extra_args = list(args.extra_arg)
    if getattr(args, "dflash2", None):
        env.setdefault("STRATA_POLY_DF2_QUANT", "q4_0")
        env.setdefault("STRATA_POLY_DF2_CB_Q4", "1")
        extra_args += ["--dflash2", str(Path(args.dflash2).resolve()), "--window", str(getattr(args, "window", 8))]
    env.update(parse_env_pairs(args.env))
    counter_setup(args, env, extra_args)

    cmd = build_strata_cmd(binary, model, eprof, extra_args, disable_batch=bool(getattr(args, "dflash2", None)),
                           without=args.without)
    tokens = [] if args.mode == "load" else make_prompt_tokens(model, prompt_tokens)

    with rtx3070_lease(args.owner):
        check_gateway_idle()
        start_temp = gpu_stats()[0]

        stderr_file = tempfile.NamedTemporaryFile(prefix="poly_bench_", suffix=".log", delete=False, mode="w+", encoding="utf-8")
        stderr_path = Path(stderr_file.name)
        proc: subprocess.Popen | None = None
        dog: Peaks | None = None
        try:
            t_launch = perf_counter()
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            dog = Peaks(proc)
            slot_cap = None
            for line in proc.stdout:
                if line.startswith("READY "):
                    slot_cap = int(line.split()[1])
                    break
            else:
                raise RuntimeError(f"strata-poly exited before READY (rc={proc.poll()}, log={stderr_path})")
            ready_s = round(perf_counter() - t_launch, 3)
            wddm_ready = wddm_snapshot()

            gen_ids: list[int] = []
            ttft_s = None
            gen_wall_s = None
            peak_vram_mib = gpu_stats()[2]
            if args.mode != "load":
                t_gen = perf_counter()
                proc.stdin.write(f"GEN {args.max_tokens} temperature=0 " + ",".join(map(str, tokens)) + "\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    parts = line.split()
                    if not parts:
                        continue
                    if parts[0] == "T":
                        if ttft_s is None:
                            ttft_s = round(perf_counter() - t_gen, 3)
                        gen_ids.append(int(parts[1]))
                    elif parts[0] == "ERR":
                        raise RuntimeError(line.strip())
                    elif parts[0] == "DONE":
                        gen_wall_s = round(perf_counter() - t_gen, 3)
                        break
                peak_vram_mib = max(peak_vram_mib, gpu_stats()[2])
            wddm_end = wddm_snapshot()
        finally:
            if dog is not None:
                dog.stop()
            stop_server(proc)
            stderr_file.close()

        log_text = stderr_path.read_text(encoding="utf-8", errors="replace")
        if not args.keep_log:
            stderr_path.unlink(missing_ok=True)

    lp = parse_load_profile(log_text)
    serve = parse_serve_stats(log_text)
    counted = counter_report(log_text, getattr(args, "spec", None))
    return counted | {
        "ok": True,
        "binary": str(binary),
        "mode": args.mode,
        "slot_capacity": slot_cap,
        "ready_s": ready_s,
        "load_profile_ms": lp,
        "prompt_tokens": len(tokens),
        "ttft_s": ttft_s,
        "gen_wall_s": gen_wall_s,
        "generated_tokens": len(gen_ids),
        "token_ids_sha12": ids_sha12(gen_ids),
        "serve": serve,
        "peak_vram_mib": peak_vram_mib,
        "wddm": {"ready": wddm_ready, "end": wddm_end, "peak": dog.wddm_peak if dog else {}},
        "start_temp_c": start_temp,
        "peak_temp_c": max(start_temp, dog.peak_temp if dog else start_temp),
        "guard_abort": dog.reason if dog else None,
        "log_path": str(stderr_path) if args.keep_log else None,
    }


def wddm_snapshot() -> dict:
    """The card's dedicated/shared use, the engine's pinned host memory and any WDDM spill now (tools/pc_bounds.py);
    {} off Windows or when the counters cannot be read."""
    if os.name != "nt":
        return {}
    try:
        w = pc_bounds.query_wddm(float(pc_bounds.query_gpu_summary()["vram_total_mib"]))
    except Exception:  # noqa: BLE001 - a snapshot never fails a bench
        return {}
    if not w.get("ok"):
        return {}
    return {k: w[k] for k in ("adapter_dedicated_mib", "adapter_shared_mib", "engine_dedicated_mib", "engine_pinned_mib",
                              "vram_headroom_mib", "spill", "spill_mib")}


def ids_sha12(ids: list[int]) -> str | None:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:12] if ids else None


def _follow_up_ids(model_path: Path) -> list[int]:
    """The user's next turn after an answer (--chat-turns): close the answer, ask for more, open the next one."""
    sys.path.insert(0, str(ROOT / "research/external/PolyStrata/terminal/tools"))
    from strata_tokenizer import Tokenizer
    return Tokenizer.from_gguf(str(model_path)).encode(
        "<|im_end|>\n<|im_start|>user\nGood. Now go deeper on the hardest part, with code.<|im_end|>\n"
        "<|im_start|>assistant\n<|thought|>\n")


def run_chats(args: argparse.Namespace) -> dict:
    """Solo 15K turn (prefill + decode), then N = each of --chats chats at once on one engine (--batch max N)."""
    binary = Path(args.bin).resolve()
    model = Path(args.model).resolve()
    eprof = scratch_eprof(None if args.no_eprof else Path(args.eprof).resolve())
    ns = [int(x) for x in args.chats.split(",")]
    env = os.environ.copy()
    env["PATH"] = f"{CUDA_BIN};{env.get('PATH', '')}"
    for k, v in {"STRATA_LOAD_PROFILE": "1", **latest_engine.env()}.items():
        env.setdefault(k, v)
    env.update(parse_env_pairs(args.env))
    extra_args = list(args.extra_arg)
    counter_setup(args, env, extra_args)
    cmd = build_strata_cmd(binary, model, eprof, extra_args, batch=max(max(ns), 3), without=args.without)
    solo_prompt = make_prompt_tokens(model, args.prompt_tokens)
    chat_prompts = [make_prompt_tokens(model, args.chat_prompt_tokens, variant=j) for j in range(max(ns))]
    follow_ids = _follow_up_ids(model) if args.chat_turns > 1 else []
    try:
        import psutil
    except ImportError:
        psutil = None

    with rtx3070_lease(args.owner):
        check_gateway_idle()
        start_temp = gpu_stats()[0]
        stderr_file = tempfile.NamedTemporaryFile(prefix="poly_chats_", suffix=".log", delete=False, mode="w+",
                                                  encoding="utf-8")
        stderr_path = Path(stderr_file.name)
        proc = dog = None
        out: dict = {"binary": str(binary), "env": parse_env_pairs(args.env), "extra": args.extra_arg,
                     "batch": max(max(ns), 3), "chat_prompt_tokens": args.chat_prompt_tokens}
        # the DDR4 ceiling the RAM experts share (measured with nothing else on the PC: we hold the compute lease)
        out["ram_read_gbs"] = mem_read_bw.measure([6, 12, 24])
        print(f"RAM read: {out['ram_read_gbs']} GB/s by threads", flush=True)
        try:
            t0 = perf_counter()
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_file, text=True,
                                    encoding="utf-8", errors="replace", bufsize=1, env=env)
            dog = Peaks(proc)
            for line in proc.stdout:
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError(f"strata-poly exited before READY (rc={proc.poll()}, log={stderr_path})")
            out["ready_s"] = round(perf_counter() - t0, 3)

            def sample() -> dict:
                r = {"vram_mib": gpu_stats()[2]}
                if psutil:
                    r["engine_rss_gib"] = round(psutil.Process(proc.pid).memory_info().rss / 2**30, 2)
                    r["ram_available_gib"] = round(psutil.virtual_memory().available / 2**30, 2)
                return r

            solo = md.solo(proc, solo_prompt, args.max_tokens)
            out["solo"] = {k: v for k, v in solo.items() if k != "ids"} | {"prompt_tokens": len(solo_prompt),
                                                                           "ids_sha12": ids_sha12(solo["ids"]),
                                                                           "sample": sample()}
            solo_chat = [md.solo(proc, p, args.max_tokens)["ids"] for p in chat_prompts] if args.parity else None
            out["chats"] = {}
            for n in ns:
                r = md.chats(proc, chat_prompts[:n], args.max_tokens, sample=sample, stagger_tokens=args.chat_stagger)
                # --chat-turns T: each chat goes on T-1 more turns (its prompt + its answer + a short follow-up), the
                # N chats at once again: the slots' caches grow as a real conversation's do
                turns = [r]
                prompts_now = [list(p) for p in chat_prompts[:n]]
                for _t in range(1, args.chat_turns):
                    prompts_now = [p + c["ids"] + follow_ids for p, c in zip(prompts_now, turns[-1]["per_chat"])]
                    nxt = md.chats(proc, prompts_now, args.max_tokens, sample=sample, stagger_tokens=args.chat_stagger)
                    turns.append(nxt)
                    print(f"N={n} turn {_t + 1}: total {nxt['total_tok_s']} tok/s, prompts {[len(p) for p in prompts_now]}, "
                          f"{nxt['readings']}", file=sys.stderr, flush=True)
                if args.chat_turns > 1:
                    r["later_turns"] = [{k: v for k, v in t.items() if k != "per_chat"} for t in turns[1:]]
                    r["last_prompt_tokens"] = [len(p) for p in prompts_now]
                for c in r["per_chat"]:
                    if solo_chat:
                        c["same_as_solo"] = md.same_prefix(c["ids"], solo_chat[c["slot"]])
                    c["ids_sha12"] = ids_sha12(c.pop("ids"))  # compares engines: same sha = same greedy text
                out["chats"][str(n)] = r
                print(f"N={n}: total {r['total_tok_s']} tok/s, per chat {r['per_chat_tok_s']}, p50/p95 gap "
                      f"{r['itl_p50_ms']}/{r['itl_p95_ms']} ms, {r['readings']}", file=sys.stderr, flush=True)
            if args.solo_after:   # the solo turn again after the chats: what a batch episode left the next lone chat
                again = md.solo(proc, solo_prompt, args.max_tokens)
                out["solo_after"] = {k: v for k, v in again.items() if k != "ids"} | {"ids_sha12": ids_sha12(again["ids"])}
        except (OSError, RuntimeError) as e:  # a closed pipe says only that the engine went: say who stopped it
            if dog is not None and dog.reason:
                raise RuntimeError(f"the GPU guard stopped the engine: {dog.reason}") from e
            raise RuntimeError(f"the engine exited (rc={proc.poll() if proc else None}, log={stderr_path})") from e
        finally:
            if dog is not None:
                dog.stop()
            stop_server(proc)
            stderr_file.close()
        log_text = stderr_path.read_text(encoding="utf-8", errors="replace")
        if not args.keep_log:
            stderr_path.unlink(missing_ok=True)
    out["load_profile_ms"] = parse_load_profile(log_text)
    out["log_path"] = str(stderr_path) if args.keep_log else None
    m = re.search(r"loaded in [\d.]+ s; (\d+) of \d+ routed experts in VRAM", log_text)
    out["vram_experts_at_load"] = int(m.group(1)) if m else None
    out["vram_guard_cuts"] = len(re.findall(r"VRAM pressure guard:", log_text))
    guard = re.findall(r"VRAM pressure guard: (.*)", log_text)
    out["vram_guard_last"] = guard[-1] if guard else None   # "... the expert cache A -> B MiB ...": where the cache ended
    # STRATA_STEP_STATS=1 (engines that have it): one line a slot's end about the batch steps since the line before
    out["step_stats"] = re.findall(r"strata-poly: step stats: (.*)", log_text)
    out.update(counter_report(log_text, getattr(args, "spec", None)))
    out["start_temp_c"] = start_temp
    out["peak_temp_c"] = max(start_temp, dog.peak_temp if dog else start_temp)
    out["guard_abort"] = dog.reason if dog else None
    if args.push:
        push_chats(out, args.label)
    return out


def push_chats(out: dict, label: str) -> None:
    """One telemetry run a chat count (tools/telemetry.py), the solo turn's numbers on each."""
    sys.path.insert(0, str(ROOT / "tools"))
    from telemetry import push_run

    import time
    ts = int(time.time() * 1000)
    runs = []
    for n, r in out["chats"].items():
        runs.append({
            "run_id": f"multichat-{label}-n{n}-{ts}", "ts_ms": ts, "host": "pc", "kind": "bench",
            "model_id": "qwen4-09-obl-iq4-poly-q8ple", "stage": f"multichat-{label}-n{n}", "status": "completed",
            "decode_tps": r["total_tok_s"], "prefill_tps": out["solo"].get("prompt_tps"),
            "notes": (f"N={n} total {r['total_tok_s']} tok/s, per chat {r['per_chat_tok_s']}, p50/p95 "
                      f"{r['itl_p50_ms']}/{r['itl_p95_ms']} ms; solo decode {out['solo'].get('decode_tps')} tok/s, "
                      f"prefill {out['solo'].get('prompt_tps')} tok/s"),
            "payload_json": json.dumps({"n": n, "chats": r, "solo": out["solo"], "ram_read_gbs": out.get("ram_read_gbs"), "env": out["env"],
                                        "extra": out["extra"], "binary": out["binary"]}, separators=(",", ":")),
        })
    try:
        push_run(runs)
    except Exception as exc:  # noqa: BLE001 - telemetry never fails a bench
        print(f"telemetry push failed: {exc}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description="One-command guarded PolyStrata micro-benchmark.")
    parser.add_argument("--bin", default=POLY_EXE, help="Path to strata-poly.exe")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to GGUF shard 1")
    parser.add_argument("--eprof", default=DEFAULT_EPROF, help="Path to expert profile")
    parser.add_argument("--no-eprof", action="store_true", help="Omit --expert-profile (use for models other than obl-iq4)")
    parser.add_argument("--mode", choices=["load", "full"], default="full", help="load-only or load+prefill+decode")
    parser.add_argument("--fast", action="store_true", help="Fast inner-loop preset (2048-tok prompt, 128-tok decode, ~2-3s)")
    parser.add_argument("--dflash2", default=None, help="Enable DFlash2 drafter path with Q4_0 + codebook Q4 + --window")
    parser.add_argument("--window", type=int, default=8, help="Speculative verify window when --dflash2 is set (default 8)")
    parser.add_argument("--prompt-tokens", type=int, default=4096, help="Prompt token length for full mode (default 4096; use 14800 for 15K)")
    parser.add_argument("--max-tokens", type=int, default=128, help="Decode tokens for full mode")
    parser.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env override (repeatable)")
    parser.add_argument("--extra-arg", action="append", default=[], help="Extra strata-poly CLI arg (repeatable)")
    parser.add_argument("--without", action="append", default=[],
                        help="Drop one of latest's flags (and its value), e.g. --without=--window; a trailing * drops a prefix: --without=--basinkv* (repeatable)")
    parser.add_argument("--owner", default="poly_bench", help="Name in a refusal message")
    parser.add_argument("--keep-log", action="store_true", help="Keep temporary stderr log file")
    parser.add_argument("--chats", default=None,
                        help="Many-chat sweep, e.g. 1,2,4,8: solo --prompt-tokens turn, then N chats at once "
                             "(per-chat and total tok/s, p50/p95 gap between tokens, VRAM/RAM); --max-tokens each")
    parser.add_argument("--chat-prompt-tokens", type=int, default=2048, help="Each chat's prompt length (--chats)")
    parser.add_argument("--parity", action="store_true", help="--chats: also answer each chat alone and compare tokens")
    parser.add_argument("--chat-stagger", type=int, default=0,
                        help="--chats: send chat b once chat b-1 has written this many tokens (0: all at once)")
    parser.add_argument("--chat-turns", type=int, default=1, help="--chats: turns each chat takes (prompt + answer + follow-up)")
    parser.add_argument("--json-out", default=None, help="also write the result JSON to this file")
    parser.add_argument("--solo-after", action="store_true", help="--chats: the solo turn again after the last N")
    parser.add_argument("--push", action="store_true", help="--chats: push one telemetry run a chat count")
    parser.add_argument("--label", default="sweep", help="--chats: telemetry stage label")
    parser.add_argument("--counters", action="store_true",
                        help="STRATA_COUNTERS=1: per-token work counts + predicted times beside measured (tools/hw_predict.py)")
    parser.add_argument("--pinned", action="store_true",
                        help="placement that repeats on any GPU: --expert-swaps 0 --cpu-share 0, fixed draft table")
    parser.add_argument("--gpu-experts", type=int, default=None, help="STRATA_GPU_EXPERTS=N: the expert cache's size")
    parser.add_argument("--spec", default=None, help="hardware spec for the prediction (default tools/hw_specs/rtx3070_3900x.json)")
    args = parser.parse_args()

    result = run_chats(args) if args.chats else run_probe(args)
    print(json.dumps(result, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

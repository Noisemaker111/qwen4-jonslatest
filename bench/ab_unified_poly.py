"""Guarded A/B ablation suite for our unified PolyStrata binary:
  1. STRATA_FAST_LOAD (+ STRATA_LOAD_PROFILE=1 stage breakdown)
  2. P1: STRATA_BASINKV_DEFER_FINALIZE + STRATA_KEEP_HRES
  3. P2: STRATA_PINGPONG_STAGE + -176 MiB hx_/mq_ VRAM reclaim + STRATA_POLY_STAGED_TILES
  4. --prompt-batch 2048 vs 4096
Every arm is latest's launch (tools/latest_engine.py) with later steps switched off.

Proves cold load, 14.8K prefill, decode tok/s, MTP accept, and answer/token parity vs control.
Runs on the 3070 only inside `compute run --need rtx3070` (bench/engine_proc.py). Use --report-existing <dir> to re-summarize saved logs
without touching the GPU.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tools/venv/Lib/site-packages"))

from bench import engine_proc
from compare_prefill import LOGS, poly_chat
from bench.engine_proc import Peaks, rtx3070_lease, stop_server
from bench.scratch_profile import scratch_eprof
from tools import latest_engine

POLY_EXE = str(ROOT / "research/external/PolyStrata/engine/build/strata-poly.exe")
CUDA_BIN = os.path.join(os.environ.get("LOCALAPPDATA", ""), "q4cuda", "Library", "bin")
DEFAULT_MODEL = ROOT / "models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
DEFAULT_EPROF = str(ROOT / "tools/qwen4-gateway/obl-iq4.eprof")
DEFAULT_CONTROL_ARM = "baseline_pb2048"

LOAD_PROFILE_RE = re.compile(r"load_profile\(ms\):\s*(.+)")
SERVE_STATS_RE = re.compile(
    r"strata serve:\s*prompt\s+(\d+)\s+tokens\s*=\s*(\d+)\s+reused\s*\+\s*(\d+)\s+read\s+in\s+"
    r"([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\),\s*(\d+)\s+generated\s+in\s+([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\)"
    r"(?:,\s*drafts accepted\s+(\d+)\s+of\s+(\d+))?"
)

def _arm_env(**over) -> dict:
    """Latest's env (tools/latest_engine.py) + stage times, with `over` on top (None removes a variable)."""
    env = {"STRATA_LOAD_PROFILE": "1", **latest_engine.env()}
    for k, v in over.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return env


# Each arm switches later steps off from latest's env; p2 / all are latest itself (+ the staging ring).
_NO_P2 = dict(STRATA_PINGPONG_STAGE="0", STRATA_POLY_STAGED_TILES=None)
_NO_P1 = dict(STRATA_BASINKV_DEFER_FINALIZE="0", STRATA_KEEP_HRES="0", **_NO_P2)
ARMS = [
    ("baseline_pb2048", 2048, _arm_env(STRATA_FAST_LOAD="0", **_NO_P1)),
    ("fast_load_pb2048", 2048, _arm_env(**_NO_P1)),
    ("p1_basinkv_pb2048", 2048, _arm_env(**_NO_P2)),
    ("p2_pingpong_pb2048", 2048, _arm_env(STRATA_POLY_STAGE_RING="1")),
    ("all_pb4096", 4096, _arm_env(STRATA_POLY_STAGE_RING="1")),
]


def parse_load_profile(log_text: str) -> dict:
    m = LOAD_PROFILE_RE.search(log_text)
    if not m:
        return {}
    out = {}
    for tok in m.group(1).split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def parse_serve_stats(log_text: str) -> dict:
    """Parse PolyStrata's final `strata serve:` telemetry line from stderr logs."""
    matches = list(SERVE_STATS_RE.finditer(log_text or ""))
    if not matches:
        return {}
    m = matches[-1]
    out = {
        "prompt_tokens": int(m.group(1)),
        "reused_tokens": int(m.group(2)),
        "read_tokens": int(m.group(3)),
        "prefill_ms": float(m.group(4)),
        "prefill_tps": float(m.group(5)),
        "completion_tokens": int(m.group(6)),
        "decode_ms": float(m.group(7)),
        "serve_decode_tps": float(m.group(8)),
    }
    if m.group(9) is not None and m.group(10) is not None:
        accepted = int(m.group(9))
        total = int(m.group(10))
        out["draft_accepted"] = accepted
        out["draft_total"] = total
        out["draft_accept_rate"] = round(100.0 * accepted / total, 1) if total > 0 else None
    return out


def _as_float(val):
    if isinstance(val, bool) or val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _as_int(val):
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def normalize_arm_record(record: dict, log_text: str = "") -> dict:
    """Compute canonical timing, decode tok/s, and metadata fields on an arm record."""
    r = dict(record)
    lp = r.get("load_profile_ms") if isinstance(r.get("load_profile_ms"), dict) else {}
    if not lp and log_text:
        lp = parse_load_profile(log_text)
        if lp:
            r["load_profile_ms"] = lp
    serve = parse_serve_stats(log_text) if log_text else {}

    ready_s = _as_float(r.get("ready_s"))
    lp_total_ms = _as_float(lp.get("total"))
    engine_load_s = round(lp_total_ms / 1000.0, 3) if lp_total_ms is not None else ready_s

    prefill_ms = _as_float(r.get("prefill_ms"))
    if prefill_ms is None:
        prefill_ms = _as_float(r.get("prompt_ms"))
    if prefill_ms is None:
        prefill_ms = _as_float(serve.get("prefill_ms"))
    prefill_s = round(prefill_ms / 1000.0, 3) if prefill_ms is not None else None

    decode_ms = _as_float(r.get("decode_ms"))
    if decode_ms is None:
        decode_ms = _as_float(serve.get("decode_ms"))
    decode_s = round(decode_ms / 1000.0, 3) if decode_ms is not None else None

    gen_ids = r.get("generated_token_ids")
    completion_tokens = _as_int(r.get("completion_tokens"))
    if completion_tokens is None and isinstance(gen_ids, list):
        completion_tokens = len(gen_ids)
    if completion_tokens is None:
        completion_tokens = _as_int(serve.get("completion_tokens"))

    if completion_tokens is not None and decode_s is not None and decode_s > 0:
        decode_tps = round(completion_tokens / decode_s, 2)
    else:
        existing_tps = _as_float(r.get("decode_tps"))
        decode_tps = round(existing_tps, 2) if existing_tps is not None else _as_float(serve.get("serve_decode_tps"))

    wall_s = _as_float(r.get("wall_s"))
    load_s_for_total = ready_s if ready_s is not None else engine_load_s
    total_from_launch_s = (
        round(load_s_for_total + wall_s, 3)
        if load_s_for_total is not None and wall_s is not None
        else None
    )

    if isinstance(gen_ids, list) and gen_ids and not r.get("token_ids_sha12"):
        r["token_ids_sha12"] = hashlib.sha256(",".join(map(str, gen_ids)).encode("utf-8")).hexdigest()[:12]

    r["engine_load_s"] = engine_load_s
    r["prefill_s"] = prefill_s
    if "prefill_tps" in serve:
        r.setdefault("prefill_tps", serve["prefill_tps"])
    r["decode_s"] = decode_s
    if completion_tokens is not None:
        r["completion_tokens"] = completion_tokens
    r["decode_tps"] = decode_tps
    r["total_from_launch_s"] = total_from_launch_s
    # Never backfill missing historical RAM guard floors with today's values.
    launch_gib = _as_float(r.get("ram_guard_launch_gib"))
    if launch_gib is None:
        legacy_floor = _as_float(r.get("ram_guard_floor_gib"))
        launch_gib = legacy_floor if legacy_floor is not None else "unknown"
    running_gib = _as_float(r.get("ram_guard_running_gib"))
    if running_gib is None:
        running_gib = "unknown"
    r["ram_guard_launch_gib"] = launch_gib
    r["ram_guard_running_gib"] = running_gib
    if _as_float(r.get("ram_guard_floor_gib")) is None:
        r["ram_guard_floor_gib"] = launch_gib
    if "draft_accepted" in serve and "draft_accepted" not in r:
        r["draft_accepted"] = serve["draft_accepted"]
        r["draft_total"] = serve["draft_total"]
        r["draft_accept_rate"] = serve["draft_accept_rate"]
    return r


def _valid_batch_id(val) -> str | None:
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def compare_against_control(rows: list[dict], control_name: str | None = None) -> tuple[list[dict], str | None]:
    """Attach final_answer_match and token_parity strictly within the same batch_id.

    Never collapses same-name controls across different runs and never silently matches
    legacy records without batch_id (surfaces them explicitly as comparison_status='UNMATCHED').
    """
    target_ctrl = control_name if control_name is not None else DEFAULT_CONTROL_ARM

    # Index controls strictly per batch_id (never across batches, never for legacy records without batch_id)
    controls_by_batch: dict[str, dict] = {}
    for row in rows:
        bid = _valid_batch_id(row.get("batch_id"))
        if bid and target_ctrl and row.get("name") == target_ctrl and bid not in controls_by_batch:
            controls_by_batch[bid] = row

    any_matched = False
    out = []
    for row in rows:
        r = dict(row)
        bid = _valid_batch_id(r.get("batch_id"))
        if not bid:
            r["batch_id"] = None
            r["control_arm"] = None
            r["is_control"] = False
            r["final_answer_match"] = None
            r["token_parity"] = None
            r["comparison_status"] = "UNMATCHED"
            r["unmatched_reason"] = "missing batch_id (legacy record)"
            out.append(r)
            continue

        ctrl = controls_by_batch.get(bid)
        if ctrl is None:
            r["batch_id"] = bid
            r["control_arm"] = None
            r["is_control"] = False
            r["final_answer_match"] = None
            r["token_parity"] = None
            r["comparison_status"] = "UNMATCHED"
            r["unmatched_reason"] = f"control arm {target_ctrl!r} absent in batch {bid!r}"
            out.append(r)
            continue

        any_matched = True
        resolved_ctrl_name = ctrl.get("name")
        ctrl_ans_sha = ctrl.get("answer_sha12")
        ctrl_tok_ids = ctrl.get("generated_token_ids") if isinstance(ctrl.get("generated_token_ids"), list) else None
        ctrl_tok_sha = ctrl.get("token_ids_sha12")

        r["batch_id"] = bid
        r["control_arm"] = resolved_ctrl_name
        r["is_control"] = bool(resolved_ctrl_name and r.get("name") == resolved_ctrl_name)
        r["comparison_status"] = "MATCHED"
        r.pop("unmatched_reason", None)

        ans_sha = r.get("answer_sha12")
        if ctrl_ans_sha and ans_sha:
            r["final_answer_match"] = (ans_sha == ctrl_ans_sha)
        else:
            r["final_answer_match"] = None

        tok_ids = r.get("generated_token_ids") if isinstance(r.get("generated_token_ids"), list) else None
        tok_sha = r.get("token_ids_sha12")
        if ctrl_tok_ids is not None and tok_ids is not None:
            r["token_parity"] = (tok_ids == ctrl_tok_ids)
        elif ctrl_tok_sha and tok_sha:
            r["token_parity"] = (tok_sha == ctrl_tok_sha)
        else:
            r["token_parity"] = None

        out.append(r)

    resolved = target_ctrl if any_matched else None
    return out, resolved


def classify_arm_checks(rows: list[dict]) -> dict:
    """Separate failed required checks from unmeasured/exploratory arms and unmatched records."""
    def _arm_label(r: dict) -> str:
        name = str(r.get("name") or "<unnamed>")
        bid = _valid_batch_id(r.get("batch_id"))
        return f"{name}[{bid}]" if bid else name

    errored = []
    wrong_recall = []
    answer_mismatch = []
    token_parity_mismatch = []
    unmeasured = []
    unmatched = []

    for r in rows:
        lbl = _arm_label(r)
        if r.get("comparison_status") == "UNMATCHED":
            unmatched.append(lbl)
        has_err = bool(r.get("error"))
        if has_err:
            errored.append(lbl)
        if r.get("correct") is False and not has_err:
            wrong_recall.append(lbl)
        if r.get("final_answer_match") is False:
            answer_mismatch.append(lbl)
        if r.get("token_parity") is False:
            token_parity_mismatch.append(lbl)
        if (
            r.get("comparison_status") == "MATCHED"
            and not has_err
            and (r.get("correct") is None or r.get("final_answer_match") is None or r.get("token_parity") is None)
        ):
            unmeasured.append(lbl)

    return {
        "errored": errored,
        "wrong_recall": wrong_recall,
        "answer_mismatch": answer_mismatch,
        "token_parity_mismatch": token_parity_mismatch,
        "unmeasured": unmeasured,
        "unmatched": unmatched,
    }


def evaluate_ab_status(
    rows: list[dict],
    requested_control: str,
    resolved_control: str | None,
) -> tuple[str, str | None, int]:
    """Return (status, reason, exit_code) in {'PASS': 0, 'FAIL': 1, 'INCOMPLETE': 2}.

    Returns FAIL (exit 1) whenever any arm has error, correct is False, final_answer_match is False,
    or token_parity is False, while keeping unmeasured/exploratory arms separate from failed checks.
    """
    if not rows:
        return "INCOMPLETE", "no arm records found", 2

    checks = classify_arm_checks(rows)
    failures = []
    if checks["errored"]:
        failures.append(f"arm error(s): {', '.join(checks['errored'])}")
    if checks["wrong_recall"]:
        failures.append(f"wrong recall (correct=False): {', '.join(checks['wrong_recall'])}")
    if checks["answer_mismatch"]:
        failures.append(f"final_answer_match=False: {', '.join(checks['answer_mismatch'])}")
    if checks["token_parity_mismatch"]:
        failures.append(f"token_parity=False: {', '.join(checks['token_parity_mismatch'])}")
    if failures:
        return "FAIL", "; ".join(failures), 1

    if not resolved_control or resolved_control != requested_control:
        if checks["unmatched"]:
            return (
                "INCOMPLETE",
                f"requested control arm {requested_control!r} is absent "
                f"({len(checks['unmatched'])} UNMATCHED record(s) without same-batch control)",
                2,
            )
        return "INCOMPLETE", f"requested control arm {requested_control!r} is absent", 2

    if checks["unmatched"]:
        return (
            "INCOMPLETE",
            f"{len(checks['unmatched'])} arm record(s) UNMATCHED (missing batch_id or control arm {requested_control!r} in batch)",
            2,
        )

    return "PASS", None, 0


def make_run_id() -> str:
    return f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"


def select_arms(requested: list[str] | None, control_name: str) -> list[tuple[str, int, dict]]:
    """Select arms to run, always validating and including the explicit control arm first."""
    by_name = {a[0]: a for a in ARMS}
    if control_name not in by_name:
        raise ValueError(f"Unknown control arm {control_name!r}. Available: {list(by_name)}")
    if not requested:
        ordered = [by_name[control_name]] + [a for a in ARMS if a[0] != control_name]
        return ordered
    unknown = [name for name in requested if name not in by_name]
    if unknown:
        raise ValueError(f"Unknown arm(s): {unknown}. Available: {list(by_name)}")
    selected = [by_name[control_name]]
    for name in requested:
        if name != control_name and by_name[name] not in selected:
            selected.append(by_name[name])
    return selected


def build_arm_command(prompt_batch: int, model: Path, eprof: str, binary: str = POLY_EXE,
                      extra: list[str] | tuple[str, ...] = ()) -> list[str]:
    """Latest's exact launch (tools/latest_engine.py), one request at a time, this arm's --prompt-batch and a scratch
    profile; `extra` flags replace latest's value of the same flag."""
    return latest_engine.command(binary, model=model, expert_profile=scratch_eprof(eprof), solo=True,
                                 extra=["--prompt-batch", str(prompt_batch), *extra])


def run_arm(
    name: str,
    prompt_batch: int,
    env_extra: dict,
    model: Path,
    eprof: str,
    binary: str = POLY_EXE,
    control_arm: str = DEFAULT_CONTROL_ARM,
    run_id: str | None = None,
    batch_id: str | None = None,
    log_dir: Path | None = None,
    extra_args: tuple[str, ...] = (),
    capture_traffic: bool = False,
) -> dict:
    fixture = LOGS / "obl-iq4-prefill-request.json"
    prompt = json.loads(fixture.read_text(encoding="utf-8"))
    body, tokens = prompt["body"], prompt["tokens"]
    cmd = build_arm_command(prompt_batch, model, eprof, binary=binary, extra=extra_args)
    env = os.environ.copy()
    env["PATH"] = f"{os.path.dirname(binary)}{os.pathsep}{CUDA_BIN}{os.pathsep}{env.get('PATH', '')}"
    env.update(env_extra)
    host_traffic = {}
    with rtx3070_lease(f"ab_unified_poly:{name}"):
        if capture_traffic:
            import psutil

            def sample(stage):
                # System-wide disk bytes include mapped reads and other processes.
                disk = psutil.disk_io_counters()
                host_traffic[stage] = dict(disk_read_bytes=disk.read_bytes if disk else None,
                                           available_bytes=psutil.virtual_memory().available)

            sample("launch")
        t0 = perf_counter()
        run_id = run_id or make_run_id()
        batch_id = _valid_batch_id(batch_id) or run_id
        log_dir = Path(log_dir) if log_dir is not None else (LOGS / "unified_ab")
        log_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{name}-{run_id}"
        logp = log_dir / f"{stem}.log"
        with logp.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=lf,
                text=True,
                encoding="utf-8",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            wd = Peaks(proc)
            try:
                kwargs = {"on_stage": sample} if capture_traffic else {}
                res = poly_chat(proc, tokens, model, body["chat_template_kwargs"]["enable_thinking"], **kwargs)
                res["ready_s"] = round(perf_counter() - t0 - res["wall_s"], 3)
            except Exception as e:
                res = {"error": wd.reason or str(e), "correct": False}
            finally:
                wd.stop()
                stop_server(proc)
            if wd.reason:
                res.update(error=wd.reason, correct=False)
    log_text = logp.read_text(encoding="utf-8", errors="replace")
    ans = res.get("answer", "")
    launch_gib = float(engine_proc.MIN_FREE_RAM_GIB)
    running_gib = float(engine_proc.MIN_RUNNING_RAM_GIB)
    raw_out = {
        "name": name,
        "batch_id": batch_id,
        "run_id": run_id,
        "record_file": f"{stem}.json",
        "control_arm": control_arm,
        "is_control": name == control_arm,
        "binary": str(binary),
        "model": str(model),
        "eprof": str(eprof),
        "flags": cmd[1:],
        "cmd": cmd,
        "prompt_batch": prompt_batch,
        "env": dict(env_extra),
        "ram_guard_floor_gib": launch_gib,
        "ram_guard_launch_gib": launch_gib,
        "ram_guard_running_gib": running_gib,
        "min_free_ram_gib": wd.min_free_ram_gib if wd.min_free_ram_gib != float("inf") else None,
        "peak_vram_mib": wd.peak_vram_mib,
        "guard_abort": wd.reason,
        "load_profile_ms": parse_load_profile(log_text),
        "answer_sha12": hashlib.sha256(ans.encode("utf-8")).hexdigest()[:12] if ans else None,
        **{k: v for k, v in res.items() if k != "answer"},
    }
    out = normalize_arm_record(raw_out, log_text=log_text)
    if capture_traffic:
        out["host_traffic"] = host_traffic
    (log_dir / f"{stem}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def report_existing(report_dir: Path, control_name: str | None = None) -> tuple[list[dict], str | None]:
    """Load and re-summarize existing unified_ab JSON/log records without touching the GPU."""
    report_dir = Path(report_dir)
    if not report_dir.is_dir():
        raise FileNotFoundError(f"Report directory not found: {report_dir}")
    rows = []
    for jp in sorted(report_dir.glob("*.json")):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or "name" not in data:
            continue
        logp = jp.with_suffix(".log")
        log_text = logp.read_text(encoding="utf-8", errors="replace") if logp.is_file() else ""
        rows.append(normalize_arm_record(data, log_text=log_text))
    return compare_against_control(rows, control_name=control_name)


def _fmt_ram_gib(val) -> str:
    num = _as_float(val)
    return f"{num:.1f} GiB" if num is not None else "unknown"


def format_summary_table(
    rows: list[dict],
    control_name: str | None,
    status: str | None = None,
    reason: str | None = None,
) -> str:
    lines = ["\n=== Unified PolyStrata A/B Summary ==="]
    launch_val = rows[0].get("ram_guard_launch_gib") if rows else None
    running_val = rows[0].get("ram_guard_running_gib") if rows else None
    header = (
        f"Control arm: {control_name or 'NONE (missing)'} | "
        f"RAM guard (launch/running): {_fmt_ram_gib(launch_val)} / {_fmt_ram_gib(running_val)}"
    )
    if status:
        header += f" | Status: {status}"
        if reason:
            header += f" ({reason})"
    lines.append(header)
    lines.append(
        f"{'Arm':<24} {'Match':<10} {'Load(s)':>8} {'Prefill(s)':>10} {'Dec(s)':>8} "
        f"{'Dec(t/s)':>9} {'Total(s)':>9} {'Recall':>7} {'AnsMatch':>9} {'TokParity':>10}"
    )
    for r in rows:
        load_s = r.get("engine_load_s")
        pp_s = r.get("prefill_s")
        dec_s = r.get("decode_s")
        dec_tps = r.get("decode_tps")
        tot_s = r.get("total_from_launch_s")
        cmp_status = str(r.get("comparison_status") or "-")
        fmt = lambda v, d=3: f"{v:.{d}f}" if isinstance(v, (int, float)) else "-"
        lines.append(
            f"{str(r.get('name', '')):<24} {cmp_status:<10} {fmt(load_s, 3):>8} {fmt(pp_s, 3):>10} {fmt(dec_s, 3):>8} "
            f"{fmt(dec_tps, 1):>9} {fmt(tot_s, 3):>9} {str(r.get('correct')):>7} "
            f"{str(r.get('final_answer_match')):>9} {str(r.get('token_parity')):>10}"
        )
    checks = classify_arm_checks(rows)
    if checks["unmeasured"]:
        lines.append(f"Unmeasured/exploratory arms (parity/recall not recorded): {', '.join(checks['unmeasured'])}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None, help="Subset of arm names to run (control arm always included)")
    ap.add_argument("--control", default=DEFAULT_CONTROL_ARM, help="Explicit control arm name")
    ap.add_argument("--binary", default=POLY_EXE, help="Path to strata-poly binary")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--eprof", default=DEFAULT_EPROF)
    ap.add_argument("--report-existing", default=None, help="Re-summarize existing unified_ab JSON/log directory without touching GPU")
    ap.add_argument("--json-out", default=None, help="Optional path to write the summarized A/B JSON report")
    args = ap.parse_args(argv)

    if args.report_existing:
        try:
            rows, ctrl_name = report_existing(Path(args.report_existing), control_name=args.control)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        status, reason, rc = evaluate_ab_status(rows, args.control, ctrl_name)
        if not rows:
            print(f"No arm JSON records found in {args.report_existing}", file=sys.stderr)
            if args.json_out:
                out_path = Path(args.json_out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps({
                    "status": status,
                    "reason": reason,
                    "requested_control_arm": args.control,
                    "control_arm": ctrl_name,
                    "arms": rows,
                }, indent=2), encoding="utf-8")
            return rc
        print(format_summary_table(rows, ctrl_name, status=status, reason=reason))
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({
                "status": status,
                "reason": reason,
                "requested_control_arm": args.control,
                "control_arm": ctrl_name,
                "checks": classify_arm_checks(rows),
                "arms": rows,
            }, indent=2), encoding="utf-8")
        if rc != 0 and reason:
            print(f"{status}: {reason}", file=sys.stderr)
        return rc

    try:
        selected = select_arms(args.arms, args.control)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    batch_run_id = make_run_id()
    raw_rows = []
    for name, pb, env_extra in selected:
        r = run_arm(
            name, pb, env_extra, Path(args.model), args.eprof,
            binary=args.binary, control_arm=args.control, run_id=batch_run_id, batch_id=batch_run_id,
        )
        raw_rows.append(r)

    rows, ctrl_name = compare_against_control(raw_rows, control_name=args.control)
    status, reason, rc = evaluate_ab_status(rows, args.control, ctrl_name)
    log_dir = LOGS / "unified_ab"
    for r in rows:
        rec_name = r.get("record_file") or f"{r['name']}-{r.get('run_id') or batch_run_id}.json"
        (log_dir / rec_name).write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in r.items() if k != "generated_token_ids"}), flush=True)

    print(format_summary_table(rows, ctrl_name, status=status, reason=reason))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({
            "batch_id": batch_run_id,
            "status": status,
            "reason": reason,
            "requested_control_arm": args.control,
            "control_arm": ctrl_name,
            "checks": classify_arm_checks(rows),
            "arms": rows,
        }, indent=2), encoding="utf-8")
    if rc != 0 and reason:
        print(f"{status}: {reason}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

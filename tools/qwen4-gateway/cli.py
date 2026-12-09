"""Control the local Qwen4 service from the terminal."""

import argparse
import json
import math
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _request_json(url: str, payload: dict | None, timeout: float):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    headers = {} if payload is None else {'Content-Type': 'application/json'}
    request = Request(url, data, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        raw = response.read().decode('utf-8', errors='replace')
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid JSON from gateway: {exc} ({raw[:200]})') from exc


def classify_quality_status(job: dict | None, min_combined_pct: float | None = None) -> tuple[str, str | None, int]:
    """Return (terminal_status, reason, exit_code) in {'PASS': 0, 'FAIL': 1, 'INCOMPLETE': 2}."""
    if not isinstance(job, dict):
        return 'INCOMPLETE', 'missing job payload', 2
    job_status = job.get('status')
    if job_status == 'cancelled':
        return 'INCOMPLETE', 'quality test was cancelled', 2
    if job_status == 'running':
        return 'INCOMPLETE', 'quality test did not finish (still running)', 2
    if job_status == 'failed':
        if job.get('terminal_status') == 'INCOMPLETE':
            return 'INCOMPLETE', job.get('error') or 'quality test incomplete', 2
        return 'FAIL', job.get('error') or 'quality test failed', 1
    if job_status != 'completed':
        return 'INCOMPLETE', f'unexpected job status {job_status!r}', 2

    result = job.get('result')
    if not isinstance(result, dict):
        return 'INCOMPLETE', 'missing evaluation result', 2

    expected = result.get('expected_tasks')
    completed = result.get('completed_tasks')
    error_tasks = result.get('error_tasks', 0) or 0
    he_total = result.get('humaneval_total', 0) or 0
    gsm_total = result.get('gsm8k_total', 0) or 0

    if result.get('status') == 'INCOMPLETE' or result.get('complete') is False:
        return 'INCOMPLETE', result.get('reason') or f'partial run ({completed}/{expected} completed, {error_tasks} errors)', 2
    if expected is not None and completed is not None and (expected <= 0 or completed < expected or error_tasks > 0):
        return 'INCOMPLETE', f'partial run ({completed}/{expected} completed, {error_tasks} errors)', 2
    if he_total + gsm_total <= 0:
        return 'INCOMPLETE', 'zero tasks evaluated', 2

    if result.get('status') == 'FAIL' or job.get('terminal_status') == 'FAIL':
        return 'FAIL', result.get('reason') or f"combined score {result.get('combined_pct')}% below threshold", 1
    if (
        result.get('unsafe_local_exec') is True
        or result.get('scorer_version') == 'v2-unsafe-local'
        or result.get('status') == 'UNSAFE_DEBUG_ONLY'
    ):
        return (
            'UNSAFE_DEBUG_ONLY',
            result.get('reason') or 'unsafe local HumanEval execution (v2-unsafe-local) is not promotion-eligible',
            2,
        )
    threshold = min_combined_pct if min_combined_pct is not None else result.get('min_combined_pct')
    if threshold is None:
        return (
            'INCOMPLETE',
            result.get('reason') or 'no explicit quality gate threshold (--min-combined-pct) or baseline provided; unthresholded measurement is not promotion-eligible',
            2,
        )
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)) or not (0.0 <= float(threshold) <= 100.0):
        return 'INCOMPLETE', f'invalid quality gate threshold {threshold!r} (must be finite in [0, 100])', 2
    threshold_f = float(threshold)
    he_pass = result.get('humaneval_pass')
    gsm_pass = result.get('gsm8k_pass')
    if (
        isinstance(he_pass, int) and not isinstance(he_pass, bool)
        and isinstance(gsm_pass, int) and not isinstance(gsm_pass, bool)
        and isinstance(he_total, int) and isinstance(gsm_total, int)
        and (he_total + gsm_total) > 0
    ):
        total_n = he_total + gsm_total
        pass_n = he_pass + gsm_pass
        if pass_n * 100.0 < threshold_f * total_n:
            return 'FAIL', f'combined score {pass_n}/{total_n} ({100.0 * pass_n / total_n:.4f}%) < {threshold_f}%', 1
    else:
        combined = result.get('combined_pct')
        if combined is None or isinstance(combined, bool) or not isinstance(combined, (int, float)) or not math.isfinite(float(combined)):
            return 'INCOMPLETE', f'invalid combined score {combined!r}', 2
        if float(combined) < threshold_f:
            return 'FAIL', f'combined score {combined}% < {threshold_f}%', 1
    if result.get('promotion_eligible') is False:
        return 'INCOMPLETE', result.get('reason') or 'evaluation is not promotion-eligible', 2
    return 'PASS', None, 0


def _wait_for_quality_job(
    base_url: str,
    initial_job: dict,
    timeout: float,
    poll_interval: float,
    wait_timeout: float,
) -> tuple[dict, str | None]:
    deadline = time.monotonic() + wait_timeout
    started = initial_job.get('started')
    current = initial_job
    while current.get('status') == 'running':
        if time.monotonic() >= deadline:
            return current, f'timed out after {wait_timeout:.0f}s waiting for quality-test to finish'
        time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
        status_payload = _request_json(f'{base_url}/admin/status', None, timeout=timeout)
        job = status_payload.get('job') if isinstance(status_payload, dict) else None
        if not isinstance(job, dict) or job.get('action') != 'quality-test':
            return current, 'quality-test job disappeared from gateway status'
        if started is not None and job.get('started') not in (None, started):
            return current, 'quality-test job was replaced by another run'
        current = job
    return current, None


GATEWAY_TASK = r'\Qwen4 local gateway'


def restart_gateway(base_url: str, force: bool = False, timeout: float = 120.0) -> int:
    """Restart the live gateway safely: refuse while a chat runs (unless force), end the process that owns the port, wait
    for its exit (an OS event), start the scheduled task, wait for /health. A start sent before the old instance has
    exited is ignored by the task (2026-12-09 1:54 AM: down 90 s), hence the wait."""
    import subprocess
    import psutil
    port = int(base_url.rsplit(':', 1)[1].split('/')[0])
    try:
        status = _request_json(f'{base_url}/admin/status', None, timeout=10)
        if status.get('active_requests') and not force:
            print(f"refusing: {status['active_requests']} request(s) in flight (pass --force)", file=sys.stderr)
            return 1
    except (URLError, OSError, ValueError):
        pass
    owners = {c.pid for c in psutil.net_connections('tcp') if c.laddr and c.laddr.port == port and c.status == 'LISTEN'}
    for pid in owners:
        try:
            proc = psutil.Process(pid)
            proc.kill()
            proc.wait(timeout=30)
        except psutil.NoSuchProcess:
            pass
    subprocess.run(['schtasks', '/Run', '/TN', GATEWAY_TASK], check=True, capture_output=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            _request_json(f'{base_url}/health', None, timeout=2)
            print(f'gateway restarted (ended pid {", ".join(map(str, owners)) or "none"})')
            return 0
        except (URLError, OSError, ValueError):
            time.sleep(0.25)
    print(f'gateway did not answer /health within {timeout:.0f} s after starting {GATEWAY_TASK}', file=sys.stderr)
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:11435')
    parser.add_argument('--timeout', type=float, default=30.0, help='HTTP request timeout in seconds')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('status', help='show installed models, active requests and the latest action')
    commands.add_parser('load', help='load an installed model').add_argument('model')
    commands.add_parser('unload', help='unload the idle model')
    commands.add_parser('cancel', help='stop the running model test')
    commands.add_parser('restart', help='restart the gateway (waits for the old one to exit, then for /health)') \
        .add_argument('--force', action='store_true', help='restart even with a chat in flight')
    context = commands.add_parser('context-test', help='test exact recall on a long input')
    context.add_argument('model')
    context.add_argument('--tokens', type=int, default=262144)
    quality = commands.add_parser('quality-test', help='run HumanEval and GSM8K evaluation')
    quality.add_argument('model')
    quality.add_argument('--mode', choices=['xhigh', 'direct'], default='direct', help='evaluation mode (xhigh or direct)')
    quality.add_argument('--max-tokens', type=int, default=None, help='max completion tokens per task (default: 4096 for xhigh, 512 for direct)')
    quality.add_argument('--full', action='store_true', help='run full 164 HumanEval + 300 GSM8K instead of 20+20 sample')
    quality.add_argument('--reuse-results', default=None, help='prior eval JSON/JSONL file for immutable-key task reuse')
    quality.add_argument('--allow-unsafe-local-exec', action='store_true', help='non-gate debugging only: allow unsandboxed local HumanEval execution')
    quality.add_argument('--min-combined-pct', type=float, default=None, help='optional pass threshold on combined_pct')
    quality.add_argument('--poll-interval', type=float, default=2.0, help='seconds between status polls')
    quality.add_argument('--wait-timeout', type=float, default=3600.0, help='max seconds to wait for completion')
    quality.add_argument('--no-wait', action='store_true', help='return immediately (marks running job INCOMPLETE)')
    args = parser.parse_args(argv)
    if getattr(args, 'min_combined_pct', None) is not None:
        v = args.min_combined_pct
        if not math.isfinite(v) or not (0.0 <= v <= 100.0):
            print(f'--min-combined-pct must be a finite percentage in [0, 100], got {v!r}', file=sys.stderr)
            return 2

    base_url = args.url.rstrip('/')
    if args.command == 'restart':
        return restart_gateway(base_url, force=args.force)
    payload = None if args.command == 'status' else {
        key: getattr(args, key)
        for key in ('model', 'tokens', 'min_combined_pct', 'mode', 'max_tokens', 'full', 'reuse_results', 'allow_unsafe_local_exec')
        if hasattr(args, key) and getattr(args, key) is not None
    }
    try:
        parsed = _request_json(f'{base_url}/admin/{args.command}', payload, timeout=args.timeout)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except HTTPError as error:
        body = error.read().decode('utf-8', errors='replace')
        print(f'HTTP {error.code}: {body}', file=sys.stderr)
        return 1
    except (URLError, TimeoutError, OSError) as error:
        reason = getattr(error, 'reason', error)
        print(f'Gateway request failed: {reason}', file=sys.stderr)
        return 1

    if args.command == 'quality-test':
        wait_error = None
        if isinstance(parsed, dict) and parsed.get('status') == 'running' and not args.no_wait:
            try:
                parsed, wait_error = _wait_for_quality_job(
                    base_url, parsed, args.timeout, args.poll_interval, args.wait_timeout
                )
            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
                wait_error = f'failed while waiting for quality-test: {exc}'
        if wait_error:
            terminal_status, reason, exit_code = 'INCOMPLETE', wait_error, 2
        else:
            terminal_status, reason, exit_code = classify_quality_status(
                parsed, min_combined_pct=args.min_combined_pct
            )
        out = dict(parsed) if isinstance(parsed, dict) else {'raw': parsed}
        out['terminal_status'] = terminal_status
        if reason:
            out['terminal_reason'] = reason
        print(json.dumps(out, indent=2))
        return exit_code

    print(json.dumps(parsed, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

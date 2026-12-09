#!/usr/bin/env python3
"""1-command JSON status across local PC (gateway + GPU), Colab (sessions + CU), and VPS (ssh gpu-host).

Clearly distinguishes `probe_status: "error"` (failed status collection) from `"idle"` (verified
reachable & idle) and `"active"` (verified reachable & active work) on every host.

Always exits 0 so callers never hit shell exit-1 traps on idle or unreachable hosts.

Usage:
  python tools/remote_status.py [--tail 8] [--timeout 20] [--skip-local] [--skip-colab] [--skip-vps] [--compact]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NOWIN = 0x08000000 if os.name == 'nt' else 0
GATEWAY_URL = os.environ.get('QWEN4_GATEWAY_URL', 'http://127.0.0.1:11435')


def _run(cmd: list[str], *, timeout: int = 15) -> tuple[int, str, str]:
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
            creationflags=NOWIN,
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
        )
        return r.returncode, r.stdout or '', r.stderr or ''
    except subprocess.TimeoutExpired:
        return -1, '', f'timed out after {timeout}s'
    except Exception as exc:
        return -1, '', str(exc)


def collect_local(timeout: int = 10) -> dict:
    out: dict = {
        'probe_status': 'error',
        'gateway': {'reachable': False},
        'gpu': None,
        'ram': None,
        'error': None,
    }
    errors: list[str] = []

    # 1. Local gateway /health
    try:
        req = urllib.request.Request(f'{GATEWAY_URL.rstrip("/")}/health', method='GET')
        with urllib.request.urlopen(req, timeout=min(4, timeout)) as resp:
            data = json.loads(resp.read().decode('utf-8', errors='replace'))
        out['gateway'] = {'reachable': True, **data}
    except Exception as exc:
        out['gateway'] = {'reachable': False, 'error': str(exc)}
        errors.append(f'gateway: {exc}')

    # 2. Local GPU via nvidia-smi (read-only query; never launches GPU compute)
    rc, stdout, stderr = _run([
        'nvidia-smi',
        '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,fan.speed',
        '--format=csv,noheader,nounits',
    ], timeout=min(8, timeout))
    if rc == 0 and stdout.strip():
        parts = [p.strip() for p in stdout.strip().splitlines()[0].split(',')]
        if len(parts) >= 6:
            def _num(s: str):
                try:
                    return int(s)
                except ValueError:
                    try:
                        return round(float(s), 1)
                    except ValueError:
                        return None
            out['gpu'] = {
                'name': parts[0],
                'util_pct': _num(parts[1]),
                'vram_used_mib': _num(parts[2]),
                'vram_total_mib': _num(parts[3]),
                'temp_c': _num(parts[4]),
                'power_w': _num(parts[5]),
                'fan_pct': _num(parts[6]) if len(parts) >= 7 else None,
            }
        else:
            errors.append(f'nvidia-smi: unexpected column count ({len(parts)})')
    else:
        errors.append(f'nvidia-smi: {(stderr or stdout or f"rc={rc}").strip()[:160]}')

    # 3. Local RAM
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        out['ram'] = {
            'available_gib': round(vm.available / (1024 ** 3), 2),
            'total_gib': round(vm.total / (1024 ** 3), 2),
            'used_pct': round(vm.percent, 1),
        }
    except Exception as exc:
        errors.append(f'ram: {type(exc).__name__}: {exc}')

    # 4. Windows power plan and PolyStrata worktrees (best-effort observability; who holds the 3070: `compute ps`)

    if os.name == 'nt':
        rc_p, out_p, _ = _run(['powercfg', '/getactivescheme'], timeout=4)
        if rc_p == 0 and out_p.strip():
            out['power_plan'] = out_p.strip()

    if errors:
        out['error'] = '; '.join(errors)
        out['probe_status'] = 'error'
    else:
        gw = out['gateway']
        gpu_util = (out['gpu'] or {}).get('util_pct')
        is_active = bool(
            gw.get('running')
            or gw.get('loading')
            or (isinstance(gpu_util, (int, float)) and gpu_util >= 25)
        )
        out['probe_status'] = 'active' if is_active else 'idle'
    return out


def colab_budget_s(timeout: int) -> int:
    """Worst case of collect_colab: usage||sessions, then per session (in parallel) two File-API downloads
    (each bounded like colab.job._query_session_status_file_api) plus the exec fallback, plus slack."""
    t = min(20, timeout)
    per_download = max(15, min(25, t))
    return t + 2 * per_download + t + 10


def collect_colab(tail_lines: int = 8, timeout: int = 25) -> dict:
    out: dict = {
        'probe_status': 'error',
        'balance_cu': None,
        'rate_cu_per_h': None,
        'hours_left': None,
        'sessions': [],
        'error': None,
    }
    try:
        from colab import cu, job as colab_job
    except Exception as exc:
        out['error'] = f'import error: {exc}'
        return out

    errors: list[str] = []
    usage_ok = False
    sessions_ok = False

    # usage and sessions are independent; side by side they cost one stage of colab_budget_s, not two.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as cpool:
        f_usage = cpool.submit(cu.run, 'usage', timeout=min(20, timeout), check=True)
        f_sess = cpool.submit(cu.run, 'sessions', timeout=min(20, timeout), check=True)
        try:
            bal, rate = cu.parse_usage(f_usage.result())
            out['balance_cu'] = bal
            out['rate_cu_per_h'] = rate
            out['hours_left'] = round(bal / rate, 1) if rate > 0 else None
            usage_ok = True
        except Exception as exc:
            errors.append(f'usage: {exc}')
        live: list[tuple[str, str]] = []
        try:
            live = cu.parse_sessions(f_sess.result(), strict=True)
            sessions_ok = True
        except Exception as exc:
            errors.append(f'sessions: {exc}')

    session_probe_error = False
    if live:
        def _probe_one(item: tuple[str, str]) -> dict:
            name, hw = item
            try:
                st = colab_job.query_session_status(name, tail_lines=tail_lines, timeout=min(20, timeout))
            except Exception as exc:
                st = {'session': name, 'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
            st['hardware'] = hw
            return st

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(live))) as spool:
            for st in spool.map(_probe_one, live):
                if not st.get('ok'):
                    session_probe_error = True
                    errors.append(f'session {st.get("session", "?")}: {st.get("error") or "probe failed"}')
                out['sessions'].append(st)

    if errors or not usage_ok or not sessions_ok or session_probe_error:
        out['error'] = '; '.join(errors) if errors else 'incomplete Colab status probe'
        out['probe_status'] = 'error'
    elif live or (out['rate_cu_per_h'] or 0.0) > 0.0:
        out['probe_status'] = 'active'
    else:
        out['probe_status'] = 'idle'
    return out


VPS_REMOTE_PY = r"""
import json, os, shutil, subprocess, sys
from pathlib import Path

tail_n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
root = Path('/srv/qwen4')
res = {
    'root_exists': root.is_dir(),
    'active_job': None,
    'active_job_alive': False,
    'processes': [],
    'untracked_processes': False,
    'newest_log': None,
    'newest_log_tail': [],
    'disk_free_gb': None,
    'disk_total_gb': None,
    'qwen4_used_bytes': 0,
    'qwen4_used_mb': 0.0,
    'leftover_entries': [],
    'leftover_bytes': 0,
    'leftover_mb': 0.0,
    'loadavg': None,
    'ram_avail_gb': None,
}

ALLOWED_DOTFILES = {'.ssh', '.bashrc', '.profile', '.bash_logout', '.cache', '.kache-ipc'}

def disk_bytes(p: Path, seen: set) -> int:
    total = 0
    stack = [p]
    while stack:
        cur = stack.pop()
        try:
            st = cur.lstat()
        except OSError:
            continue
        key = (st.st_dev, st.st_ino)
        if key in seen:
            continue
        seen.add(key)
        total += getattr(st, 'st_blocks', 0) * 512 or st.st_size
        if cur.is_dir() and not cur.is_symlink():
            try:
                stack.extend(cur.iterdir())
            except OSError:
                pass
    return total

def read_tail(path: Path, n: int, max_chars: int = 220):
    if n <= 0 or not path.is_file():
        return []
    chunk_size = 8192
    data = b''
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
            while pos > 0 and data.count(b'\n') <= n:
                read_len = min(chunk_size, pos)
                pos -= read_len
                f.seek(pos)
                data = f.read(read_len) + data
                if len(data) > 512 * 1024:
                    break
        lines = data.decode('utf-8', errors='replace').splitlines()
        return [l[:max_chars] for l in lines[-n:]]
    except OSError:
        return []

active_log = None
if root.is_dir():
    try:
        du = shutil.disk_usage(root)
        res['disk_free_gb'] = round(du.free / (1024**3), 2)
        res['disk_total_gb'] = round(du.total / (1024**3), 2)
    except OSError:
        pass

    try:
        seen_inodes = set()
        used_total = 0
        leftovers = []
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            eb = disk_bytes(entry, seen_inodes)
            used_total += eb
            if entry.name not in ALLOWED_DOTFILES:
                leftovers.append({
                    'name': entry.name,
                    'bytes': eb,
                    'mb': round(eb / (1024**2), 2),
                })
        leftovers.sort(key=lambda x: (-x['bytes'], x['name']))
        res['qwen4_used_bytes'] = used_total
        res['qwen4_used_mb'] = round(used_total / (1024**2), 2)
        res['leftover_entries'] = leftovers
        res['leftover_bytes'] = sum(x['bytes'] for x in leftovers)
        res['leftover_mb'] = round(res['leftover_bytes'] / (1024**2), 2)
    except OSError:
        pass

    aj = root / 'active_job.json'
    if aj.is_file():
        try:
            meta = json.loads(aj.read_text(encoding='utf-8', errors='replace'))
            res['active_job'] = meta
            pid = meta.get('pid')
            alive = bool(pid and Path(f'/proc/{pid}').exists())
            res['active_job_alive'] = alive
            lp = meta.get('log_path')
            if alive and lp and Path(lp).is_file():
                active_log = Path(lp)
        except Exception as exc:
            res['active_job'] = {'error': str(exc)}

    logs_dir = root / 'logs'
    target_log = active_log
    if target_log is None and logs_dir.is_dir():
        files = [p for p in logs_dir.iterdir() if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        if files:
            target_log = files[0]
    if target_log is not None and target_log.is_file():
        st = target_log.stat()
        res['newest_log'] = {'name': target_log.name, 'bytes': st.st_size, 'mtime': int(st.st_mtime)}
        res['newest_log_tail'] = read_tail(target_log, tail_n)

try:
    la = Path('/proc/loadavg').read_text().split()[:3]
    res['loadavg'] = [float(x) for x in la]
except Exception:
    pass

try:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            kb = int(line.split()[1])
            res['ram_avail_gb'] = round(kb / (1024**2), 2)
            break
except Exception:
    pass

try:
    ps = subprocess.run(['ps', '-eo', 'pid,pcpu,pmem,etime,args'], capture_output=True, text=True, timeout=5)
    keywords = ('/srv/qwen4', 'llama-', 'job_obl', 'job_scan', 'strip_ple_shard', 'ablate_', 'trellis_', 'quant_', 'hf download', 'huggingface', 'curl')
    my_pid = str(os.getpid())
    for line in ps.stdout.splitlines()[1:]:
        low = line.lower()
        if any(k in low for k in keywords) and my_pid not in line.split()[:1]:
            parts = line.split(None, 4)
            if len(parts) == 5:
                res['processes'].append({
                    'pid': int(parts[0]) if parts[0].isdigit() else parts[0],
                    'cpu': parts[1],
                    'mem': parts[2],
                    'etime': parts[3],
                    'cmd': parts[4][:180],
                })
except Exception:
    pass

res['untracked_processes'] = bool(res['processes'] and not res['active_job_alive'])
print(json.dumps(res))
"""


def collect_vps(host: str = 'qwen4', tail_lines: int = 8, timeout: int = 20) -> dict:
    cmd = [
        'ssh',
        '-o', 'BatchMode=yes',
        '-o', f'ConnectTimeout={min(8, timeout)}',
        host,
        'python3', '-', str(tail_lines),
    ]
    try:
        r = subprocess.run(
            cmd,
            input=VPS_REMOTE_PY,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
            creationflags=NOWIN,
        )
    except subprocess.TimeoutExpired:
        return {'host': host, 'reachable': False, 'probe_status': 'error', 'error': f'ssh timed out after {timeout}s'}
    except Exception as exc:
        return {'host': host, 'reachable': False, 'probe_status': 'error', 'error': str(exc)}

    if r.returncode != 0:
        err = (r.stderr or r.stdout or '').strip()[:240]
        return {'host': host, 'reachable': False, 'probe_status': 'error', 'returncode': r.returncode, 'error': err}

    try:
        data = json.loads((r.stdout or '').strip())
    except Exception as exc:
        return {
            'host': host,
            'reachable': False,
            'probe_status': 'error',
            'error': f'json parse error: {exc}',
            'raw': (r.stdout or '')[:200],
        }

    if not data.get('root_exists'):
        return {
            'host': host,
            'reachable': True,
            'probe_status': 'error',
            'error': '/srv/qwen4 missing on VPS',
            **data,
        }

    aj = data.get('active_job')
    aj_running = bool(
        isinstance(aj, dict)
        and aj.get('status') in ('running', 'starting')
        and (data.get('active_job_alive') or aj.get('pid') is None)
    )
    has_procs = bool(data.get('processes'))
    is_active = bool(aj_running or has_procs)
    leftover_entries = data.get('leftover_entries') or []
    leftover_bytes = int(data.get('leftover_bytes') or 0)
    stale_files = bool((not is_active) and (leftover_entries or leftover_bytes > 0))
    if stale_files:
        items = ', '.join(f"{e.get('name', '?')} ({e.get('mb', 0)} MiB)" for e in leftover_entries[:5])
        err = (
            f"Qwen4 files outlived their job in /srv/qwen4 "
            f"({round(leftover_bytes / (1024**2), 1)} MiB: {items or 'unknown'}) — "
            "remove them; CPU jobs must be stateless via tools/cpu_kld.ts"
        )
        return {
            'host': host,
            'reachable': True,
            'probe_status': 'error',
            'stale_files': True,
            'error': err,
            **data,
        }
    probe_status = 'active' if is_active else 'idle'
    return {'host': host, 'reachable': True, 'probe_status': probe_status, 'stale_files': False, 'error': None, **data}


def gather_all(*, tail_lines: int = 8, timeout: int = 20, vps_host: str = 'qwen4',
               skip_local: bool = False, skip_colab: bool = False, skip_vps: bool = False) -> dict:
    t0 = time.time()
    result: dict = {
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'summary': {
            'local': 'skipped' if skip_local else 'error',
            'colab': 'skipped' if skip_colab else 'error',
            'vps': 'skipped' if skip_vps else 'error',
        },
        'local': None,
        'colab': None,
        'vps': None,
    }
    futures: dict[str, concurrent.futures.Future] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        if not skip_local:
            futures['local'] = pool.submit(collect_local, timeout)
        if not skip_colab:
            futures['colab'] = pool.submit(collect_colab, tail_lines, timeout)
        if not skip_vps:
            futures['vps'] = pool.submit(collect_vps, vps_host, tail_lines, timeout)

        budgets = {'local': timeout + 15, 'vps': timeout + 15, 'colab': colab_budget_s(timeout)}
        for key, fut in futures.items():
            try:
                res = fut.result(timeout=budgets[key])
                result[key] = res
                result['summary'][key] = res.get('probe_status', 'error') if isinstance(res, dict) else 'error'
            except Exception as exc:
                err_msg = f'{type(exc).__name__}: {exc}' if str(exc) else type(exc).__name__
                result[key] = {'probe_status': 'error', 'error': err_msg}
                result['summary'][key] = 'error'

    result['elapsed_s'] = round(time.time() - t0, 2)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='tools/remote_status.py',
        description='1-command JSON status for local PC/gateway, Colab sessions+CU, and VPS (always exits 0).',
    )
    p.add_argument('--tail', type=int, default=8, help='Newest log tail lines per remote host (default: 8)')
    p.add_argument('--timeout', type=int, default=20, help='Per-host command timeout seconds (default: 20)')
    p.add_argument('--vps-host', default='qwen4', help='SSH alias for VPS (default: qwen4)')
    p.add_argument('--skip-local', action='store_true', help='Skip local PC/gateway check')
    p.add_argument('--skip-colab', action='store_true', help='Skip Colab check')
    p.add_argument('--skip-vps', action='store_true', help='Skip VPS SSH check')
    p.add_argument('--check-vps-clean', action='store_true', help='Exit 1 if Qwen4 files outlived their job on the VPS (or VPS probe errored)')
    p.add_argument('--compact', action='store_true', help='Emit single-line compact JSON')
    return p


def main(argv: list[str] | None = None) -> int:
    check_vps_clean = False
    try:
        args = build_parser().parse_args(argv)
        check_vps_clean = bool(args.check_vps_clean)
        data = gather_all(
            tail_lines=args.tail,
            timeout=args.timeout,
            vps_host=args.vps_host,
            skip_local=args.skip_local,
            skip_colab=args.skip_colab,
            skip_vps=args.skip_vps,
        )
        print(json.dumps(data, indent=None if args.compact else 2))
        if check_vps_clean:
            vps = data.get('vps') or {}
            if vps.get('stale_files') or vps.get('probe_status') == 'error':
                return 1
    except SystemExit as exc:
        # Preserve --help exit 0; never fail non-zero on runtime issues unless --check-vps-clean
        return int(exc.code) if isinstance(exc.code, int) and exc.code == 0 else (1 if check_vps_clean else 0)
    except Exception as exc:
        print(json.dumps({'probe_status': 'error', 'error': str(exc)}))
        return 1 if check_vps_clean else 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

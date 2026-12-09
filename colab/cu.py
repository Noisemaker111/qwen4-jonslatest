"""Colab compute-unit check: balance, burn rate, live sessions, hours left at this rate. Appends a line to
colab/usage.csv each run so spending over time is visible. Never buys units (no `colab pay`).
usage: python colab/cu.py            show and log
       python colab/cu.py --stop-all stop every live session (idle VMs burn units)"""
import csv
import datetime
import os
import re
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
colab = os.path.join(here, '..', 'tools', 'venv', 'Scripts', 'colab.exe')
env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}


def run(*a, timeout=30, check=False):
    if not os.path.isfile(colab):
        raise FileNotFoundError(f'colab CLI not found: {colab}')
    try:
        r = subprocess.run(
            [colab, *a],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            env=env,
            timeout=timeout,
            creationflags=0x08000000 if os.name == 'nt' else 0,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'colab {" ".join(a)} timed out after {timeout}s') from exc
    out = (r.stdout or '') + (r.stderr or '')
    if check and r.returncode != 0:
        raise RuntimeError(f'colab {" ".join(a)} exited {r.returncode}: {out.strip()[:200]}')
    return out


def parse_usage(text):
    bal_m = re.search(r'balance:\s*(\d+(?:\.\d+)?)', text or '')
    rate_m = re.search(r'rate:\s*(\d+(?:\.\d+)?)', text or '')
    if not bal_m or not rate_m:
        raise ValueError(f'could not parse balance/rate from colab usage output: {(text or "").strip()[:200]!r}')
    return float(bal_m.group(1)), float(rate_m.group(1))


_NO_SESSIONS_RE = re.compile(r'\bno(?:\s+active)?\s+sessions?\b', re.I)


def parse_sessions(text, *, strict=False):
    matches = re.findall(r'^\[(\S+)\].*Hardware:\s*(\S+)', text or '', re.M)
    if matches:
        return matches
    if strict:
        if _NO_SESSIONS_RE.search(text or ''):
            return []
        raise ValueError(f'unrecognized colab sessions output: {(text or "").strip()[:200]!r}')
    return []


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    try:
        u = run('usage', check=True)
        bal, rate = parse_usage(u)
        s = run('sessions', check=True)
        live = parse_sessions(s, strict=True)
        if '--stop-all' in args:
            for name, _ in live:
                print(run('stop', '-s', name).strip())
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1

    hours = bal / rate if rate else float('inf')
    print(f'balance {bal:.2f} CU | burning {rate:.2f} CU/h | sessions {", ".join(f"{n} ({h})" for n, h in live) or "none"}'
          + (f' | {hours:.1f} h left at this rate' if rate else ''))
    path = os.path.join(here, 'usage.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['utc', 'balance_cu', 'rate_cu_per_h', 'sessions'])
        w.writerow([datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), bal, rate,
                    ';'.join(f'{n}:{h}' for n, h in live)])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

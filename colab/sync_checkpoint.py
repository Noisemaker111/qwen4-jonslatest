#!/usr/bin/env python3
"""PC side of Colab milestone checkpoints (VM side: colab/milestone.py).

  python colab/sync_checkpoint.py mount <session>
      Mount Google Drive on the VM. The per-VM Drive consent is clicked in a background OpenCode Browse tab
      (`browse execute`), never in a window on Jon's screen.
  python colab/sync_checkpoint.py status <session> [--run-id ID]
      Milestones of the active (or given) run and whether each reached Drive.
  python colab/sync_checkpoint.py pull <session> <name> [--run-id ID] [--dest DIR]
      Download a milestone's files to models/colab_ckpt/<job>/<name>/ and verify sha256.
  python colab/sync_checkpoint.py record <session> <name> <remote_path>... [--key K] [--local]
      For a job launched before milestones existed: upload milestone.py and record + Drive-copy files now.

`colab/job.py pack-run` mounts Drive and bundles milestone.py by default; `colab/job.py wait` reports milestone
events as they happen and pulls the ones recorded with --local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab import job as colab_job  # noqa: E402

MILESTONE_PY = HERE / 'milestone.py'
REMOTE_MILESTONE_PY = '/content/milestone.py'
LOCAL_CKPT_ROOT = ROOT / 'models' / 'colab_ckpt'
VENV_PY = ROOT / 'tools' / 'venv' / 'Scripts' / 'python.exe'
_CONSENT_URL_RE = re.compile(r'https://accounts\.google\.com/\S+')

# Runs colab_cli in-process with webbrowser.open stubbed, so the CLI never opens a browser window itself.
_DRIVEMOUNT_SHIM = (
    "import sys, webbrowser\n"
    "webbrowser.open = lambda *a, **k: True\n"
    "sys.argv = ['colab', *sys.argv[1:]]\n"
    "from colab_cli.cli import main\n"
    "sys.exit(main())\n"
)

CONSENT_JS = r"""
await page.goto(URL);
for (let step = 0; step < 6; step++) {
  await page.waitForLoadState('domcontentloaded');
  if (page.url().includes('colab.research.google.com')) break;
  const btn = page.getByRole('button', { name: /^(Continue|Allow)$/ }).last();
  await btn.waitFor();
  const before = page.url();
  await btn.click();
  await page.waitForURL(u => String(u) !== before);
}
const done = page.url().includes('colab.research.google.com');
const text = done ? (await page.evaluate(() => document.body.innerText)).slice(0, 120) : '';
await page.close();
return { done, text };
"""


def _exec_py(session: str, code: str, timeout: int = 60) -> str:
    ex = colab_job._exec_remote_py(session, code, timeout=timeout, colab_timeout=float(max(10, timeout - 10)))
    return (ex.stdout or '') + (ex.stderr or '')


def drive_mounted(session: str) -> bool:
    out = _exec_py(session, "import os; print('DRIVE_MOUNTED=' + str(os.path.isdir('/content/drive/MyDrive')))", 45)
    return 'DRIVE_MOUNTED=True' in out


def approve_drive_consent(url: str, timeout_s: int = 90) -> dict:
    """Click through Google's per-VM Drive consent in a background browse tab."""
    code = 'const URL = ' + json.dumps(url) + ';\n' + CONSENT_JS
    browse = shutil.which('browse') or str(Path.home() / '.local' / 'bin' / 'browse')
    print(f'[mount-drive] approving Drive consent via {browse} (timeout {timeout_s}s)...', file=sys.stderr, flush=True)
    try:
        res = subprocess.run([browse, 'execute', '--code', code, '--timeoutMs', str(timeout_s * 1000)],
                             capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout_s + 15,
                             creationflags=colab_job.NOWIN)
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f'[mount-drive] browse consent failed: {exc}', file=sys.stderr, flush=True)
        return {'ok': False, 'output': f'{type(exc).__name__}: {exc}'}
    out = (res.stdout or '') + (res.stderr or '')
    ok = res.returncode == 0 and '"done":true' in out.replace(' ', '')
    print(f'[mount-drive] browse consent ok={ok} rc={res.returncode}', file=sys.stderr, flush=True)
    return {'ok': ok, 'output': out.strip()[-400:]}


def mount_drive(session: str, mount: str = '/content/drive', timeout_s: int = 120) -> dict:
    if drive_mounted(session):
        print(f'[mount-drive] {session}: already mounted at {mount}', file=sys.stderr, flush=True)
        return {'ok': True, 'session': session, 'already_mounted': True}
    py = str(VENV_PY if VENV_PY.is_file() else sys.executable)
    print(f'[mount-drive] {session}: starting colab drivemount -> {mount} (timeout {timeout_s}s)', file=sys.stderr, flush=True)
    # -u: piped stdout is block-buffered, so the consent URL would sit unseen while the CLI waits for Enter (hang)
    proc = subprocess.Popen([py, '-u', '-c', _DRIVEMOUNT_SHIM, 'drivemount', '-s', session, mount],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding='utf-8', errors='replace', env=colab_job._colab_env(),
                            creationflags=colab_job.NOWIN)
    import queue as _queue
    import threading as _threading
    q: _queue.Queue[str | None] = _queue.Queue()

    def _pump() -> None:
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                q.put(raw_line)
        finally:
            q.put(None)

    _threading.Thread(target=_pump, daemon=True).start()
    lines: list[str] = []
    consent: dict | None = None
    timed_out = False
    deadline = time.monotonic() + float(timeout_s)
    try:
        assert proc.stdin is not None
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                timed_out = True
                print(f'[mount-drive] {session}: timed out after {timeout_s}s; killing drivemount', file=sys.stderr, flush=True)
                proc.kill()
                break
            try:
                line = q.get(timeout=min(1.0, rem))
            except _queue.Empty:
                if proc.poll() is not None:
                    break
                continue
            if line is None:
                break
            stripped = line.rstrip()
            lines.append(stripped)
            if stripped:
                print(f'[mount-drive] {stripped[:180]}', file=sys.stderr, flush=True)
            m = _CONSENT_URL_RE.search(line)
            if m and consent is None:
                consent = approve_drive_consent(m.group(0), timeout_s=max(15, int(deadline - time.monotonic())))
                if not consent['ok']:
                    proc.kill()
                    break
                # The CLI waits for Enter after the browser step ("Press Enter ..." has no newline).
                try:
                    proc.stdin.write('\n')
                    proc.stdin.flush()
                except OSError:
                    pass
        rc = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = -1
        timed_out = True
    ok = (not timed_out) and (rc == 0 and any('Mounted at' in l for l in lines) or drive_mounted(session))
    return {'ok': ok, 'session': session, 'returncode': rc, 'timed_out': timed_out,
            'consent': consent, 'output': '\n'.join(lines[-6:])}


def _active_job(session: str) -> dict:
    raw = colab_job._download_small_text(session, '/content/active_job.json', timeout=25)
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}


def milestone_events(session: str, run_id: str) -> list[dict]:
    raw = colab_job._download_small_text(session, f'/content/logs/{run_id}.milestones.jsonl', timeout=25)
    out = []
    for line in (raw or '').splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def summarize(events: list[dict]) -> dict[str, dict]:
    """Latest recorded milestone per name, with the newest Drive outcome for that record."""
    by_name: dict[str, dict] = {}
    for ev in events:
        name = ev.get('name')
        if not name:
            continue
        if ev.get('event') == 'recorded':
            by_name[name] = {'record': ev, 'drive': 'copying'}
        elif name in by_name and ev.get('seq') == by_name[name]['record'].get('seq'):
            if ev.get('event') in ('drive_synced', 'drive_full', 'drive_unavailable', 'drive_failed'):
                by_name[name]['drive'] = ev['event']
                by_name[name]['drive_event'] = ev
    return by_name


def _sha256_local(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def pull(session: str, record: dict, dest: Path | None = None) -> dict:
    dest = dest or (LOCAL_CKPT_ROOT / str(record.get('job_name') or 'manual') / record['name'])
    dest.mkdir(parents=True, exist_ok=True)
    got = []
    for f in record['files']:
        local = dest / Path(f['path']).name
        if local.is_file() and local.stat().st_size == f['bytes'] and _sha256_local(local) == f['sha256']:
            got.append(str(local))
            continue
        tmp = local.with_name(local.name + '.part')
        res = colab_job.run_colab(['download', '-s', session, f['path'], str(tmp)], timeout=None)
        if res.returncode != 0 or not tmp.is_file() or _sha256_local(tmp) != f['sha256']:
            tmp.unlink(missing_ok=True)
            return {'ok': False, 'name': record['name'], 'failed': f['path'],
                    'output': ((res.stdout or '') + (res.stderr or '')).strip()[-300:]}
        os.replace(tmp, local)
        got.append(str(local))
    (dest / 'milestone.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return {'ok': True, 'name': record['name'], 'files': got}


class MilestoneFollower:
    """Used by `colab/job.py wait`: reports new milestone events and pulls --local ones, once each."""

    def __init__(self, session: str, run_id: str | None):
        self.session = session
        self.run_id = run_id
        self.seq_seen = 0
        self.events_seen = 0
        self.pulled: set[tuple[str, int]] = set()

    def poll(self, active_job: dict) -> list[str]:
        run_id = self.run_id or active_job.get('run_id')
        seq = int(active_job.get('milestone_seq') or 0)
        if not run_id or (seq <= self.seq_seen and not self._copies_pending()):
            return []
        events = milestone_events(self.session, run_id)
        msgs = []
        for ev in events[self.events_seen:]:
            kind, name = ev.get('event'), ev.get('name')
            if kind == 'recorded':
                msgs.append(f"milestone {name} #{ev.get('seq')} recorded ({ev.get('bytes', 0) / 1e9:.2f} GB)")
                if ev.get('local') and (name, ev.get('seq')) not in self.pulled:
                    self.pulled.add((name, ev.get('seq')))
                    res = pull(self.session, ev)
                    msgs.append(f"milestone {name} pulled to PC: {res.get('ok')}")
            elif kind:
                msgs.append(f"milestone {name} #{ev.get('seq')}: {kind}")
        self.events_seen = len(events)
        self.seq_seen = max(self.seq_seen, seq)
        self._pending = any(v['drive'] == 'copying' for v in summarize(events).values())
        return msgs

    def _copies_pending(self) -> bool:
        return getattr(self, '_pending', False)


def record_remote(session: str, name: str, paths: list[str], key: str | None, local: bool) -> dict:
    up = colab_job.run_colab(['upload', '-s', session, str(MILESTONE_PY), REMOTE_MILESTONE_PY], timeout=120)
    if up.returncode != 0:
        return {'ok': False, 'step': 'upload', 'output': ((up.stdout or '') + (up.stderr or '')).strip()[-300:]}
    aj = _active_job(session)
    argv = ['python3', REMOTE_MILESTONE_PY, 'record', name, *paths]
    if key:
        argv += ['--key', key]
    if local:
        argv.append('--local')
    env = {'RUN_ID': aj.get('run_id') or 'manual', 'JOB_NAME': aj.get('job_name') or 'manual'}
    # Hashing a 20+ GB file takes minutes, so the record itself runs detached from the kernel.
    code = (
        "import json, os, subprocess\n"
        f"argv = {json.dumps(argv)}\nenv = dict(os.environ, **{json.dumps(env)})\n"
        "log = open('/content/logs/' + env['RUN_ID'] + '.milestone_record.log', 'ab')\n"
        "p = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,"
        " start_new_session=True)\n"
        "print('RECORD_PID=' + str(p.pid))\n"
    )
    out = _exec_py(session, code, 45)
    return {'ok': 'RECORD_PID=' in out, 'run_id': env['RUN_ID'], 'job_name': env['JOB_NAME'], 'output': out.strip()[-200:]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='colab/sync_checkpoint.py')
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('mount')
    m.add_argument('session')
    s = sub.add_parser('status')
    s.add_argument('session')
    s.add_argument('--run-id')
    p = sub.add_parser('pull')
    p.add_argument('session')
    p.add_argument('name')
    p.add_argument('--run-id')
    p.add_argument('--dest')
    r = sub.add_parser('record')
    r.add_argument('session')
    r.add_argument('name')
    r.add_argument('paths', nargs='+')
    r.add_argument('--key')
    r.add_argument('--local', action='store_true')
    a = ap.parse_args(argv)

    if a.cmd == 'mount':
        res = mount_drive(a.session)
    elif a.cmd == 'record':
        if not drive_mounted(a.session):
            mres = mount_drive(a.session)
            if not mres['ok']:
                print(json.dumps({'ok': False, 'step': 'mount', **mres}, indent=2))
                return 1
        res = record_remote(a.session, a.name, a.paths, a.key, a.local)
    else:
        run_id = a.run_id or _active_job(a.session).get('run_id')
        if not run_id:
            print(json.dumps({'ok': False, 'error': 'no active run on session'}))
            return 1
        summary = summarize(milestone_events(a.session, run_id))
        if a.cmd == 'status':
            res = {'ok': True, 'run_id': run_id, 'milestones': {
                k: {'seq': v['record'].get('seq'), 'bytes': v['record'].get('bytes'), 'drive': v['drive'],
                    'key': v['record'].get('key')} for k, v in summary.items()}}
        else:
            if a.name not in summary:
                print(json.dumps({'ok': False, 'error': f'no milestone {a.name!r} in run {run_id}'}))
                return 1
            res = pull(a.session, summary[a.name]['record'], Path(a.dest) if a.dest else None)
    print(json.dumps(res, indent=2))
    return 0 if res.get('ok') else 1


if __name__ == '__main__':
    raise SystemExit(main())

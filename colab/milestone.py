#!/usr/bin/env python3
"""Milestone checkpoints for Colab jobs: get finished intermediate artifacts off the ephemeral VM disk.

Runs ON the Colab VM (stdlib only). A job calls it the moment a milestone finishes:

  python3 /content/milestone.py record NAME PATH [PATH ...] [--key STAGE_KEY] [--local]
      Hashes the files (reusing `<file>.sha256` sidecars), appends a `recorded` event to
      /content/logs/<RUN_ID>.milestones.jsonl, bumps `milestone_seq` in /content/active_job.json, and starts a
      detached copier that writes them to Google Drive (<CKPT_ROOT>/<JOB_NAME>/<NAME>/, tmp + rename, sha-verified)
      when Drive is mounted. A newer record of the same NAME supersedes a copy still in flight. `--local` asks the
      PC-side `colab/job.py wait` to also download the files (only for small results).
  python3 /content/milestone.py restore NAME [--key STAGE_KEY]
      On a fresh VM after preemption: copies NAME back from Drive to its original paths when the Drive copy has the
      same key, verifying sha256. Exit 0 = files present and verified, 1 = nothing usable on Drive.
  python3 /content/milestone.py wait
      Blocks until every copier of this run has finished (call before the job exits).

Events: recorded | drive_synced | drive_full | drive_unavailable | drive_failed | superseded.
Drive is the off-VM store: the Google AI plan has 20 TB. `df /content/drive` on the VM shows the VM-side
DriveFS cache disk, not the quota, and that cache is what can fill, so a copy bigger than it reports
drive_full instead of evicting anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

DRIVE_ROOT = Path(os.environ.get('MILESTONE_DRIVE_ROOT', '/content/drive/MyDrive'))
CKPT_DIRNAME = os.environ.get('MILESTONE_CKPT_DIR', 'qwen4_ckpt')
CONTENT = Path(os.environ.get('MILESTONE_CONTENT_DIR', '/content'))
SIDECAR_MIN_BYTES = 64 * 1024 * 1024


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def run_id() -> str:
    return os.environ.get('RUN_ID') or 'manual'


def job_name() -> str:
    return os.environ.get('JOB_NAME') or 'manual'


def logs_dir() -> Path:
    d = CONTENT / 'logs'
    d.mkdir(parents=True, exist_ok=True)
    return d


def events_path() -> Path:
    return logs_dir() / f'{run_id()}.milestones.jsonl'


def pids_dir() -> Path:
    d = logs_dir() / f'{run_id()}.milestone_pids'
    d.mkdir(parents=True, exist_ok=True)
    return d


def ckpt_dir(name: str) -> Path:
    return DRIVE_ROOT / CKPT_DIRNAME / job_name() / name


def drive_available() -> bool:
    return DRIVE_ROOT.is_dir()


def append_event(ev: dict) -> None:
    ev = {'timestamp_utc': _now(), 'run_id': run_id(), 'job_name': job_name(), **ev}
    line = (json.dumps(ev, sort_keys=True) + '\n').encode('utf-8')
    fd = os.open(events_path(), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def read_events(path: Path | None = None) -> list[dict]:
    p = path or events_path()
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def sha256_file(path: Path) -> str:
    """sha256 with the same `<file>.sha256` sidecar format the job scripts use (digest size mtime_ns ino)."""
    st = path.stat()
    sidecar = Path(str(path) + '.sha256')
    if st.st_size >= SIDECAR_MIN_BYTES and sidecar.is_file():
        try:
            parts = sidecar.read_text(encoding='utf-8').split()
            if (len(parts) >= 3 and len(parts[0]) == 64 and int(parts[1]) == st.st_size
                    and int(parts[2]) == st.st_mtime_ns and (len(parts) < 4 or int(parts[3]) == st.st_ino)):
                return parts[0]
        except (OSError, ValueError):
            pass
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    digest = h.hexdigest()
    try:
        tmp = Path(f'{sidecar}.tmp.{os.getpid()}')
        tmp.write_text(f'{digest} {st.st_size} {st.st_mtime_ns} {st.st_ino}\n', encoding='utf-8')
        os.replace(tmp, sidecar)
    except OSError:
        pass
    return digest


def _bump_active_job(name: str, seq: int) -> None:
    active = CONTENT / 'active_job.json'
    try:
        cur = json.loads(active.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return
    if cur.get('run_id') and cur.get('run_id') != run_id():
        return
    cur['milestone_seq'] = seq
    cur['last_milestone'] = name
    cur['milestones_path'] = str(events_path())
    tmp = active.with_suffix(f'.json.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(cur, indent=2), encoding='utf-8')
    os.replace(tmp, active)


def _next_seq() -> int:
    return 1 + sum(1 for e in read_events() if e.get('event') == 'recorded')


def _pid_alive(pid: int) -> bool:
    """Linux /proc check (the tool only runs on Colab VMs); a zombie is a finished copier, not a live one."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except OSError:
        return False
    try:
        return stat.rsplit(')', 1)[1].split()[0] != 'Z'
    except IndexError:
        return False


def cmd_record(a: argparse.Namespace) -> int:
    files = []
    for p in a.paths:
        path = Path(p).resolve()
        if not path.is_file() or path.stat().st_size == 0:
            print(f'[milestone] FATAL: {path} missing or empty', file=sys.stderr)
            return 2
        files.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
    seq = _next_seq()
    rec = {'event': 'recorded', 'seq': seq, 'name': a.name, 'key': a.key or '', 'local': bool(a.local),
           'run_id': run_id(), 'job_name': job_name(),
           'files': files, 'bytes': sum(f['bytes'] for f in files)}
    append_event(rec)
    _bump_active_job(a.name, seq)
    print(f"[milestone] recorded {a.name} seq={seq} files={len(files)} bytes={rec['bytes']}", flush=True)
    if not drive_available():
        append_event({'event': 'drive_unavailable', 'seq': seq, 'name': a.name})
        print('[milestone] Drive not mounted: milestone stays on VM disk only', flush=True)
        return 0
    pid_file = pids_dir() / f'{a.name}.pid'
    if pid_file.is_file():
        try:
            old = int(pid_file.read_text().split()[0])
            if _pid_alive(old):
                os.killpg(old, signal.SIGTERM)
                append_event({'event': 'superseded', 'seq': seq, 'name': a.name, 'old_pid': old})
        except (OSError, ValueError):
            pass
    rec_path = pids_dir() / f'{a.name}.{seq}.json'
    rec_path.write_text(json.dumps(rec), encoding='utf-8')
    with open(os.devnull, 'rb') as dn, open(logs_dir() / f'{run_id()}.milestone_copy.log', 'ab') as lg:
        cp = subprocess.Popen([sys.executable, os.path.abspath(__file__), '_copy', str(rec_path)],
                              stdin=dn, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True, env=os.environ)
    pid_file.write_text(f'{cp.pid} {seq}\n', encoding='utf-8')
    if a.sync:
        cp.wait()
    return 0


def copy_to_drive(rec: dict) -> dict:
    """Copy one recorded milestone to Drive; returns the event it appended."""
    name, seq = rec['name'], rec['seq']
    dst_dir = ckpt_dir(name)
    need = int(rec['bytes'])
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dst_dir.parent).free
    old_bytes = 0
    old_manifest = dst_dir / 'milestone.json'
    if old_manifest.is_file():
        try:
            old_bytes = int(json.loads(old_manifest.read_text(encoding='utf-8')).get('bytes', 0))
        except (OSError, ValueError, json.JSONDecodeError):
            old_bytes = 0
    if need > free:
        ev = {'event': 'drive_full', 'seq': seq, 'name': name, 'need_bytes': need, 'free_bytes': free,
              'replaceable_bytes': old_bytes}
        append_event(ev)
        return ev
    stage = dst_dir.parent / f'.{name}.tmp.{seq}'
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    t0 = time.time()
    try:
        for f in rec['files']:
            src = Path(f['path'])
            dst = stage / src.name
            shutil.copyfile(src, dst)
            if dst.stat().st_size != f['bytes']:
                raise OSError(f'size mismatch after copy: {dst}')
        (stage / 'milestone.json').write_text(json.dumps(rec, indent=2), encoding='utf-8')
        old = dst_dir.parent / f'.{name}.old.{seq}'
        if dst_dir.exists():
            os.replace(dst_dir, old)
        os.replace(stage, dst_dir)
        shutil.rmtree(old, ignore_errors=True)
    except Exception as exc:
        shutil.rmtree(stage, ignore_errors=True)
        ev = {'event': 'drive_failed', 'seq': seq, 'name': name, 'error': f'{type(exc).__name__}: {exc}'}
        append_event(ev)
        return ev
    secs = time.time() - t0
    ev = {'event': 'drive_synced', 'seq': seq, 'name': name, 'drive_dir': str(dst_dir), 'bytes': need,
          'seconds': round(secs, 1), 'mb_per_s': round(need / 1e6 / max(secs, 1e-3), 1)}
    append_event(ev)
    return ev


def cmd_copy(a: argparse.Namespace) -> int:
    rec = json.loads(Path(a.rec).read_text(encoding='utf-8'))
    ev = copy_to_drive(rec)
    print(f"[milestone] {ev['event']} {rec['name']} seq={rec['seq']}", flush=True)
    return 0 if ev['event'] == 'drive_synced' else 1


def restore(name: str, key: str | None) -> bool:
    src_dir = ckpt_dir(name)
    man = src_dir / 'milestone.json'
    if not man.is_file():
        return False
    rec = json.loads(man.read_text(encoding='utf-8'))
    if key and rec.get('key') != key:
        print(f"[milestone] Drive copy of {name} has key {rec.get('key')!r}, want {key!r}: not restoring", flush=True)
        return False
    for f in rec['files']:
        dst = Path(f['path'])
        if dst.is_file() and dst.stat().st_size == f['bytes'] and sha256_file(dst) == f['sha256']:
            continue
        src = src_dir / dst.name
        if not src.is_file():
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + '.restore.tmp')
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
        for side in (Path(str(dst) + '.sha256'),):
            side.unlink(missing_ok=True)
        if sha256_file(dst) != f['sha256']:
            print(f'[milestone] restored {dst} fails sha256', file=sys.stderr)
            dst.unlink(missing_ok=True)
            return False
    append_event({'event': 'restored', 'name': name, 'key': rec.get('key'), 'from_run_id': rec.get('run_id')})
    print(f"[milestone] restored {name} ({len(rec['files'])} files) from Drive", flush=True)
    return True


def cmd_restore(a: argparse.Namespace) -> int:
    if not drive_available():
        return 1
    return 0 if restore(a.name, a.key) else 1


def cmd_wait(a: argparse.Namespace) -> int:
    d = pids_dir()
    while True:
        live = []
        for pf in d.glob('*.pid'):
            try:
                pid = int(pf.read_text().split()[0])
            except (OSError, ValueError):
                continue
            if _pid_alive(pid):
                live.append(pid)
        if not live:
            return 0
        time.sleep(1)  # copiers are not our children (each `record` call starts its own), so poll /proc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='milestone.py')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('record')
    r.add_argument('name')
    r.add_argument('paths', nargs='+')
    r.add_argument('--key', default=None)
    r.add_argument('--local', action='store_true')
    r.add_argument('--sync', action='store_true', help='wait for the Drive copy (tests, final artifacts)')
    r.set_defaults(fn=cmd_record)
    rs = sub.add_parser('restore')
    rs.add_argument('name')
    rs.add_argument('--key', default=None)
    rs.set_defaults(fn=cmd_restore)
    w = sub.add_parser('wait')
    w.set_defaults(fn=cmd_wait)
    c = sub.add_parser('_copy')
    c.add_argument('rec')
    c.set_defaults(fn=cmd_copy)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == '__main__':
    raise SystemExit(main())

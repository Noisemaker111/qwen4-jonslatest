#!/usr/bin/env python3
"""Unified Colab job runner: allocate+adopt, pack+LF-normalize+upload+launch detached, wait/tail, status, stop.

Usage:
  python colab/job.py allocate <session> --gpu H100 [--high-ram|--no-high-ram] [--no-adopt]
  python colab/job.py pack-run <session> <script> [files...] [--name NAME] [--run-id ID] [--env K=V ...] [--wait]
  python colab/job.py wait <session> [--run-id ID] [--poll 5]
  python colab/job.py status [session] [--tail 15]
  python colab/job.py stop <session> [--job-only]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COLAB_EXE = ROOT / 'tools' / 'venv' / 'Scripts' / 'colab.exe'
VENV_PYTHON = ROOT / 'tools' / 'venv' / 'Scripts' / 'python.exe'
ALLOCATE_JS = HERE / 'allocate_browser.js'
ADOPT_PY = HERE / 'adopt_browser_session.py'
CANONICAL_KLD_CORPUS = ROOT / 'bench' / 'kld_corpus.txt'
CANONICAL_KLD_SHA256 = '57bd512a0efeb29f65499a0a9f16e8edcc365058a9ea515af9f30217336c4f63'
CANONICAL_KLD_BYTES = 68010
DEFAULT_RUNS_JSONL = ROOT / 'bench' / 'runs.jsonl'
if str(ROOT) not in sys.path:  # `python colab/job.py` must still import colab.sync_checkpoint
    sys.path.insert(0, str(ROOT))

EXIT_CAPACITY_UNAVAILABLE = 3
EXIT_HANDOFF_REQUIRED = 4

NOWIN = 0x08000000 if os.name == 'nt' else 0
TEXT_EXTS = {
    '.sh', '.py', '.patch', '.diff', '.txt', '.json', '.jsonl',
    '.md', '.yaml', '.yml', '.cfg', '.ini', '.toml', '.env', '.recipe',
}
_NO_SESSIONS_RE = re.compile(r'\bno(?:\s+active)?\s+sessions?\b', re.I)
_VOLATILE_ENV_KEYS = {'RUN_ID', 'RECIPE_KEY', 'RUN_STATE_PATH', 'RUN_EVENTS_PATH', 'JOB_NAME'}


def _colab_env() -> dict[str, str]:
    env = dict(os.environ)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    return env


def run_colab(args: list[str], *, timeout: int | None = 60, stream: bool = False) -> subprocess.CompletedProcess:
    if not COLAB_EXE.is_file():
        raise FileNotFoundError(f'colab CLI not found: {COLAB_EXE}')
    cmd = [str(COLAB_EXE), *args]
    if stream:
        return subprocess.run(cmd, env=_colab_env(), timeout=timeout)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        env=_colab_env(),
        timeout=timeout,
        creationflags=NOWIN,
    )


def parse_sessions(text: str, *, strict: bool = False) -> list[tuple[str, str]]:
    matches = re.findall(r'^\[(\S+)\].*Hardware:\s*(\S+)', text or '', re.M)
    if matches:
        return matches
    if strict:
        if _NO_SESSIONS_RE.search(text or ''):
            return []
        raise ValueError(f'unrecognized colab sessions output: {(text or "").strip()[:200]!r}')
    return []


def verify_kld_corpus(path: Path = CANONICAL_KLD_CORPUS) -> dict:
    """Verify the pinned canonical KLD corpus exists, has exact byte size, and matches SHA-256 57bd512a..."""
    p = Path(path)
    if not p.is_file():
        raise RuntimeError(
            f'Pinned KLD corpus missing: {p}. Refusing to proceed (never silently generate WikiText-2).'
        )
    data = p.read_bytes()
    actual_bytes = len(data)
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_bytes != CANONICAL_KLD_BYTES or actual_sha != CANONICAL_KLD_SHA256:
        raise RuntimeError(
            f'Pinned KLD corpus mismatch for {p}: got {actual_bytes} bytes sha256={actual_sha}, '
            f'expected {CANONICAL_KLD_BYTES} bytes sha256={CANONICAL_KLD_SHA256}'
        )
    return {'path': str(p), 'bytes': actual_bytes, 'sha256': actual_sha}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_recipe_key(
    script: Path,
    extra_files: list[Path],
    env_map: dict[str, str],
    *,
    kld_sha256: str = CANONICAL_KLD_SHA256,
) -> str:
    """Deterministic 16-char recipe key from script, bundled inputs, pinned KLD corpus, and env overrides."""
    file_entries: list[dict] = []
    for item in [script, *extra_files]:
        if item.is_dir():
            for child in sorted(item.rglob('*')):
                if child.is_file() and '__pycache__' not in child.parts:
                    rel = (Path(item.name) / child.relative_to(item)).as_posix()
                    file_entries.append({'name': rel, 'sha256': _file_sha256(child)})
        elif item.is_file():
            file_entries.append({'name': item.name, 'sha256': _file_sha256(item)})
    stable_env = {k: v for k, v in sorted(env_map.items()) if k not in _VOLATILE_ENV_KEYS}
    payload = {
        'script': script.name,
        'files': sorted(file_entries, key=lambda x: x['name']),
        'kld_corpus_sha256': kld_sha256,
        'env': stable_env,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()[:16]


def make_run_id(job_name: str, recipe_key: str) -> str:
    safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', job_name).strip('_') or 'job'
    ts = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    return f'{safe}-{ts}-{recipe_key[:8]}'


def get_runs_jsonl_path(runs_path: str | Path | None = None) -> Path:
    if runs_path is not None:
        return Path(runs_path)
    env_override = os.environ.get('QWEN4_RUNS_JSONL')
    if env_override:
        return Path(env_override)
    return DEFAULT_RUNS_JSONL


def append_run_record(
    *,
    run_id: str,
    host: str,
    stage: str,
    exit_code: int | None,
    artifact: str | None = None,
    timing_s: float | None = None,
    cu_used: float | None = None,
    outcome: str | None = None,
    job_name: str | None = None,
    recipe_key: str | None = None,
    session: str | None = None,
    hardware: str | None = None,
    extra: dict | None = None,
    runs_path: str | Path | None = None,
) -> dict:
    """Append one structured per-run JSONL record to bench/runs.jsonl (items #22, #27)."""
    target = get_runs_jsonl_path(runs_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    record: dict = {
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'run_id': run_id,
        'job_name': job_name,
        'recipe_key': recipe_key,
        'host': host,
        'session': session,
        'hardware': hardware,
        'stage': stage,
        'exit_code': exit_code,
        'artifact': artifact,
        'timing_s': round(float(timing_s), 3) if timing_s is not None else None,
        'cu_used': round(float(cu_used), 4) if cu_used is not None else None,
        'outcome': outcome,
        'kld_corpus_sha256': CANONICAL_KLD_SHA256,
    }
    if extra:
        for k, v in extra.items():
            if k not in record:
                record[k] = v
    line = json.dumps(record, sort_keys=False) + '\n'
    with open(target, 'a', encoding='utf-8') as f:
        f.write(line)
    return record


def _snapshot_cu_balance(timeout: int = 15) -> float | None:
    try:
        from colab import cu
        out = cu.run('usage', timeout=timeout, check=True)
        bal, _ = cu.parse_usage(out)
        return bal
    except Exception:
        return None


def is_text_file(path: Path) -> bool:
    if path.suffix.lower() in TEXT_EXTS:
        return True
    try:
        sample = path.read_bytes()[:4096]
    except OSError:
        return False
    return b'\x00' not in sample and sample.startswith(b'#!')


def build_bundle_tar_gz(
    script: Path,
    extra_files: list[Path],
    out_tar: Path,
    *,
    kld_corpus: Path | None = CANONICAL_KLD_CORPUS,
) -> list[str]:
    """Pack script + extra files + pinned KLD corpus into a .tar.gz with LF line endings for text/script files.

    Always verifies and bundles the pinned canonical KLD corpus (SHA-256 57bd512a...) as `kld_corpus.txt`
    with exact raw bytes so Colab jobs never fall back to generating WikiText-2.
    """
    kld_info = None
    if kld_corpus is not None:
        kld_info = verify_kld_corpus(kld_corpus)

    packed: list[str] = []
    seen: set[str] = set()
    all_inputs = [script, *extra_files]

    def add_one_file(src: Path, arcname: str, *, preserve_raw: bool = False) -> None:
        arcname = arcname.replace('\\', '/').lstrip('/')
        if arcname in seen:
            return
        seen.add(arcname)
        data = src.read_bytes()
        if not preserve_raw and is_text_file(src):
            data = data.replace(b'\r\n', b'\n')
        info = tarfile.TarInfo(name=arcname)
        info.size = len(data)
        info.mtime = int(time.time())
        info.mode = 0o755 if src.suffix.lower() in ('.sh', '.py') else 0o644
        tf.addfile(info, io.BytesIO(data))
        packed.append(arcname)

    with tarfile.open(out_tar, 'w:gz') as tf:
        for item in all_inputs:
            if not item.exists():
                raise FileNotFoundError(f'Local path not found: {item}')
            if item.is_dir():
                for child in sorted(item.rglob('*')):
                    if child.is_file() and '__pycache__' not in child.parts:
                        rel = Path(item.name) / child.relative_to(item)
                        preserve = child.name == 'kld_corpus.txt'
                        add_one_file(child, str(rel), preserve_raw=preserve)
            else:
                if item.name == 'kld_corpus.txt' and kld_corpus is not None:
                    # Ensure any explicitly passed kld_corpus.txt also passes the pinned SHA-256 check
                    verify_kld_corpus(item)
                    add_one_file(item, 'kld_corpus.txt', preserve_raw=True)
                else:
                    add_one_file(item, item.name)
        if kld_info is not None and 'kld_corpus.txt' not in seen:
            add_one_file(Path(kld_info['path']), 'kld_corpus.txt', preserve_raw=True)
    return packed


def _exec_remote_py(session: str, code: str, *, timeout: int | None = 90,
                    colab_timeout: float = 60.0, stream: bool = False) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile('w', suffix='.py', encoding='utf-8', newline='\n', delete=False) as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)
    try:
        args = ['exec', '-s', session, '--timeout', str(colab_timeout), '-f', str(tmp_path)]
        return run_colab(args, timeout=timeout, stream=stream)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _make_launch_code(*, session: str, run_id: str, job_name: str, recipe_key: str,
                      script_name: str, remote_dir: str, bundle_remote: str,
                      env_map: dict[str, str], files: list[str]) -> str:
    payload = {
        'session': session,
        'run_id': run_id,
        'job_name': job_name,
        'recipe_key': recipe_key,
        'script_name': script_name,
        'remote_dir': remote_dir,
        'bundle_remote': bundle_remote,
        'env_map': env_map,
        'files': files,
    }
    return f"""import json, os, subprocess, sys, tarfile, time
from pathlib import Path

CFG = {json.dumps(payload)}
remote_dir = Path(CFG['remote_dir'])
remote_dir.mkdir(parents=True, exist_ok=True)
logs_dir = remote_dir / 'logs'
logs_dir.mkdir(parents=True, exist_ok=True)

bundle = Path(CFG['bundle_remote'])
with tarfile.open(bundle, 'r:gz') as tf:
    tf.extractall(remote_dir)
try:
    bundle.unlink()
except OSError:
    pass

script_path = remote_dir / CFG['script_name']
if script_path.suffix in ('.sh', '.py'):
    try:
        os.chmod(script_path, 0o755)
    except OSError:
        pass

run_id = CFG['run_id']
job_name = CFG['job_name']
log_path = logs_dir / f'{{run_id}}.log'
exit_path = logs_dir / f'{{run_id}}.exit'
done_path = logs_dir / f'{{run_id}}.done'
state_path = logs_dir / f'{{run_id}}.state.json'
events_path = logs_dir / f'{{run_id}}.events.jsonl'
active_path = Path('/content/active_job.json')
wrapper_path = logs_dir / f'_wrapper_{{run_id}}.py'

for old in (exit_path, done_path):
    try:
        old.unlink()
    except OSError:
        pass

wrapper_src = r'''import json, os, subprocess, sys, time
from pathlib import Path

meta = json.loads(sys.argv[1])
active_path = Path(meta['active_job_path'])
state_path = Path(meta['state_path'])
log_path = Path(meta['log_path'])
exit_path = Path(meta['exit_path'])
done_path = Path(meta['done_path'])
events_path = Path(meta['events_path'])
run_id = meta['run_id']

def _atomic_write(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + f'.tmp.{{os.getpid()}}')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    os.replace(tmp, path)

def _merge_script_updates():
    if state_path.exists():
        try:
            cur = json.loads(state_path.read_text(encoding='utf-8'))
            if cur.get('run_id') == run_id:
                for k in ('stage', 'progress', 'artifact', 'outcome', 'stages'):
                    if k in cur and cur[k] is not None:
                        meta[k] = cur[k]
        except Exception:
            pass

def save_meta():
    meta['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    _atomic_write(state_path, meta)
    should_update_active = True
    if active_path.exists():
        try:
            cur = json.loads(active_path.read_text(encoding='utf-8'))
            if cur.get('run_id') and cur.get('run_id') != run_id:
                should_update_active = False
        except Exception:
            pass
    if should_update_active:
        _atomic_write(active_path, meta)

def append_event(stage, status, exit_code=None):
    ev = {{
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'run_id': run_id,
        'host': 'colab',
        'stage': stage,
        'status': status,
        'exit_code': exit_code,
        'artifact': meta.get('artifact'),
    }}
    with open(events_path, 'a', encoding='utf-8') as ef:
        ef.write(json.dumps(ev) + '\\n')

env = dict(os.environ)
env.update(meta.get('env_map') or {{}})
env['RUN_ID'] = run_id
env['RECIPE_KEY'] = meta['recipe_key']
env['JOB_NAME'] = meta['job_name']
env['RUN_STATE_PATH'] = str(state_path)
env['RUN_EVENTS_PATH'] = str(events_path)
script = meta['remote_script']
if script.endswith('.py'):
    cmd = [sys.executable, '-u', script]
else:
    cmd = ['bash', script]

t0 = time.time()
with open(log_path, 'wb') as logf:
    proc = subprocess.Popen(cmd, cwd=meta['remote_dir'], env=env, stdout=logf, stderr=subprocess.STDOUT)
    meta['pid'] = proc.pid
    meta['wrapper_pid'] = os.getpid()
    meta['status'] = 'running'
    meta['stage'] = 'running'
    save_meta()
    append_event('running', 'running', None)
    rc = proc.wait()

_merge_script_updates()
meta['exit_code'] = rc
meta['timing_s'] = round(time.time() - t0, 3)
meta['status'] = 'done' if rc == 0 else 'failed'
meta['outcome'] = meta.get('outcome') or ('success' if rc == 0 else 'failed')
meta['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
save_meta()
append_event(meta.get('stage') or 'finish', meta['status'], rc)
exit_path.write_text(str(rc) + '\\n', encoding='utf-8')
if rc == 0:
    done_path.write_text(meta['finished_at'] + '\\n', encoding='utf-8')
'''
wrapper_path.write_text(wrapper_src, encoding='utf-8')

meta = {{
    'host': 'colab',
    'session': CFG['session'],
    'run_id': run_id,
    'job_name': job_name,
    'recipe_key': CFG['recipe_key'],
    'script': CFG['script_name'],
    'remote_dir': str(remote_dir),
    'remote_script': str(script_path),
    'log_path': str(log_path),
    'exit_path': str(exit_path),
    'done_path': str(done_path),
    'state_path': str(state_path),
    'events_path': str(events_path),
    'active_job_path': str(active_path),
    'files': CFG['files'],
    'env_keys': sorted(CFG['env_map'].keys()),
    'env_map': CFG['env_map'],
    'status': 'starting',
    'stage': 'starting',
    'progress': None,
    'artifact': None,
    'outcome': None,
    'exit_code': None,
    'timing_s': None,
    'pid': None,
    'wrapper_pid': None,
    'started_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'updated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'finished_at': None,
}}

tmp_state = state_path.with_suffix('.json.tmp')
tmp_state.write_text(json.dumps(meta, indent=2), encoding='utf-8')
os.replace(tmp_state, state_path)
tmp_active = active_path.with_suffix('.json.tmp')
tmp_active.write_text(json.dumps(meta, indent=2), encoding='utf-8')
os.replace(tmp_active, active_path)

with open(os.devnull, 'rb') as devnull_in, open(logs_dir / f'_boot_{{run_id}}.log', 'wb') as boot_log:
    wp = subprocess.Popen(
        [sys.executable, '-u', str(wrapper_path), json.dumps(meta)],
        cwd=str(remote_dir),
        stdin=devnull_in,
        stdout=boot_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

deadline = time.time() + 10.0
while time.time() < deadline:
    try:
        cur = json.loads(state_path.read_text(encoding='utf-8'))
        if cur.get('pid'):
            meta = cur
            break
    except Exception:
        pass
    time.sleep(0.1)

out = {{k: v for k, v in meta.items() if k != 'env_map'}}
out['wrapper_pid'] = out.get('wrapper_pid') or wp.pid
print('ACTIVE_JOB_JSON:' + json.dumps(out), flush=True)
"""


def _make_wait_code(poll_s: float, run_id: str | None = None, remote_dir: str = '/content') -> str:
    return f"""import json, os, sys, time
from pathlib import Path

POLL = {float(poll_s)}
WANT_RUN_ID = {json.dumps(run_id)}
REMOTE_DIR = Path({json.dumps(remote_dir)})

if WANT_RUN_ID:
    state_path = REMOTE_DIR / 'logs' / f'{{WANT_RUN_ID}}.state.json'
    if not state_path.exists():
        print(f'ERROR: {{state_path}} not found on remote VM', file=sys.stderr, flush=True)
        raise SystemExit(2)
else:
    state_path = Path('/content/active_job.json')
    if not state_path.exists():
        print('ERROR: /content/active_job.json not found on remote VM', file=sys.stderr, flush=True)
        raise SystemExit(2)

meta = json.loads(state_path.read_text(encoding='utf-8'))
if meta.get('state_path') and Path(meta['state_path']).exists():
    state_path = Path(meta['state_path'])
    meta = json.loads(state_path.read_text(encoding='utf-8'))

log_path = Path(meta['log_path'])
exit_path = Path(meta['exit_path'])
pid = meta.get('pid')
wrapper_pid = meta.get('wrapper_pid')
print(f"[wait] run_id={{meta.get('run_id')}} job={{meta.get('job_name')}} pid={{pid}} log={{log_path}}", flush=True)

offset = 0

def drain():
    global offset
    if not log_path.exists():
        return
    try:
        size = log_path.stat().st_size
        if size > offset:
            with open(log_path, 'rb') as f:
                f.seek(offset)
                chunk = f.read(size - offset)
            offset = size
            sys.stdout.write(chunk.decode('utf-8', errors='replace'))
            sys.stdout.flush()
    except OSError:
        pass

def emit_final(rc):
    try:
        cur = json.loads(state_path.read_text(encoding='utf-8'))
        cur.pop('env_map', None)
    except Exception:
        cur = {{'run_id': meta.get('run_id'), 'job_name': meta.get('job_name'), 'exit_code': rc}}
    cur['exit_code'] = rc
    print('\\nWAIT_RESULT_JSON:' + json.dumps(cur), flush=True)

while True:
    drain()
    if exit_path.exists():
        drain()
        rc_txt = exit_path.read_text(encoding='utf-8', errors='ignore').strip()
        rc = int(rc_txt) if rc_txt.lstrip('-').isdigit() else 1
        print(f"\\n[wait] run_id={{meta.get('run_id')}} job={{meta.get('job_name')}} finished exit_code={{rc}}", flush=True)
        emit_final(rc)
        raise SystemExit(rc)
    try:
        cur = json.loads(state_path.read_text(encoding='utf-8'))
        pid = cur.get('pid') or pid
        wrapper_pid = cur.get('wrapper_pid') or wrapper_pid
        if cur.get('status') in ('done', 'failed', 'stopped') and cur.get('exit_code') is not None:
            drain()
            rc = int(cur['exit_code'])
            print(f"\\n[wait] run_id={{cur.get('run_id')}} job={{cur.get('job_name')}} status={{cur.get('status')}} exit_code={{rc}}", flush=True)
            emit_final(rc)
            raise SystemExit(rc)
    except Exception:
        pass
    alive = False
    for p in (pid, wrapper_pid):
        if p and Path(f'/proc/{{p}}').exists():
            alive = True
            break
    if not alive and pid:
        time.sleep(0.5)
        drain()
        if exit_path.exists():
            rc_txt = exit_path.read_text(encoding='utf-8', errors='ignore').strip()
            rc = int(rc_txt) if rc_txt.lstrip('-').isdigit() else 1
            print(f"\\n[wait] run_id={{meta.get('run_id')}} job={{meta.get('job_name')}} finished exit_code={{rc}}", flush=True)
            emit_final(rc)
            raise SystemExit(rc)
        print(f"\\n[wait] ERROR: process pid={{pid}} exited without exit_path", file=sys.stderr, flush=True)
        emit_final(1)
        raise SystemExit(1)
    time.sleep(POLL)
"""


def _make_status_code(tail_lines: int) -> str:
    return f"""import json, os, shutil, subprocess, time
from pathlib import Path

TAIL = {int(tail_lines)}
res = {{
    'active_job': None,
    'alive': False,
    'gpu': None,
    'disk_free_gb': None,
    'log_name': None,
    'log_tail': [],
    'logs': [],
}}

def read_tail(path: Path, n: int, max_chars: int = 240):
    if n <= 0 or not path.is_file():
        return []
    chunk_size = 8192
    data = b''
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
            while pos > 0 and data.count(b'\\n') <= n:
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

try:
    du = shutil.disk_usage('/content')
    res['disk_free_gb'] = round(du.free / (1024**3), 2)
except OSError:
    pass

try:
    r = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu',
         '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=5,
    )
    if r.returncode == 0 and r.stdout.strip():
        parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(',')]
        if len(parts) >= 5:
            res['gpu'] = {{
                'name': parts[0],
                'util_pct': int(parts[1]) if parts[1].isdigit() else parts[1],
                'vram_used_mib': int(parts[2]) if parts[2].isdigit() else parts[2],
                'vram_total_mib': int(parts[3]) if parts[3].isdigit() else parts[3],
                'temp_c': int(parts[4]) if parts[4].isdigit() else parts[4],
            }}
except Exception:
    pass

active_path = Path('/content/active_job.json')
active_log = None
if active_path.exists():
    try:
        meta = json.loads(active_path.read_text(encoding='utf-8'))
        meta.pop('env_map', None)
        res['active_job'] = meta
        pid = meta.get('pid')
        res['alive'] = bool(pid and Path(f'/proc/{{pid}}').exists())
        if meta.get('log_path') and Path(meta['log_path']).exists():
            active_log = Path(meta['log_path'])
    except Exception as exc:
        res['active_job_error'] = str(exc)

logs_dir = Path('/content/logs')
if logs_dir.is_dir():
    entries = sorted(
        (p for p in logs_dir.glob('*.log') if not p.name.startswith('_boot_')),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    res['logs'] = [{{'name': p.name, 'bytes': p.stat().st_size}} for p in entries[:10]]
    if active_log is None and entries:
        active_log = entries[0]

if active_log is not None and active_log.exists():
    res['log_name'] = active_log.name
    res['log_tail'] = read_tail(active_log, TAIL)

print('STATUS_JSON:' + json.dumps(res), flush=True)
"""


def _make_kill_job_code() -> str:
    return """import json, os, signal, time
from pathlib import Path

active_path = Path('/content/active_job.json')
if not active_path.exists():
    print('STOP_JSON:' + json.dumps({'ok': False, 'error': 'no active_job.json'}))
    raise SystemExit(0)

meta = json.loads(active_path.read_text(encoding='utf-8'))
killed = []
for key in ('wrapper_pid', 'pid'):
    p = meta.get(key)
    if p and Path(f'/proc/{p}').exists():
        try:
            os.killpg(os.getpgid(p), signal.SIGTERM)
        except Exception:
            try:
                os.kill(p, signal.SIGTERM)
            except Exception:
                pass
        killed.append(p)
time.sleep(1.0)
for p in killed:
    if Path(f'/proc/{p}').exists():
        try:
            os.kill(p, signal.SIGKILL)
        except Exception:
            pass
meta['status'] = 'stopped'
meta['outcome'] = 'stopped'
meta['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
active_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
if meta.get('state_path'):
    try:
        Path(meta['state_path']).write_text(json.dumps(meta, indent=2), encoding='utf-8')
    except OSError:
        pass
print('STOP_JSON:' + json.dumps({'ok': True, 'run_id': meta.get('run_id'), 'killed_pids': killed}))
"""


def _extract_marked_json(output: str, marker: str) -> dict | None:
    for line in (output or '').splitlines():
        if marker in line:
            raw = line.split(marker, 1)[1].strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                pass
    return None


def _extract_last_json_object(text: str) -> dict | None:
    """Parse the JSON object returned by `browse execute` (which prefixes metadata lines like `tab: ...`)."""
    raw = (text or '').strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    last_obj = None
    idx = 0
    n = len(raw)
    while idx < n:
        if raw[idx] != '{':
            idx += 1
            continue
        try:
            obj, end = decoder.raw_decode(raw, idx)
            if isinstance(obj, dict):
                last_obj = obj
            idx = max(end, idx + 1)
        except json.JSONDecodeError:
            idx += 1
    return last_obj


def build_allocator_script(
    *,
    gpu: str,
    high_ram: bool | None = None,
    notebook_url: str | None = None,
    close_tab: bool = False,
    allocator_js: Path = ALLOCATE_JS,
) -> str:
    """Build parameterized JavaScript for `browse execute --file -` from colab/allocate_browser.js."""
    if not allocator_js.is_file():
        raise FileNotFoundError(f'Browser allocator script not found: {allocator_js}')
    header = (
        f'const __TARGET_GPU__ = {json.dumps(gpu.strip().upper())};\n'
        f'const __HIGH_RAM__ = {json.dumps(high_ram)};\n'
        f'const __NOTEBOOK_URL__ = {json.dumps(notebook_url)};\n'
        f'const __CLOSE_TAB__ = {json.dumps(bool(close_tab))};\n'
    )
    return header + allocator_js.read_text(encoding='utf-8')


def _hardware_matches_requested(requested_gpu: str, gpu_name: str, vram_total_mib: int | None = None) -> bool:
    req = requested_gpu.strip().upper()
    if req == 'CPU':
        return True
    name_up = (gpu_name or '').upper()
    if req in name_up:
        return True
    # GCP/Colab G4 exposes NVIDIA RTX PRO 6000 Blackwell Server Edition (~96 GiB VRAM)
    if req == 'G4' and ('RTX PRO 6000' in name_up or 'BLACKWELL' in name_up or (vram_total_mib or 0) >= 90000):
        return True
    return False


def _try_cli_allocate(session: str, gpu: str, high_ram: bool | None, timeout: int = 120) -> dict:
    """Try CLI-backed `colab start` first (immune to Chrome tab idle/close disconnects).

    Sets `COLAB_CLI_ASSIGN_RETRIES=0` so pool-capacity 503s fail fast (~2s) instead of
    silently retrying 30s x 6 (~3 min per GPU tier in a cascade).
    """
    g = gpu.strip().upper()
    cmd = ['start', '--session', session]
    if g in ('T4', 'L4', 'G4', 'A100', 'H100'):
        cmd.extend(['--gpu', g])
    elif g in ('V5E1', 'V6E1'):
        cmd.extend(['--tpu', g])
    elif g != 'CPU':
        return {'ok': False, 'status': 'unsupported_cli_gpu', 'message': f'CLI start does not accept {g}'}
    if high_ram is True and g in ('CPU', 'T4', 'A100', 'H100', 'G4'):
        cmd.append('--high-mem')
    prev_retries = os.environ.get('COLAB_CLI_ASSIGN_RETRIES')
    os.environ['COLAB_CLI_ASSIGN_RETRIES'] = '0'
    try:
        res = run_colab(cmd, timeout=max(30, min(timeout, 90)))
    except subprocess.TimeoutExpired:
        return {'ok': False, 'status': 'cli_timeout', 'message': f'colab start timed out for {g}'}
    except Exception as exc:
        return {'ok': False, 'status': 'cli_error', 'message': str(exc)}
    finally:
        if prev_retries is None:
            os.environ.pop('COLAB_CLI_ASSIGN_RETRIES', None)
        else:
            os.environ['COLAB_CLI_ASSIGN_RETRIES'] = prev_retries
    combined = ((res.stdout or '') + '\n' + (res.stderr or '')).strip()
    if res.returncode == 0:
        return {'ok': True, 'status': 'allocated', 'transport': 'cli', 'output': combined[:400]}
    low = combined.lower()
    if any(tok in low for tok in ('unavailable', 'capacity', 'quota', '503', 'cannot currently connect')):
        return {'ok': False, 'status': 'capacity_unavailable', 'transport': 'cli', 'message': combined[:400]}
    return {'ok': False, 'status': 'cli_failed', 'transport': 'cli', 'message': combined[:400]}


def _expand_gpu_cascade(gpu_spec: str) -> list[str]:
    """Expand `--gpu auto` or comma-separated GPU cascade (fastest first: H100 -> A100 -> G4 -> L4)."""
    spec = (gpu_spec or 'H100').strip().upper()
    if spec == 'AUTO':
        return ['H100', 'A100', 'G4', 'L4']
    return [g.strip() for g in spec.split(',') if g.strip()]


def _normalize_msys_posix_path(val: str) -> str:
    """Undo Git Bash / MSYS2 auto-conversion of remote Linux paths (e.g. C:/Program Files/Git/content/... -> /content/...)."""
    if not val:
        return val
    m = re.match(r'^[A-Za-z]:[/\\]Program Files[/\\]Git(/(?:content|srv|tmp|usr|root|opt|var|home|etc)(?:/.*)?)$', val.replace('\\', '/'), re.I)
    if m:
        return m.group(1)
    return val


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == 'nt':
        try:
            import psutil
            return psutil.pid_exists(pid)
        except Exception:
            pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class _BrowserAllocLock:
    """Serialize OpenCode Browse Colab tab allocations so two threads never hijack each other's Chrome tab."""

    def __init__(self, path: Path = HERE / '.browser_alloc.lock', wait_s: float = 180.0):
        self.path = path
        self.wait_s = wait_s
        self.acquired = False

    def __enter__(self):
        deadline = time.time() + self.wait_s
        while True:
            try:
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, json.dumps({'pid': os.getpid(), 'ts': time.time()}).encode('utf-8'))
                finally:
                    os.close(fd)
                self.acquired = True
                return self
            except FileExistsError:
                stale = False
                try:
                    info = json.loads(self.path.read_text(encoding='utf-8'))
                    holder_pid = int(info.get('pid') or 0)
                    age = time.time() - float(info.get('ts') or 0)
                    if not _pid_alive(holder_pid) or age > 300:
                        stale = True
                except Exception:
                    stale = True
                if stale:
                    try:
                        self.path.unlink()
                    except OSError:
                        pass
                    continue
                if time.time() >= deadline:
                    raise TimeoutError(f'Timed out waiting for browser allocator lock {self.path}')
                time.sleep(1.0)

    def __exit__(self, *_exc):
        if self.acquired:
            try:
                self.path.unlink()
            except OSError:
                pass
            self.acquired = False


def _try_adopt_existing_or_orphan(
    session: str,
    gpu_candidates: list[str],
    *,
    no_adopt: bool = False,
) -> dict | None:
    """Reuse an already-live matching session or auto-adopt an unnamed [?] Colab runtime so nothing orphans or hangs."""
    try:
        s_res = run_colab(['sessions'], timeout=20)
    except Exception:
        return None
    if s_res.returncode != 0:
        return None
    live = parse_sessions((s_res.stdout or '') + '\n' + (s_res.stderr or ''), strict=False)
    if not live:
        return None

    cand_upper = [g.strip().upper() for g in gpu_candidates]

    # 1. Exact session name already live and matching a requested GPU
    for name, hw in live:
        if name == session and any(_hardware_matches_requested(c, hw) for c in cand_upper):
            st = query_session_status(session, tail_lines=5, timeout=30)
            gpu_info = st.get('gpu') or {}
            gpu_name = str(gpu_info.get('name') or hw)
            vram_mib = gpu_info.get('vram_total_mib') if isinstance(gpu_info.get('vram_total_mib'), int) else None
            matched_cand = next((c for c in cand_upper if _hardware_matches_requested(c, gpu_name, vram_mib)), None)
            if st.get('ok') and matched_cand:
                return {
                    'ok': True,
                    'status': 'allocated',
                    'transport': 'existing',
                    'session': session,
                    'requested_gpu': matched_cand,
                    'detected_hardware': gpu_name,
                    'verified_status': st,
                }

    # 2. Unnamed/orphaned [?] runtime matching a requested GPU — adopt it instead of leaking or spawning a duplicate
    if no_adopt:
        return None
    for name, hw in live:
        if name != '?':
            continue
        matched_cand = next((c for c in cand_upper if _hardware_matches_requested(c, hw)), None)
        if not matched_cand:
            continue
        adopt_py = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
        try:
            ad = subprocess.run(
                [adopt_py, str(ADOPT_PY), session, matched_cand],
                capture_output=True, text=True, encoding='utf-8',
                errors='replace', timeout=45, creationflags=NOWIN, env=_colab_env(),
            )
        except Exception:
            continue
        if ad.returncode != 0:
            continue
        st = query_session_status(session, tail_lines=5, timeout=30)
        gpu_info = st.get('gpu') or {}
        gpu_name = str(gpu_info.get('name') or hw)
        vram_mib = gpu_info.get('vram_total_mib') if isinstance(gpu_info.get('vram_total_mib'), int) else None
        if st.get('ok') and _hardware_matches_requested(matched_cand, gpu_name, vram_mib):
            return {
                'ok': True,
                'status': 'allocated',
                'transport': 'adopted_orphan',
                'session': session,
                'requested_gpu': matched_cand,
                'detected_hardware': gpu_name,
                'verified_status': st,
                'adopt': {'ok': True, 'returncode': 0, 'output': ((ad.stdout or '') + (ad.stderr or '')).strip()},
            }
    return None


def cmd_allocate(args: argparse.Namespace) -> int:
    """Allocate a Colab GPU (reuse/adopt existing or [?] orphan first, then CLI `colab start`, then locked browser fallback)."""
    t0 = time.time()
    gpu_candidates = _expand_gpu_cascade(args.gpu)
    gpu = gpu_candidates[0]
    run_id = args.run_id or make_run_id(f'alloc_{args.session}_{gpu.lower()}', hashlib.sha256(f'{args.session}:{args.gpu}'.encode()).hexdigest()[:16])
    cu_start = _snapshot_cu_balance()

    def _finish_alloc(out: dict) -> int:
        out['run_id'] = run_id
        out['session'] = args.session
        cu_end = _snapshot_cu_balance()
        cu_used = max(0.0, cu_start - cu_end) if (cu_start is not None and cu_end is not None) else None
        append_run_record(
            run_id=run_id, host='colab', stage='allocate', exit_code=0,
            artifact=args.session, timing_s=time.time() - t0, cu_used=cu_used,
            outcome='allocated', session=args.session,
            hardware=out.get('detected_hardware') or out.get('requested_gpu') or gpu,
            extra={'transport': out.get('transport', 'unknown'), 'cascade': gpu_candidates},
        )
        print(json.dumps(out, indent=2))
        return 0

    # Fast-path: reuse already-live session or adopt an orphaned [?] runtime matching the requested GPU
    recovered = _try_adopt_existing_or_orphan(args.session, gpu_candidates, no_adopt=args.no_adopt)
    if recovered:
        return _finish_alloc(recovered)

    if not getattr(args, 'browser', False):
        last_cli_alloc: dict = {}
        # --retry-minutes: Colab answers 503 when a tier is full; rerun the whole cascade every 2 min until one frees
        deadline = t0 + 60 * max(0, getattr(args, 'retry_minutes', 0) or 0)
        rounds = 0
        while rounds == 0 or (last_cli_alloc.get('status') == 'capacity_unavailable' and time.time() < deadline):
            if rounds:
                print(f'[allocate] {",".join(gpu_candidates)} at capacity (round {rounds}); retrying in 120 s',
                      file=sys.stderr, flush=True)
                time.sleep(min(120.0, max(0.0, deadline - time.time())))
            rounds += 1
            for cand_gpu in gpu_candidates:
                cli_alloc = _try_cli_allocate(args.session, cand_gpu, args.high_ram, timeout=args.timeout)
                last_cli_alloc = cli_alloc
                if cli_alloc.get('ok'):
                    st = query_session_status(args.session, tail_lines=5, timeout=30)
                    gpu_info = st.get('gpu') or {}
                    gpu_name = str(gpu_info.get('name') or '')
                    vram_mib = gpu_info.get('vram_total_mib') if isinstance(gpu_info.get('vram_total_mib'), int) else None
                    if st.get('ok') and _hardware_matches_requested(cand_gpu, gpu_name, vram_mib):
                        return _finish_alloc({
                            'ok': True,
                            'status': 'allocated',
                            'transport': 'cli',
                            'requested_gpu': cand_gpu,
                            'detected_hardware': gpu_name or cand_gpu,
                            'verified_status': st,
                        })
                elif cli_alloc.get('status') in ('cli_timeout', 'cli_failed'):
                    # CLI start may have allocated the backend VM right before timing out — adopt it before falling back!
                    recovered = _try_adopt_existing_or_orphan(args.session, [cand_gpu], no_adopt=args.no_adopt)
                    if recovered:
                        return _finish_alloc(recovered)
        if last_cli_alloc.get('status') == 'capacity_unavailable' and getattr(args, 'cli_only', False):
            last_cli_alloc.update({'run_id': run_id, 'session': args.session, 'requested_gpu': args.gpu})
            append_run_record(
                run_id=run_id, host='colab', stage='allocate', exit_code=EXIT_CAPACITY_UNAVAILABLE,
                timing_s=time.time() - t0, outcome='capacity_unavailable', session=args.session,
                hardware=args.gpu, extra={'transport': 'cli', 'message': last_cli_alloc.get('message')},
            )
            print(json.dumps(last_cli_alloc, indent=2))
            return EXIT_CAPACITY_UNAVAILABLE

    browse_exe = shutil.which('browse')
    if not browse_exe:
        res = {
            'ok': False,
            'status': 'error',
            'run_id': run_id,
            'session': args.session,
            'requested_gpu': gpu,
            'error': 'browse CLI not found in PATH',
        }
        append_run_record(
            run_id=run_id, host='colab', stage='allocate', exit_code=1,
            timing_s=time.time() - t0, outcome='error', session=args.session,
            hardware=gpu, extra={'error': res['error']},
        )
        print(json.dumps(res, indent=2))
        return 1

    script_src = build_allocator_script(
        gpu=gpu,
        high_ram=args.high_ram,
        notebook_url=args.notebook_url,
        close_tab=args.close_tab,
    )
    browser_timeout_s = max(60, min(int(args.timeout), 150))
    cmd = [browse_exe, 'execute', '--timeoutMs', str(browser_timeout_s * 1000), '--file', '-']
    if args.tab:
        cmd.extend(['--tab', str(args.tab)])
    try:
        with _BrowserAllocLock():
            # Re-check right after acquiring lock in case a concurrent run just spawned/adopted one
            recovered = _try_adopt_existing_or_orphan(args.session, gpu_candidates, no_adopt=args.no_adopt)
            if recovered:
                return _finish_alloc(recovered)
            proc = subprocess.run(
                cmd,
                input=script_src,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=browser_timeout_s + 15,
                creationflags=NOWIN,
            )
    except (subprocess.TimeoutExpired, TimeoutError) as exc:
        # Even if Chrome timed out waiting for the toolbar badge, Google may have already allocated the runtime!
        recovered = _try_adopt_existing_or_orphan(args.session, gpu_candidates, no_adopt=args.no_adopt)
        if recovered:
            return _finish_alloc(recovered)
        res = {
            'ok': False, 'status': 'error', 'run_id': run_id, 'session': args.session,
            'requested_gpu': gpu, 'error': f'browse execute timed out after {browser_timeout_s}s ({exc})',
        }
        append_run_record(
            run_id=run_id, host='colab', stage='allocate', exit_code=1,
            timing_s=time.time() - t0, outcome='timeout', session=args.session,
            hardware=gpu, extra={'error': res['error']},
        )
        print(json.dumps(res, indent=2))
        return 1

    combined = (proc.stdout or '') + '\n' + (proc.stderr or '')
    alloc = _extract_last_json_object(combined) or {
        'ok': False,
        'status': 'error',
        'requested_gpu': gpu,
        'message': combined.strip()[:400] or f'browse exited {proc.returncode}',
    }
    alloc['run_id'] = run_id
    alloc['session'] = args.session
    status = alloc.get('status') or ('allocated' if alloc.get('ok') else 'error')

    if status == 'capacity_unavailable':
        append_run_record(
            run_id=run_id, host='colab', stage='allocate', exit_code=EXIT_CAPACITY_UNAVAILABLE,
            timing_s=time.time() - t0, outcome='capacity_unavailable', session=args.session,
            hardware=gpu, extra={'message': alloc.get('message')},
        )
        print(json.dumps(alloc, indent=2))
        return EXIT_CAPACITY_UNAVAILABLE

    if status == 'handoff_required':
        append_run_record(
            run_id=run_id, host='colab', stage='allocate', exit_code=EXIT_HANDOFF_REQUIRED,
            timing_s=time.time() - t0, outcome='handoff_required', session=args.session,
            hardware=gpu, extra={'message': alloc.get('message')},
        )
        print(json.dumps(alloc, indent=2))
        return EXIT_HANDOFF_REQUIRED

    if not alloc.get('ok'):
        recovered = _try_adopt_existing_or_orphan(args.session, gpu_candidates, no_adopt=args.no_adopt)
        if recovered:
            return _finish_alloc(recovered)
        append_run_record(
            run_id=run_id, host='colab', stage='allocate', exit_code=1,
            timing_s=time.time() - t0, outcome='error', session=args.session,
            hardware=gpu, extra={'message': alloc.get('message')},
        )
        print(json.dumps(alloc, indent=2))
        return 1

    if not args.no_adopt:
        adopt_py = str(VENV_PYTHON) if VENV_PYTHON.is_file() else sys.executable
        adopt_cmd = [adopt_py, str(ADOPT_PY), args.session, gpu]
        ad = subprocess.run(
            adopt_cmd, capture_output=True, text=True, encoding='utf-8',
            errors='replace', timeout=60, creationflags=NOWIN, env=_colab_env(),
        )
        adopt_out = ((ad.stdout or '') + (ad.stderr or '')).strip()
        alloc['adopt'] = {'ok': ad.returncode == 0, 'returncode': ad.returncode, 'output': adopt_out}
        if ad.returncode != 0:
            alloc['ok'] = False
            alloc['status'] = 'adopt_failed'
            append_run_record(
                run_id=run_id, host='colab', stage='adopt', exit_code=ad.returncode or 1,
                timing_s=time.time() - t0, outcome='adopt_failed', session=args.session,
                hardware=gpu, extra={'adopt_output': adopt_out[:300]},
            )
            print(json.dumps(alloc, indent=2))
            return ad.returncode or 1

        st = query_session_status(args.session, tail_lines=5, timeout=30)
        alloc['verified_status'] = st
        gpu_info = st.get('gpu') or {}
        gpu_name = str(gpu_info.get('name') or '')
        vram_mib = gpu_info.get('vram_total_mib') if isinstance(gpu_info.get('vram_total_mib'), int) else None
        if not st.get('ok') or not _hardware_matches_requested(gpu, gpu_name, vram_mib):
            alloc['ok'] = False
            alloc['status'] = 'hardware_mismatch'
            append_run_record(
                run_id=run_id, host='colab', stage='verify_hardware', exit_code=1,
                timing_s=time.time() - t0, outcome='hardware_mismatch', session=args.session,
                hardware=gpu_name or gpu, extra={'requested_gpu': gpu},
            )
            print(json.dumps(alloc, indent=2))
            return 1
        alloc['detected_hardware'] = gpu_name or alloc.get('detected_hardware')

    cu_end = _snapshot_cu_balance()
    cu_used = max(0.0, cu_start - cu_end) if (cu_start is not None and cu_end is not None) else None
    append_run_record(
        run_id=run_id, host='colab', stage='allocate', exit_code=0,
        artifact=args.session, timing_s=time.time() - t0, cu_used=cu_used,
        outcome='allocated', session=args.session, hardware=alloc.get('detected_hardware') or gpu,
    )
    print(json.dumps(alloc, indent=2))
    return 0


def cmd_pack_run(args: argparse.Namespace) -> int:
    t0 = time.time()
    script = Path(args.script).resolve()
    extra = [Path(p).resolve() for p in args.files]
    # Every job can checkpoint milestones off the VM (colab/milestone.py); bundle it unconditionally.
    for helper in (HERE / 'milestone.py', HERE / 'stage_util.py', HERE / 'lib_job.sh', HERE / 'prebuilt.py'):
        if helper.is_file() and helper not in extra:
            extra.append(helper)
    job_name = args.name or re.sub(r'[^A-Za-z0-9_.-]+', '_', script.stem)

    # Pin and verify canonical KLD corpus before touching remote runtime (item #4)
    try:
        kld_info = verify_kld_corpus(CANONICAL_KLD_CORPUS)
    except RuntimeError as exc:
        print(json.dumps({'ok': False, 'step': 'verify_kld_corpus', 'error': str(exc)}, indent=2))
        return 1

    args.remote_dir = _normalize_msys_posix_path(args.remote_dir)
    env_map: dict[str, str] = {}
    for item in args.env or []:
        if '=' not in item:
            print(f'ERROR: --env expects KEY=VALUE, got {item!r}', file=sys.stderr)
            return 2
        k, v = item.split('=', 1)
        norm_v = _normalize_msys_posix_path(v)
        if norm_v != v:
            print(f'[pack-run] normalized MSYS2-mangled path for {k}: {v!r} -> {norm_v!r}', file=sys.stderr, flush=True)
        env_map[k] = norm_v

    recipe_key = compute_recipe_key(script, extra, env_map, kld_sha256=kld_info['sha256'])
    run_id = args.run_id or make_run_id(job_name, recipe_key)
    env_map['RUN_ID'] = run_id
    env_map['RECIPE_KEY'] = recipe_key
    env_map['JOB_NAME'] = job_name
    env_map['KLD_CORPUS_SHA256'] = kld_info['sha256']
    env_map['KLD_CORPUS_BYTES'] = str(kld_info['bytes'])

    cu_start = _snapshot_cu_balance()

    if getattr(args, 'drive', True):
        from colab.sync_checkpoint import mount_drive
        mres = mount_drive(args.session)
        if not mres.get('ok'):
            print(f"[pack-run] WARNING: Drive not mounted on {args.session}; milestones stay on VM disk only: "
                  f"{(mres.get('output') or '')[-200:]}", file=sys.stderr, flush=True)

    with tempfile.NamedTemporaryFile(suffix='.tar.gz', delete=False) as tmp:
        tar_path = Path(tmp.name)

    try:
        packed = build_bundle_tar_gz(script, extra, tar_path, kld_corpus=CANONICAL_KLD_CORPUS)
        size_kb = tar_path.stat().st_size / 1024.0
        remote_bundle = f'{args.remote_dir.rstrip("/")}/_bundle_{run_id}.tar.gz'
        up = run_colab(['upload', '-s', args.session, str(tar_path), remote_bundle], timeout=180)
        if up.returncode != 0:
            err_out = (up.stdout + up.stderr).strip()
            append_run_record(
                run_id=run_id, host='colab', stage='upload', exit_code=up.returncode or 1,
                timing_s=time.time() - t0, outcome='upload_failed',
                job_name=job_name, recipe_key=recipe_key, session=args.session,
                extra={'output': err_out[:300]},
            )
            print(json.dumps({
                'ok': False, 'step': 'upload', 'run_id': run_id, 'recipe_key': recipe_key,
                'returncode': up.returncode, 'output': err_out,
            }, indent=2))
            return up.returncode or 1

        launch_code = _make_launch_code(
            session=args.session,
            run_id=run_id,
            job_name=job_name,
            recipe_key=recipe_key,
            script_name=script.name,
            remote_dir=args.remote_dir,
            bundle_remote=remote_bundle,
            env_map=env_map,
            files=packed,
        )
        ex = _exec_remote_py(args.session, launch_code, timeout=120, colab_timeout=90.0)
        out = (ex.stdout or '') + (ex.stderr or '')
        meta = _extract_marked_json(out, 'ACTIVE_JOB_JSON:')
        if ex.returncode != 0 or meta is None:
            append_run_record(
                run_id=run_id, host='colab', stage='launch', exit_code=ex.returncode or 1,
                timing_s=time.time() - t0, outcome='launch_failed',
                job_name=job_name, recipe_key=recipe_key, session=args.session,
                extra={'output': out.strip()[:300]},
            )
            print(json.dumps({
                'ok': False, 'step': 'launch', 'run_id': run_id, 'recipe_key': recipe_key,
                'returncode': ex.returncode, 'output': out.strip(),
            }, indent=2))
            return ex.returncode or 1

        meta['ok'] = True
        meta['bundle_kb'] = round(size_kb, 1)
        meta['kld_corpus_sha256'] = kld_info['sha256']
        append_run_record(
            run_id=run_id, host='colab', stage='launch', exit_code=0,
            artifact=meta.get('log_path'), timing_s=time.time() - t0,
            outcome='launched', job_name=job_name, recipe_key=recipe_key,
            session=args.session,
        )
        print(json.dumps(meta, indent=2), flush=True)
    finally:
        try:
            tar_path.unlink(missing_ok=True)
        except OSError:
            pass

    if args.wait:
        wait_args = argparse.Namespace(
            session=args.session,
            poll=args.poll,
            run_id=run_id,
            remote_dir=args.remote_dir,
            _cu_start=cu_start,
            _t0=t0,
            _job_name=job_name,
            _recipe_key=recipe_key,
        )
        return cmd_wait(wait_args)
    return 0


def _acquire_wait_lock(session: str) -> Path:
    """Ensure only one local `colab/job.py wait` holds the Jupyter kernel for a session at a time."""
    safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', session) or 'default'
    lock_path = HERE / f'.wait_{safe}.pid'
    if lock_path.is_file():
        try:
            old_pid = int(lock_path.read_text(encoding='utf-8').strip())
            if old_pid > 0 and old_pid != os.getpid():
                if os.name == 'nt':
                    subprocess.run(
                        ['taskkill', '/PID', str(old_pid), '/T', '/F'],
                        capture_output=True, timeout=10, creationflags=NOWIN,
                    )
                else:
                    import signal as _sig
                    os.kill(old_pid, _sig.SIGTERM)
        except Exception:
            pass
    try:
        lock_path.write_text(str(os.getpid()), encoding='utf-8')
    except OSError:
        pass
    return lock_path


def _release_wait_lock(lock_path: Path) -> None:
    try:
        if lock_path.is_file() and lock_path.read_text(encoding='utf-8').strip() == str(os.getpid()):
            lock_path.unlink(missing_ok=True)
    except OSError:
        pass


def _send_kernel_keepalive(session: str, timeout: int = 20) -> bool:
    """Send a tiny 1-line kernel ping (`colab exec -f`) so Colab's idle-reaper never reclaims a VM running a detached job.

    Never raises and never blocks long; uses a short timeout so a transient blip cannot fail or hang wait.
    """
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix='colab_ka_', suffix='.py', mode='w', encoding='utf-8', delete=False) as tf:
            tf.write('print("keepalive")\n')
            tmp_path = Path(tf.name)
        res = run_colab(['exec', '-s', session, '--timeout', str(min(15, timeout)), '-f', str(tmp_path)], timeout=timeout)
        return res.returncode == 0
    except Exception:
        return False
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _session_listed(session: str) -> bool | None:
    """True/False when `colab sessions` answers whether `session` is live; None when the CLI itself cannot answer."""
    try:
        res = run_colab(['sessions'], timeout=25)
    except Exception:
        return None
    if res.returncode != 0:
        return None
    text = (res.stdout or '') + '\n' + (res.stderr or '')
    try:
        live = parse_sessions(text, strict=True)
    except ValueError:
        return None
    return any(name == session for name, _hw in live)


def _print_failure_tail(session: str, st: dict, lines: int = 40) -> None:
    """The job's own last log lines, so a failed wait shows the real error instead of only `exited rc=1`."""
    aj = (st or {}).get('active_job') or {}
    log_path = aj.get('log_path')
    tail: list[str] = []
    if isinstance(log_path, str) and log_path.startswith('/content/'):
        raw = _download_small_text(session, log_path, timeout=25)
        if raw is not None:
            tail = raw.splitlines()[-lines:]
    if not tail:
        tail = list((st or {}).get('log_tail') or [])
    print(f"[wait:{session}] FAILED at stage={aj.get('stage') or '?'} ({aj.get('progress') or 'no progress text'}); "
          f"last {len(tail)} log lines of {log_path or 'the job log'}:", flush=True)
    for line in tail:
        print(f"  | {line}", flush=True)


def _wait_via_file_api(
    session: str,
    *,
    poll_s: int = 15,
    run_id: str | None = None,
    remote_dir: str = '/content',
    max_consecutive_errors: int = 6,
    keepalive_interval_s: float = 300.0,
    max_silence_s: float = 900.0,
) -> tuple[int, dict]:
    """Wait for a detached Colab job via stateless File-API polls with periodic kernel keepalive.

    Eliminates four stall/reclaim failure classes at the root:
      - Infinite `colab exec --timeout 0` half-open TCP hangs
      - `colab_cli` calling `state.prune_session()` on a transient WebSocket drop
      - Jupyter kernel lockups during multi-hour runs
      - Google Colab idle-reaper reclaiming VMs whose detached subprocess is busy while the kernel is quiet
    """
    poll_s = max(5, int(poll_s))
    consecutive_errors = 0
    last_line = ''
    last_stage = ''
    last_heartbeat = 0.0
    last_keepalive = time.time()
    last_st: dict = {}
    from colab.sync_checkpoint import MilestoneFollower
    milestones = MilestoneFollower(session, run_id)
    last_contact = time.time()

    while True:
        try:
            st = _query_session_status_file_api(session, tail_lines=8, timeout=20)
        except Exception as exc:  # a network blip (ReadTimeout, lost connection) is a missed poll, never a crash
            print(f"[wait:{session}] poll error {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            st = None
        if st is None:
            consecutive_errors += 1
            silent_s = time.time() - last_contact
            print(
                f"[wait:{session}] missed poll {consecutive_errors} ({silent_s:.0f}s without contact, "
                f"limit {max_silence_s:.0f}s); retrying...",
                flush=True,
            )
            if consecutive_errors >= max_consecutive_errors:
                # Missed polls alone never fail a running job: ask whether the VM is still there.
                listed = _session_listed(session)
                if listed is False:
                    return 1, {'session': session, 'ok': False, 'probe_status': 'gone',
                               'error': f'Colab session {session!r} is gone (not in `colab sessions`): the VM was '
                                        f'reclaimed or stopped; its milestones on Drive survive (colab/milestone.py)'}
                if silent_s >= max_silence_s:
                    return 1, {'session': session, 'ok': False, 'probe_status': 'unreachable',
                               'error': f'no contact with {session!r} for {silent_s:.0f}s (session listed: {listed})'}
                consecutive_errors = 0
            time.sleep(min(60, poll_s * min(max(consecutive_errors, 1), 3)))
            continue
        consecutive_errors = 0
        last_contact = time.time()

        last_st = st
        aj = st.get('active_job') or {}
        cur_run_id = aj.get('run_id')
        stage = str(aj.get('stage') or '')
        progress = str(aj.get('progress') or '')
        status = str(aj.get('status') or '').lower()
        tail = st.get('log_tail') or []
        newest = tail[-1].strip() if tail else ''

        # Emit immediate update whenever stage/progress/log changes, plus a 60s liveness heartbeat
        now = time.time()
        stage_sig = f'{stage}|{progress}|{status}'
        changed = stage_sig != last_stage or newest != last_line
        if changed or (now - last_heartbeat) >= 60.0:
            last_stage = stage_sig
            last_line = newest
            last_heartbeat = now
            ts = time.strftime('%H:%M:%S')
            # The liveness heartbeat never repeats the log tail, so watchers filtering on log
            # lines (scores, FAIL-FAST) wake only on new output.
            tail_part = f" | {newest[:160]}" if changed else " | (heartbeat, no new output)"
            print(f"[{ts}] [{session}] status={status or '?'} stage={stage or '?'} {progress}{tail_part}", flush=True)

        try:
            for msg in milestones.poll(aj):
                print(f"[{time.strftime('%H:%M:%S')}] [{session}] {msg}", flush=True)
        except Exception as exc:  # a milestone report must never end the wait
            print(f"[wait:{session}] milestone poll error: {type(exc).__name__}: {exc}", flush=True)

        # Reset Colab's idle-reaper timer every ~10 min with a tiny non-blocking kernel ping
        if keepalive_interval_s > 0 and (now - last_keepalive) >= keepalive_interval_s:
            last_keepalive = now
            _send_kernel_keepalive(session, timeout=12)

        # Check explicit exit file first (authoritative when detached wrapper finishes)
        exit_path = aj.get('exit_path')
        if not exit_path and (run_id or cur_run_id):
            exit_path = f"{remote_dir.rstrip('/')}/logs/{run_id or cur_run_id}.exit"
        if isinstance(exit_path, str) and exit_path.startswith('/content/'):
            raw_exit = _download_small_text(session, exit_path, timeout=12)
            if raw_exit is not None and raw_exit.strip():
                tok = raw_exit.strip().splitlines()[-1].strip()
                if tok.lstrip('-').isdigit():
                    return int(tok), st

        # If a different run_id took over, or active_job explicitly recorded terminal state
        if run_id and cur_run_id and cur_run_id != run_id:
            # Verify whether our run_id has a .done or .exit file
            done_txt = _download_small_text(session, f"{remote_dir.rstrip('/')}/logs/{run_id}.done", timeout=12)
            if done_txt is not None:
                return 0, st
            return 1, st

        if status in ('completed', 'done', 'succeeded', 'success'):
            ec = aj.get('exit_code')
            return (int(ec) if isinstance(ec, int) else 0), st
        if status in ('failed', 'error', 'killed', 'cancelled'):
            ec = aj.get('exit_code')
            return (int(ec) if isinstance(ec, int) and ec != 0 else 1), st

        time.sleep(poll_s)


def cmd_wait(args: argparse.Namespace) -> int:
    lock_path = _acquire_wait_lock(args.session)
    try:
        t0 = getattr(args, '_t0', None) or time.time()
        cu_start = getattr(args, '_cu_start', None)
        if cu_start is None:
            cu_start = _snapshot_cu_balance()
        run_id = getattr(args, 'run_id', None)
        remote_dir = getattr(args, 'remote_dir', '/content')
        rc, st = _wait_via_file_api(
            args.session,
            poll_s=args.poll,
            run_id=run_id,
            remote_dir=remote_dir,
        )
        if rc != 0:
            if st and st.get('active_job'):
                _print_failure_tail(args.session, st)
            elif st and st.get('error'):
                print(f"[wait:{args.session}] FAILED: {st['error']}", flush=True)
        aj_final = (st or {}).get('active_job') or {}
        # One line a watcher can wait for: `watch-run wait --log <out> --until "summary wait"`
        print(f"[wait:{args.session}] summary wait rc={rc} status={aj_final.get('status') or (st or {}).get('probe_status') or '?'} "
              f"stage={aj_final.get('stage') or '?'} elapsed={time.time() - t0:.0f}s", flush=True)
        cu_end = _snapshot_cu_balance()
        cu_used = max(0.0, cu_start - cu_end) if (cu_start is not None and cu_end is not None) else None

        if not st or not st.get('ok'):
            st = query_session_status(args.session, tail_lines=5, timeout=20)
        aj = st.get('active_job') or {}
        final_run_id = run_id or aj.get('run_id') or f'wait-{args.session}-{int(t0)}'
        append_run_record(
            run_id=final_run_id,
            host='colab',
            stage=aj.get('stage') or 'wait',
            exit_code=rc,
            artifact=aj.get('artifact') or aj.get('log_path'),
            timing_s=aj.get('timing_s') if aj.get('timing_s') is not None else (time.time() - t0),
            cu_used=cu_used,
            outcome='success' if rc == 0 else 'failed',
            job_name=getattr(args, '_job_name', None) or aj.get('job_name'),
            recipe_key=getattr(args, '_recipe_key', None) or aj.get('recipe_key'),
            session=args.session,
            hardware=(st.get('gpu') or {}).get('name'),
        )
        return rc
    finally:
        _release_wait_lock(lock_path)


def _download_small_text(session: str, remote_path: str, timeout: int = 12) -> str | None:
    """Read a remote Colab file via the non-blocking File API (`colab download`) without touching the Jupyter kernel."""
    if not remote_path:
        return None
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix='colab_stat_', suffix='.tmp', delete=False) as tf:
            tmp_path = Path(tf.name)
        res = run_colab(['download', '-s', session, remote_path, str(tmp_path)], timeout=timeout)
        if res.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            return None
        return tmp_path.read_text(encoding='utf-8', errors='replace')
    except Exception:
        return None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _query_session_status_file_api(session: str, tail_lines: int = 15, timeout: int = 25) -> dict | None:
    """Fast non-blocking status read via Colab File API (works even while `colab exec` holds the kernel busy)."""
    per_call = max(15, min(25, timeout))
    raw_active = _download_small_text(session, '/content/active_job.json', timeout=per_call)
    if not raw_active:
        return None
    try:
        meta = json.loads(raw_active)
    except json.JSONDecodeError:
        return None
    if not isinstance(meta, dict):
        return None

    meta.pop('env_map', None)
    status_val = str(meta.get('status') or '').lower()
    alive = status_val in ('running', 'starting', 'launched')
    out: dict = {
        'session': session,
        'ok': True,
        'probe_status': 'active' if alive else 'idle',
        'probe_transport': 'file_api',
        'alive': alive,
        'active_job': meta,
    }
    log_path = meta.get('log_path')
    if tail_lines > 0 and isinstance(log_path, str) and log_path.startswith('/content/'):
        raw_log = _download_small_text(session, log_path, timeout=per_call)
        if raw_log is not None:
            lines = raw_log.splitlines()
            out['log_name'] = Path(log_path).name
            out['log_tail'] = lines[-tail_lines:]
    return out


def query_session_status(session: str, tail_lines: int = 15, timeout: int = 30) -> dict:
    # Try non-blocking Colab File API first so live jobs under `colab/job.py wait` never time out on kernel contention
    file_status = _query_session_status_file_api(session, tail_lines=tail_lines, timeout=min(timeout, 25))
    if file_status is not None:
        return file_status

    code = _make_status_code(tail_lines)
    try:
        ex = _exec_remote_py(session, code, timeout=timeout, colab_timeout=max(10.0, timeout - 5.0))
    except Exception as exc:
        return {'session': session, 'ok': False, 'probe_status': 'error', 'error': str(exc)}
    out = (ex.stdout or '') + (ex.stderr or '')
    parsed = _extract_marked_json(out, 'STATUS_JSON:')
    if parsed is None:
        return {
            'session': session, 'ok': False, 'probe_status': 'error',
            'returncode': ex.returncode, 'error': out.strip()[:300],
        }
    probe_status = 'active' if parsed.get('alive') else 'idle'
    return {'session': session, 'ok': True, 'probe_status': probe_status, 'probe_transport': 'exec', **parsed}


def _maybe_keepalive_on_status(session: str, info: dict, min_interval_s: float = 300.0) -> None:
    """Ping the Colab kernel when `status` sees an active detached job, rate-limited to once per 5 min.

    Prevents Colab's ~15 min idle reaper from terminating VMs watched only via `job.py status`.
    """
    if not info or not info.get('ok') or not info.get('alive'):
        return
    stamp = Path(tempfile.gettempdir()) / f'qwen4_colab_ka_{re.sub(r"[^A-Za-z0-9_.-]+", "_", session)}.ts'
    now = time.time()
    try:
        if stamp.exists() and (now - float(stamp.read_text(encoding='utf-8').strip() or '0')) < min_interval_s:
            return
    except Exception:
        pass
    if _send_kernel_keepalive(session, timeout=12):
        try:
            stamp.write_text(f'{now:.1f}\n', encoding='utf-8')
        except Exception:
            pass


def cmd_status(args: argparse.Namespace) -> int:
    if args.session:
        info = query_session_status(args.session, tail_lines=args.tail)
        _maybe_keepalive_on_status(args.session, info)
        print(json.dumps(info, indent=2))
        return 0 if info.get('ok') else 1

    try:
        s_res = run_colab(['sessions'], timeout=25)
        raw = (s_res.stdout or '') + (s_res.stderr or '')
        if s_res.returncode != 0:
            raise RuntimeError(f'colab sessions exited {s_res.returncode}: {raw.strip()[:200]}')
        sessions = parse_sessions(raw, strict=True)
    except Exception as exc:
        print(json.dumps({'ok': False, 'probe_status': 'error', 'sessions': [], 'error': str(exc)}, indent=2))
        return 1

    results = []
    any_error = False
    for name, hw in sessions:
        st = query_session_status(name, tail_lines=args.tail)
        st['hardware'] = hw
        _maybe_keepalive_on_status(name, st)
        if not st.get('ok'):
            any_error = True
        results.append(st)
    probe_status = 'error' if any_error else ('active' if results else 'idle')
    print(json.dumps({'ok': not any_error, 'probe_status': probe_status, 'sessions': results}, indent=2))
    return 0 if not any_error else 1


def cmd_stop(args: argparse.Namespace) -> int:
    t0 = time.time()
    if args.job_only:
        ex = _exec_remote_py(args.session, _make_kill_job_code(), timeout=30, colab_timeout=20.0)
        out = (ex.stdout or '') + (ex.stderr or '')
        parsed = _extract_marked_json(out, 'STOP_JSON:') or {'ok': ex.returncode == 0, 'output': out.strip()}
        append_run_record(
            run_id=parsed.get('run_id') or f'stop-{args.session}-{int(t0)}',
            host='colab', stage='stop_job', exit_code=ex.returncode,
            timing_s=time.time() - t0, outcome='stopped' if parsed.get('ok') else 'error',
            session=args.session,
        )
        print(json.dumps(parsed, indent=2))
        return ex.returncode

    res = run_colab(['stop', '-s', args.session], timeout=45)
    out = ((res.stdout or '') + (res.stderr or '')).strip()
    append_run_record(
        run_id=f'stop-session-{args.session}-{int(t0)}',
        host='colab', stage='stop_session', exit_code=res.returncode,
        timing_s=time.time() - t0, outcome='stopped' if res.returncode == 0 else 'error',
        session=args.session,
    )
    print(json.dumps({'ok': res.returncode == 0, 'session': args.session, 'output': out}, indent=2))
    return res.returncode


def cmd_mount_drive(args: argparse.Namespace) -> int:
    """Mount Google Drive on a Colab VM; the per-VM consent is clicked in a background browse tab."""
    from colab.sync_checkpoint import mount_drive
    res = mount_drive(args.session, args.mount)
    print(json.dumps(res, indent=2))
    return 0 if res.get('ok') else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='colab/job.py',
        description='Unified Colab job runner: allocate/adopt, pack/upload with LF normalization + pinned KLD corpus, launch detached, wait, status, stop.',
    )
    sub = p.add_subparsers(dest='cmd', required=True)

    p_alloc = sub.add_parser('allocate', help='Allocate a Colab GPU via allocate_browser.js and adopt into colab-cli')
    p_alloc.add_argument('session', help='Session name to register in colab-cli (e.g. h100_gptq, poly_l4)')
    p_alloc.add_argument('--gpu', default='auto', help='Requested GPU type or cascade (auto=H100,A100,L4; or H100, A100, L4, G4, T4, TPU, CPU)')
    p_alloc.add_argument('--high-ram', dest='high_ram', action='store_true', default=None, help='Request High-RAM')
    p_alloc.add_argument('--no-high-ram', dest='high_ram', action='store_false', help='Disable High-RAM')
    p_alloc.add_argument('--notebook-url', default=None, help='Colab notebook URL (default: #create=true)')
    p_alloc.add_argument('--tab', default=None, help='Optional existing OpenCode Browse tab id')
    p_alloc.add_argument('--close-tab', action='store_true', help='Close Colab tab after successful allocation')
    p_alloc.add_argument('--no-adopt', action='store_true', help='Skip colab/adopt_browser_session.py')
    p_alloc.add_argument('--browser', action='store_true', help='Skip CLI `colab start` and allocate via OpenCode Browse tab')
    p_alloc.add_argument('--cli-only', action='store_true', help='Do not fall back to OpenCode Browse if CLI `colab start` reports capacity unavailable')
    p_alloc.add_argument('--retry-minutes', type=int, default=0,
                         help='Keep retrying the CLI cascade every 2 min while every tier answers capacity-unavailable')
    p_alloc.add_argument('--run-id', default=None, help='Explicit run_id for bench/runs.jsonl')
    p_alloc.add_argument('--timeout', type=int, default=180, help='Overall allocation timeout seconds (default: 180)')
    p_alloc.set_defaults(func=cmd_allocate)

    p_run = sub.add_parser('pack-run', help='Verify pinned KLD corpus, tar+LF-normalize script & files, upload once, launch detached')
    p_run.add_argument('session', help='Colab session name (e.g. h100, poly_l4)')
    p_run.add_argument('script', help='Entry .sh or .py script to upload and run')
    p_run.add_argument('files', nargs='*', help='Extra local files or directories to pack alongside script')
    p_run.add_argument('--name', help='Job name (default: script stem)')
    p_run.add_argument('--run-id', default=None, help='Explicit run_id (default: <name>-<utc>-<recipe8>)')
    p_run.add_argument('--remote-dir', default='/content', help='Remote extraction dir (default: /content)')
    p_run.add_argument('--env', action='append', default=[], help='Environment override KEY=VALUE (repeatable)')
    p_run.add_argument('--no-drive', dest='drive', action='store_false', help='Skip mounting Google Drive (milestones then stay on VM disk)')
    p_run.add_argument('--wait', action='store_true', help='Immediately tail log until job finishes')
    p_run.add_argument('--poll', type=float, default=5.0, help='Poll interval in seconds when --wait is set')
    p_run.set_defaults(func=cmd_pack_run)

    p_wait = sub.add_parser('wait', help='Attach to a detached job already running (or exact --run-id) until it finishes; '
                                         'run it in the background and wait on its "summary wait" line with watch-run. '
                                         'New GPU jobs: `compute run --need gpu --out ... -- <cmd>` instead')
    p_wait.add_argument('session', nargs='?', help='Colab session name')
    p_wait.add_argument('--session', dest='session_opt', default=None, help='Alias for positional session name')
    p_wait.add_argument('--run-id', default=None, help='Attach to a specific run_id state/log')
    p_wait.add_argument('--remote-dir', default='/content', help='Remote work dir (default: /content)')
    p_wait.add_argument('--poll', type=float, default=5.0, help='Log/liveness poll interval seconds (default: 5)')
    p_wait.set_defaults(func=cmd_wait)

    p_st = sub.add_parser('status', help='Inspect /content/active_job.json, GPU, disk, and bounded log tail')
    p_st.add_argument('session', nargs='?', help='Colab session name (omit to inspect all live sessions)')
    p_st.add_argument('--session', dest='session_opt', default=None, help='Alias for positional session name')
    p_st.add_argument('--tail', type=int, default=15, help='Log tail lines (default: 15)')
    p_st.set_defaults(func=cmd_status)

    p_stop = sub.add_parser('stop', help='Stop a Colab session (or only the detached job with --job-only)')
    p_stop.add_argument('session', nargs='?', help='Colab session name')
    p_stop.add_argument('--session', dest='session_opt', default=None, help='Alias for positional session name')
    p_stop.add_argument('--job-only', action='store_true', help='Kill only the detached job process; keep VM running')
    p_stop.set_defaults(func=cmd_stop)

    p_drv = sub.add_parser('mount-drive', help='Mount Google Drive on a Colab session for shared Hessian/binary cache')
    p_drv.add_argument('session', nargs='?', help='Colab session name')
    p_drv.add_argument('--session', dest='session_opt', default=None, help='Alias for positional session name')
    p_drv.add_argument('--mount', default='/content/drive', help='Mount path (default: /content/drive)')
    p_drv.set_defaults(func=cmd_mount_drive)

    return p


def _msys_root() -> str | None:
    """Windows folder that Git Bash/MSYS2 maps `/` to, e.g. `C:/Program Files/Git/` (None off MSYS)."""
    if os.name != 'nt':
        return None
    cyg = shutil.which('cygpath')
    if cyg:
        try:
            out = subprocess.run([cyg, '-m', '/'], capture_output=True, text=True, timeout=10,
                                 creationflags=NOWIN).stdout.strip()
            if out:
                return out.rstrip('/') + '/'
        except (OSError, subprocess.SubprocessError):
            pass
    exe = os.environ.get('EXEPATH')  # set by git-bash.exe to <Git>\bin
    return (Path(exe).parent.as_posix().rstrip('/') + '/') if exe else None


def remote_posix(value: str, root: str | None = None) -> str:
    """Undo Git Bash's rewrite of a Linux path argument (`/content/x` -> `C:/Program Files/Git/content/x`).

    Everything handed to the VM (env values, --remote-dir) is a Linux path, so a value under the MSYS root
    can only be a mangled one. Colon lists (`/a:/b` -> `C:\\...;C:\\...`) are mapped back element-wise.
    """
    root = root if root is not None else _msys_root()
    if not root or not value:
        return value
    norm_root = root.replace('\\', '/').rstrip('/').lower() + '/'
    parts = value.split(';') if ';' in value else [value]
    out = []
    for part in parts:
        p = part.replace('\\', '/')
        if p.lower().startswith(norm_root):
            out.append('/' + p[len(norm_root):])
        elif p.lower() + '/' == norm_root:
            out.append('/')
        else:
            return value  # not (wholly) a mangled path: leave it exactly as given
    return ':'.join(out)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, 'session_opt', None) and not getattr(args, 'session', None):
        args.session = args.session_opt
    if args.cmd in ('wait', 'stop', 'mount-drive') and not getattr(args, 'session', None):
        parser.error(f'{args.cmd}: session name is required')
    root = _msys_root()
    if root:
        if getattr(args, 'env', None):
            fixed = []
            for item in args.env:
                k, sep, v = item.partition('=')
                nv = remote_posix(v, root) if sep else v
                if nv != v:
                    print(f'[job] {k}: undid Git Bash path rewrite {v!r} -> {nv!r}', file=sys.stderr, flush=True)
                fixed.append(f'{k}{sep}{nv}')
            args.env = fixed
        if isinstance(getattr(args, 'remote_dir', None), str):
            args.remote_dir = remote_posix(args.remote_dir, root)
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())

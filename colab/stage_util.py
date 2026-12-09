#!/usr/bin/env python3
"""Stage bookkeeping for Colab job scripts, sourced through colab/lib_job.sh (one copy instead of a heredoc per job).

  publish STATE EVENTS RUN_ID JOB STAGE STATUS [PROGRESS] [ARTIFACT] [EXIT]   update state/active_job + event line
  done MARKER RUN_ID STAGE KEY PRIMARY PATH...    write a stage marker with size + sha256 of every artifact
  valid MARKER KEY PATH...                        exit 0 when the marker matches KEY and every artifact still hashes
  sha256 PATH                                     sha256 with the shared `<file>.sha256` sidecar cache
"""
import json, os, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from milestone import sha256_file  # noqa: E402

CONTENT = Path(os.environ.get('MILESTONE_CONTENT_DIR', '/content'))


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _update(p, run_id, job, fields, check_run_id):
    cur = {}
    if p.is_file():
        try:
            cur = json.loads(p.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            cur = {}
    if check_run_id and cur.get('run_id') and cur.get('run_id') != run_id:
        return
    cur.setdefault('host', 'colab')
    cur.setdefault('run_id', run_id)
    cur.setdefault('job_name', job)
    cur.update({k: v for k, v in fields.items() if v not in (None, '')})
    cur['updated_at'] = _now()
    tmp = p.with_suffix(p.suffix + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(cur, indent=2), encoding='utf-8')
    os.replace(tmp, p)


def publish(state, events, run_id, job, stage, status, progress='', artifact='', exit_code=''):
    ec = int(exit_code) if exit_code.lstrip('-').isdigit() else None
    fields = {'stage': stage, 'status': status, 'progress': progress, 'artifact': artifact, 'exit_code': ec}
    _update(Path(state), run_id, job, fields, False)
    _update(CONTENT / 'active_job.json', run_id, job, fields, True)
    with open(events, 'a', encoding='utf-8') as f:
        f.write(json.dumps({'timestamp_utc': _now(), 'run_id': run_id, 'host': 'colab', 'stage': stage,
                            'status': status, 'progress': progress or None, 'artifact': artifact or None,
                            'exit_code': ec}) + '\n')


def mark_done(marker, run_id, stage, key, primary, paths):
    arts = {}
    for p in paths:
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            raise SystemExit(f'stage {stage}: artifact missing or empty: {p}')
        arts[p] = {'bytes': os.path.getsize(p), 'sha256': sha256_file(Path(p))}
    payload = {'ok': True, 'run_id': run_id, 'stage': stage, 'stage_key': key, 'artifact': primary or None,
               'artifacts': arts, 'completed_at_utc': _now()}
    tmp = f'{marker}.tmp.{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, marker)


def is_valid(marker, key, paths):
    try:
        data = json.loads(Path(marker).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return False
    rec = data.get('artifacts')
    if not data.get('ok') or data.get('stage_key') != key or not isinstance(rec, dict) or not paths:
        return False
    for p in paths:
        r = rec.get(p)
        if not isinstance(r, dict) or not os.path.isfile(p) or os.path.getsize(p) != r.get('bytes'):
            return False
        if sha256_file(Path(p)) != r.get('sha256'):
            return False
    return True


def main(argv):
    cmd, *rest = argv
    if cmd == 'publish':
        publish(*rest)
    elif cmd == 'done':
        marker, run_id, stage, key, primary, *paths = rest
        mark_done(marker, run_id, stage, key, primary, paths)
    elif cmd == 'valid':
        marker, key, *paths = rest
        return 0 if is_valid(marker, key, paths) else 1
    elif cmd == 'sha256':
        print(sha256_file(Path(rest[0])))
    else:
        raise SystemExit(f'unknown command {cmd}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))

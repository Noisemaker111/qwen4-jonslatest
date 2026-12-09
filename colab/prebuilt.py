#!/usr/bin/env python3
"""Prebuilt artifacts on Google Drive, so a fresh Colab VM does real work in minutes instead of rebuilding.

Runs ON the Colab VM (stdlib only); `colab/job.py pack-run` bundles it and `colab/lib_job.sh` wraps it.
Everything is content-addressed under MyDrive/qwen4_cache/v1/:

  blobs/<sha256>        the bytes (a model file, or a tar of a build / wheelhouse)
  blobs/<sha256>.json   {sha256, bytes, chunk_bytes, chunks: [sha256 per chunk], name, sources}, written last
  refs/<kind>/<key>.json  {kind, key, recipe, blob, bytes}: what a build recipe produced (key = hash of the recipe)
  speeds.jsonl          measured MB/s per source, so `fetch` reads each file from whichever source is faster

A restore verifies every chunk's sha256 while it copies, so a stale, partial or corrupt Drive copy is a miss, never
a silent restore. A key names the whole recipe (commit, patch sha, flags, CUDA archs, nvcc), so another recipe can
never restore this one's build.

  fetch DEST --sha S [--bytes N] [--hf REPO FILE REV]... [--name N] [--source auto|drive|hf] [--guard-pid PID]
      Put the file with sha256 S at DEST: already there (sidecar) -> Drive blob (parallel, chunk-verified) -> HF
      (pinned revision). An HF download is saved to Drive in the background; that copier hashes it and, on a
      mismatch, marks DEST.BAD and SIGTERMs --guard-pid (the job), so the job never finishes on a bad file.
  get KIND KEY DEST        extract the build/wheelhouse stored under KEY into DEST (0 = hit, 1 = miss)
  put KIND KEY SRC [--recipe JSON] [--exclude GLOB]...   tar SRC and store it under KEY (detached)
  save PATH --name N [--sha S]   store an existing file as a blob (detached)
  wait                     block until this VM's copiers finish; exit 1 if any copy failed verification
  ls                       what the cache holds
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import fnmatch
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

DRIVE_ROOT = Path(os.environ.get('MILESTONE_DRIVE_ROOT', '/content/drive/MyDrive'))
CACHE = DRIVE_ROOT / os.environ.get('PREBUILT_DIR', 'qwen4_cache/v1')
CONTENT = Path(os.environ.get('MILESTONE_CONTENT_DIR', '/content'))
CHUNK = 256 << 20
PIECE = 16 << 20
THREADS = int(os.environ.get('PREBUILT_THREADS', '8'))


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def log(msg: str) -> None:
    print(f"[prebuilt {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def drive_ok() -> bool:
    return DRIVE_ROOT.is_dir()


def logs_dir() -> Path:
    d = CONTENT / 'logs'
    d.mkdir(parents=True, exist_ok=True)
    return d


def pids_dir() -> Path:
    d = logs_dir() / 'prebuilt_pids'
    d.mkdir(parents=True, exist_ok=True)
    return d


def event(ev: dict) -> None:
    ev = {'ts': _now(), 'run_id': os.environ.get('RUN_ID', 'manual'), **ev}
    with open(logs_dir() / 'prebuilt.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(ev, sort_keys=True) + '\n')


def blob_path(sha: str) -> Path:
    return CACHE / 'blobs' / sha


def blob_meta(sha: str) -> dict | None:
    p = CACHE / 'blobs' / f'{sha}.json'
    try:
        m = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    b = blob_path(sha)
    if m.get('sha256') != sha or not b.is_file() or b.stat().st_size != m.get('bytes'):
        return None
    return m


def _gpu_name() -> str:
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True,
                              text=True, timeout=10).stdout.strip().splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        return 'cpu'


def record_speed(source: str, nbytes: int, secs: float, name: str) -> None:
    rec = {'ts': _now(), 'source': source, 'bytes': nbytes, 'seconds': round(secs, 2),
           'mb_per_s': round(nbytes / 1e6 / max(secs, 1e-3), 1), 'name': name, 'gpu': _gpu_name()}
    event({'event': 'speed', **rec})
    if drive_ok() and nbytes >= 1 << 30:
        try:
            CACHE.mkdir(parents=True, exist_ok=True)
            with open(CACHE / 'speeds.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec) + '\n')
        except OSError:
            pass


def faster_source() -> str:
    """'drive' or 'hf': the source with the higher median MB/s over the last big reads (default drive)."""
    rates: dict[str, list[float]] = {'drive': [], 'hf': []}
    try:
        for line in (CACHE / 'speeds.jsonl').read_text(encoding='utf-8').splitlines()[-40:]:
            r = json.loads(line)
            if r.get('source') in rates:
                rates[r['source']].append(float(r['mb_per_s']))
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    med = {k: sorted(v)[len(v) // 2] for k, v in rates.items() if v}
    if 'drive' in med and 'hf' in med:
        return 'drive' if med['drive'] >= med['hf'] else 'hf'
    return os.environ.get('PREBUILT_DEFAULT_SOURCE', 'drive')


# ---- sidecars (same format as milestone.py / stage_util.py: "digest size mtime_ns ino") ----

def sidecar_sha(path: Path) -> str | None:
    try:
        st = path.stat()
        parts = Path(str(path) + '.sha256').read_text(encoding='utf-8').split()
        if (len(parts) >= 3 and int(parts[1]) == st.st_size and int(parts[2]) == st.st_mtime_ns
                and (len(parts) < 4 or int(parts[3]) == st.st_ino)):
            return parts[0]
    except (OSError, ValueError):
        pass
    return None


def write_sidecar(path: Path, digest: str) -> None:
    st = path.stat()
    tmp = Path(f'{path}.sha256.tmp.{os.getpid()}')
    tmp.write_text(f'{digest} {st.st_size} {st.st_mtime_ns} {st.st_ino}\n', encoding='utf-8')
    os.replace(tmp, Path(str(path) + '.sha256'))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for piece in iter(lambda: f.read(PIECE), b''):
            h.update(piece)
    return h.hexdigest()


# ---- parallel chunk-verified copy / verify ----

def _chunk_job(src: Path | None, dst: Path, idx: int, size: int, want: str) -> bool:
    off = idx * CHUNK
    n = min(CHUNK, size - off)
    h = hashlib.sha256()
    with open(src if src else dst, 'rb', buffering=0) as fi:
        fo = open(dst, 'r+b', buffering=0) if src else None
        try:
            fi.seek(off)
            if fo:
                fo.seek(off)
            left = n
            while left:
                b = fi.read(min(PIECE, left))
                if not b:
                    return False
                h.update(b)
                if fo:
                    fo.write(b)
                left -= len(b)
        finally:
            if fo:
                fo.close()
    return h.hexdigest() == want


def chunked_copy(meta: dict, src: Path | None, dst: Path) -> bool:
    """Copy src -> dst (or verify dst in place when src is None) in parallel CHUNK ranges, checking each chunk."""
    size = int(meta['bytes'])
    if int(meta.get('chunk_bytes', CHUNK)) != CHUNK:
        return False
    if src:
        with open(dst, 'wb') as f:
            f.truncate(size)
    with cf.ThreadPoolExecutor(THREADS) as ex:
        futs = [ex.submit(_chunk_job, src, dst, i, size, want) for i, want in enumerate(meta['chunks'])]
        bad = [i for i, f in enumerate(futs) if not f.result()]
    if bad:
        log(f'{meta.get("name")}: {len(bad)} chunk(s) fail sha256 (first {bad[0]})')
    return not bad


# ---- blobs ----

def save_blob(src: Path, name: str, want_sha: str | None, sources: list | None = None,
              guard_pid: int | None = None, ref: dict | None = None) -> dict:
    """Copy src into blobs/ (one sequential pass: full + chunk sha256), then write the meta, then the ref."""
    t0 = time.time()
    full = hashlib.sha256()
    chunks: list[str] = []
    (CACHE / 'blobs').mkdir(parents=True, exist_ok=True)
    existing = blob_meta(want_sha) if want_sha else None
    tmp = CACHE / 'blobs' / f'.{src.name}.tmp.{os.getpid()}'
    try:
        with open(src, 'rb') as fi, (open(tmp, 'wb') if not existing else open(os.devnull, 'wb')) as fo:
            ch = hashlib.sha256()
            in_chunk = 0
            for piece in iter(lambda: fi.read(PIECE), b''):
                full.update(piece)
                fo.write(piece)
                while piece:
                    take = min(len(piece), CHUNK - in_chunk)
                    ch.update(piece[:take])
                    in_chunk += take
                    piece = piece[take:]
                    if in_chunk == CHUNK:
                        chunks.append(ch.hexdigest())
                        ch, in_chunk = hashlib.sha256(), 0
            if in_chunk:
                chunks.append(ch.hexdigest())
        digest = full.hexdigest()
        if want_sha and digest != want_sha:
            Path(str(src) + '.BAD').write_text(f'{digest} != {want_sha}\n', encoding='utf-8')
            ev = {'event': 'sha_mismatch', 'name': name, 'path': str(src), 'got': digest, 'want': want_sha}
            event(ev)
            log(f'FATAL {name}: sha256 {digest[:12]} != {want_sha[:12]}')
            if guard_pid:
                try:
                    os.killpg(os.getpgid(guard_pid), signal.SIGTERM)
                except OSError:
                    pass
            return ev
        write_sidecar(src, digest)
        if not existing and blob_meta(digest) is None:
            os.replace(tmp, blob_path(digest))
            meta = {'sha256': digest, 'bytes': src.stat().st_size, 'chunk_bytes': CHUNK, 'chunks': chunks,
                    'name': name, 'sources': sources or [], 'saved_at': _now(),
                    'run_id': os.environ.get('RUN_ID', 'manual')}
            mp = CACHE / 'blobs' / f'{digest}.json'
            mt = mp.with_name(mp.name + f'.tmp.{os.getpid()}')
            mt.write_text(json.dumps(meta), encoding='utf-8')
            os.replace(mt, mp)
        if ref:
            ref = {**ref, 'blob': digest, 'bytes': src.stat().st_size, 'saved_at': _now()}
            rp = CACHE / 'refs' / ref['kind'] / f"{ref['key']}.json"
            rp.parent.mkdir(parents=True, exist_ok=True)
            rt = rp.with_name(rp.name + f'.tmp.{os.getpid()}')
            rt.write_text(json.dumps(ref, indent=1), encoding='utf-8')
            os.replace(rt, rp)
        secs = time.time() - t0
        ev = {'event': 'saved', 'name': name, 'sha256': digest, 'bytes': src.stat().st_size,
              'seconds': round(secs, 1), 'mb_per_s': round(src.stat().st_size / 1e6 / max(secs, 1e-3), 1),
              'ref': f"{ref['kind']}/{ref['key']}" if ref else None, 'already': bool(existing)}
        event(ev)
        log(f"saved {name} -> blobs/{digest[:12]} ({ev['bytes'] / 1e9:.2f} GB, {ev['mb_per_s']} MB/s)")
        return ev
    finally:
        if tmp.exists():
            tmp.unlink()


def detach(args: list[str], tag: str) -> None:
    with open(os.devnull, 'rb') as dn, open(logs_dir() / 'prebuilt_copy.log', 'ab') as lg:
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), *args], stdin=dn, stdout=lg,
                             stderr=subprocess.STDOUT, start_new_session=True, env=os.environ)
    (pids_dir() / f'{tag}.{p.pid}.pid').write_text(str(p.pid), encoding='utf-8')
    log(f'saving {tag} to Drive in the background (pid {p.pid})')


def hf_download(repo: str, file: str, rev: str, dst: Path) -> bool:
    stage = dst.parent / f'.hf.{dst.name}'
    env = {**os.environ, 'HF_XET_HIGH_PERFORMANCE': '1', 'HF_HUB_DISABLE_PROGRESS_BARS': '1'}
    r = subprocess.run(['hf', 'download', repo, file, '--revision', rev, '--local-dir', str(stage)], env=env,
                       capture_output=True, text=True)
    got = stage / file
    if r.returncode != 0 or not got.is_file():
        log(f'hf download {repo}/{file}@{rev[:10]} failed: {(r.stderr or r.stdout)[-300:]}')
        return False
    os.replace(got, dst)
    shutil.rmtree(stage, ignore_errors=True)
    return True


def cmd_fetch(a: argparse.Namespace) -> int:
    dst = Path(a.dest)
    dst.parent.mkdir(parents=True, exist_ok=True)
    name = a.name or dst.name
    bad = Path(str(dst) + '.BAD')
    if dst.is_file() and not bad.exists() and sidecar_sha(dst) == a.sha:
        log(f'{name}: already on this VM ({a.sha[:12]})')
        return 0
    meta = blob_meta(a.sha) if drive_ok() else None
    hfs = [tuple(x) for x in (a.hf or [])]
    forced = os.environ.get('PREBUILT_FORCE_SOURCE')  # measurements: one source, no fallback
    order = ([forced] if forced in ('drive', 'hf') else
             ['drive', 'hf'] if a.source == 'drive' or (a.source == 'auto' and faster_source() == 'drive') else ['hf', 'drive'])
    for src in order:
        t0 = time.time()
        if src == 'drive' and meta:
            log(f'{name}: Drive -> {dst} ({meta["bytes"] / 1e9:.1f} GB, {THREADS} streams, chunk-verified)')
            if chunked_copy(meta, blob_path(a.sha), dst):
                write_sidecar(dst, a.sha)
                bad.unlink(missing_ok=True)
                record_speed('drive', int(meta['bytes']), time.time() - t0, name)
                log(f'{name}: restored from Drive in {time.time() - t0:.1f} s')
                return 0
            dst.unlink(missing_ok=True)
            # a Drive copy that fails its own manifest is retired, so the next save replaces it
            mp = CACHE / 'blobs' / f'{a.sha}.json'
            os.replace(mp, mp.with_name(mp.name + f'.bad.{int(time.time())}'))
            event({'event': 'drive_blob_bad', 'name': name, 'sha256': a.sha})
            meta = None
        elif src == 'hf' and hfs:
            for repo, file, rev in hfs:
                log(f'{name}: HF {repo}/{file}@{rev[:10]}')
                if not hf_download(repo, file, rev, dst):
                    continue
                nbytes = dst.stat().st_size
                if a.bytes and nbytes != a.bytes:
                    log(f'{name}: HF size {nbytes} != {a.bytes}')
                    dst.unlink(missing_ok=True)
                    continue
                record_speed('hf', nbytes, time.time() - t0, name)
                log(f'{name}: downloaded in {time.time() - t0:.1f} s')
                bad.unlink(missing_ok=True)
                if meta:  # known chunk hashes: verify in parallel now
                    t1 = time.time()
                    if not chunked_copy(meta, None, dst):
                        dst.unlink(missing_ok=True)
                        continue
                    write_sidecar(dst, a.sha)
                    log(f'{name}: verified against the Drive manifest in {time.time() - t1:.1f} s')
                elif drive_ok() and not a.no_save:
                    sources = [{'hf': list(x)} for x in hfs]
                    detach(['_save', str(dst), '--name', name, '--sha', a.sha, '--sources', json.dumps(sources),
                            *(['--guard-pid', str(a.guard_pid)] if a.guard_pid else [])], f'blob-{name}')
                else:  # no Drive: verify before use
                    got = sha256_file(dst)
                    if got != a.sha:
                        log(f'{name}: sha256 {got[:12]} != {a.sha[:12]}')
                        dst.unlink(missing_ok=True)
                        continue
                    write_sidecar(dst, got)
                return 0
    log(f'{name}: no source had {a.sha[:12]}')
    return 1


def _tar_filter(excludes: list[str]):
    def f(ti: tarfile.TarInfo):
        base = os.path.basename(ti.name.rstrip('/'))
        for pat in excludes:
            if fnmatch.fnmatch(base, pat):
                return None
        return ti
    return f


def cmd_put(a: argparse.Namespace) -> int:
    if not drive_ok():
        log(f'{a.kind}/{a.key}: Drive not mounted, not saved')
        return 0
    src = Path(a.src)
    tmpdir = CONTENT / 'prebuilt_tmp'
    tmpdir.mkdir(parents=True, exist_ok=True)
    tar_path = tmpdir / f'{a.kind}-{a.key}.tar'
    t0 = time.time()
    with tarfile.open(tar_path, 'w') as tf:
        tf.add(src, arcname='.', filter=_tar_filter(a.exclude or []))
    log(f'{a.kind}/{a.key}: packed {tar_path.stat().st_size / 1e6:.0f} MB in {time.time() - t0:.1f} s')
    recipe = json.loads(a.recipe) if a.recipe else {}
    ref = {'kind': a.kind, 'key': a.key, 'recipe': recipe, 'run_id': os.environ.get('RUN_ID', 'manual')}
    args = ['_save', str(tar_path), '--name', f'{a.kind}-{a.key}', '--ref', json.dumps(ref), '--remove-src']
    if a.sync:
        return cmd__save(build_parser().parse_args(args))
    detach(args, f'{a.kind}-{a.key}')
    return 0


def cmd_get(a: argparse.Namespace) -> int:
    if not drive_ok():
        return 1
    rp = CACHE / 'refs' / a.kind / f'{a.key}.json'
    try:
        ref = json.loads(rp.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        log(f'{a.kind}/{a.key}: not on Drive')
        return 1
    if ref.get('key') != a.key or ref.get('kind') != a.kind:
        return 1
    meta = blob_meta(ref['blob'])
    if not meta:
        log(f'{a.kind}/{a.key}: ref points at a missing blob')
        return 1
    t0 = time.time()
    tmpdir = CONTENT / 'prebuilt_tmp'
    tmpdir.mkdir(parents=True, exist_ok=True)
    tar_path = tmpdir / f'get-{a.kind}-{a.key}.tar'
    if not chunked_copy(meta, blob_path(ref['blob']), tar_path):
        tar_path.unlink(missing_ok=True)
        return 1
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        tf.extractall(dest, filter='tar') if sys.version_info >= (3, 12) else tf.extractall(dest)
    tar_path.unlink(missing_ok=True)
    (dest / '.prebuilt.json').write_text(json.dumps({**ref, 'restored_at': _now()}, indent=1), encoding='utf-8')
    secs = time.time() - t0
    event({'event': 'restored', 'kind': a.kind, 'key': a.key, 'bytes': meta['bytes'], 'seconds': round(secs, 1)})
    log(f'{a.kind}/{a.key}: restored {meta["bytes"] / 1e6:.0f} MB into {dest} in {secs:.1f} s')
    return 0


def cmd_save(a: argparse.Namespace) -> int:
    if not drive_ok():
        return 0
    args = ['_save', a.path, '--name', a.name, *(['--sha', a.sha] if a.sha else [])]
    detach(args, f'blob-{a.name}')
    return 0


def cmd__save(a: argparse.Namespace) -> int:
    src = Path(a.path)
    ev = save_blob(src, a.name, a.sha, json.loads(a.sources) if a.sources else None, a.guard_pid,
                   json.loads(a.ref) if a.ref else None)
    if a.remove_src:
        src.unlink(missing_ok=True)
        Path(str(src) + '.sha256').unlink(missing_ok=True)
    return 0 if ev.get('event') == 'saved' else 1


def _alive(pid: int) -> bool:
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        return stat.rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError):
        return False


def cmd_wait(a: argparse.Namespace) -> int:
    t0 = time.time()
    while True:
        live = [p for p in pids_dir().glob('*.pid') if _alive(int(p.read_text() or 0))]
        if not live:
            break
        time.sleep(1)  # copiers are detached (not our children), so poll /proc
    evs = []
    try:
        evs = [json.loads(l) for l in (logs_dir() / 'prebuilt.jsonl').read_text().splitlines() if l.strip()]
    except OSError:
        pass
    bad = [e for e in evs if e.get('event') == 'sha_mismatch']
    log(f'copies done after {time.time() - t0:.0f} s wait; {sum(e.get("event") == "saved" for e in evs)} saved, '
        f'{len(bad)} failed verification')
    return 1 if bad else 0


def cmd_ls(a: argparse.Namespace) -> int:
    if not drive_ok():
        print('Drive not mounted')
        return 1
    out = {'refs': {}, 'blobs': []}
    for rp in sorted((CACHE / 'refs').glob('*/*.json')):
        try:
            r = json.loads(rp.read_text(encoding='utf-8'))
            out['refs'][f"{r['kind']}/{r['key']}"] = {'blob': r['blob'][:12], 'bytes': r.get('bytes'),
                                                     'recipe': r.get('recipe')}
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    for mp in sorted((CACHE / 'blobs').glob('*.json')):
        try:
            m = json.loads(mp.read_text(encoding='utf-8'))
            out['blobs'].append({'sha256': m['sha256'][:12], 'name': m.get('name'), 'gb': round(m['bytes'] / 1e9, 2)})
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    print(json.dumps(out, indent=1))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='prebuilt.py')
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fetch')
    f.add_argument('dest')
    f.add_argument('--sha', required=True)
    f.add_argument('--bytes', type=int, default=0)
    f.add_argument('--hf', nargs=3, action='append', metavar=('REPO', 'FILE', 'REV'))
    f.add_argument('--name')
    f.add_argument('--source', choices=['auto', 'drive', 'hf'], default='auto')
    f.add_argument('--guard-pid', type=int)
    f.add_argument('--no-save', action='store_true')
    f.set_defaults(fn=cmd_fetch)
    g = sub.add_parser('get')
    g.add_argument('kind')
    g.add_argument('key')
    g.add_argument('dest')
    g.set_defaults(fn=cmd_get)
    p = sub.add_parser('put')
    p.add_argument('kind')
    p.add_argument('key')
    p.add_argument('src')
    p.add_argument('--recipe')
    p.add_argument('--exclude', action='append')
    p.add_argument('--sync', action='store_true')
    p.set_defaults(fn=cmd_put)
    s = sub.add_parser('save')
    s.add_argument('path')
    s.add_argument('--name', required=True)
    s.add_argument('--sha')
    s.set_defaults(fn=cmd_save)
    s2 = sub.add_parser('_save')
    s2.add_argument('path')
    s2.add_argument('--name', required=True)
    s2.add_argument('--sha')
    s2.add_argument('--sources')
    s2.add_argument('--guard-pid', type=int)
    s2.add_argument('--ref')
    s2.add_argument('--remove-src', action='store_true')
    s2.set_defaults(fn=cmd__save)
    w = sub.add_parser('wait')
    w.set_defaults(fn=cmd_wait)
    l = sub.add_parser('ls')
    l.set_defaults(fn=cmd_ls)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == '__main__':
    raise SystemExit(main())

"""Follow a detached job on the VPS or a GCP VM over ONE ssh stream until its process exits: replaces `ssh gpu-host
pgrep ...` / `gcp.py ssh <vm> "tail ..."` polling loops (wait-audit 2026-12-07: 2.3 h + 2.1 h of re-run polls).

New jobs do not need this: `compute run --need cpu|gpu --out ... -- <cmd>` streams their output and returns their exit
code. This is for a job that is already running detached (setsid/nohup) with a log file.

  python tools/remote_follow.py --host qwen4 --log /srv/qwen4/logs/x.log --match 'vps_fetch' [--until RE] [--fail-on RE]
  python tools/remote_follow.py --host gcp:<vm> --log /content/logs/<run_id>.log --exit-file /content/logs/<run_id>.exit
  python tools/remote_follow.py --host qwen4 --log ... --pid 1234

Remote side: `tail -F --pid=<pid>` (GNU tail ends when the process does), sent over stdin to `bash -s` so the
--match pattern never appears in any remote command line (pgrep would otherwise find its own shell). Every line
prints live with a local timestamp. Exit: 0 when --until matched, or the process ended (exit file 0 / no exit file and
no --until); the job's own code from --exit-file; 1 on --fail-on, a nonzero exit file, or the process ending before
--until; 2 when no process matched; 255 when ssh could not reconnect (5 tries). Ends with one `summary remote_follow`
line for `watch-run wait --log <out> --until "summary remote_follow"`.
"""
from __future__ import annotations

import argparse
import io
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MARK = 'REMOTE_FOLLOW'
SSH_OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15',
            '-o', 'ServerAliveCountMax=4']


def remote_script(log: str, *, pid: int | None = None, match: str | None = None, exit_file: str | None = None,
                  backlog: int = 20) -> str:
    """The bash program the remote side runs (from stdin): find the process, stream the log until it exits, then
    print the exit file."""
    q = shlex.quote
    lines = ['set -u', f'log={q(log)}']
    if pid:
        lines.append(f'pid={int(pid)}')
    elif match:
        lines.append(f'pid=$(pgrep -o -f -- {q(match)} || true)')
    else:
        lines.append('pid=')
    lines += [
        f'if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "{MARK}_PID $pid";'
        f' tail -n {int(backlog)} -F --pid="$pid" "$log" 2>/dev/null;'
        f' else echo "{MARK}_NOPROC"; tail -n 40 "$log" 2>/dev/null; fi',
        f'echo "{MARK}_END"',
    ]
    if exit_file:
        lines.append(f'[ -s {q(exit_file)} ] && echo "{MARK}_EXIT $(tail -n 1 {q(exit_file)})"')
    return '\n'.join(lines) + '\n'


def linux_path(value: str) -> str:
    """Undo Git Bash's rewrite of a remote path argument: /srv/... and /content/... become `C:/Program Files/Git/...`
    (colab.job.remote_posix), /tmp/... becomes the Windows temp folder."""
    from colab.job import _msys_root, remote_posix
    out = remote_posix(value)
    if out != value or not _msys_root():
        return out
    import tempfile
    tmp = Path(tempfile.gettempdir()).as_posix().rstrip('/')
    v = value.replace('\\', '/')
    if v.lower() == tmp.lower() or v.lower().startswith(tmp.lower() + '/'):
        return '/tmp' + v[len(tmp):]
    return value


def ssh_command(host: str) -> list[str]:
    """`qwen4` (an ssh config alias) or `gcp:<vm>` (colab/gcp.py's key and the VM's IP)."""
    if host.startswith('gcp:'):
        sys.path.insert(0, str(ROOT))
        from colab import gcp
        args = gcp.ssh_args(host[4:])
        return [args[0], *SSH_OPTS, *args[1:]]
    return ['ssh', *SSH_OPTS, host]


class Verdict:
    """Reads the stream line by line and decides the exit code (pure: unit-tested without ssh)."""

    def __init__(self, until: str | None, fail_on: str | None):
        self.until = re.compile(until) if until else None
        self.fail_on = re.compile(fail_on) if fail_on else None
        self.pid: int | None = None
        self.noproc = False
        self.ended = False
        self.exit_code: int | None = None
        self.result: tuple[int, str] | None = None   # set once decided early (until / fail-on)
        self.tail: list[str] = []

    def feed(self, line: str) -> tuple[int, str] | None:
        if line.startswith(f'{MARK}_PID '):
            self.pid = int(line.split()[1])
            return None
        if line == f'{MARK}_NOPROC':
            self.noproc = True
            return None
        if line == f'{MARK}_END':
            self.ended = True
            return None
        if line.startswith(f'{MARK}_EXIT '):
            tok = line.split(maxsplit=1)[1].strip()
            self.exit_code = int(tok) if tok.lstrip('-').isdigit() else None
            return None
        self.tail = (self.tail + [line])[-40:]
        if self.fail_on and self.fail_on.search(line):
            self.result = (1, f'fail-on matched: {line[:200]}')
        elif self.until and self.until.search(line):
            self.result = (0, f'until matched: {line[:200]}')
        return self.result

    def finish(self) -> tuple[int, str]:
        if self.result:
            return self.result
        if self.exit_code is not None:
            return (self.exit_code, f'job exited {self.exit_code} (exit file)')
        if self.noproc and self.pid is None:
            if self.until:
                return (2, 'no running process matched, and the log never showed --until')
            return (2, 'no running process matched (the job is not running)')
        if self.until:
            return (1, f'process {self.pid} ended before --until matched')
        return (0, f'process {self.pid} ended (no exit file: its exit status is unknown)')


def follow(host: str, script: str, verdict: Verdict, *, retries: int = 5, out=sys.stdout) -> tuple[int, str]:
    base = ssh_command(host)
    for attempt in range(retries + 1):
        # binary stdin: a text pipe on Windows would send CRLF, which bash reads as part of each command
        proc = subprocess.Popen([*base, 'bash -s'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        assert proc.stdin and proc.stdout
        proc.stdin.write(script.encode('utf-8'))
        proc.stdin.close()
        decided = None
        for raw in io.TextIOWrapper(proc.stdout, encoding='utf-8', errors='replace'):
            line = raw.rstrip('\r\n')
            if not line.startswith(MARK):
                print(f'[{time.strftime("%H:%M:%S")}] {line}', file=out, flush=True)
            decided = verdict.feed(line)
            if decided:
                proc.kill()
                break
        rc = proc.wait()
        if decided or verdict.ended:
            return verdict.finish()
        if rc != 255:   # ssh itself worked; the remote side ended without the END mark
            return (1, f'remote side ended early (ssh exit {rc})')
        print(f'[remote_follow] ssh dropped (try {attempt + 1}/{retries}); reconnecting', file=out, flush=True)
        script = re.sub(r'tail -n \d+ -F', 'tail -n 0 -F', script)   # no replay of lines already printed
        time.sleep(min(30, 2 ** attempt))
    return (255, f'ssh to {host} failed {retries + 1} times')


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', required=True, help='ssh alias (qwen4) or gcp:<vm>')
    ap.add_argument('--log', required=True, help='remote log file to stream')
    who = ap.add_mutually_exclusive_group()
    who.add_argument('--pid', type=int, help='remote process id to follow until it exits')
    who.add_argument('--match', help='pgrep -f pattern naming the remote process (oldest match)')
    ap.add_argument('--exit-file', help="remote file holding the job's exit code (gcp.py pack-run writes <run>.exit)")
    ap.add_argument('--until', help='regex: exit 0 when a log line matches')
    ap.add_argument('--fail-on', help='regex: exit 1 when a log line matches')
    a = ap.parse_args(argv)
    a.log = linux_path(a.log)
    a.exit_file = linux_path(a.exit_file) if a.exit_file else None
    t0 = time.time()
    verdict = Verdict(a.until, a.fail_on)
    rc, why = follow(a.host, remote_script(a.log, pid=a.pid, match=a.match, exit_file=a.exit_file), verdict)
    print(f'[remote_follow] summary remote_follow rc={rc} host={a.host} {why} elapsed={time.time() - t0:.0f}s',
          flush=True)
    return rc


if __name__ == '__main__':
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run a colab/job_*.sh job on a Google Cloud Spot GPU VM when Colab has no GPUs (paid only from the free credits).

Every VM is Spot with a hard `--max-run-duration` (default 3h) and `--instance-termination-action=DELETE`, so a
forgotten VM deletes itself. The job runs exactly as on Colab: the same bundle (colab/job.py build_bundle_tar_gz:
script + helpers + pinned KLD corpus) extracted into /content, which is the VM's local NVMe SSD.

  python colab/gcp.py create <name> [--machine a2-ultragpu-1g] [--zones us-central1-a,us-central1-c] [--hours 3]
  python colab/gcp.py pack-run <name> <script> [files...] [--job JOB] [--env K=V ...]
  python colab/gcp.py status <name> [--tail 20]
  python colab/gcp.py follow <name> [--run-id RUN] [--until RE] [--fail-on RE]   # stream a job to its end
  python colab/gcp.py ssh <name> <command>   # one-off command; never a polling loop (use follow)
  python colab/gcp.py delete <name>          # also run when the job finishes or fails
  python colab/gcp.py list                   # every VM in the project; 0 rows = nothing billing

VPS <-> VM files: `python colab/relay_to_vps.py fetch|push gcp:<name> ...` (the relay's transport takes a gcp: session).
Project, billing and quota: `<gcp-project>` on the billing account holding the Google Developer Program credits
(replaces the deleted `<gcp-project>` project; all pool GPU jobs go through `compute run`).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

PROJECT = os.environ.get('GCP_PROJECT', '<gcp-project>')
SDK = Path(os.environ.get('LOCALAPPDATA', '')) / 'Google' / 'Cloud SDK' / 'google-cloud-sdk'
KEY = Path.home() / '.ssh' / 'gcp_qwen4'
USER = 'qwen4'
IMAGE_PROJECT = 'deeplearning-platform-release'
IMAGE_FAMILY = 'pytorch-2-9-cu129-ubuntu-2404-nvidia-580'

# runs as root at boot: the local NVMe SSD becomes /content (formatted once; a Spot VM never reboots with it)
STARTUP = r'''#!/bin/bash
set -e
mountpoint -q /content && exit 0
DEV=$(ls /dev/disk/by-id/google-local-nvme-ssd-0 2>/dev/null || ls /dev/nvme0n2 2>/dev/null || true)
mkdir -p /content
if [ -n "$DEV" ]; then
  mkfs.ext4 -F -q -E nodiscard "$DEV" && mount -o noatime "$DEV" /content
fi
chmod 1777 /content
# the image has no cmake (llama.cpp builds need it) and its system Python refuses pip without this flag (PEP 668)
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q cmake || true
# nor make / cc for llama.cpp (apt waits for the image's unattended-upgrades lock)
DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 -qq install -y build-essential > /dev/null || true
# 2026-12-07 on a g2 (L4) VM the first try left no g++ and .ready came up anyway: the job's build then failed at once
command -v g++ > /dev/null || { apt-get -qq update; DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 \
  -qq install -y build-essential > /dev/null; }
command -v g++ > /dev/null || exit 1
# jobs pip-install like on Colab; Debian-owned packages (typing_extensions) cannot be upgraded in place, so they go
# into a venv over the image's PyTorch, run with the system pip (the image has no ensurepip)
if [ ! -x /content/venv/bin/pip ]; then
  python3 -m venv --system-site-packages --without-pip /content/venv
  printf '#!/bin/sh\nexec /content/venv/bin/python -m pip "$@"\n' > /content/venv/bin/pip
  chmod +x /content/venv/bin/pip
fi
touch /content/.ready
'''


def gcloud(*args: str, check: bool = True, capture: bool = True, timeout: int = 600) -> subprocess.CompletedProcess:
    """gcloud through its own Python: gcloud.cmd breaks on arguments with quotes or spaces under Git Bash/cmd."""
    py = SDK / 'platform' / 'bundledpython' / 'python.exe'
    cmd = [str(py), str(SDK / 'lib' / 'gcloud.py'), *args, f'--project={PROJECT}']
    r = subprocess.run(cmd, capture_output=capture, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if check and r.returncode != 0:
        raise RuntimeError(f'gcloud {" ".join(args[:3])} failed ({r.returncode}): {(r.stderr or "")[-800:]}')
    return r


def instance(name: str) -> dict | None:
    r = gcloud('compute', 'instances', 'list', f'--filter=name={name}', '--format=json', check=False)
    rows = json.loads(r.stdout or '[]')
    return rows[0] if rows else None


def ip(name: str) -> str:
    inst = instance(name)
    if not inst:
        raise RuntimeError(f'no VM named {name} in {PROJECT}')
    return inst['networkInterfaces'][0]['accessConfigs'][0]['natIP']


def ssh_args(name: str) -> list[str]:
    return ['ssh', '-i', str(KEY), '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
            '-o', 'LogLevel=ERROR', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15', f'{USER}@{ip(name)}']


def ssh(name: str, command: str, stdin: str | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([*ssh_args(name), command], input=stdin, capture_output=True, text=True, timeout=timeout)


def vm_exec(name: str, code: str, timeout: int = 600) -> str:
    """Python code run as root on the VM (the transport colab/relay_to_vps.py uses for gcp: sessions)."""
    r = ssh(name, 'sudo python3 -', stdin=code, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f'vm exec on {name} failed ({r.returncode}): {r.stdout}\n{r.stderr}')
    return r.stdout


def ensure_key() -> str:
    if not KEY.exists():
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C', USER, '-f', str(KEY)], check=True)
    return KEY.with_suffix('.pub').read_text().strip()


def cmd_create(a: argparse.Namespace) -> int:
    if instance(a.name):
        print(f'[gcp] {a.name} already exists')
        return 0
    pub = ensure_key()
    with tempfile.TemporaryDirectory() as td:
        meta = Path(td) / 'startup.sh'
        meta.write_text(STARTUP, newline='\n')
        keys = Path(td) / 'ssh-keys'
        keys.write_text(f'{USER}:{pub}\n', newline='\n')
        last = ''
        for zone in a.zones.split(','):
            t0 = time.time()
            r = gcloud('compute', 'instances', 'create', a.name, f'--zone={zone}', f'--machine-type={a.machine}',
                       '--provisioning-model=SPOT', '--instance-termination-action=DELETE',
                       f'--max-run-duration={a.hours}h', '--maintenance-policy=TERMINATE',
                       f'--image-family={IMAGE_FAMILY}', f'--image-project={IMAGE_PROJECT}',
                       f'--boot-disk-size={a.boot_gb}GB', '--boot-disk-type=pd-ssd',
                       f'--metadata-from-file=startup-script={meta},ssh-keys={keys}',
                       '--metadata=install-nvidia-driver=True', check=False, timeout=900)
            if r.returncode == 0:
                print(f'[gcp] {a.name} created in {zone} in {time.time() - t0:.0f} s (Spot, deletes itself after {a.hours}h)')
                break
            last = (r.stderr or '')[-600:]
            print(f'[gcp] {zone}: {last.strip().splitlines()[-1] if last.strip() else r.returncode}', flush=True)
        else:
            print(f'[gcp] no zone had capacity: {last}')
            return 3
    for _ in range(90):  # sshd + the startup script mounting /content
        r = subprocess.run([*ssh_args(a.name), 'test -f /content/.ready && nvidia-smi --query-gpu=name,memory.total '
                            '--format=csv,noheader && df -h /content | tail -1 && nproc && free -g | sed -n 2p'],
                           capture_output=True, text=True, timeout=60)
        if r.returncode == 0:
            print(r.stdout.strip())
            return 0
        time.sleep(5)
    print('[gcp] VM up but not reachable over SSH yet')
    return 1


def cmd_pack_run(a: argparse.Namespace) -> int:
    from colab.job import CANONICAL_KLD_CORPUS, build_bundle_tar_gz
    script = Path(a.script).resolve()
    extra = [Path(p).resolve() for p in a.files]
    for helper in (HERE / 'milestone.py', HERE / 'stage_util.py', HERE / 'lib_job.sh', HERE / 'prebuilt.py'):
        if helper not in extra:
            extra.append(helper)
    job = a.job or script.stem
    run_id = f'{job}_gcp_{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}'
    env = {'RUN_ID': run_id, 'JOB_NAME': job}
    for kv in a.env or []:
        k, v = kv.split('=', 1)
        env[k] = v
    with tempfile.TemporaryDirectory() as td:
        tar = Path(td) / 'bundle.tar.gz'
        packed = build_bundle_tar_gz(script, extra, tar, kld_corpus=CANONICAL_KLD_CORPUS)
        r = subprocess.run(['scp', *ssh_args(a.name)[1:-1], str(tar), f'{USER}@{ip(a.name)}:/content/_bundle.tar.gz'],
                           capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f'scp failed: {r.stderr}')
    # bytes, not text: a text pipe on Windows sends CRLF, which bash reads as part of each command
    r = subprocess.run([*ssh_args(a.name), 'bash -ls'], input=launch_script(script.name, run_id, env).encode(),
                       capture_output=True, timeout=600)
    print((r.stdout or r.stderr).decode('utf-8', 'replace').strip())
    print(json.dumps({'run_id': run_id, 'log': f'/content/logs/{run_id}.log', 'exit_file': f'/content/logs/{run_id}.exit',
                      'files': packed}))
    if r.returncode != 0:
        return 1
    if a.follow:
        return follow(a.name, run_id)
    print(f'[gcp] stream it to its end: python colab/gcp.py follow {a.name} --run-id {run_id}')
    return 0


def launch_script(script_name: str, run_id: str, env: dict[str, str]) -> str:
    """The bash program (sent on stdin, so no quoting layers) that starts the job detached as root with the venv and
    CUDA first on PATH (sudo's secure_path would drop them) and writes its exit code to logs/<run_id>.exit."""
    exports = ' '.join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    return (
        "cd /content && tar xzf _bundle.tar.gz && mkdir -p logs || exit 1\n"
        f"cat > /content/logs/{run_id}.run.sh <<'RUN'\n"
        f"bash /content/{script_name}\n"
        f"echo $? > /content/logs/{run_id}.exit\n"
        "RUN\n"
        # one backgrounded command with its own redirections, so nothing keeps the SSH channel open
        f"setsid nohup sudo -E env PATH=\"/content/venv/bin:/usr/local/cuda/bin:$PATH\" {exports} "
        f"bash /content/logs/{run_id}.run.sh > /content/logs/{run_id}.log 2>&1 < /dev/null &\n"
        "echo started\n"
    )


def latest_run_id(name: str) -> str:
    r = ssh(name, "ls -t /content/logs/*_gcp_*.log 2>/dev/null | head -1", timeout=60)
    path = (r.stdout or '').strip()
    if not path:
        raise RuntimeError(f'no job log on {name}')
    return Path(path).name[:-len('.log')]


def follow(name: str, run_id: str | None, until: str | None = None, fail_on: str | None = None) -> int:
    """Streams the job's log over one ssh connection until its runner exits; returns the job's own exit code."""
    from tools import remote_follow
    run_id = run_id or latest_run_id(name)
    log, exit_file = f'/content/logs/{run_id}.log', f'/content/logs/{run_id}.exit'
    script = remote_follow.remote_script(log, match=f'/content/logs/{run_id}.run.sh', exit_file=exit_file)
    t0 = time.time()
    rc, why = remote_follow.follow(f'gcp:{name}', script, remote_follow.Verdict(until, fail_on))
    print(f'[gcp] summary follow rc={rc} vm={name} run={run_id} {why} elapsed={time.time() - t0:.0f}s', flush=True)
    return rc


def cmd_status(a: argparse.Namespace) -> int:
    r = ssh(a.name, f"ls -t /content/logs/*_gcp_*.log 2>/dev/null | head -1 | xargs -r tail -n {a.tail}; "
                    "echo ---; nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader; "
                    "df -h /content | tail -1; free -g | sed -n 2p; uptime")
    print(r.stdout + r.stderr)
    return r.returncode


def cmd_delete(a: argparse.Namespace) -> int:
    inst = instance(a.name)
    if not inst:
        print(f'[gcp] {a.name} is already gone')
        return 0
    zone = inst['zone'].rsplit('/', 1)[-1]
    gcloud('compute', 'instances', 'delete', a.name, f'--zone={zone}', '--quiet', timeout=900)
    print(f'[gcp] deleted {a.name}')
    return cmd_list(a)


def cmd_list(_a: argparse.Namespace) -> int:
    r = gcloud('compute', 'instances', 'list', '--format=value(name,zone.basename(),status,machineType.basename())')
    rows = [ln for ln in r.stdout.splitlines() if ln.strip()]
    print('\n'.join(rows) if rows else '[gcp] 0 VMs')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('create'); c.add_argument('name')
    c.add_argument('--machine', default='a2-ultragpu-1g')
    c.add_argument('--zones', default='us-central1-a,us-central1-c,us-central1-b,us-central1-f')
    c.add_argument('--hours', type=int, default=3)
    c.add_argument('--boot-gb', type=int, default=300)
    p = sub.add_parser('pack-run'); p.add_argument('name'); p.add_argument('script'); p.add_argument('files', nargs='*')
    p.add_argument('--job', default=None); p.add_argument('--env', action='append')
    p.add_argument('--follow', action='store_true', help='stream the job to its end and exit with its code')
    f = sub.add_parser('follow'); f.add_argument('name'); f.add_argument('--run-id', default=None)
    f.add_argument('--until', default=None); f.add_argument('--fail-on', default=None)
    s = sub.add_parser('status'); s.add_argument('name'); s.add_argument('--tail', type=int, default=20)
    x = sub.add_parser('ssh'); x.add_argument('name'); x.add_argument('command')
    d = sub.add_parser('delete'); d.add_argument('name')
    sub.add_parser('list')
    a = ap.parse_args()
    if a.cmd == 'create':
        return cmd_create(a)
    if a.cmd == 'pack-run':
        return cmd_pack_run(a)
    if a.cmd == 'status':
        return cmd_status(a)
    if a.cmd == 'follow':
        return follow(a.name, a.run_id, a.until, a.fail_on)
    if a.cmd == 'ssh':
        r = ssh(a.name, a.command)
        print(r.stdout + r.stderr)
        return r.returncode
    if a.cmd == 'delete':
        return cmd_delete(a)
    return cmd_list(a)


if __name__ == '__main__':
    sys.exit(main())

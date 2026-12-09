"""Canonical VPS artifact vault and safe cleanup tool.

Design (zero redownloads):
- /srv/qwen4/vault/ holds the ONE permanent copy of each canonical model artifact:
    * ple-Q8_0-00002-of-00002.gguf   (20.3 GiB; hardlinked into every 2-shard model)
    * OBLITERATED-Q8_0-core.gguf     (gold reference + quant source)
    * OBLITERATED-Q8_0-base.kld      (permanent KLD baseline)
    * UD-IQ4_XS-core.gguf            (current latest)
    * DP-Q6Q8-29G-core.gguf          (best 6-bit candidate)
  Nothing in /srv/qwen4/vault/ is ever deleted by cleanup.
- /srv/qwen4/scratch/ holds temporary conversions, dumps, and one-off experiments.
  `clean` removes scratch files and stale .partial/.tmp artifacts that are not
  currently open by any running process.

Usage:
    python tools/vps_vault.py status
    python tools/vps_vault.py init
    python tools/vps_vault.py clean [--dry-run]
"""
import argparse
import subprocess
import sys


SSH_HOST = 'qwen4'


def run_ssh(script: str) -> int:
    proc = subprocess.run(['ssh', SSH_HOST, script], text=True)
    return proc.returncode


def cmd_status() -> int:
    script = r'''
set -e
df -h /srv/qwen4
echo "--- VAULT (/srv/qwen4/vault) ---"
if [ -d /srv/qwen4/vault ]; then
    ls -lh /srv/qwen4/vault
else
    echo "(not initialized yet - run: python tools/vps_vault.py init)"
fi
echo "--- TOP DIRS IN /srv/qwen4 ---"
du -xh -d 2 /srv/qwen4 2>/dev/null | sort -hr | head -n 20
'''
    return run_ssh(script)


def cmd_init() -> int:
    script = r'''
set -e
mkdir -p /srv/qwen4/vault /srv/qwen4/scratch
link_if_present() {
    src="$1"
    dst="/srv/qwen4/vault/$2"
    if [ -f "$src" ] && [ ! -e "$dst" ]; then
        ln "$src" "$dst"
        echo "linked $dst <- $src"
    elif [ -e "$dst" ]; then
        echo "exists $dst"
    fi
}
link_if_present /srv/qwen4/models/flagship-backup/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00002-of-00002.gguf ple-Q8_0-00002-of-00002.gguf
link_if_present /srv/qwen4/models/flagship-backup/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf UD-IQ4_XS-core.gguf
link_if_present /srv/qwen4/models/DP-Q6Q8-29G-GPTQd1/Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-GPTQd1-00001-of-00002.gguf DP-Q6Q8-29G-core.gguf
link_if_present /srv/qwen4/calib/obl_q8_d3ca.gguf OBLITERATED-Q8_0-full.gguf
link_if_present /srv/qwen4/kld/obl_q8_cpu_base.kld OBLITERATED-Q8_0-cpu-base.kld
ls -lh /srv/qwen4/vault
'''
    return run_ssh(script)


def cmd_clean(dry_run: bool) -> int:
    action = 'echo "[dry-run] would remove:"' if dry_run else 'rm -rf'
    script = f'''
set -e
OPEN_FILES=$(ls -l /proc/[0-9]*/fd/* 2>/dev/null | awk '{{print $NF}}' | sort -u)
is_open() {{
    echo "$OPEN_FILES" | grep -Fq "$1"
}}
for target in /srv/qwen4/scratch/* /srv/qwen4/l4-gptq/*.partial /srv/qwen4/l4-gptq/*.gguf /srv/qwen4/calib/dump/hf_* /srv/qwen4/calib/dump/q8cpu_*; do
    [ -e "$target" ] || continue
    if is_open "$target"; then
        echo "skip (open): $target"
        continue
    fi
    {action} "$target"
done
df -h /srv/qwen4
'''
    return run_ssh(script)


def main() -> int:
    parser = argparse.ArgumentParser(description='Manage canonical VPS model vault and safe scratch cleanup.')
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('status')
    sub.add_parser('init')
    p_clean = sub.add_parser('clean')
    p_clean.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.cmd == 'status':
        return cmd_status()
    if args.cmd == 'init':
        return cmd_init()
    return cmd_clean(args.dry_run)


if __name__ == '__main__':
    sys.exit(main())

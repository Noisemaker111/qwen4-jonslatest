"""A chat whose prompt read ran slower than ~2x its expected time leaves two snapshots of the card in
bench/logs/slow_read/<time>-<n>.json: one at once, one 60 s later. The slow minute that made OpenCode's first chat 24-65 s
(2026-12-09 02:26, 03:06, 04:32: every pass ~3x slow, host copy and decode normal, each seconds after another tenant left
the card) cannot be made on demand, so the live gateway catches it: every process on the card with its VRAM and engine
load, the card's clocks, power, P-state, temperature and PCIe link (current against maximum generation and width), our
engine's dedicated and shared (WDDM) memory, the seconds since another tenant left and since our engine started, and the
engine's last read lines.
usage: python tools/qwen4-gateway/slow_read.py   (one snapshot now, printed; nothing written)"""
import json
import os
import subprocess
import threading
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'bench', 'logs', 'slow_read')
ENGINE_LOG = os.path.join(ROOT, 'bench', 'logs', 'polystrata-engine.log')

# A pass of n tokens on latest (RTX 3070, 2026-12-09, `read's wall` runs): 1.24 s + 0.309 ms a token, i.e. ~2.1 s at
# 2.6K (the host copying ~15 GB of experts out of the mapped files) and 6.3 s at 16,384; a prompt is read in passes of
# at most 16,384 tokens.
PASS_TOKENS, PASS_BASE_S, PASS_TOKEN_S = 16384, 1.24, 0.000309
MIN_TOKENS = 2048          # shorter reads go through other paths (one call): no curve for them
SMI_GPU = ('timestamp,pstate,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,power.limit,temperature.gpu,'
           'utilization.gpu,utilization.memory,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,'
           'pcie.link.width.max,memory.used,memory.total,clocks_event_reasons.active,fan.speed')


def expected_read_s(tokens: int) -> float:
    full, rest = divmod(max(int(tokens), 0), PASS_TOKENS)
    return full * (PASS_BASE_S + PASS_TOKENS * PASS_TOKEN_S) + (PASS_BASE_S + rest * PASS_TOKEN_S if rest else 0.0)


def is_slow(prefill_s, tokens, factor: float = 2.0) -> bool:
    try:
        return int(tokens) >= MIN_TOKENS and float(prefill_s) > factor * expected_read_s(int(tokens))
    except (TypeError, ValueError):
        return False


def _smi(args):
    try:
        r = subprocess.run(['nvidia-smi', *args], capture_output=True, text=True, timeout=10,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return r.stdout.strip() if r.returncode == 0 else f'error {r.returncode}: {r.stderr.strip()[:200]}'
    except (OSError, subprocess.SubprocessError) as e:
        return f'error: {e}'


def card() -> dict:
    keys = SMI_GPU.split(',')
    line = _smi([f'--query-gpu={SMI_GPU}', '--format=csv,noheader,nounits'])
    vals = [v.strip() for v in line.splitlines()[0].split(',')] if line and not line.startswith('error') else []
    return dict(zip(keys, vals)) if len(vals) == len(keys) else {'error': line}


def tenants(own=()) -> dict:
    """every process with VRAM or engine load on the card (two PDH samples 1 s apart: load is a rate), our engine's
    shared (WDDM, system RAM) GPU memory, and nvidia-smi's compute apps"""
    out = {'compute_apps': _smi(['--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'])}
    try:
        import gpu_tenants
        import psutil
        g = gpu_tenants.reader()
        if g is None:
            return {**out, 'pdh': 'no reader'}
        g.sample()
        time.sleep(1.0)
        snap = g.sample()
        shared = g.shared_mib()
        rows = []
        for pid, s in snap.items():
            load = {k: round(v, 1) for k, v in s.get('engines', {}).items() if v >= 0.5}
            if s.get('vram_mib', 0) < 16 and not load and pid not in own:
                continue
            try:
                name = psutil.Process(pid).name()
            except psutil.Error:
                name = '?'
            rows.append({'pid': pid, 'name': name, 'ours': pid in own, 'vram_mib': round(s.get('vram_mib', 0)),
                         'shared_mib': round(shared.get(pid, 0)), 'engines': load})
        out['processes'] = sorted(rows, key=lambda r: -r['vram_mib'])
    except Exception as e:   # a snapshot is evidence, never a reason for a chat to fail
        out['pdh'] = f'error: {e}'
    return out


def engine_reads(path=ENGINE_LOG, n=12) -> list:
    try:
        with open(path, 'rb') as f:
            f.seek(max(0, os.path.getsize(path) - (256 << 10)))
            lines = f.read().decode('utf-8', 'replace').splitlines()
    except OSError:
        return []
    keep = [ln for ln in lines if 'strata-poly: read ' in ln or "read's wall" in ln or 'strata serve: prompt' in ln
            or 'VRAM pressure guard' in ln]
    return keep[-n:]


def snapshot(context: dict, own=()) -> dict:
    return {'at': time.strftime('%Y-%m-%d %I:%M:%S %p'), 'unix': time.time(), **context, 'card': card(),
            'tenants': tenants(own), 'engine_reads': engine_reads()}


class SlowReads:
    """check(stats, context_fn) after each chat: a slow read writes the snapshot at once and another `later_s` on, at
    most one pair every `gap_s` (a slow minute has several slow chats)."""

    def __init__(self, out_dir=OUT, later_s: float | None = 60.0, gap_s: float = 300.0, own_fn=None, wait=False):
        self.out_dir, self.later_s, self.gap_s, self.own_fn, self.wait = out_dir, later_s, gap_s, own_fn, wait
        self.last = 0.0
        self.lock = threading.Lock()

    def check(self, stats: dict, context_fn=None):
        tokens, prefill = stats.get('new_prompt_tokens'), stats.get('prefill_s')
        if not is_slow(prefill, tokens):
            return None
        with self.lock:
            now = time.time()
            if now - self.last < self.gap_s:
                return None
            self.last = now
        why = {'prefill_s': prefill, 'new_prompt_tokens': tokens, 'expected_read_s': round(expected_read_s(tokens), 2),
               'first_reasoning_s': stats.get('first_reasoning_s'), 'load': stats.get('load'),
               'active_chats': stats.get('active_chats')}
        os.makedirs(self.out_dir, exist_ok=True)
        stem = os.path.join(self.out_dir, time.strftime('%Y%m%d-%H%M%S'))
        path = f'{stem}-0.json'
        if self.wait:
            self._write(path, why, context_fn)
        else:   # (the chat's handler is not held up: ~1.5 s for nvidia-smi and two PDH samples)
            threading.Thread(target=self._write, args=(path, why, context_fn), daemon=True, name='slow-read').start()
        if self.later_s is not None:
            t = threading.Timer(self.later_s, self._write, args=(f'{stem}-60.json', why, context_fn))
            t.daemon = True
            t.start()
        return path

    def _write(self, path, why, context_fn):
        try:
            ctx = context_fn() if context_fn else {}
        except Exception as e:
            ctx = {'context_error': str(e)}
        own = set(self.own_fn()) if self.own_fn else set()
        rec = snapshot({'slow_read': why, **ctx}, own)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(rec, f, indent=1)
        return path


if __name__ == '__main__':
    print(json.dumps(snapshot({'manual': True}), indent=1))

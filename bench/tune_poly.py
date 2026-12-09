"""Tune PolyStrata flags on 4-bit OBLITERATUS (15K diagnostic and 256K recall) under hardware guard."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'bench'))
sys.path.insert(0, str(ROOT / 'tools/venv/Lib/site-packages'))

from compare_prefill import poly_chat, LOGS, CONFIG, MODEL
from engine_proc import Peaks, require_rtx3070, stop_server

CU13_BIN = str(ROOT / 'tools/polystrata-v0.2.20-poly.10/deps/nvidia/cu13/bin/x86_64')
sys.path.insert(0, str(ROOT / 'tools'))
import latest_engine  # noqa: E402


def run_one(name, fixture, extra_flags, env_extra):
    prompt = json.loads(fixture.read_text(encoding='utf-8'))
    body, tokens = prompt['body'], prompt['tokens']
    model = next(m for m in json.loads(CONFIG.read_text())['checkpoints'] if m['id'] == MODEL)
    # latest's exact launch (tools/latest_engine.py) on this checkpoint's model, with the flags under test on top
    cmd = latest_engine.command(model=ROOT / model['model'], extra=list(extra_flags))
    env = {**os.environ, **latest_engine.env()}
    env['PATH'] = CU13_BIN + os.pathsep + env.get('PATH', '')
    env.update(env_extra)
    require_rtx3070("tune_poly")
    start = perf_counter()
    logp = LOGS / f'obl-iq4-poly-{name}.log'
    with logp.open('w', encoding='utf-8') as lf:
        proc = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
            text=True, encoding='utf-8', creationflags=subprocess.CREATE_NO_WINDOW,
        )
        wd = Peaks(proc)
        try:
            res = poly_chat(proc, tokens, ROOT / model['model'], body['chat_template_kwargs']['enable_thinking'])
            res['ready_s'] = round(perf_counter() - start - res['wall_s'], 3)
        except Exception as e:
            res = {'error': wd.reason or str(e), 'correct': False}
        finally:
            wd.stop()
            stop_server(proc)
    lines = [l for l in logp.read_text(encoding='utf-8').splitlines() if 'strata serve:' in l]
    tail = lines[-1] if lines else ''
    print(json.dumps({'name': name, **{k: v for k, v in res.items() if k != 'answer'}, 'serve': tail}), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('sweep15k', 'ctx256k'), default='sweep15k')
    args = ap.parse_args()
    if args.mode == 'sweep15k':
        fix = LOGS / 'obl-iq4-prefill-request.json'
        configs = [
            ('mtp_base', [], {}),
            ('mtp_defer4', ['--defer-rank', '4'], {}),
            ('mtp_ts6_defer4', ['--tail-skip', '6', '--defer-rank', '4'], {}),
            ('mtp_ts4_defer4', ['--tail-skip', '4', '--defer-rank', '4'], {}),
        ]
        for name, extra, env_extra in configs:
            run_one(name, fix, extra, env_extra)
    else:
        fix = LOGS / 'obl-iq4-256k-request.json'
        run_one('ctx256k_mtp_defer4', fix, ['--defer-rank', '4'], {})


if __name__ == '__main__':
    main()

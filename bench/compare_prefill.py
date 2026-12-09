"""Compare engines on one rendered 15K-token xhigh request. Run with the gateway model unloaded."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter, strftime
from urllib.request import Request, urlopen

from ctx256k import CODES, prepare_request
from engine_proc import Peaks, require_rtx3070, stop_server
from scratch_profile import with_scratch_eprof
try:
    from run_ablation import wait_for_health
except ImportError:
    wait_for_health = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import latest_engine  # noqa: E402
LOGS = ROOT / 'bench/logs'
CONFIG = ROOT / 'tools/qwen4-gateway/checkpoints.json'
PORT = 8089
URL = f'http://127.0.0.1:{PORT}'
MODEL = latest_engine.checkpoint()['id']   # the checkpoint latest points at
OUTPUT = 512


def llama_chat(body, expected):
    body = {**body, 'stream': True, 'stream_options': {'include_usage': True}, 'n_predict': OUTPUT}
    request = Request(URL + '/v1/chat/completions', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
    start = perf_counter()
    answer = []
    stats = {}
    with urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b'data: {'):
                continue
            event = json.loads(line[6:])
            for choice in event['choices']:
                delta = choice.get('delta', {})
                if delta.get('reasoning_content'):
                    stats.setdefault('first_reasoning_s', round(perf_counter() - start, 3))
                if delta.get('content'):
                    answer.append(delta['content'])
                    if delta['content'].strip():
                        stats.setdefault('first_answer_s', round(perf_counter() - start, 3))
            if event.get('timings'):
                stats['timings'] = event['timings']
            if event.get('usage'):
                stats['actual_input_tokens'] = event['usage']['prompt_tokens']
    if stats.get('actual_input_tokens') != expected:
        raise RuntimeError(f'Expected {expected} input tokens, got {stats.get("actual_input_tokens")}')
    output = ''.join(answer)
    return {**stats, 'answer': output, 'correct': ' '.join(output.split()) == ' '.join(CODES),
            'wall_s': round(perf_counter() - start, 3)}


def poly_chat(proc, tokens, model_path, thinking, on_stage=None):
    sys.path.insert(0, str(ROOT / 'research/external/PolyStrata/terminal/tools'))
    from strata_tokenizer import Tokenizer

    tokenizer = Tokenizer.from_gguf(model_path)
    for line in proc.stdout:
        if line.startswith('READY '):
            break
    else:
        raise RuntimeError('PolyStrata exited before it was ready')
    if on_stage:
        on_stage('ready')
    started = perf_counter()
    proc.stdin.write(f'GEN {OUTPUT} temperature=0 ' + ','.join(map(str, tokens)) + '\n')
    proc.stdin.flush()
    result = {'slot_capacity': int(line.split()[1])}
    generated_ids = []
    reasoning_closed = not thinking
    reported = 0
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'PP' and int(fields[1]) >= reported + 16384:
            reported = int(fields[1])
            print(f'PolyStrata prefill {reported}/{fields[2]} at {fields[4]} tok/s', flush=True)
        if fields[0] == 'T':
            elapsed = round(perf_counter() - started, 3)
            if on_stage and not generated_ids:
                on_stage('first_token')
            result.setdefault('first_generated_token_s', elapsed)
            token = int(fields[1])
            generated_ids.append(token)
            piece = tokenizer.decode([token]).strip()
            if piece == '</think>':
                reasoning_closed = True
            elif reasoning_closed and piece and not piece.startswith('<|'):
                result.setdefault('first_answer_s', elapsed)
        if fields[0] == 'ERR':
            raise RuntimeError(line.strip())
        if fields[0] == 'DONE':
            if on_stage:
                on_stage('done')
            if int(fields[2]) != len(tokens) or int(fields[8]) != 0:
                raise RuntimeError('PolyStrata input count or reused-token count differed')
            answer = tokenizer.decode(generated_ids).split('</think>', 1)[-1]
            answer = answer.removesuffix('<|im_end|>')
            token_ids_sha12 = (
                hashlib.sha256(','.join(map(str, generated_ids)).encode('utf-8')).hexdigest()[:12]
                if generated_ids else None
            )
            return {**result, 'actual_input_tokens': int(fields[2]), 'prefill_ms': float(fields[3]),
                    'decode_ms': float(fields[4]), 'finish': fields[5],
                    'completion_tokens': len(generated_ids),
                    'generated_token_ids': generated_ids,
                    'token_ids_sha12': token_ids_sha12,
                    'answer': answer, 'correct': ' '.join(answer.split()) == ' '.join(CODES),
                    'wall_s': round(perf_counter() - started, 3)}
    raise RuntimeError('PolyStrata exited during generation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=LOGS / 'obl-iq4-prefill-request.json')
    mode = parser.add_subparsers(dest='engine', required=True)
    prepare = mode.add_parser('prepare')
    prepare.add_argument('--tokenizer-url', default='http://127.0.0.1:8099')
    prepare.add_argument('--tokens', type=int, default=14816)
    prepare.add_argument('--no-thinking', action='store_true')
    llama = mode.add_parser('llama')
    llama.add_argument('--batch', type=int, choices=(512, 1024, 2048), default=512)
    llama.add_argument('--binary', type=Path)
    llama.add_argument('--host-kv', action='store_true')
    llama.add_argument('--mmap', action='store_true')
    llama.add_argument('--no-warmup', action='store_true')
    poly = mode.add_parser('poly')
    poly.add_argument('--binary', type=Path, required=True)
    poly.add_argument('--draft', type=Path)
    args = parser.parse_args()
    prompt_file = args.fixture
    if args.engine == 'prepare':
        body, tokens, capacity = prepare_request(args.tokenizer_url, MODEL, args.tokens,
                                                 None if args.no_thinking else 'xhigh')
        if len(tokens) + OUTPUT > capacity:
            raise RuntimeError('The slot does not have room for the response')
        prompt_file.write_text(json.dumps({'body': body, 'tokens': tokens}), encoding='utf-8')
        print(f'Prepared {len(tokens)} input tokens')
        return

    prompt = json.loads(prompt_file.read_text(encoding='utf-8'))
    body, tokens = prompt['body'], prompt['tokens']
    model = next(model for model in json.loads(CONFIG.read_text())['checkpoints'] if model['id'] == MODEL)
    env = os.environ.copy()
    if args.engine == 'llama':
        flags = model['args'].copy()
        for flag in ('-b', '-ub'):
            flags[flags.index(flag) + 1] = str(args.batch)
        env.update(model['env'], Q4_KV_HOST=str(int(args.host_kv)), Q4_UVA_MAX_GIB='3')
        label = f'obl-iq4-ub{args.batch}' + ('-host-kv' if args.host_kv else '')
        if args.mmap:
            flags[flags.index('--load-mode') + 1] = 'mmap'
            label += '-mmap'
        if args.no_warmup:
            flags.append('--no-warmup')
            label += '-no-warmup'
        command = [str(args.binary or ROOT / model['binary']), '-m', str(ROOT / model['model']),
                   '--host', '127.0.0.1', '--port', str(PORT), '-c', str(model['context']), '-np', '1', '--no-webui', *flags]
    else:
        label = 'obl-iq4-polystrata'
        # latest's exact launch (tools/latest_engine.py) on this model, one request at a time, this run's drafter
        draft = ['--draft-model', str(args.draft)] if args.draft else ['--no-draft']
        command = latest_engine.command(args.binary, model=ROOT / model['model'], solo=True, extra=draft)
        command = [command[0]] + with_scratch_eprof(command[1:])
        if args.draft:
            label += '-dflash'
    if args.fixture != LOGS / 'obl-iq4-prefill-request.json':
        label += f'-{len(tokens)}t'

    require_rtx3070("compare_prefill")
    start = perf_counter()
    with (LOGS / f'{label}.log').open('w', encoding='utf-8') as engine_log:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE, stderr=engine_log,
                                stdout=engine_log if args.engine == 'llama' else subprocess.PIPE,
                                text=True, encoding='utf-8', creationflags=subprocess.CREATE_NO_WINDOW)
        watchdog = Peaks(proc)
        try:
            if args.engine == 'llama':
                if not wait_for_health(URL, proc):
                    raise RuntimeError('llama-server did not become ready')
                ready_s = round(perf_counter() - start, 3)
                result = {**llama_chat(body, len(tokens)), 'ready_s': ready_s}
            else:
                result = poly_chat(proc, tokens, ROOT / model['model'], body['chat_template_kwargs']['enable_thinking'])
                result['ready_s'] = round(perf_counter() - start - result['wall_s'], 3)
        except (OSError, RuntimeError) as error:
            result = {'error': watchdog.reason or str(error)}
        finally:
            watchdog.stop()
            stop_server(proc)
            if watchdog.reason:
                print(f'GPU guard stopped the engine: {watchdog.reason}')
    result.update(label=label, cmd=command, model=MODEL, input_tokens=len(tokens), ts=strftime('%Y-%m-%dT%H:%M:%S'))
    with (ROOT / 'bench/results.jsonl').open('a', encoding='utf-8') as output:
        output.write(json.dumps(result) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'cmd'}), flush=True)
    return int('error' in result)


if __name__ == '__main__':
    raise SystemExit(main())

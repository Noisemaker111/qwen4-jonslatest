"""Model controls and benchmark results shared by the dashboard and CLI."""

import json
import math
import threading
import time
import urllib.request
from argparse import Namespace
from pathlib import Path


VALID_ACTIONS = frozenset({'load', 'unload', 'context-test', 'quality-test'})
VALID_LOAD_KINDS = frozenset({'process_cold', 'hot_standby', 'warm'})
VALID_QUALITY_MODES = frozenset({'xhigh', 'direct'})
RETRY_CHAIN_WINDOW_S = 30.0
RECENT_503_WINDOW_S = 900.0
CONCURRENCY_POLL_TTL_S = 1.0


def _default_ram_guard_floor_gib():
    try:
        import engine_guard
        return float(engine_guard.MIN_FREE_RAM_GIB)
    except Exception:
        return 8.0


def _default_ram_guard_running_gib():
    try:
        import engine_guard
        return float(engine_guard.MIN_RUNNING_RAM_GIB)
    except Exception:
        return 4.0


class Workbench:
    def __init__(self, child, checkpoints, context, backend_url, results_path, probe):
        self.child = child
        self.checkpoints = checkpoints
        self.context = context
        self.backend_url = backend_url
        self.results_path = Path(results_path)
        self.probe = probe
        self.lock = threading.Lock()
        self.job = None
        self.chat_timings = {}
        self._in_flight = {}
        self.last_inference = None
        self._pending_failures = {}
        self._recent_503_ts = []
        self._last_retry_chain = None
        self._concurrency_cache = None
        self._concurrency_cache_at = 0.0
        now_ts = time.time()
        if self.results_path.exists():
            try:
                with self.results_path.open(encoding='utf-8', errors='replace') as results:
                    for line in results:
                        try:
                            record = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(record, dict):
                            continue
                        ct = record.get('chat_timing')
                        model = record.get('model')
                        if isinstance(ct, dict) and isinstance(model, str):
                            if 'load' in ct and ct.get('outcome', 'completed') == 'completed':
                                self.remember_chat(model, ct)
                            at_val = ct.get('at')
                            if (
                                ct.get('http_status') == 503
                                and isinstance(at_val, (int, float))
                                and at_val >= now_ts - RECENT_503_WINDOW_S
                            ):
                                self._recent_503_ts.append(float(at_val))
            except OSError:
                pass

    @staticmethod
    def _configured_batch_slots(cps, running_id):
        if not isinstance(cps, dict):
            return 1
        entry = cps.get(running_id) or cps.get('qwen4-jonslatest')
        if not isinstance(entry, dict):
            return 1
        if entry.get('backend') == 'polystrata' and entry.get('config'):
            cfg_path = Path(__file__).resolve().parent.parent.parent / entry['config']
            try:
                cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
                args = cfg.get('args') or []
                for idx, tok in enumerate(args):
                    if tok in ('--batch', '--slots') and idx + 1 < len(args):
                        return max(1, int(args[idx + 1]))
            except (ValueError, IndexError):
                pass
        return 1

    @staticmethod
    def _normalize_slot(raw_slot, idx):
        state = str(raw_slot.get('state') or ('processing' if raw_slot.get('is_processing') else 'idle'))
        if state == 'reading':
            phase = 'prefilling'
        elif state in ('decoding', 'generating'):
            phase = 'decoding'
        elif state == 'idle':
            phase = 'idle'
        else:
            phase = state
        prompt_tokens = raw_slot.get('prompt_tokens')
        if prompt_tokens is None:
            prompt_tokens = raw_slot.get('n_prompt_tokens')
        if prompt_tokens is None:
            prompt_tokens = raw_slot.get('held_tokens')
        cached_tokens = raw_slot.get('cached_tokens')
        if cached_tokens is None:
            cached_tokens = raw_slot.get('held_tokens') or 0
        decode_tps = raw_slot.get('tok_s')
        if decode_tps is None:
            decode_tps = raw_slot.get('decode_tps')
        return {
            'slot_id': int(raw_slot.get('slot', raw_slot.get('id', idx))),
            'state': state,
            'phase': phase,
            'prompt_tokens': int(prompt_tokens or 0),
            'cached_tokens': int(cached_tokens or 0),
            'gen_tokens': int(raw_slot.get('generated', raw_slot.get('gen_tokens', 0)) or 0),
            'decode_tps': round(float(decode_tps), 1) if isinstance(decode_tps, (int, float)) else None,
            'elapsed_s': round(float(raw_slot['elapsed_s']), 1) if isinstance(raw_slot.get('elapsed_s'), (int, float)) else None,
        }

    def _fetch_backend_json(self, path, timeout=0.5):
        url = f"{self.backend_url.rstrip('/')}{path}"
        req = urllib.request.Request(url, headers={'Accept': 'application/json'}, method='GET')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode('utf-8', errors='replace'))

    def _poll_polystrata_concurrency(self, alive, running, cps):
        now_mono = time.monotonic()
        with self.lock:
            cached = self._concurrency_cache
            cached_at = self._concurrency_cache_at
        if cached is not None and (now_mono - cached_at) < CONCURRENCY_POLL_TTL_S and cached.get('_running') == running:
            return cached

        default_slots = self._configured_batch_slots(cps, running)
        polled = {
            '_running': running,
            'max_batch_slots': default_slots,
            'queued_chats': 0,
            'parked_conversations': 0,
            'parked_tokens': 0,
            'parked_mib': 0.0,
            'slots': [],
        }

        is_poly = bool(alive and running and getattr(self.child, 'backend', None) == 'polystrata')
        if is_poly:
            metrics = None
            try:
                metrics = self._fetch_backend_json('/metrics', timeout=0.5)
            except Exception:
                metrics = None
            if isinstance(metrics, dict):
                live = metrics.get('live') if isinstance(metrics.get('live'), dict) else {}
                raw_slots = live.get('slots') if isinstance(live.get('slots'), list) else []
                polled['max_batch_slots'] = max(
                    1, int(live.get('parallel') or len(raw_slots) or default_slots)
                )
                polled['queued_chats'] = int(live.get('queued') or 0) + int(live.get('waiting') or 0)
                polled['slots'] = [
                    self._normalize_slot(s, idx) for idx, s in enumerate(raw_slots) if isinstance(s, dict)
                ]
                cc = metrics.get('conversation_cache') if isinstance(metrics.get('conversation_cache'), dict) else {}
                parked_n = int(cc.get('parked') or 0)
                polled['parked_conversations'] = parked_n
                toks = cc.get('tokens')
                if toks is None and parked_n > 0:
                    toks = cc.get('last_tokens')
                polled['parked_tokens'] = int(toks or 0) if parked_n > 0 else 0
                raw_bytes = cc.get('bytes')
                if isinstance(raw_bytes, (int, float)):
                    polled['parked_mib'] = round(float(raw_bytes) / (1024.0 * 1024.0), 1)
                elif isinstance(cc.get('mib'), (int, float)):
                    polled['parked_mib'] = round(float(cc['mib']), 1)
            else:
                try:
                    raw_slots = self._fetch_backend_json('/slots', timeout=0.5)
                except Exception:
                    raw_slots = None
                if isinstance(raw_slots, list):
                    polled['max_batch_slots'] = max(1, len(raw_slots) or default_slots)
                    polled['slots'] = [
                        self._normalize_slot(s, idx) for idx, s in enumerate(raw_slots) if isinstance(s, dict)
                    ]

        with self.lock:
            self._concurrency_cache = polled
            self._concurrency_cache_at = now_mono
        return polled

    def invalidate_concurrency_cache(self):
        with self.lock:
            self._concurrency_cache = None
            self._concurrency_cache_at = 0.0

    def status(self):
        proc = self.child.proc
        alive = bool(proc and proc.poll() is None)
        running = self.child.loaded_id if alive else None
        now_ts = time.time()
        with self.lock:
            job = self.job.copy() if self.job else None
            chat_timings = self.chat_timings.copy()
            in_flight_items = list(self._in_flight.items())
            last_inference = self.last_inference.copy() if self.last_inference else None
            self._recent_503_ts = [ts for ts in self._recent_503_ts if ts >= now_ts - RECENT_503_WINDOW_S]
            recent_503_count_15m = len(self._recent_503_ts)
            last_retry_chain = dict(self._last_retry_chain) if self._last_retry_chain else None
        try:
            cps = self.checkpoints()
            config_error = None
        except Exception as exc:
            cps = {}
            config_error = str(exc)
        polled = self._poll_polystrata_concurrency(alive, running, cps)
        slots = [dict(s) for s in polled['slots']]
        busy_slots = sum(1 for s in slots if s.get('state') != 'idle')
        active_chats = max(int(self.child.active), busy_slots)
        concurrency = {
            'active_chats': active_chats,
            'max_batch_slots': int(polled['max_batch_slots']),
            'queued_chats': int(polled['queued_chats']),
            'parked_conversations': int(polled['parked_conversations']),
            'parked_tokens': int(polled['parked_tokens']),
            'parked_mib': float(polled['parked_mib']),
            'slots': slots,
            'recent_503_count_15m': recent_503_count_15m,
            'last_retry_chain': last_retry_chain,
        }
        out = {
            'running': running,
            'standby': self.child.id if alive and not running else None,
            'loading': self.child.loading_id if alive and not running else None,
            'active_requests': self.child.active,
            'concurrency': concurrency,
            'in_flight': [
                timing.in_flight_snapshot(req_id, model_id, path)
                for req_id, (model_id, path, timing) in in_flight_items
            ],
            'last_inference': last_inference,
            'job': job,
            'chat_timings': chat_timings,
            'models': [
                {**{key: model[key] for key in ('id', 'name', 'quant', 'model') if key in model},
                 'alias_of': model.get('alias_of'),
                 'context': model.get('context', self.context)}
                for model in cps.values()
            ],
        }
        if config_error:
            out['config_error'] = config_error
        return out

    def start(self, action, request):
        if action not in VALID_ACTIONS:
            return 400, {'error': f'unknown action {action!r}'}
        model = request.get('model')
        target = request.get('tokens', 32768)
        checkpoints = {}
        if action != 'unload':
            try:
                checkpoints = self.checkpoints()
            except Exception as exc:
                return 500, {'error': f'checkpoint config error: {exc}'}
            if not isinstance(model, str) or model not in checkpoints:
                return 400, {'error': 'choose an installed model'}
        if action == 'context-test':
            from bench.ctx256k import OUTPUT_TOKENS
            capacity = checkpoints[model].get('context', self.context)
            if type(target) is not int or target <= 0 or target + OUTPUT_TOKENS > capacity:
                return 400, {'error': f'input plus {OUTPUT_TOKENS} output tokens must fit the {capacity}-token slot'}

        quality_opts = {}
        if action == 'quality-test':
            mode = request.get('mode') or 'direct'
            if mode not in VALID_QUALITY_MODES:
                return 400, {'error': f'invalid mode {mode!r} (expected xhigh or direct)'}
            full = bool(request.get('full', False))
            max_tokens = request.get('max_tokens')
            if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
                return 400, {'error': 'max_tokens must be a positive integer'}
            if max_tokens is None:
                max_tokens = 4096 if mode == 'xhigh' else 512
            reuse_results = request.get('reuse_results')
            if reuse_results is not None and not isinstance(reuse_results, str):
                return 400, {'error': 'reuse_results must be a string path'}
            quality_opts = {
                'mode': mode,
                'full': full,
                'max_tokens': max_tokens,
                'reuse_results': reuse_results or '',
                'allow_unsafe_local_exec': bool(request.get('allow_unsafe_local_exec', False)),
                'checkpoint': checkpoints.get(model),
            }

        min_combined_pct = request.get('min_combined_pct')
        if min_combined_pct is not None:
            if (
                isinstance(min_combined_pct, bool)
                or not isinstance(min_combined_pct, (int, float))
                or not math.isfinite(float(min_combined_pct))
                or not (0.0 <= float(min_combined_pct) <= 100.0)
            ):
                return 400, {'error': f'min_combined_pct must be a finite percentage in [0, 100], got {min_combined_pct!r}'}

        force = bool(request.get('force', False))
        if action == 'unload' and not force:
            check_fn = getattr(self.child, 'check_unload_allowed', None)
            if callable(check_fn):
                blocked = check_fn(force=False)
                if blocked:
                    return 409, {'error': blocked}

        with self.lock:
            if self.job and self.job['status'] == 'running':
                return 409, {'error': 'a model action is already running'}
            self.job = {'action': action, 'model': model, 'status': 'running', 'started': time.time()}
            if action == 'unload' and force:
                self.job['force'] = True
            if quality_opts:
                self.job.update(
                    mode=quality_opts['mode'],
                    full=quality_opts['full'],
                    max_tokens=quality_opts['max_tokens'],
                )
            job = self.job.copy()
            threading.Thread(
                target=self._run, args=(action, model, target, min_combined_pct, quality_opts, force), daemon=True
            ).start()
        return 202, job

    def cancel_test(self):
        with self.lock:
            if not self.job or self.job['action'] not in ('context-test', 'quality-test') or self.job['status'] != 'running':
                return 409, {'error': 'no model test is running'}
            if not self.child.cancel_exclusive():
                return 409, {'error': 'the test does not own the model'}
            self.job['cancel_requested'] = True
            return 202, self.job.copy()

    def _run(self, action, model, target, min_combined_pct=None, quality_opts=None, force=False):
        outcome = {}
        quality_opts = quality_opts or {}
        try:
            if action == 'unload':
                try:
                    error = self.child.unload_idle(force=force)
                except TypeError:
                    error = self.child.unload_idle()
                if error:
                    raise RuntimeError(error)
                self.invalidate_concurrency_cache()
            else:
                error = self.child.acquire(model, exclusive=True)
                if error:
                    raise RuntimeError(error)
                try:
                    if action == 'context-test':
                        result, passed = self.probe(self.backend_url, self.backend_url, model, target)
                        outcome['result'] = result
                        self.results_path.parent.mkdir(parents=True, exist_ok=True)
                        with self.results_path.open('a', encoding='utf-8') as output:
                            output.write(json.dumps({
                                'label': f'{model} context {target}',
                                'model': model,
                                'context_probes': [result],
                                'passed': passed,
                                'ts': time.strftime('%Y-%m-%dT%H:%M:%S'),
                            }) + '\n')
                        if not passed:
                            raise RuntimeError('The exact-token recall check failed')
                    elif action == 'quality-test':
                        from bench.eval_suite import compute_checkpoint_sigs, evaluate
                        mode = quality_opts.get('mode', 'direct')
                        full = bool(quality_opts.get('full', False))
                        max_tokens = int(quality_opts.get('max_tokens', 4096 if mode == 'xhigh' else 512))
                        reuse_results = quality_opts.get('reuse_results', '')
                        allow_unsafe = bool(quality_opts.get('allow_unsafe_local_exec', False))
                        n_he = 164 if full else 20
                        n_gsm = 300 if full else 20
                        thinking = (mode == 'xhigh')
                        reasoning_effort = 'xhigh' if mode == 'xhigh' else 'none'
                        repo_root = Path(__file__).resolve().parent.parent.parent
                        model_sig, binary_sig, template_sig = compute_checkpoint_sigs(
                            quality_opts.get('checkpoint'), root=repo_root
                        )
                        scope = 'full' if full else 'sample'
                        label = f'{model} HumanEval and GSM8K {scope} ({mode}, max_tokens={max_tokens})'
                        datasets_file = self.results_path.with_name('datasets_full.json' if full else 'datasets.json')
                        result = evaluate(Namespace(
                            url=self.backend_url,
                            model=model,
                            candidate_id=model,
                            label=label,
                            mode=mode,
                            reasoning_effort=reasoning_effort,
                            datasets=datasets_file,
                            n_he=n_he,
                            n_gsm=n_gsm,
                            full=full,
                            max_tokens=max_tokens,
                            thinking=thinking,
                            reuse_results=reuse_results,
                            model_sig=model_sig,
                            binary_sig=binary_sig,
                            template_sig=template_sig,
                            min_combined_pct=min_combined_pct,
                            allow_unsafe_local_exec=allow_unsafe,
                        ), report=self.quality_progress)
                        outcome['result'] = result
                        outcome['terminal_status'] = result.get('status', 'INCOMPLETE')
                        outcome['promotion_eligible'] = bool(result.get('promotion_eligible', False))
                        self.results_path.parent.mkdir(parents=True, exist_ok=True)
                        with self.results_path.open('a', encoding='utf-8') as output:
                            output.write(json.dumps({'label': label, 'model': model, 'eval': result,
                                                     'ts': time.strftime('%Y-%m-%dT%H:%M:%S')}) + '\n')
                finally:
                    self.child.release(exclusive=True)
        except Exception as error:
            outcome.update(status='failed', error=str(error))
            if action == 'quality-test':
                outcome.setdefault('terminal_status', 'INCOMPLETE')
        else:
            outcome['status'] = 'completed'
        with self.lock:
            if self.job.get('cancel_requested') and 'result' not in outcome:
                outcome = {'status': 'cancelled'}
                if action == 'quality-test':
                    outcome['terminal_status'] = 'INCOMPLETE'
            self.job.update(outcome, finished=time.time())

    def quality_progress(self, message, **_):
        with self.lock:
            if self.job:
                self.job['progress'] = message.split(']', 1)[0].lstrip('[')

    def register_in_flight(self, request_id, model_id, path, timing):
        with self.lock:
            self._in_flight[request_id] = (model_id, path, timing)
            self._concurrency_cache = None

    def finish_in_flight(self, request_id, last_event=None):
        with self.lock:
            self._in_flight.pop(request_id, None)
            self._concurrency_cache = None
            if isinstance(last_event, dict):
                self.last_inference = dict(last_event)

    def correlate_chat_attempt(self, model, stats, http_status=200):
        """Correlate consecutive failed/503 attempts with the eventual 200 completion on the same model."""
        key = str(model or 'unknown')
        now = float(stats.get('at') or time.time())
        wall_s = float(stats.get('wall_s') or 0.0)
        started_at = now - wall_s
        outcome = str(stats.get('outcome') or 'completed')
        status_code = int(http_status)
        stats['http_status'] = status_code

        with self.lock:
            self._recent_503_ts = [ts for ts in self._recent_503_ts if ts >= now - RECENT_503_WINDOW_S]
            is_failure = (outcome != 'completed') or (status_code >= 400)
            if is_failure:
                if status_code == 503:
                    self._recent_503_ts.append(now)
                bucket = [
                    e for e in self._pending_failures.get(key, [])
                    if e['at'] >= started_at - RETRY_CHAIN_WINDOW_S
                ]
                bucket.append({
                    'started_at': started_at,
                    'at': now,
                    'outcome': outcome,
                    'http_status': status_code,
                    'error': stats.get('error'),
                })
                self._pending_failures[key] = bucket
                stats['retry_count'] = len(bucket)
                first_started = min(e['started_at'] for e in bucket)
                stats['retry_wait_s'] = round(max(0.0, now - first_started), 3)
                stats['user_perceived_wall_s'] = stats['retry_wait_s']
                return stats

            pending = [
                e for e in self._pending_failures.pop(key, [])
                if e['at'] >= started_at - RETRY_CHAIN_WINDOW_S
            ]
            if pending:
                first_started = min(e['started_at'] for e in pending)
                retry_wait_s = round(max(0.0, started_at - first_started), 3)
                retry_count = len(pending)
                stats['retry_count'] = retry_count
                stats['retry_wait_s'] = retry_wait_s
                if isinstance(stats.get('first_reasoning_s'), (int, float)):
                    stats['user_perceived_first_reasoning_s'] = round(
                        retry_wait_s + float(stats['first_reasoning_s']), 3
                    )
                if isinstance(stats.get('first_answer_or_tool_s'), (int, float)):
                    stats['user_perceived_first_answer_or_tool_s'] = round(
                        retry_wait_s + float(stats['first_answer_or_tool_s']), 3
                    )
                stats['user_perceived_wall_s'] = round(retry_wait_s + wall_s, 3)
                self._last_retry_chain = {
                    'model': key,
                    'at': now,
                    'retry_count': retry_count,
                    'retry_wait_s': retry_wait_s,
                    'user_perceived_first_reasoning_s': stats.get('user_perceived_first_reasoning_s'),
                    'user_perceived_answer_or_tool_s': stats.get('user_perceived_first_answer_or_tool_s'),
                    'user_perceived_wall_s': stats['user_perceived_wall_s'],
                    'outcomes': [e['outcome'] for e in pending],
                    'http_statuses': [e['http_status'] for e in pending],
                }
            else:
                stats.setdefault('retry_count', 0)
                stats.setdefault('retry_wait_s', 0.0)
                if isinstance(stats.get('first_reasoning_s'), (int, float)):
                    stats.setdefault('user_perceived_first_reasoning_s', round(float(stats['first_reasoning_s']), 3))
                if isinstance(stats.get('first_answer_or_tool_s'), (int, float)):
                    stats.setdefault('user_perceived_first_answer_or_tool_s', round(float(stats['first_answer_or_tool_s']), 3))
                stats.setdefault('user_perceived_wall_s', round(wall_s, 3))
        return stats

    def record_chat(self, model, stats):
        with self.lock:
            if stats.get('outcome', 'completed') == 'completed' and (
                'first_reasoning_s' in stats or 'first_answer_or_tool_s' in stats
            ):
                self.remember_chat(model, stats)
            self.results_path.parent.mkdir(parents=True, exist_ok=True)
            with self.results_path.open('a', encoding='utf-8') as output:
                output.write(json.dumps({'model': model, 'chat_timing': stats}) + '\n')

    def remember_chat(self, model, stats):
        if stats.get('outcome', 'completed') != 'completed':
            return
        load_key = stats.get('load')
        if not load_key:
            return
        previous = self.chat_timings.get(model, {})
        self.chat_timings[model] = {**previous, load_key: stats}


class ChatTiming:
    def __init__(
        self,
        reasoning_effort,
        ram_guard_floor_gib=None,
        ram_guard_launch_gib=None,
        ram_guard_running_gib=None,
    ):
        self.start = time.monotonic()
        self.started_at_ms = int(time.time() * 1000)
        self.phase = 'acquiring'
        self._live_tokens = 0
        self.pending = b''
        if ram_guard_launch_gib is not None:
            launch_gib = float(ram_guard_launch_gib)
        elif ram_guard_floor_gib is not None:
            launch_gib = float(ram_guard_floor_gib)
        else:
            launch_gib = _default_ram_guard_floor_gib()
        running_gib = (
            _default_ram_guard_running_gib()
            if ram_guard_running_gib is None
            else float(ram_guard_running_gib)
        )
        self.stats = {
            'reasoning_effort': reasoning_effort,
            'ram_guard_floor_gib': launch_gib,
            'ram_guard_launch_gib': launch_gib,
            'ram_guard_running_gib': running_gib,
            'attempts': [],
        }
        self.completed = False

    def record_attempt(self, kind, outcome, reason=None, load_kind=None):
        entry = {
            'at_s': round(time.monotonic() - self.start, 3),
            'kind': kind,
            'outcome': outcome,
        }
        if load_kind is not None:
            entry['load_kind'] = load_kind
        if reason is not None:
            entry['reason'] = str(reason)
        self.stats['attempts'].append(entry)

    def fail(self, outcome, reason, kind=None, load_kind=None):
        self.stats['outcome'] = outcome
        self.stats['error'] = str(reason)
        if kind is not None:
            self.record_attempt(kind, outcome, reason=reason, load_kind=load_kind)

    def ready(self, load, load_kind=None):
        if load_kind is None:
            load_kind = 'warm' if load == 'warm' else 'process_cold'
        if load_kind not in VALID_LOAD_KINDS:
            raise ValueError(f'invalid load_kind {load_kind!r}')
        self.phase = 'prefilling'
        self.stats.update(
            load=load,
            load_kind=load_kind,
            ready_s=round(time.monotonic() - self.start, 3),
        )

    def _apply_timings_and_usage(self, event):
        usage = event.get('usage')
        if isinstance(usage, dict):
            self.stats.update(
                prompt_tokens=usage.get('prompt_tokens'),
                completion_tokens=usage.get('completion_tokens'),
            )
        timings = event.get('timings')
        if isinstance(timings, dict):
            prompt_ms = timings.get('prompt_ms')
            self.stats.update(
                prefill_s=round((prompt_ms or 0) / 1000, 3),
                new_prompt_tokens=timings.get('prompt_n'),
                decode_tps=timings.get('predicted_per_second'),
            )
            if isinstance(timings.get('predicted_ms'), (int, float)):
                self.stats['decode_ms'] = round(float(timings['predicted_ms']), 1)
            if isinstance(timings.get('prompt_per_second'), (int, float)):
                self.stats['prefill_tps'] = round(float(timings['prompt_per_second']), 1)
            if isinstance(timings.get('draft_n_accepted'), (int, float)):
                self.stats['mtp_accepted'] = int(timings['draft_n_accepted'])
            if isinstance(timings.get('draft_n'), (int, float)):
                self.stats['mtp_drafted'] = int(timings['draft_n'])
            if self.stats.get('completion_tokens') is None and isinstance(timings.get('predicted_n'), (int, float)):
                self.stats['completion_tokens'] = int(timings['predicted_n'])

    def feed_json(self, raw_bytes):
        if not raw_bytes:
            return
        try:
            event = json.loads(raw_bytes)
        except (ValueError, UnicodeError):
            return
        if not isinstance(event, dict):
            return
        elapsed = round(time.monotonic() - self.start, 3)
        self._apply_timings_and_usage(event)
        for choice in (event.get('choices') or []):
            if not isinstance(choice, dict):
                continue
            msg = choice.get('message') if isinstance(choice.get('message'), dict) else choice
            if msg.get('reasoning_content'):
                self.stats.setdefault('first_reasoning_s', elapsed)
            if (msg.get('content') or msg.get('text') or '').strip():
                self.stats.setdefault('first_text_s', elapsed)
                self.stats.setdefault('first_answer_or_tool_s', elapsed)
            tool_name = next(
                (
                    (call.get('function') or {}).get('name')
                    for call in (msg.get('tool_calls') or [])
                    if isinstance(call, dict) and (call.get('function') or {}).get('name')
                ),
                None,
            )
            if tool_name:
                self.stats.setdefault('first_tool_s', elapsed)
                self.stats.setdefault('first_tool_name', tool_name)
                self.stats.setdefault('first_answer_or_tool_s', elapsed)
        self.completed = True
        self.phase = 'completed'

    def in_flight_snapshot(self, request_id, model_id, path):
        elapsed_ms = round((time.monotonic() - self.start) * 1000.0, 1)
        gen_toks = self.stats.get('completion_tokens')
        if gen_toks is None and self._live_tokens > 0:
            gen_toks = self._live_tokens
        return {
            'request_id': str(request_id),
            'model_id': str(model_id),
            'path': str(path),
            'phase': self.phase,
            'load_kind': self.stats.get('load_kind'),
            'started_at_ms': self.started_at_ms,
            'elapsed_ms': elapsed_ms,
            'prompt_tokens': self.stats.get('prompt_tokens') or self.stats.get('new_prompt_tokens'),
            'gen_tokens': gen_toks,
            'decode_tps': self.stats.get('decode_tps'),
            'prefill_tps': self.stats.get('prefill_tps'),
        }

    def feed(self, chunk):
        lines = (self.pending + chunk).split(b'\n')
        self.pending = lines.pop()
        for line in lines:
            if line.rstrip() == b'data: [DONE]':
                self.completed = True
                self.phase = 'completed'
                continue
            if not line.startswith(b'data: {'):
                continue
            try:
                event = json.loads(line[6:])
            except (ValueError, UnicodeError):
                continue
            if not isinstance(event, dict):
                continue
            elapsed = round(time.monotonic() - self.start, 3)
            for choice in (event.get('choices') or []):
                if not isinstance(choice, dict):
                    continue
                delta = choice.get('delta') or {}
                if not isinstance(delta, dict):
                    continue
                if delta.get('reasoning_content'):
                    self.phase = 'reasoning'
                    self._live_tokens += 1
                    self.stats.setdefault('first_reasoning_s', elapsed)
                has_text = bool((delta.get('content') or '').strip())
                if delta.get('content'):
                    self.phase = 'generating'
                    self._live_tokens += 1
                tool_name = next(
                    (
                        (call.get('function') or {}).get('name')
                        for call in (delta.get('tool_calls') or [])
                        if isinstance(call, dict) and (call.get('function') or {}).get('name')
                    ),
                    None,
                )
                if has_text:
                    self.stats.setdefault('first_text_s', elapsed)
                    self.stats.setdefault('first_answer_or_tool_s', elapsed)
                if tool_name:
                    self.phase = 'generating'
                    self._live_tokens += 1
                    self.stats.setdefault('first_tool_s', elapsed)
                    self.stats.setdefault('first_tool_name', tool_name)
                    self.stats.setdefault('first_answer_or_tool_s', elapsed)
            self._apply_timings_and_usage(event)

    def finish(self):
        outcome = self.stats.get('outcome')
        if outcome is None:
            outcome = 'completed' if self.completed else 'incomplete'
        return {
            **self.stats,
            'outcome': outcome,
            'wall_s': round(time.monotonic() - self.start, 3),
            'at': time.time(),
        }

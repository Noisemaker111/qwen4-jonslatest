#!/usr/bin/env python3
"""Fast (<2s), CPU-only, zero-GPU self-test suite for Qwen4 project tooling."""
import gc
import io
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'qwen4-gateway'))

import gateway
import control
import cli as gateway_cli
from tools.dashboard import dashboard
import engine_guard
from bench import ab_unified_poly, engine_proc, eval_suite
from tools import strip_ple_shard, remote_status, telemetry as telemetry_mod
from colab import adopt_browser_session, cu, job as colab_job


class FakeProc:
    def __init__(self, alive=True):
        self._alive = alive
        self.killed = False
        self.terminated = False

    def poll(self):
        return None if self._alive else 0

    def terminate(self):
        self.terminated = True
        self._alive = False

    def kill(self):
        self.killed = True
        self._alive = False

    def wait(self, timeout=None):
        self._alive = False
        return 0


class TestGatewayConfigValidation(unittest.TestCase):
    def test_real_repo_configs_are_valid(self):
        cfg = gateway.load_and_validate_config(gateway.CONFIG, root=ROOT)
        self.assertIn('checkpoints', cfg)
        self.assertGreater(len(cfg['checkpoints']), 0)

    def test_catches_engine_args_typo_in_checkpoints(self):
        bad = {
            'checkpoints': [{
                'id': 'qwen4-test',
                'name': 'Test',
                'binary': 'a.exe',
                'model': 'm.gguf',
                'engine_args': ['-ngl', '99'],
            }]
        }
        with self.assertRaises(gateway.ConfigError) as ctx:
            gateway.validate_checkpoint_config(bad, root=None)
        self.assertIn("did you mean 'args'", str(ctx.exception))

    def test_catches_engine_args_typo_in_polystrata_config(self):
        bad = {'exe': 'strata-poly.exe', 'engine_args': ['--serve']}
        with self.assertRaises(gateway.ConfigError) as ctx:
            gateway.validate_polystrata_config(bad, source='test.json')
        self.assertIn("did you mean 'args'", str(ctx.exception))

    def test_catches_duplicate_ids_and_missing_polystrata_config(self):
        dup = {
            'checkpoints': [
                {'id': 'dup', 'name': 'A', 'binary': 'a', 'model': 'm'},
                {'id': 'dup', 'name': 'B', 'binary': 'a', 'model': 'm'},
            ]
        }
        with self.assertRaises(gateway.ConfigError):
            gateway.validate_checkpoint_config(dup, root=None)

        no_cfg = {
            'checkpoints': [
                {'id': 'p1', 'name': 'P', 'binary': 'a', 'model': 'm', 'backend': 'polystrata'},
            ]
        }
        with self.assertRaises(gateway.ConfigError):
            gateway.validate_checkpoint_config(no_cfg, root=None)


class _GatewayLogIsolationMixin:
    """Redirect gateway.LOGDIR to a temporary directory so tests never touch bench/logs/gateway.log."""

    def setUp(self):
        super().setUp()
        self._gw_log_td = tempfile.TemporaryDirectory()
        self._gw_log_patcher = mock.patch.object(gateway, 'LOGDIR', self._gw_log_td.name)
        self._gw_log_patcher.start()
        self.addCleanup(self._gw_log_td.cleanup)
        self.addCleanup(self._gw_log_patcher.stop)


class TestGatewayStateAndErrors(_GatewayLogIsolationMixin, unittest.TestCase):
    def test_lazy_standby_load_and_unload_cycle(self):
        ch = gateway.Child()
        fake_proc = FakeProc(alive=True)
        ch.proc = fake_proc
        ch.id = 'qwen4-09-obl-iq4-poly-q8ple'
        ch.backend = 'polystrata'
        ch.loaded_id = None

        fake_cps = {
            'qwen4-jonslatest': {
                'id': 'qwen4-jonslatest',
                'alias_of': 'qwen4-09-obl-iq4-poly-q8ple',
                'backend': 'polystrata',
                'name': 'Latest',
                'binary': 'b',
                'model': 'm',
                'config': 'c.json',
            },
            'qwen4-09-obl-iq4-poly-q8ple': {
                'id': 'qwen4-09-obl-iq4-poly-q8ple',
                'backend': 'polystrata',
                'name': '09',
                'binary': 'b',
                'model': 'm',
                'config': 'c.json',
            },
        }

        class DummyWatchdog:
            def __init__(self, proc, **_):
                self.proc = proc
                self.reason = None

            def stop(self):
                pass

        with mock.patch.object(gateway, 'checkpoints', return_value=fake_cps), \
             mock.patch.object(gateway, 'check', return_value=45), \
             mock.patch.object(gateway, 'Watchdog', DummyWatchdog), \
             mock.patch.object(ch, '_poly_post', return_value=(200, {'ok': True})) as post_mock:
            err = ch.acquire('qwen4-jonslatest')
            self.assertIsNone(err)
            self.assertEqual(ch.loaded_id, 'qwen4-09-obl-iq4-poly-q8ple')
            self.assertEqual(ch.active, 1)
            post_mock.assert_called_with('/v1/load', timeout=180)

            # Warm reuse should not call /v1/load again
            post_mock.reset_mock()
            err2 = ch.acquire('qwen4-jonslatest')
            self.assertIsNone(err2)
            self.assertEqual(ch.active, 2)
            post_mock.assert_not_called()

            # Unload while active is rejected
            self.assertIsNotNone(ch.unload_idle())

            ch.release()
            ch.release()
            ch.release()  # extra release must not go negative
            self.assertEqual(ch.active, 0)

            # Unload stops the child cleanly (single loading pipeline, no half-loaded standby)
            self.assertIsNone(ch.unload_idle())
            self.assertIsNone(ch.loaded_id)
            self.assertIsNone(ch.proc)

    def test_checkpoint_aliases_resolve_and_reject_duplicates(self):
        cps = gateway.checkpoints()
        self.assertIn('jonmodel-fast', cps)
        self.assertEqual(cps['jonmodel-fast'].get('alias_of'), 'qwen4-09-obl-iq4-poly-q8ple')
        self.assertIn('jonmodel-smart', cps)
        self.assertEqual(cps['jonmodel-smart'].get('alias_of'), 'qwen4-14-obl-dp-q6q8-poly')
        self.assertIn('qwen4-jonslatest', cps)
        bad = {
            'checkpoints': [
                {'id': 'a', 'name': 'A', 'binary': 'b', 'model': 'm', 'aliases': ['dup']},
                {'id': 'b', 'name': 'B', 'binary': 'b', 'model': 'm', 'aliases': ['dup']},
            ]
        }
        with self.assertRaises(gateway.ConfigError):
            gateway.validate_checkpoint_config(bad, root=None, check_polystrata_configs=False)

    def test_read_body_rejects_bad_content_length(self):
        h = object.__new__(gateway.Handler)
        h.headers = {'Content-Length': 'abc'}
        h.rfile = io.BytesIO(b'')
        _, err = h._read_body()
        self.assertEqual(err[0], 400)

        h.headers = {'Content-Length': '-5'}
        _, err = h._read_body()
        self.assertEqual(err[0], 400)

        h.headers = {'Content-Length': str(gateway.MAX_BODY_BYTES + 1)}
        _, err = h._read_body()
        self.assertEqual(err[0], 413)

        h.headers = {'Content-Length': '2'}
        h.rfile = io.BytesIO(b'{}')
        body, err = h._read_body()
        self.assertIsNone(err)
        self.assertEqual(body, b'{}')

    def test_guard_blocker_refuses_unchanged_ram_and_recovers_immediately_when_safe(self):
        fake_cp = {'m1': {'id': 'm1', 'backend': 'polystrata', 'binary': 'x.exe', 'model': 'm.gguf', 'env': {}, 'args': []}}

        class FakeProc:
            def poll(self):
                return None

        class FakeWatchdog:
            def __init__(self, reason=None):
                self.reason = reason
            def stop(self):
                pass

        # 1. Mid-run RAM kill with unchanged config & unrecovered RAM refuses reload without spawning
        child = gateway.Child()
        child.id = 'm1'
        child.proc = FakeProc()
        child._last_fingerprint = child._config_fingerprint(fake_cp['m1'])
        child.watchdog = FakeWatchdog('only 7.2 GiB RAM free (need 8.0)')
        with mock.patch.object(gateway, 'stop_server'), \
             mock.patch.object(child, '_avail_ram_gib', return_value=46.0):
            child.stop()
        self.assertIsNotNone(child._guard_blocker)

        spawned = []
        with mock.patch.object(gateway, 'checkpoints', return_value=fake_cp), \
             mock.patch.object(gateway, 'check', return_value=45), \
             mock.patch.object(child, '_avail_ram_gib', return_value=46.5), \
             mock.patch.object(child, '_spawn_polystrata', side_effect=lambda *a, **k: spawned.append(a)):
            err = child.acquire('m1')
            self.assertIsNotNone(err)
            self.assertIn('not reloading m1', err)
            self.assertEqual(spawned, [])

        # 2. Once RAM recovers (>= +1.5 GiB), the very first safe request proceeds immediately (0 s wait)
        child.proc = FakeProc()
        child.id = 'm1'
        child.backend = 'polystrata'
        child.loaded_id = None
        with mock.patch.object(gateway, 'checkpoints', return_value=fake_cp), \
             mock.patch.object(gateway, 'check', return_value=45), \
             mock.patch.object(child, '_avail_ram_gib', return_value=48.0), \
             mock.patch.object(gateway, 'Watchdog', side_effect=lambda p, **_: FakeWatchdog()), \
             mock.patch.object(child, '_poly_post', return_value=(200, {})):
            err = child.acquire('m1')
            self.assertIsNone(err)
            self.assertIsNone(child._guard_blocker)
            child.release()

        # 3. Transient external blocker (overlapping engine / game) clears immediately with 0 s wait once check() passes
        child.watchdog = FakeWatchdog('overlapping engine process running: strata-poly.exe (pid 99)')
        with mock.patch.object(gateway, 'stop_server'):
            child.stop()
        child.proc = FakeProc()
        child.id = 'm1'
        child.backend = 'polystrata'
        child.loaded_id = None
        with mock.patch.object(gateway, 'checkpoints', return_value=fake_cp), \
             mock.patch.object(gateway, 'check', return_value=45), \
             mock.patch.object(gateway, 'Watchdog', side_effect=lambda p, **_: FakeWatchdog()), \
             mock.patch.object(child, '_poly_post', return_value=(200, {})):
            err = child.acquire('m1')
            self.assertIsNone(err)
            self.assertIsNone(child._guard_blocker)
            child.release()


class TestControlAndChatTiming(_GatewayLogIsolationMixin, unittest.TestCase):
    def test_workbench_survives_malformed_jsonl_and_rejects_bad_action(self):
        with tempfile.TemporaryDirectory() as td:
            res_path = os.path.join(td, 'results.jsonl')
            with open(res_path, 'w', encoding='utf-8') as f:
                f.write('not json\nnull\n123\n[]\n{"model": "m1", "chat_timing": {"ready_s": 1.0}}\n')
                f.write('{"model": "m1", "chat_timing": {"load": "cold", "ready_s": 2.5}}\n')
            wb = control.Workbench(gateway.Child(), lambda: {}, 262144, 'http://127.0.0.1:8099', res_path, None)
            self.assertIn('m1', wb.chat_timings)
            self.assertEqual(wb.chat_timings['m1']['cold']['ready_s'], 2.5)
            code, resp = wb.start('bogus', {})
            self.assertEqual(code, 400)
            self.assertIn('unknown action', resp['error'])

    def test_chat_timing_handles_null_fields_and_separates_text_vs_tool(self):
        ct = control.ChatTiming('xhigh')
        ct.ready('cold')
        chunk = (
            b'data: null\n'
            b'data: {"choices": null, "timings": {"prompt_ms": null, "prompt_n": 10, "predicted_per_second": 55.5}}\n'
            b'data: {"choices": [{"delta": {"reasoning_content": "hi"}}]}\n'
            b'data: {"choices": [{"delta": {"content": "ok"}}]}\n'
            b'data: {"choices": [{"delta": {"tool_calls": [{"function": {"name": "read_file"}}]}}]}\n'
            b'data: [DONE]\n'
        )
        ct.feed(chunk)
        stats = ct.finish()
        self.assertTrue(ct.completed)
        self.assertEqual(stats['prefill_s'], 0.0)
        self.assertEqual(stats['decode_tps'], 55.5)
        self.assertIn('first_reasoning_s', stats)
        self.assertIn('first_text_s', stats)
        self.assertIn('first_tool_s', stats)
        self.assertEqual(stats['first_tool_name'], 'read_file')
        self.assertEqual(stats['first_answer_or_tool_s'], stats['first_text_s'])
        self.assertEqual(stats['ram_guard_launch_gib'], float(engine_guard.MIN_FREE_RAM_GIB))
        self.assertEqual(stats['ram_guard_running_gib'], float(engine_guard.MIN_RUNNING_RAM_GIB))

        # Tool-only stream must NOT populate first_text_s
        ct_tool = control.ChatTiming('xhigh')
        ct_tool.ready('warm')
        ct_tool.feed(
            b'data: {"choices": [{"delta": {"tool_calls": [{"function": {"name": "bash"}}]}}]}\n'
            b'data: [DONE]\n'
        )
        tstats = ct_tool.finish()
        self.assertNotIn('first_text_s', tstats)
        self.assertIn('first_tool_s', tstats)
        self.assertEqual(tstats['first_tool_name'], 'bash')
        self.assertEqual(tstats['first_answer_or_tool_s'], tstats['first_tool_s'])


class TestDashboardResilience(unittest.TestCase):
    def test_parse_runs_and_kld_resilience(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'results.jsonl')
            with open(p, 'w', encoding='utf-8') as f:
                f.write('\n{bad json\nnull\n42\n')
                f.write(json.dumps({
                    'label': 'r1',
                    'cmd': ['/bin/llama-server', '-c', '262144', '-ctk', 'q4_0'],
                    'timings': None,
                    'input_tokens': 1024,
                }) + '\n')
            runs = dashboard.parse_runs(p)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]['ctx'], 262144)
            self.assertEqual(runs[0]['kv'], 'q4_0')

        self.assertEqual(dashboard.parse_runs(os.path.join(ROOT, 'nonexistent_results_xyz.jsonl')), [])
        self.assertEqual(dashboard.tail(os.path.join(ROOT, 'nonexistent_log_xyz.log')), [])

        kld = dashboard.kld_lines('bad . 1.2.3\ngood_model 0.072 same-top 94.5\n', 'pc')
        self.assertEqual(len(kld), 1)
        self.assertAlmostEqual(kld[0]['kld'], 0.072)
        self.assertAlmostEqual(kld[0]['top'], 94.5)

    def test_vps_and_colab_parsers_handle_errors(self):
        vps_err = dashboard.parse_vps_output('!! ssh timed out after 35s')
        self.assertIsNotNone(vps_err['error'])
        self.assertEqual(vps_err['results'], [])

        cb = dashboard.parse_colab_output('balance: 142.5\nrate: 1.96\n', '[poly_l4] Hardware: L4\n')
        self.assertEqual(cb['balance'], 142.5)
        self.assertEqual(cb['rate'], 1.96)
        self.assertEqual(cb['sessions'], [('poly_l4', 'L4')])

        cb_empty = dashboard.parse_colab_output('!! auth expired', '')
        self.assertIsNone(cb_empty['balance'])
        self.assertEqual(cb_empty['sessions'], [])

        vps_ok = dashboard.parse_vps_output(
            'Welcome banner\nVPS_JSON:' + json.dumps({
                'root_exists': True,
                'active_job': {'job_name': 'q6_97plus', 'status': 'running'},
                'processes': [{'pid': 123, 'cpu': '95.0', 'mem': '12.1', 'etime': '05:10', 'cmd': 'llama-quantize ...'}],
                'newest_log': {'name': 'job_obl_q6_97plus.log', 'bytes': 4096, 'mtime': 1700000000},
                'newest_log_tail': ['quantizing blk.24...'],
                'disk_free_gb': 118.4,
                'disk_total_gb': 240.0,
                'loadavg': [4.1, 3.8, 2.9],
                'ram_total_gb': 64.0,
                'ram_avail_gb': 48.2,
                'kld_text': 'obl_q6 0.0014 same-top 95.23\n',
            })
        )
        self.assertTrue(vps_ok['reachable'])
        self.assertIsNone(vps_ok['error'])
        self.assertEqual(vps_ok['disk_free_gb'], 118.4)
        self.assertEqual(len(vps_ok['processes']), 1)
        self.assertEqual(vps_ok['step'], 'job_obl_q6_97plus.log')
        self.assertEqual(len(vps_ok['results']), 1)
        self.assertAlmostEqual(vps_ok['results'][0]['top'], 95.23)

    def test_parse_state_md_and_project_snapshot(self):
        parsed = dashboard.load_state_md()
        self.assertTrue(parsed['updated'])
        self.assertEqual(parsed['latest'].get('alias'), 'ollama/qwen4-jonslatest')
        self.assertGreater(len(parsed['latest'].get('items', [])), 0)
        self.assertGreater(len(parsed['active_now']), 0)
        for row in parsed['active_now']:
            self.assertIsInstance(row.get('is_idle'), bool)
            self.assertTrue(row.get('area'))
        self.assertGreater(len(parsed['recent_landed']), 0)
        self.assertGreater(len(parsed['open_queue']), 0)
        # the live list's numbering is the lead's (it may start at 0); the parser must keep its order
        ranks = [item['rank'] for item in parsed['open_queue']]
        self.assertEqual(ranks, sorted(ranks))

        # Controlled parser inputs: all-busy fleet, all-idle fleet, mixed fleet, and empty input
        all_busy_md = (
            "## Active now\n"
            "| Area / Resource | Owner (Thread) | Doing | Files / Session | Updated |\n"
            "|---|---|---|---|---|\n"
            "| Local RTX 3070 | `thread-a` | Cold xhigh proof | `bench/ab.py` | 15:00 |\n"
            "| VPS (`ssh gpu-host`) | `thread-b` | Running KLD | `vps/job.sh` | 15:01 |\n"
            "| Colab | `thread-c` | H100 GPTQ | `colab/job.sh` | 15:02 |\n"
        )
        all_busy = dashboard.parse_state_md(all_busy_md)
        self.assertEqual(len(all_busy['active_now']), 3)
        self.assertTrue(all(not r['is_idle'] for r in all_busy['active_now']))

        all_idle_md = (
            "## Active now\n"
            "| Area / Resource | Owner (Thread) | Doing | Files / Session | Updated |\n"
            "|---|---|---|---|---|\n"
            "| Local RTX 3070 | *free (compute run --need rtx3070)* | Ready | — | 15:00 |\n"
            "| VPS (`ssh gpu-host`) | idle | Waiting | — | 15:01 |\n"
        )
        all_idle = dashboard.parse_state_md(all_idle_md)
        self.assertEqual(len(all_idle['active_now']), 2)
        self.assertTrue(all(r['is_idle'] for r in all_idle['active_now']))

        mixed_md = (
            "## Active now\n"
            "| Area / Resource | Owner (Thread) | Doing | Files / Session | Updated |\n"
            "|---|---|---|---|---|\n"
            "| Local RTX 3070 | *free* | Idle | — | 15:00 |\n"
            "| VPS (`ssh gpu-host`) | `thread-b` | Running KLD | `vps/job.sh` | 15:01 |\n"
        )
        mixed = dashboard.parse_state_md(mixed_md)
        self.assertTrue(any(r['is_idle'] for r in mixed['active_now']))
        self.assertTrue(any(not r['is_idle'] for r in mixed['active_now']))

        # Empty input must not raise
        empty = dashboard.parse_state_md('')
        self.assertEqual(empty['active_now'], [])
        self.assertEqual(empty['open_queue'], [])

        # Strip markdown preserves globs like blk.40.*
        self.assertIn('blk.40.*', dashboard._strip_md('splice `blk.40.*` and **keep** *free*'))

        snap = dashboard.collect_project_snapshot(models_latest=[], scan_models=False)
        self.assertEqual(snap['repo'], 'research/external/PolyStrata')
        self.assertGreater(len(snap['branches']), 0)
        self.assertGreater(len(snap['commits']), 0)
        self.assertIn('active_now', snap)
        self.assertIn('open_queue', snap)
        self.assertNotIn('leads', snap['facts'])
        self.assertNotIn('vram_modes', snap['facts'])
        quant_names = [r['quant'] for r in snap['facts'].get('quant_reference', {}).get('rows', [])]
        self.assertNotIn('UD-IQ2_XXS (current base)', quant_names)

        # /status.json telemetry serialization check
        dashboard.put('live_state', snap['live_state'])
        dashboard.put('project', snap)
        handler = object.__new__(dashboard.DashboardHandler)
        payload = json.loads(json.dumps(handler.telemetry()))
        self.assertIn('live_state', payload)
        self.assertEqual(payload['live_state']['latest']['alias'], 'ollama/qwen4-jonslatest')
        self.assertEqual(payload['project']['repo'], 'research/external/PolyStrata')

    def test_collect_colab_status_dynamic_sessions(self):
        fake_cu = SimpleNamespace(
            run=lambda cmd, timeout=20: (
                'balance: 1098.24\nrate: 5.37\n' if cmd == 'usage'
                else '[h100_gptq] Hardware: H100\n[poly_l4] Hardware: L4\n'
            )
        )
        fake_job = SimpleNamespace(
            query_session_status=lambda name, tail_lines=15, timeout=25: {
                'session': name,
                'ok': True,
                'alive': name == 'h100_gptq',
                'active_job': {'job_name': f'job_{name}', 'status': 'running'},
                'gpu': {'name': 'H100', 'util_pct': 92, 'vram_used_mib': 40000, 'vram_total_mib': 81920, 'temp_c': 62},
                'disk_free_gb': 140.5,
                'log_name': f'{name}.log',
                'log_tail': ['layer 7 done', 'layer 8 done'],
            }
        )
        with mock.patch.object(dashboard.os.path, 'isfile', return_value=True), \
             mock.patch.dict(sys.modules, {'colab': SimpleNamespace(cu=fake_cu, job=fake_job), 'colab.cu': fake_cu, 'colab.job': fake_job}):
            info = dashboard.collect_colab_status(tail_lines=10, timeout=10)
        self.assertAlmostEqual(info['balance'], 1098.24)
        self.assertEqual(len(info['sessions']), 2)
        self.assertEqual([s['session'] for s in info['session_details']], ['h100_gptq', 'poly_l4'])
        self.assertEqual(info['active_job']['job_name'], 'job_h100_gptq')
        self.assertEqual(info['gptq_layers'], 9)


class TestGpuGuardAndEvalHelpers(unittest.TestCase):
    def test_parse_gpu_stats(self):
        self.assertEqual(engine_proc.parse_gpu_stats('58, 12, 1200, 45.2\n'), (58, 12, 1200, 45.2))
        self.assertEqual(engine_proc.parse_gpu_stats('58, 0, 500, [N/A]\n'), (58, 0, 500, 0.0))
        with self.assertRaises(ValueError):
            engine_proc.parse_gpu_stats('')
        with self.assertRaises(ValueError):
            engine_proc.parse_gpu_stats('58, 12')
        engine_proc.stop_server(None)

    def test_eval_suite_helpers_and_temp_cleanup(self):
        self.assertEqual(eval_suite.extract_gsm8k_number('Step 1... #### 1,234.5'), '1234.5')
        self.assertEqual(eval_suite.extract_gsm8k_number(r'Therefore \boxed{-42}.'), '-42')
        self.assertIsNone(eval_suite.extract_gsm8k_number('no numbers here'))

        prompt = 'def add(a, b):\n'
        test = 'def check(fn):\n    assert fn(2, 3) == 5\n'
        with tempfile.TemporaryDirectory() as isolated_tmp:
            with mock.patch.object(tempfile, 'tempdir', isolated_tmp), \
                 mock.patch.object(eval_suite, 'detect_humaneval_sandbox', return_value=None):
                self.assertTrue(eval_suite.check_humaneval(
                    prompt, test, 'add', '```python\ndef add(a, b):\n    return a + b\n```',
                    allow_unsafe_local_exec=True,
                ))
                self.assertFalse(eval_suite.check_humaneval(
                    prompt, test, 'add', '```python\ndef add(a, b):\n    return a - b\n```',
                    allow_unsafe_local_exec=True,
                ))
            leaked = [f for f in os.listdir(isolated_tmp) if f.endswith('.py')]
            self.assertEqual(leaked, [])


class TestStripPleShard(unittest.TestCase):
    def test_input_validation(self):
        with self.assertRaises(FileNotFoundError):
            strip_ple_shard.strip_ple_shard('does_not_exist.gguf', 'out-00001-of-00002.gguf')
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, 'in.gguf')
            with open(src, 'wb') as f:
                f.write(b'GGUF')
            with self.assertRaises(ValueError):
                strip_ple_shard.strip_ple_shard(src, src)

    def test_resplice_mtp_into_already_stripped_shard(self):
        # A GPU host strips PLE without an MTP donor; the VPS later splices blk.40.* into that shard 1.
        strip_ple_shard.add_gguf_py(os.path.join(ROOT, 'src', 'llama.cpp-59b716523', 'gguf-py'))
        try:
            import gguf
            import numpy as np
        except ImportError:
            self.skipTest('gguf or numpy not installed in current Python')
        with tempfile.TemporaryDirectory() as td:
            src, donor = os.path.join(td, 'mono.gguf'), os.path.join(td, 'donor.gguf')
            bare = os.path.join(td, 'bare-00001-of-00002.gguf')
            full = os.path.join(td, 'full-00001-of-00002.gguf')
            for path, tensors in ((src, {'blk.0.attn_q.weight': 0.0, 'per_layer_token_embd.weight': 1.0}),
                                  (donor, {'blk.40.mtp.weight': 2.0})):
                w = gguf.GGUFWriter(path, arch='qwen4')
                for name, val in tensors.items():
                    w.add_tensor(name, np.full((4, 4), val, dtype=np.float32))
                w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            first = strip_ple_shard.strip_ple_shard(src, bare)
            self.assertEqual(first['spliced'], 0)
            with self.assertRaises(RuntimeError):  # no PLE tensor and no manifest to say what it was
                strip_ple_shard.strip_ple_shard(bare, full, splice_donor=donor)
            info = strip_ple_shard.strip_ple_shard(bare, full, splice_donor=donor,
                                                   src_manifest=bare + '.package.json', expected_splice_count=1)
            self.assertEqual((info['kept'], info['spliced'], info['total_tensors']), (1, 1, 3))
            self.assertEqual(info['ple_tensor_sha256'], first['ple_tensor_sha256'])
            # The original PLE shard 2 still verifies against the re-spliced shard's manifest.
            ple2 = os.path.join(td, 'full-00002-of-00002.gguf')
            wp = gguf.GGUFWriter(ple2, arch='qwen4')
            wp.add_tensor('per_layer_token_embd.weight', np.full((4, 4), 1.0, dtype=np.float32))
            wp.write_header_to_file(); wp.write_kv_data_to_file(); wp.write_tensors_to_file(); wp.close()
            vres = strip_ple_shard.verify_package_manifest(full + '.package.json', ple_shard=ple2, splice_donor=donor)
            self.assertIs(vres['package_ready'], True)

    def test_atomic_strip_and_splice_synthetic_gguf(self):
        strip_ple_shard.add_gguf_py(os.path.join(ROOT, 'src', 'llama.cpp-59b716523', 'gguf-py'))
        try:
            import gguf
            import numpy as np
        except ImportError:
            self.skipTest('gguf or numpy not installed in current Python')

        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, 'mono.gguf')
            donor = os.path.join(td, 'donor.gguf')
            dst = os.path.join(td, 'out-00001-of-00002.gguf')

            w = gguf.GGUFWriter(src, arch='qwen4')
            w.add_tensor('blk.0.attn_q.weight', np.zeros((4, 4), dtype=np.float32))
            w.add_tensor('per_layer_token_embd.weight', np.ones((4, 4), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            wd = gguf.GGUFWriter(donor, arch='qwen4')
            wd.add_tensor('blk.40.mtp.weight', np.full((2, 2), 2.0, dtype=np.float32))
            wd.write_header_to_file()
            wd.write_kv_data_to_file()
            wd.write_tensors_to_file()
            wd.close()

            info = strip_ple_shard.strip_ple_shard(src, dst, splice_donor=donor, splice_prefix='blk.40.')
            self.assertEqual(info['kept'], 1)
            self.assertEqual(info['spliced'], 1)
            self.assertEqual(info['total_tensors'], 3)
            # (a) Omitting --ple-shard MUST set shard1_transfer_ready=True, ple_identity_verified=False, package_ready=False
            self.assertIs(info['shard1_transfer_ready'], True)
            self.assertIs(info['ple_identity_verified'], False)
            self.assertIs(info['package_ready'], False)
            self.assertEqual(info['splice_status'], 'spliced')
            self.assertFalse(any(f.endswith('.tmp') or '.tmp.' in f for f in os.listdir(td)))

            # Verify <shard1>.package.json manifest & SHA-256 checksums
            manifest_path = dst + '.package.json'
            self.assertTrue(os.path.isfile(manifest_path))
            with open(manifest_path, encoding='utf-8') as mf:
                manifest = json.load(mf)
            self.assertIs(manifest['shard1_transfer_ready'], True)
            self.assertIs(manifest['package_ready'], False)
            self.assertIs(manifest['checks']['ple_identity_verified'], False)
            self.assertIs(manifest['checks']['mtp_identity_verified'], True)
            self.assertEqual(manifest['shard1']['sha256'], strip_ple_shard.sha256_file(dst))
            self.assertEqual(manifest['parent']['sha256'], strip_ple_shard.sha256_file(src))
            self.assertEqual(manifest['donor']['sha256'], strip_ple_shard.sha256_file(donor))
            self.assertEqual(manifest['donor']['splice_status'], 'spliced')
            self.assertEqual(len(manifest['donor']['prefix_tensors']), 1)
            self.assertEqual(len(manifest['donor']['prefix_tensors'][0]['tensor_sha256']), 64)
            self.assertEqual(manifest['coverage']['shard1_tensors'], 2)
            self.assertEqual(manifest['coverage']['total_tensors_with_ple'], 3)
            self.assertIs(manifest['coverage']['shard1_checks_passed'], True)
            self.assertIs(manifest['coverage']['all_checks_passed'], False)

            # verify_package_manifest without --ple-shard keeps package_ready=False
            vres_no_ple = strip_ple_shard.verify_package_manifest(manifest_path, splice_donor=donor)
            self.assertIs(vres_no_ple['shard1_transfer_ready'], True)
            self.assertIs(vres_no_ple['ple_identity_verified'], False)
            self.assertIs(vres_no_ple['package_ready'], False)

            # (c) Supplying matching --ple-shard sets package_ready=True (both via verify_package_manifest and strip_ple_shard)
            ple2 = os.path.join(td, 'out-00002-of-00002.gguf')
            wp = gguf.GGUFWriter(ple2, arch='qwen4')
            wp.add_key_value('split.no', 1, gguf.GGUFValueType.UINT16)
            wp.add_key_value('split.count', 2, gguf.GGUFValueType.UINT16)
            wp.add_tensor('per_layer_token_embd.weight', np.ones((4, 4), dtype=np.float32))
            wp.write_header_to_file()
            wp.write_kv_data_to_file()
            wp.write_tensors_to_file()
            wp.close()
            vres = strip_ple_shard.verify_package_manifest(manifest_path, ple_shard=ple2, splice_donor=donor)
            self.assertIs(vres['shard1_transfer_ready'], True)
            self.assertIs(vres['ple_identity_verified'], True)
            self.assertIs(vres['ple_shard_verified'], True)
            self.assertIs(vres['package_ready'], True)

            dst_with_ple = os.path.join(td, 'withple-00001-of-00002.gguf')
            info_ple = strip_ple_shard.strip_ple_shard(
                src, dst_with_ple, splice_donor=donor, splice_prefix='blk.40.', ple_shard=ple2
            )
            self.assertIs(info_ple['shard1_transfer_ready'], True)
            self.assertIs(info_ple['ple_identity_verified'], True)
            self.assertIs(info_ple['package_ready'], True)
            with open(dst_with_ple + '.package.json', encoding='utf-8') as mf:
                m_ple = json.load(mf)
            self.assertIs(m_ple['package_ready'], True)
            self.assertIs(m_ple['checks']['ple_identity_verified'], True)

            # Corrupt PLE shard 2 -> BOTH verify_package_manifest and strip_ple_shard MUST fail
            bad_ple2 = os.path.join(td, 'bad-00002-of-00002.gguf')
            wb = gguf.GGUFWriter(bad_ple2, arch='qwen4')
            wb.add_tensor('per_layer_token_embd.weight', np.full((4, 4), 9.0, dtype=np.float32))
            wb.write_header_to_file()
            wb.write_kv_data_to_file()
            wb.write_tensors_to_file()
            wb.close()
            with self.assertRaises(RuntimeError):
                strip_ple_shard.verify_package_manifest(manifest_path, ple_shard=bad_ple2)
            dst_bad_ple = os.path.join(td, 'badple-00001-of-00002.gguf')
            with self.assertRaises(RuntimeError):
                strip_ple_shard.strip_ple_shard(
                    src, dst_bad_ple, splice_donor=donor, splice_prefix='blk.40.', ple_shard=bad_ple2
                )
            with open(dst_bad_ple + '.package.json', encoding='utf-8') as mf:
                m_bad_ple = json.load(mf)
            self.assertIs(m_bad_ple['checks']['ple_identity_verified'], False)
            self.assertIs(m_bad_ple['package_ready'], False)

            out_r = gguf.GGUFReader(dst)
            names = {t.name for t in out_r.tensors}
            self.assertEqual(names, {'blk.0.attn_q.weight', 'blk.40.mtp.weight'})
            self.assertEqual(out_r.fields['split.no'].contents(), 0)
            self.assertEqual(out_r.fields['split.count'].contents(), 2)
            self.assertNotIn('split.tensors.count', out_r.fields)
            del out_r
            gc.collect()

    def test_corrupted_mtp_raw_tensor_bytes_fail_even_when_descriptors_match(self):
        strip_ple_shard.add_gguf_py(os.path.join(ROOT, 'src', 'llama.cpp-59b716523', 'gguf-py'))
        try:
            import gguf
            import numpy as np
        except ImportError:
            self.skipTest('gguf or numpy not installed in current Python')

        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, 'mono.gguf')
            donor = os.path.join(td, 'donor.gguf')
            dst = os.path.join(td, 'corrupt-00001-of-00002.gguf')

            w = gguf.GGUFWriter(src, arch='qwen4')
            w.add_tensor('blk.0.attn_q.weight', np.zeros((4, 4), dtype=np.float32))
            w.add_tensor('per_layer_token_embd.weight', np.ones((4, 4), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            wd = gguf.GGUFWriter(donor, arch='qwen4')
            wd.add_tensor('blk.40.mtp.weight', np.full((2, 2), 2.0, dtype=np.float32))
            wd.write_header_to_file()
            wd.write_kv_data_to_file()
            wd.write_tensors_to_file()
            wd.close()

            # (b1) Corrupt spliced MTP bytes during write while keeping exact shape/type/nbytes/count
            orig_write = gguf.GGUFWriter.write_tensor_data
            call_idx = {'n': 0}

            def corrupt_mtp_write(self_w, tensor, *args, **kwargs):
                call_idx['n'] += 1
                if call_idx['n'] == 2:  # 2nd tensor written is spliced blk.40.mtp.weight
                    bad = np.array(tensor, copy=True)
                    bad.view(np.uint8)[0] ^= 0xFF
                    return orig_write(self_w, bad, *args, **kwargs)
                return orig_write(self_w, tensor, *args, **kwargs)

            with mock.patch.object(gguf.GGUFWriter, 'write_tensor_data', corrupt_mtp_write):
                with self.assertRaises(RuntimeError) as ctx:
                    strip_ple_shard.strip_ple_shard(src, dst, splice_donor=donor, splice_prefix='blk.40.')
            self.assertIn('SHA-256 mismatch', str(ctx.exception))
            with open(dst + '.package.json', encoding='utf-8') as mf:
                bad_manifest = json.load(mf)
            self.assertIs(bad_manifest['checks']['tensor_count_verified'], True)
            self.assertIs(bad_manifest['checks']['tensor_coverage_verified'], True)
            self.assertIs(bad_manifest['checks']['mtp_identity_verified'], False)
            self.assertIs(bad_manifest['shard1_transfer_ready'], False)
            self.assertIs(bad_manifest['package_ready'], False)

            # (b2) Tamper MTP bytes in-place on a valid shard1 (even if shard1 file SHA were updated) -> verify_package_manifest MUST fail
            dst_ok = os.path.join(td, 'good-00001-of-00002.gguf')
            strip_ple_shard.strip_ple_shard(src, dst_ok, splice_donor=donor, splice_prefix='blk.40.')
            m_path = dst_ok + '.package.json'

            r_off = gguf.GGUFReader(dst_ok)
            mtp_off = int([t for t in r_off.tensors if t.name == 'blk.40.mtp.weight'][0].data_offset)
            strip_ple_shard._close_reader(r_off)
            del r_off
            gc.collect()

            with open(dst_ok, 'r+b') as f:
                f.seek(mtp_off)
                b0 = f.read(1)
                f.seek(mtp_off)
                f.write(bytes([b0[0] ^ 0x55]))

            # Even if shard1 file-level SHA were refreshed, per-tensor MTP SHA-256 MUST still catch corruption
            with open(m_path, encoding='utf-8') as mf:
                m_tampered = json.load(mf)
            m_tampered['shard1']['sha256'] = strip_ple_shard.sha256_file(dst_ok)
            with open(m_path, 'w', encoding='utf-8') as mf:
                json.dump(m_tampered, mf)

            with self.assertRaises(RuntimeError) as ctx2:
                strip_ple_shard.verify_package_manifest(m_path, splice_donor=donor)
            self.assertIn('MTP/prefix tensor SHA-256 mismatch', str(ctx2.exception))
            gc.collect()

    def test_distinguishes_already_complete_head_vs_genuinely_missing_mtp(self):
        strip_ple_shard.add_gguf_py(os.path.join(ROOT, 'src', 'llama.cpp-59b716523', 'gguf-py'))
        try:
            import gguf
            import numpy as np
        except ImportError:
            self.skipTest('gguf or numpy not installed in current Python')

        with tempfile.TemporaryDirectory() as td:
            # 1) Already-complete head (src already has blk.40.mtp.weight) -> succeeds with already_present
            src_full = os.path.join(td, 'full.gguf')
            donor_same = os.path.join(td, 'donor_same.gguf')
            dst_full = os.path.join(td, 'full-00001-of-00002.gguf')

            w = gguf.GGUFWriter(src_full, arch='qwen4')
            w.add_tensor('blk.0.attn_q.weight', np.zeros((4, 4), dtype=np.float32))
            w.add_tensor('blk.40.mtp.weight', np.full((2, 2), 2.0, dtype=np.float32))
            w.add_tensor('per_layer_token_embd.weight', np.ones((4, 4), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            wd = gguf.GGUFWriter(donor_same, arch='qwen4')
            wd.add_tensor('blk.40.mtp.weight', np.full((2, 2), 2.0, dtype=np.float32))
            wd.write_header_to_file()
            wd.write_kv_data_to_file()
            wd.write_tensors_to_file()
            wd.close()

            info = strip_ple_shard.strip_ple_shard(
                src_full, dst_full, splice_donor=donor_same, splice_prefix='blk.40.', expected_splice_count=1
            )
            self.assertIs(info['shard1_transfer_ready'], True)
            self.assertIs(info['ple_identity_verified'], False)
            self.assertIs(info['package_ready'], False)
            self.assertEqual(info['spliced'], 0)
            self.assertEqual(info['splice_status'], 'already_present')

            # 2) Genuinely missing blk.40.* in both src and donor -> MUST fail
            src_missing = os.path.join(td, 'missing.gguf')
            donor_empty = os.path.join(td, 'donor_empty.gguf')
            dst_fail = os.path.join(td, 'fail-00001-of-00002.gguf')

            wm = gguf.GGUFWriter(src_missing, arch='qwen4')
            wm.add_tensor('blk.0.attn_q.weight', np.zeros((4, 4), dtype=np.float32))
            wm.add_tensor('per_layer_token_embd.weight', np.ones((4, 4), dtype=np.float32))
            wm.write_header_to_file()
            wm.write_kv_data_to_file()
            wm.write_tensors_to_file()
            wm.close()

            we = gguf.GGUFWriter(donor_empty, arch='qwen4')
            we.add_tensor('blk.0.other.weight', np.zeros((2, 2), dtype=np.float32))
            we.write_header_to_file()
            we.write_kv_data_to_file()
            we.write_tensors_to_file()
            we.close()

            with self.assertRaises(RuntimeError):
                strip_ple_shard.strip_ple_shard(src_missing, dst_fail, splice_donor=donor_empty, splice_prefix='blk.40.')
            with self.assertRaises(RuntimeError):
                strip_ple_shard.strip_ple_shard(
                    src_full, os.path.join(td, 'badcnt-00001-of-00002.gguf'),
                    splice_donor=donor_same, splice_prefix='blk.40.', expected_splice_count=30
                )
            gc.collect()


class TestColabHelpers(unittest.TestCase):
    def test_relay_push_reassembles_ranges_and_verifies(self):
        # VM_PUSH with `ssh` replaced by a local runner: every byte range must land at its offset,
        # a sidecar package.json gates the SHA-256 check, and a wrong hash must never be renamed into place.
        import hashlib
        import shutil
        import subprocess
        from colab import relay_to_vps
        bash = shutil.which('bash')
        if not bash:
            self.skipTest('bash not available')
        with tempfile.TemporaryDirectory() as td:
            td_posix = td.replace('\\', '/')
            bindir = os.path.join(td, 'bin'); os.makedirs(bindir)
            fake_ssh = os.path.join(bindir, 'ssh')
            with open(fake_ssh, 'w', newline='\n') as f:  # drop options + host, run the remote command locally
                f.write('#!/bin/bash\nwhile [ $# -gt 1 ]; do shift; done\nexec bash -c "$1"\n')
            os.chmod(fake_ssh, 0o755)
            with open(os.path.join(bindir, 'python3'), 'w', newline='\n') as f:  # the VPS has python3; Windows only a stub
                f.write(f'#!/bin/bash\nexec "{sys.executable.replace(os.sep, "/")}" "$@"\n')
            script = os.path.join(td, 'push.sh')
            with open(script, 'w', newline='\n') as f:
                f.write(relay_to_vps.VM_PUSH)
            src_dir, dest = os.path.join(td, 'src'), td_posix + '/dest'
            os.makedirs(src_dir)
            data = os.urandom(5 * 1024 * 1024 + 123)
            name = 'm-00001-of-00002.gguf'
            with open(os.path.join(src_dir, name), 'wb') as f:
                f.write(data)

            def run(pkg_sha):
                pkg = os.path.join(src_dir, name + '.package.json')
                with open(pkg, 'w') as f:
                    json.dump({'shard1': {'sha256': pkg_sha}}, f)
                env = dict(os.environ, VPS='x@y', DEST=dest, PARTS='3', LOG=td_posix + '/push.log',
                           PATH=bindir + os.pathsep + os.environ['PATH'])
                files = [p.replace('\\', '/') for p in (pkg, os.path.join(src_dir, name))]
                return subprocess.run([bash, script, *files], env=env, capture_output=True, text=True, timeout=120)

            good = hashlib.sha256(data).hexdigest()
            bad = run('0' * 64)
            self.assertEqual(bad.returncode, 2, bad.stderr)
            self.assertFalse(os.path.exists(os.path.join(dest, name)))
            ok = run(good)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            with open(os.path.join(dest, name), 'rb') as f:
                self.assertEqual(f.read(), data)
            with open(os.path.join(dest, name + '.verified')) as f:
                self.assertTrue(f.read().startswith(good))

    def test_cu_parsers(self):
        self.assertEqual(cu.parse_usage('balance: 88.50\nrate: 1.96\n'), (88.5, 1.96))
        with self.assertRaises(ValueError):
            cu.parse_usage('auth error: please login')
        self.assertEqual(cu.parse_sessions('[poly_l4] Hardware: L4\n[h100] Hardware: H100\n'), [('poly_l4', 'L4'), ('h100', 'H100')])
        # Strict session parsing distinguishes verified zero sessions from unrecognized/error output
        self.assertEqual(cu.parse_sessions('[colab] No active sessions found on server.\n', strict=True), [])
        with self.assertRaises(ValueError):
            cu.parse_sessions('ERROR: oauth token expired', strict=True)
        with self.assertRaises(ValueError):
            cu.parse_sessions('', strict=True)

    def test_adopt_select_assignment_does_not_silently_pick_wrong_gpu(self):
        l4 = SimpleNamespace(endpoint='ep1', accelerator=SimpleNamespace(name='L4'))
        h100 = SimpleNamespace(endpoint='ep2', accelerator=SimpleNamespace(name='H100'))
        self.assertIs(adopt_browser_session.select_assignment([l4, h100], set(), 'H100'), h100)
        with self.assertRaises(RuntimeError):
            adopt_browser_session.select_assignment([l4], set(), 'H100')

    def test_pinned_kld_corpus_bundle_recipe_key_and_runs_jsonl(self):
        import hashlib
        import tarfile
        from pathlib import Path

        kld = colab_job.verify_kld_corpus()
        self.assertEqual(kld['bytes'], 68010)
        self.assertTrue(kld['sha256'].startswith('57bd512a'))

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Missing or tampered corpus MUST fail immediately
            with self.assertRaises(RuntimeError):
                colab_job.verify_kld_corpus(tdp / 'missing.txt')
            bad = tdp / 'bad_kld.txt'
            bad.write_text('wikitext-2 fallback', encoding='utf-8')
            with self.assertRaises(RuntimeError):
                colab_job.verify_kld_corpus(bad)

            # build_bundle_tar_gz auto-bundles pinned kld_corpus.txt with exact SHA-256 and LF-normalizes .sh
            script = tdp / 'run.sh'
            script.write_bytes(b'#!/bin/bash\r\necho hi\r\n')
            tar_path = tdp / 'bundle.tar.gz'
            packed = colab_job.build_bundle_tar_gz(script, [], tar_path)
            self.assertIn('run.sh', packed)
            self.assertIn('kld_corpus.txt', packed)
            with tarfile.open(tar_path, 'r:gz') as tf:
                sh_bytes = tf.extractfile('run.sh').read()
                self.assertNotIn(b'\r\n', sh_bytes)
                kld_bytes = tf.extractfile('kld_corpus.txt').read()
                self.assertEqual(len(kld_bytes), 68010)
                self.assertEqual(hashlib.sha256(kld_bytes).hexdigest(), colab_job.CANONICAL_KLD_SHA256)

            # Recipe keys reflect inputs and env, ignore volatile RUN_ID
            k1 = colab_job.compute_recipe_key(script, [], {'CANDIDATES': 'iq4', 'RUN_ID': 'a'})
            k2 = colab_job.compute_recipe_key(script, [], {'CANDIDATES': 'iq4', 'RUN_ID': 'b'})
            k3 = colab_job.compute_recipe_key(script, [], {'CANDIDATES': 'q6', 'RUN_ID': 'a'})
            self.assertEqual(k1, k2)
            self.assertNotEqual(k1, k3)

            # Structured per-run JSONL logging
            runs_file = tdp / 'runs.jsonl'
            rec = colab_job.append_run_record(
                run_id='run-1', host='colab', stage='complete', exit_code=0,
                artifact='/content/out/model.gguf', timing_s=42.5, cu_used=1.25,
                outcome='success', runs_path=runs_file,
            )
            lines = runs_file.read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(lines), 1)
            parsed = json.loads(lines[0])
            for key in ('run_id', 'host', 'stage', 'exit_code', 'artifact', 'timing_s', 'cu_used', 'outcome'):
                self.assertIn(key, parsed)
                self.assertEqual(parsed[key], rec[key])

    def test_allocate_browser_js_parameterized_and_no_guessed_sleeps(self):
        src = colab_job.build_allocator_script(gpu='L4', high_ram=True)
        self.assertIn('const __TARGET_GPU__ = "L4";', src)
        self.assertIn('const __HIGH_RAM__ = true;', src)
        self.assertIn('capacity_unavailable', src)
        raw_js = colab_job.ALLOCATE_JS.read_text(encoding='utf-8')
        # Enforce no guessed sleeps (waitForTimeout / setTimeout) outside comments
        code_lines = [ln for ln in raw_js.splitlines() if not ln.lstrip().startswith('//')]
        code_only = '\n'.join(code_lines)
        self.assertNotIn('waitForTimeout', code_only)
        self.assertNotIn('setTimeout', code_only)

    def test_msys_posix_path_normalization_fixes_git_bash_mangling(self):
        self.assertEqual(
            colab_job._normalize_msys_posix_path('C:/Program Files/Git/content/out/model.gguf'),
            '/content/out/model.gguf',
        )
        self.assertEqual(
            colab_job._normalize_msys_posix_path(r'C:\Program Files\Git\srv\qwen4\models'),
            '/srv/qwen4/models',
        )
        self.assertEqual(
            colab_job._normalize_msys_posix_path('/content/out/model.gguf'),
            '/content/out/model.gguf',
        )
        self.assertEqual(
            colab_job._normalize_msys_posix_path(r'~\models\local.gguf'),
            r'~\models\local.gguf',
        )

    def test_allocate_adopts_orphan_and_reuses_existing_without_spawning_duplicate(self):
        # 1) Orphaned [?] L4 already live on server -> auto-adopted immediately
        fake_sessions = SimpleNamespace(
            returncode=0,
            stdout='[?] gpu-l4-s-abc | Hardware: L4 | Shape: Standard | Variant: GPU\n',
            stderr='',
        )
        fake_adopt = SimpleNamespace(returncode=0, stdout='Adopted gpu-l4-s-abc as qwen4_eval', stderr='')
        fake_status = {'ok': True, 'gpu': {'name': 'NVIDIA L4', 'vram_total_mib': 23034}}
        with mock.patch.object(colab_job, 'run_colab', return_value=fake_sessions), \
             mock.patch.object(colab_job.subprocess, 'run', return_value=fake_adopt) as m_sub, \
             mock.patch.object(colab_job, 'query_session_status', return_value=fake_status):
            got = colab_job._try_adopt_existing_or_orphan('qwen4_eval', ['L4'])
        self.assertIsNotNone(got)
        self.assertEqual(got['transport'], 'adopted_orphan')
        self.assertEqual(got['detected_hardware'], 'NVIDIA L4')
        self.assertEqual(m_sub.call_count, 1)

        # 2) Existing named session already live -> reused directly without calling adopt
        fake_existing = SimpleNamespace(
            returncode=0,
            stdout='[qwen4_eval] gpu-l4-s-abc | Hardware: L4 | Shape: Standard | Variant: GPU\n',
            stderr='',
        )
        with mock.patch.object(colab_job, 'run_colab', return_value=fake_existing), \
             mock.patch.object(colab_job.subprocess, 'run', side_effect=AssertionError('should not adopt')) , \
             mock.patch.object(colab_job, 'query_session_status', return_value=fake_status):
            got2 = colab_job._try_adopt_existing_or_orphan('qwen4_eval', ['L4'])
        self.assertIsNotNone(got2)
        self.assertEqual(got2['transport'], 'existing')

    def test_browser_alloc_lock_clears_stale_pid_lock(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / '.browser_alloc.lock'
            lock_path.write_text(json.dumps({'pid': 99999999, 'ts': 0.0}), encoding='utf-8')
            with colab_job._BrowserAllocLock(path=lock_path, wait_s=5.0) as lk:
                self.assertTrue(lk.acquired)
                self.assertTrue(lock_path.exists())
            self.assertFalse(lock_path.exists())


class TestRemoteStatusProbeDistinction(unittest.TestCase):
    def test_local_distinguishes_error_idle_and_active(self):
        # Gateway down + nvidia-smi failure -> error (never idle!)
        with mock.patch.object(remote_status.urllib.request, 'urlopen', side_effect=OSError('refused')), \
             mock.patch.object(remote_status, '_run', return_value=(-1, '', 'nvidia-smi failed')):
            res = remote_status.collect_local(timeout=5)
        self.assertEqual(res['probe_status'], 'error')
        self.assertIsNotNone(res['error'])

        # Gateway healthy + idle GPU -> idle
        class _FakeResp:
            def __init__(self, payload):
                self._p = json.dumps(payload).encode('utf-8')
            def read(self):
                return self._p
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        with mock.patch.object(remote_status.urllib.request, 'urlopen', return_value=_FakeResp({'status': 'ok', 'running': None, 'loading': None})), \
             mock.patch.object(remote_status, '_run', return_value=(0, 'RTX 3070, 2, 860, 8192, 45, 25.0\n', '')):
            res_idle = remote_status.collect_local(timeout=5)
        self.assertEqual(res_idle['probe_status'], 'idle')

        with mock.patch.object(remote_status.urllib.request, 'urlopen', return_value=_FakeResp({'status': 'ok', 'running': 'qwen4-jonslatest', 'loading': None})), \
             mock.patch.object(remote_status, '_run', return_value=(0, 'RTX 3070, 88, 6200, 8192, 68, 190.0\n', '')):
            res_active = remote_status.collect_local(timeout=5)
        self.assertEqual(res_active['probe_status'], 'active')

    def test_colab_distinguishes_error_idle_and_active(self):
        # Unrecognized sessions output -> error (never idle!)
        bad_cu = SimpleNamespace(
            run=lambda cmd, timeout=20, check=False: 'balance: 100.0\nrate: 0.0\n' if cmd == 'usage' else '503 Service Unavailable',
            parse_usage=cu.parse_usage,
            parse_sessions=cu.parse_sessions,
        )
        with mock.patch.dict(sys.modules, {'colab': SimpleNamespace(cu=bad_cu, job=colab_job), 'colab.cu': bad_cu, 'colab.job': colab_job}):
            err_res = remote_status.collect_colab(timeout=5)
        self.assertEqual(err_res['probe_status'], 'error')

        # Verified zero sessions + 0 CU/h -> idle
        idle_cu = SimpleNamespace(
            run=lambda cmd, timeout=20, check=False: 'balance: 100.0\nrate: 0.0\n' if cmd == 'usage' else '[colab] No active sessions found on server.\n',
            parse_usage=cu.parse_usage,
            parse_sessions=cu.parse_sessions,
        )
        with mock.patch.dict(sys.modules, {'colab': SimpleNamespace(cu=idle_cu, job=colab_job), 'colab.cu': idle_cu, 'colab.job': colab_job}):
            idle_res = remote_status.collect_colab(timeout=5)
        self.assertEqual(idle_res['probe_status'], 'idle')
        self.assertIsNone(idle_res['error'])

    def test_vps_distinguishes_error_idle_and_active(self):
        # SSH failure -> error
        with mock.patch.object(remote_status.subprocess, 'run', return_value=SimpleNamespace(returncode=255, stdout='', stderr='Connection timed out')):
            err_res = remote_status.collect_vps(timeout=5)
        self.assertEqual(err_res['probe_status'], 'error')

        # Reachable + zero processes + no active_job -> idle
        idle_payload = json.dumps({
            'root_exists': True, 'active_job': None, 'active_job_alive': False,
            'processes': [], 'untracked_processes': False,
        })
        with mock.patch.object(remote_status.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=idle_payload, stderr='')):
            idle_res = remote_status.collect_vps(timeout=5)
        self.assertEqual(idle_res['probe_status'], 'idle')

        # Reachable + active llama-perplexity process even with active_job=None -> active
        active_payload = json.dumps({
            'root_exists': True, 'active_job': None, 'active_job_alive': False,
            'processes': [{'pid': 999, 'cpu': '500', 'mem': '25', 'etime': '10:00', 'cmd': 'llama-perplexity'}],
            'untracked_processes': True,
            'leftover_entries': [{'name': 'models', 'bytes': 1024 * 1024, 'mb': 1.0}],
            'leftover_bytes': 1024 * 1024,
        })
        with mock.patch.object(remote_status.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=active_payload, stderr='')):
            act_res = remote_status.collect_vps(timeout=5)
        self.assertEqual(act_res['probe_status'], 'active')
        self.assertTrue(act_res['untracked_processes'])
        self.assertFalse(act_res['stale_files'])

    def test_vps_fails_when_files_outlive_job(self):
        # Idle VPS with leftover files in /srv/qwen4 -> error + stale_files=True, --check-vps-clean exits 1
        stale_payload = json.dumps({
            'root_exists': True, 'active_job': None, 'active_job_alive': False,
            'processes': [], 'untracked_processes': False,
            'qwen4_used_bytes': 59_078_061_088, 'qwen4_used_mb': 56341.2,
            'leftover_entries': [{'name': 'calib', 'bytes': 59_078_061_088, 'mb': 56341.2}],
            'leftover_bytes': 59_078_061_088, 'leftover_mb': 56341.2,
        })
        with mock.patch.object(remote_status.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=stale_payload, stderr='')):
            res = remote_status.collect_vps(timeout=5)
            rc = remote_status.main(['--skip-local', '--skip-colab', '--check-vps-clean', '--compact'])
        self.assertEqual(res['probe_status'], 'error')
        self.assertTrue(res['stale_files'])
        self.assertIn('calib', res['error'])
        self.assertIn('tools/cpu_kld.ts', res['error'])
        self.assertEqual(rc, 1)

        # Clean idle VPS (dotfiles only) -> idle + stale_files=False, --check-vps-clean exits 0
        clean_payload = json.dumps({
            'root_exists': True, 'active_job': None, 'active_job_alive': False,
            'processes': [], 'untracked_processes': False,
            'qwen4_used_bytes': 516_096, 'qwen4_used_mb': 0.49,
            'leftover_entries': [], 'leftover_bytes': 0, 'leftover_mb': 0.0,
        })
        with mock.patch.object(remote_status.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=clean_payload, stderr='')):
            rc_clean = remote_status.main(['--skip-local', '--skip-colab', '--check-vps-clean', '--compact'])
        self.assertEqual(rc_clean, 0)

    def test_cpu_kld_script_is_stateless_and_cleans_up(self):
        with open(os.path.join(ROOT, 'tools', 'cpu_kld.ts'), encoding='utf-8') as f:
            src = f.read()
        self.assertNotIn('/srv/qwen4', src)
        self.assertIn('finally {', src)
        self.assertIn('SIGINT', src)
        self.assertIn('SIGTERM', src)


class TestAbUnifiedPoly(unittest.TestCase):
    def test_decode_tps_and_timing_fields_and_ram_guard_floor(self):
        log_text = (
            "strata-poly: load_profile(ms): dense_upload=900.0 total=2750.0\n"
            "strata serve: prompt 14821 tokens = 0 reused + 14821 read in 7100 ms (2087.5 tok/s), "
            "160 generated in 2000 ms (80.0 tok/s), drafts accepted 90 of 120\n"
        )
        raw = {
            "name": "winner_pb2048",
            "ready_s": 2.9,
            "wall_s": 9.5,
            "prefill_ms": 7100.0,
            "decode_ms": 2000.0,
            "answer_sha12": "aaaaaaaaaaaa",
        }
        # Historical record with no RAM guard fields MUST show "unknown", never backfill today's floor
        norm = ab_unified_poly.normalize_arm_record(raw, log_text=log_text)
        self.assertEqual(norm["engine_load_s"], 2.75)
        self.assertEqual(norm["prefill_s"], 7.1)
        self.assertEqual(norm["prefill_tps"], 2087.5)
        self.assertEqual(norm["decode_s"], 2.0)
        self.assertEqual(norm["completion_tokens"], 160)
        self.assertAlmostEqual(norm["decode_tps"], 80.0)
        self.assertAlmostEqual(norm["total_from_launch_s"], 12.4)
        self.assertEqual(norm["ram_guard_launch_gib"], "unknown")
        self.assertEqual(norm["ram_guard_running_gib"], "unknown")
        self.assertEqual(norm["ram_guard_floor_gib"], "unknown")
        self.assertEqual(norm["draft_accepted"], 90)
        self.assertEqual(norm["draft_total"], 120)
        tbl = ab_unified_poly.format_summary_table([norm], "winner_pb2048")
        self.assertIn("unknown / unknown", tbl)

    def test_run_arm_preserves_repetitions_and_records_both_ram_guards(self):
        with tempfile.TemporaryDirectory() as td:
            from pathlib import Path
            tdp = Path(td)
            fixture_dir = tdp / "logs"
            fixture_dir.mkdir()
            (fixture_dir / "obl-iq4-prefill-request.json").write_text(json.dumps({
                "body": {"chat_template_kwargs": {"enable_thinking": False}},
                "tokens": [1, 2, 3],
            }), encoding="utf-8")

            class _DummyWd:
                def __init__(self, proc):
                    self.reason = None
                    self.min_free_ram_gib = 5.25
                    self.peak_vram_mib = 6300
                def stop(self):
                    pass

            import contextlib

            with mock.patch.object(ab_unified_poly, "LOGS", fixture_dir), \
                 mock.patch.object(ab_unified_poly, "rtx3070_lease", side_effect=lambda *a, **kw: contextlib.nullcontext()), \
                 mock.patch.object(ab_unified_poly.subprocess, "Popen", return_value=FakeProc(alive=True)), \
                 mock.patch.object(ab_unified_poly, "Peaks", _DummyWd), \
                 mock.patch.object(ab_unified_poly, "stop_server"), \
                 mock.patch.object(ab_unified_poly, "poly_chat", return_value={
                     "wall_s": 1.0, "answer": "ok", "correct": True, "completion_tokens": 10, "decode_ms": 200.0,
                 }):
                r1 = ab_unified_poly.run_arm("baseline_pb2048", 2048, {}, Path("m.gguf"), "e.eprof", run_id="run-1")
                r2 = ab_unified_poly.run_arm("baseline_pb2048", 2048, {}, Path("m.gguf"), "e.eprof",
                                             run_id="run-2", extra_args=("--lock-experts",))

            self.assertEqual(r1["ram_guard_launch_gib"], float(engine_proc.MIN_FREE_RAM_GIB))
            self.assertEqual(r1["ram_guard_running_gib"], float(engine_proc.MIN_RUNNING_RAM_GIB))
            self.assertEqual(r1["min_free_ram_gib"], 5.25)
            self.assertEqual(r1["peak_vram_mib"], 6300)
            self.assertEqual(r2["cmd"][-1], "--lock-experts")
            out_dir = fixture_dir / "unified_ab"
            self.assertTrue((out_dir / "baseline_pb2048-run-1.json").is_file())
            self.assertTrue((out_dir / "baseline_pb2048-run-2.json").is_file())
            self.assertTrue((out_dir / "baseline_pb2048-run-1.log").is_file())
            self.assertTrue((out_dir / "baseline_pb2048-run-2.log").is_file())

    def test_missing_control_arm_never_silently_substituted(self):
        rows = [
            {"name": "baseline_pb2048", "is_control": True, "answer_sha12": "aaa", "generated_token_ids": [1]},
            {"name": "p1_basinkv_pb2048", "answer_sha12": "aaa", "generated_token_ids": [1]},
        ]
        # Requesting an absent control arm MUST return resolved_ctrl=None, never fall back to baseline_pb2048
        compared, resolved = ab_unified_poly.compare_against_control(rows, control_name="fast_load_pb2048")
        self.assertIsNone(resolved)
        self.assertTrue(all(r["control_arm"] is None and r["is_control"] is False for r in compared))

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "p1_basinkv_pb2048.json"), "w", encoding="utf-8") as f:
                json.dump({"name": "p1_basinkv_pb2048", "is_control": True, "answer_sha12": "111", "correct": True}, f)
            out_json = os.path.join(td, "summary.json")
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with mock.patch.object(ab_unified_poly, "rtx3070_lease", side_effect=AssertionError("GPU check must not run")), \
                 mock.patch.object(sys, "stdout", out_buf), \
                 mock.patch.object(sys, "stderr", err_buf):
                rc = ab_unified_poly.main(["--report-existing", td, "--control", "baseline_pb2048", "--json-out", out_json])
            self.assertEqual(rc, 2)
            with open(out_json, encoding="utf-8") as f:
                summary = json.load(f)
            self.assertEqual(summary["status"], "INCOMPLETE")
            self.assertIsNone(summary["control_arm"])
            self.assertIn("baseline_pb2048", summary["reason"])

    def test_final_answer_match_never_conflated_with_token_parity(self):
        rows = [
            {"name": "baseline_pb2048", "batch_id": "b1", "answer_sha12": "abc123456789", "generated_token_ids": [1, 2, 3], "correct": True},
            {"name": "same_ans_diff_tok", "batch_id": "b1", "answer_sha12": "abc123456789", "generated_token_ids": [1, 2, 4], "correct": True},
            {"name": "same_ans_no_tok", "batch_id": "b1", "answer_sha12": "abc123456789", "correct": True},
            {"name": "exact_tok_match", "batch_id": "b1", "answer_sha12": "abc123456789", "generated_token_ids": [1, 2, 3], "correct": True},
        ]
        compared, ctrl = ab_unified_poly.compare_against_control(rows, control_name="baseline_pb2048")
        self.assertEqual(ctrl, "baseline_pb2048")
        by_name = {r["name"]: r for r in compared}
        self.assertTrue(by_name["baseline_pb2048"]["is_control"])
        self.assertEqual(by_name["baseline_pb2048"]["comparison_status"], "MATCHED")
        self.assertTrue(by_name["same_ans_diff_tok"]["final_answer_match"])
        self.assertFalse(by_name["same_ans_diff_tok"]["token_parity"])
        self.assertTrue(by_name["same_ans_no_tok"]["final_answer_match"])
        self.assertIsNone(by_name["same_ans_no_tok"]["token_parity"])
        self.assertTrue(by_name["exact_tok_match"]["final_answer_match"])
        self.assertTrue(by_name["exact_tok_match"]["token_parity"])

    def test_explicit_control_arm_selection_and_report_existing_zero_gpu(self):
        selected = ab_unified_poly.select_arms(["p1_basinkv_pb2048"], "baseline_pb2048")
        self.assertEqual([a[0] for a in selected], ["baseline_pb2048", "p1_basinkv_pb2048"])
        with self.assertRaises(ValueError):
            ab_unified_poly.select_arms(["p1_basinkv_pb2048"], "missing_control")

        with tempfile.TemporaryDirectory() as td:
            ctrl_json = os.path.join(td, "baseline_pb2048.json")
            treat_json = os.path.join(td, "p1_basinkv_pb2048.json")
            out_json = os.path.join(td, "summary.json")
            with open(ctrl_json, "w", encoding="utf-8") as f:
                json.dump({
                    "name": "baseline_pb2048",
                    "batch_id": "batch-test-1",
                    "ready_s": 14.0,
                    "wall_s": 20.0,
                    "prefill_ms": 16000.0,
                    "decode_ms": 4000.0,
                    "completion_tokens": 200,
                    "generated_token_ids": [10, 20],
                    "answer_sha12": "111111111111",
                    "correct": True,
                }, f)
            with open(treat_json, "w", encoding="utf-8") as f:
                json.dump({
                    "name": "p1_basinkv_pb2048",
                    "batch_id": "batch-test-1",
                    "ready_s": 3.0,
                    "wall_s": 10.0,
                    "prefill_ms": 7000.0,
                    "decode_ms": 3000.0,
                    "completion_tokens": 210,
                    "generated_token_ids": [10, 20],
                    "answer_sha12": "111111111111",
                    "correct": True,
                }, f)
            buf = io.StringIO()
            with mock.patch.object(ab_unified_poly, "rtx3070_lease", side_effect=AssertionError("GPU check must not run")), \
                 mock.patch.object(sys, "stdout", buf):
                rc = ab_unified_poly.main(["--report-existing", td, "--json-out", out_json])
            self.assertEqual(rc, 0)
            with open(out_json, encoding="utf-8") as f:
                summary = json.load(f)
            self.assertEqual(summary["control_arm"], "baseline_pb2048")
            by_name = {a["name"]: a for a in summary["arms"]}
            self.assertAlmostEqual(by_name["p1_basinkv_pb2048"]["decode_tps"], 70.0)
            self.assertAlmostEqual(by_name["p1_basinkv_pb2048"]["total_from_launch_s"], 13.0)
            self.assertTrue(by_name["p1_basinkv_pb2048"]["final_answer_match"])
            self.assertTrue(by_name["p1_basinkv_pb2048"]["token_parity"])

    def test_batch_scoped_control_matching_legacy_unmatched_and_fail_on_parity_or_recall(self):
        # 1) Same-name controls across different batch_ids MUST NOT collapse; legacy without batch_id -> UNMATCHED
        rows = [
            {"name": "baseline_pb2048", "batch_id": "batch-A", "answer_sha12": "aaa", "generated_token_ids": [1, 2], "correct": True},
            {"name": "p1_basinkv_pb2048", "batch_id": "batch-A", "answer_sha12": "aaa", "generated_token_ids": [1, 2], "correct": True},
            {"name": "baseline_pb2048", "batch_id": "batch-B", "answer_sha12": "bbb", "generated_token_ids": [9, 9], "correct": True},
            {"name": "p1_basinkv_pb2048", "batch_id": "batch-B", "answer_sha12": "bbb", "generated_token_ids": [9, 9], "correct": True},
            {"name": "p2_pingpong_pb2048", "batch_id": "batch-C", "answer_sha12": "aaa", "generated_token_ids": [1, 2], "correct": True},
            {"name": "legacy_arm", "answer_sha12": "aaa", "generated_token_ids": [1, 2], "correct": True},
        ]
        compared, ctrl = ab_unified_poly.compare_against_control(rows, control_name="baseline_pb2048")
        self.assertEqual(ctrl, "baseline_pb2048")
        # Both batch-A and batch-B match their OWN batch's control even though answers differ between batches
        self.assertTrue(compared[1]["final_answer_match"])
        self.assertTrue(compared[1]["token_parity"])
        self.assertEqual(compared[1]["comparison_status"], "MATCHED")
        self.assertTrue(compared[3]["final_answer_match"])
        self.assertTrue(compared[3]["token_parity"])
        self.assertEqual(compared[3]["comparison_status"], "MATCHED")
        # batch-C has no control in batch-C -> UNMATCHED
        self.assertEqual(compared[4]["comparison_status"], "UNMATCHED")
        self.assertIsNone(compared[4]["control_arm"])
        self.assertIsNone(compared[4]["final_answer_match"])
        # Legacy record without batch_id -> UNMATCHED (never silently matched)
        self.assertEqual(compared[5]["comparison_status"], "UNMATCHED")
        self.assertIsNone(compared[5]["control_arm"])
        self.assertIn("legacy", compared[5]["unmatched_reason"])
        # Because batch-C and legacy_arm are UNMATCHED (with no hard failures), status is INCOMPLETE (rc=2)
        st, reason, rc = ab_unified_poly.evaluate_ab_status(compared, "baseline_pb2048", ctrl)
        self.assertEqual((st, rc), ("INCOMPLETE", 2))
        self.assertIn("UNMATCHED", reason)

        # 2) Pure legacy batch (no batch_id anywhere) -> every row UNMATCHED, resolved_control=None, INCOMPLETE
        legacy_only = [
            {"name": "baseline_pb2048", "answer_sha12": "aaa", "correct": True},
            {"name": "p1_basinkv_pb2048", "answer_sha12": "aaa", "correct": True},
        ]
        leg_cmp, leg_ctrl = ab_unified_poly.compare_against_control(legacy_only, control_name="baseline_pb2048")
        self.assertIsNone(leg_ctrl)
        self.assertTrue(all(r["comparison_status"] == "UNMATCHED" for r in leg_cmp))
        self.assertEqual(ab_unified_poly.evaluate_ab_status(leg_cmp, "baseline_pb2048", leg_ctrl)[0::2], ("INCOMPLETE", 2))

        # 3) Hard FAIL (exit 1) on wrong recall (correct=False), final_answer_match=False, or token_parity=False
        for label, bad_row in (
            ("wrong_recall", {"name": "p1", "batch_id": "b1", "answer_sha12": "aaa", "generated_token_ids": [1, 2], "correct": False}),
            ("ans_mismatch", {"name": "p1", "batch_id": "b1", "answer_sha12": "zzz", "generated_token_ids": [1, 2], "correct": True}),
            ("tok_mismatch", {"name": "p1", "batch_id": "b1", "answer_sha12": "aaa", "generated_token_ids": [1, 3], "correct": True}),
        ):
            pair = [
                {"name": "baseline_pb2048", "batch_id": "b1", "answer_sha12": "aaa", "generated_token_ids": [1, 2], "correct": True},
                bad_row,
            ]
            cmp_rows, c_name = ab_unified_poly.compare_against_control(pair, control_name="baseline_pb2048")
            st, reason, rc = ab_unified_poly.evaluate_ab_status(cmp_rows, "baseline_pb2048", c_name)
            self.assertEqual((st, rc), ("FAIL", 1), f"Expected FAIL for {label}, got {(st, reason, rc)}")

        # 4) Unmeasured/exploratory arm (token_parity=None) is separated from failed checks and does not trigger FAIL
        unmeas_pair = [
            {"name": "baseline_pb2048", "batch_id": "b1", "answer_sha12": "aaa", "generated_token_ids": [1, 2], "correct": True},
            {"name": "exploratory", "batch_id": "b1", "answer_sha12": "aaa", "correct": True},
        ]
        u_cmp, u_ctrl = ab_unified_poly.compare_against_control(unmeas_pair, control_name="baseline_pb2048")
        self.assertEqual(ab_unified_poly.evaluate_ab_status(u_cmp, "baseline_pb2048", u_ctrl)[0::2], ("PASS", 0))
        checks = ab_unified_poly.classify_arm_checks(u_cmp)
        self.assertEqual(checks["unmeasured"], ["exploratory[b1]"])
        self.assertEqual(checks["token_parity_mismatch"], [])


class TestQualityCliAndEvalSuite(unittest.TestCase):
    def test_cli_quality_test_terminal_statuses_and_exit_codes(self):
        self.assertEqual(
            gateway_cli.classify_quality_status({
                "status": "completed",
                "result": {"status": "PASS", "complete": True, "expected_tasks": 40, "completed_tasks": 40, "error_tasks": 0, "humaneval_total": 20, "gsm8k_total": 20, "combined_pct": 95.0, "min_combined_pct": 90.0},
            })[0::2],
            ("PASS", 0),
        )
        # Unthresholded 0.0% score with omitted min_combined_pct must NEVER return PASS / exit 0
        self.assertEqual(
            gateway_cli.classify_quality_status({
                "status": "completed",
                "result": {"status": "INCOMPLETE", "promotion_eligible": False, "complete": True, "expected_tasks": 40, "completed_tasks": 40, "error_tasks": 0, "humaneval_total": 20, "gsm8k_total": 20, "combined_pct": 0.0},
            })[0::2],
            ("INCOMPLETE", 2),
        )
        self.assertEqual(
            gateway_cli.classify_quality_status({
                "status": "completed",
                "result": {"status": "PASS", "complete": True, "expected_tasks": 40, "completed_tasks": 40, "error_tasks": 0, "humaneval_total": 20, "gsm8k_total": 20, "combined_pct": 0.0},
            })[0::2],
            ("INCOMPLETE", 2),
        )
        self.assertEqual(
            gateway_cli.classify_quality_status({
                "status": "completed",
                "result": {"status": "PASS", "complete": True, "expected_tasks": 40, "completed_tasks": 40, "error_tasks": 0, "humaneval_total": 20, "gsm8k_total": 20, "combined_pct": 70.0},
            }, min_combined_pct=85.0)[0::2],
            ("FAIL", 1),
        )
        self.assertEqual(
            gateway_cli.classify_quality_status({
                "status": "completed",
                "result": {"status": "INCOMPLETE", "complete": False, "expected_tasks": 40, "completed_tasks": 12, "error_tasks": 28, "humaneval_total": 20, "gsm8k_total": 20},
            })[0::2],
            ("INCOMPLETE", 2),
        )
        self.assertEqual(gateway_cli.classify_quality_status({"status": "running"})[0::2], ("INCOMPLETE", 2))
        self.assertEqual(gateway_cli.classify_quality_status({"status": "cancelled"})[0::2], ("INCOMPLETE", 2))

        # --no-wait on running job must exit 2 (INCOMPLETE), never 0
        buf = io.StringIO()
        with mock.patch.object(gateway_cli, "_request_json", return_value={"action": "quality-test", "status": "running", "started": 1.0}), \
             mock.patch.object(sys, "stdout", buf):
            rc = gateway_cli.main(["quality-test", "qwen4-test", "--no-wait"])
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(buf.getvalue())["terminal_status"], "INCOMPLETE")

        # Polling running -> completed PASS exits 0 and forwards mode/max-tokens/full/reuse-results
        buf = io.StringIO()
        sent_payloads = []
        responses = [
            {"action": "quality-test", "status": "running", "started": 1.0},
            {"job": {
                "action": "quality-test",
                "status": "completed",
                "started": 1.0,
                "result": {"status": "PASS", "complete": True, "expected_tasks": 2, "completed_tasks": 2, "error_tasks": 0, "humaneval_total": 1, "gsm8k_total": 1, "combined_pct": 100.0},
            }},
        ]
        def _capture_req(url, payload, timeout):
            if payload is not None:
                sent_payloads.append(payload)
            return responses.pop(0)
        with mock.patch.object(gateway_cli, "_request_json", side_effect=_capture_req), \
             mock.patch.object(sys, "stdout", buf):
            rc = gateway_cli.main([
                "quality-test", "qwen4-test", "--mode", "xhigh", "--max-tokens", "2048",
                "--full", "--reuse-results", "prior.json", "--min-combined-pct", "90", "--poll-interval", "0.001",
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["terminal_status"], "PASS")
        self.assertEqual(sent_payloads[0]["mode"], "xhigh")
        self.assertEqual(sent_payloads[0]["max_tokens"], 2048)
        self.assertTrue(sent_payloads[0]["full"])
        self.assertEqual(sent_payloads[0]["reuse_results"], "prior.json")

    def test_workbench_quality_test_exposes_mode_max_tokens_full_and_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            res_path = os.path.join(td, "results.jsonl")
            fake_child = SimpleNamespace(
                proc=None, loaded_id=None, id=None, loading_id=None, active=0,
                acquire=lambda model, exclusive=False: None,
                release=lambda exclusive=False: None,
            )
            fake_cps = {
                "qwen4-test": {"id": "qwen4-test", "name": "Test", "binary": "b.exe", "model": "m.gguf", "args": [], "env": {}},
            }
            wb = control.Workbench(fake_child, lambda: fake_cps, 266240, "http://127.0.0.1:8099", res_path, None)
            code, err = wb.start("quality-test", {"model": "qwen4-test", "mode": "bogus"})
            self.assertEqual(code, 400)
            self.assertIn("invalid mode", err["error"])

            captured = {}
            def fake_eval(ns, report=print):
                captured["ns"] = ns
                return {"status": "PASS", "complete": True, "expected_tasks": 464, "completed_tasks": 464, "error_tasks": 0}

            wb.job = {'action': 'quality-test', 'model': 'qwen4-test', 'status': 'running'}
            with mock.patch.object(eval_suite, "evaluate", side_effect=fake_eval):
                wb._run("quality-test", "qwen4-test", 32768, None, {
                    "mode": "xhigh", "full": True, "max_tokens": 4096,
                    "reuse_results": "prior.jsonl", "checkpoint": fake_cps["qwen4-test"],
                })
            ns = captured["ns"]
            self.assertEqual(ns.mode, "xhigh")
            self.assertEqual(ns.reasoning_effort, "xhigh")
            self.assertTrue(ns.thinking)
            self.assertEqual(ns.n_he, 164)
            self.assertEqual(ns.n_gsm, 300)
            self.assertEqual(ns.datasets.name, "datasets_full.json")
            self.assertEqual(ns.max_tokens, 4096)
            self.assertEqual(ns.reuse_results, "prior.jsonl")
            self.assertTrue(ns.model_sig.startswith("model:"))
            self.assertTrue(ns.binary_sig.startswith("binary:"))
            self.assertTrue(ns.template_sig.startswith("template:"))

    def test_eval_suite_per_task_records_and_immutable_reuse_results(self):
        with tempfile.TemporaryDirectory() as td:
            ds_path = os.path.join(td, "datasets.json")
            prior_path = os.path.join(td, "prior.json")
            ds = {
                "humaneval": [
                    {"task_id": "HumanEval/0", "prompt": "def add(a, b):\n", "test": "def check(fn):\n    assert fn(1, 2) == 3\n", "entry_point": "add"},
                    {"task_id": "HumanEval/1", "prompt": "def mul(a, b):\n", "test": "def check(fn):\n    assert fn(2, 3) == 6\n", "entry_point": "mul"},
                ],
                "gsm8k": [
                    {"id": "gsm8k/0", "question": "What is 2+2?", "answer": "4"},
                    {"id": "gsm8k/1", "question": "What is 3*3?", "answer": "9"},
                ],
            }
            with open(ds_path, "w", encoding="utf-8") as f:
                json.dump(ds, f)

            calls = []
            def fake_chat(base_url, prompt, system, **kwargs):
                calls.append(prompt)
                if "Say OK." in prompt:
                    content = "OK"
                elif "def add" in prompt:
                    content = "```python\ndef add(a, b):\n    return a + b\n```"
                elif "def mul" in prompt:
                    content = "```python\ndef mul(a, b):\n    return a * b\n```"
                elif "2+2" in prompt:
                    content = "#### 4"
                else:
                    content = "#### 9"
                return {
                    "content": content,
                    "wall_s": 0.1,
                    "prompt_tokens": 10,
                    "completion_tokens": 12,
                    "predicted_per_second": 50.0,
                    "prompt_per_second": 500.0,
                    "draft_n": 0,
                    "draft_n_accepted": 0,
                }

            base_kwargs = dict(
                url="http://127.0.0.1:8080", model="qwen4-jonslatest", candidate_id="qwen4-jonslatest",
                mode="direct", reasoning_effort="none", datasets=ds_path, n_he=1, n_gsm=1,
                max_tokens=128, thinking=False, label="r1", reuse_results="",
                model_sig="model:weights_v1", binary_sig="binary:bin_v1", template_sig="template:tpl_v1",
                allow_unsafe_local_exec=True,
            )
            args1 = SimpleNamespace(**base_kwargs)
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=fake_chat):
                s1 = eval_suite.evaluate(args1, report=lambda *a, **k: None)
            self.assertEqual(s1["status"], "UNSAFE_DEBUG_ONLY")
            self.assertIs(s1["promotion_eligible"], False)
            self.assertTrue(s1["complete"])
            self.assertEqual(len(s1["tasks"]), 2)
            for t in s1["tasks"]:
                for key in (
                    "task_id", "task_content_sha256", "suite", "passed", "error", "tokens", "wall_s", "reasoning_effort", "candidate_id",
                    "model_sig", "binary_sig", "template_sig", "mode", "max_tokens", "dataset_sig", "scorer_version",
                ):
                    self.assertIn(key, t)
            with open(prior_path, "w", encoding="utf-8") as f:
                json.dump(s1, f)

            # Expand to 2+2 reusing prior 1+1 with identical immutable identity -> only warmup + 2 new tasks
            calls.clear()
            args2 = SimpleNamespace(**{**base_kwargs, "n_he": 2, "n_gsm": 2, "label": "r2", "reuse_results": prior_path})
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=fake_chat):
                s2 = eval_suite.evaluate(args2, report=lambda *a, **k: None)
            self.assertEqual(s2["reused_tasks"], 2)
            self.assertEqual(len(calls), 3)  # 1 warmup + 2 new tasks
            self.assertEqual(s2["combined_pct"], 100.0)

            # Swapping ANY immutable identity component behind the same alias MUST invalidate reuse
            for override in (
                {"model_sig": "model:weights_v2"},
                {"binary_sig": "binary:bin_v2"},
                {"template_sig": "template:tpl_v2"},
                {"mode": "xhigh", "reasoning_effort": "xhigh", "thinking": True},
                {"max_tokens": 512},
            ):
                calls.clear()
                args_mut = SimpleNamespace(**{**base_kwargs, **override, "reuse_results": prior_path})
                with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None), \
                     mock.patch.object(eval_suite, "chat_completion", side_effect=fake_chat):
                    s_mut = eval_suite.evaluate(args_mut, report=lambda *a, **k: None)
                self.assertEqual(s_mut["reused_tasks"], 0, f"Stale reuse for override {override}")
                self.assertEqual(len(calls), 3, f"Expected live calls for override {override}")

            # Request failure marks run INCOMPLETE and records per-task error
            def failing_chat(base_url, prompt, system, **kwargs):
                if "Say OK." in prompt:
                    return fake_chat(base_url, prompt, system, **kwargs)
                raise RuntimeError("HTTP 503: GPU guard")

            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=failing_chat):
                s_err = eval_suite.evaluate(args1, report=lambda *a, **k: None)
            self.assertEqual(s_err["status"], "INCOMPLETE")
            self.assertFalse(s_err["complete"])
            self.assertEqual(s_err["error_tasks"], 2)
            self.assertTrue(all(t["error"] for t in s_err["tasks"]))

    def test_compute_file_sig_detects_middle_byte_mutation_and_hashes_all_shards(self):
        with tempfile.TemporaryDirectory() as td:
            # (a) 2 MiB file mutated in the middle with exact same size and mtime MUST change compute_file_sig
            big = os.path.join(td, "weights.bin")
            data = bytearray(b"A" * (2 * 1024 * 1024))
            with open(big, "wb") as f:
                f.write(data)
            st0 = os.stat(big)
            sig1 = eval_suite.compute_file_sig(big, "model")

            data[1024 * 1024] ^= 0xFF  # mutate strictly in the middle
            with open(big, "wb") as f:
                f.write(data)
            os.utime(big, ns=(st0.st_atime_ns, st0.st_mtime_ns))
            st1 = os.stat(big)
            self.assertEqual(st0.st_size, st1.st_size)
            self.assertEqual(st0.st_mtime_ns, st1.st_mtime_ns)
            sig2 = eval_suite.compute_file_sig(big, "model")
            self.assertNotEqual(sig1, sig2)

            # Multi-shard GGUF discovery hashes EVERY shard (mutating shard 2 changes compute_model_sig)
            s1 = os.path.join(td, "qwen4-00001-of-00002.gguf")
            s2 = os.path.join(td, "qwen4-00002-of-00002.gguf")
            with open(s1, "wb") as f:
                f.write(b"SHARD1" * 100)
            with open(s2, "wb") as f:
                f.write(b"SHARD2" * 100)
            msig1 = eval_suite.compute_model_sig(s1)
            self.assertTrue(eval_suite.is_valid_identity_value(msig1))
            with open(s2, "wb") as f:
                f.write(b"SHARDX" * 100)
            msig2 = eval_suite.compute_model_sig(s1)
            self.assertNotEqual(msig1, msig2)
            # Missing shard 2 -> model:unknown
            os.unlink(s2)
            self.assertEqual(eval_suite.compute_model_sig(s1), "model:unknown")

    def test_full_dataset_selection_validation_and_40_to_464_content_hash_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            sample_path = os.path.join(td, "datasets.json")
            full_path = os.path.join(td, "datasets_full.json")
            he_all = [
                {
                    "task_id": f"HumanEval/{i}",
                    "prompt": f"def f_{i}(x):\n",
                    "test": f"def check(fn):\n    assert fn(1) == {i + 1}\n",
                    "entry_point": f"f_{i}",
                }
                for i in range(164)
            ]
            gsm_all = [
                {"id": f"gsm8k/{i}", "question": f"What is {i} + 1?", "answer": str(i + 1)}
                for i in range(300)
            ]
            with open(sample_path, "w", encoding="utf-8") as f:
                json.dump({"humaneval": he_all[:20], "gsm8k": gsm_all[:20]}, f)

            # Missing datasets_full.json with full=True MUST fail cleanly
            missing_args = SimpleNamespace(
                url="http://127.0.0.1:8080", model="qwen4", candidate_id="qwen4",
                mode="direct", reasoning_effort="none", datasets=sample_path,
                n_he=20, n_gsm=20, full=True, max_tokens=128, thinking=False, label="missing-full",
                reuse_results="", model_sig="model:abc", binary_sig="binary:def", template_sig="template:ghi",
            )
            with self.assertRaises(FileNotFoundError):
                eval_suite.evaluate(missing_args, report=lambda *a, **k: None)

            # Short datasets_full.json MUST fail cleanly
            with open(full_path, "w", encoding="utf-8") as f:
                json.dump({"humaneval": he_all[:20], "gsm8k": gsm_all[:20]}, f)
            with self.assertRaises(ValueError):
                eval_suite.evaluate(missing_args, report=lambda *a, **k: None)

            # Full 164 + 300 dataset present: run 20+20 sample, then expand with full=True -> reuse all 40 + run 424 new!
            with open(full_path, "w", encoding="utf-8") as f:
                json.dump({"humaneval": he_all, "gsm8k": gsm_all}, f)

            live_calls = []
            def fake_chat(base_url, prompt, system, **kwargs):
                live_calls.append(prompt)
                return {
                    "content": "#### 1",
                    "wall_s": 0.01,
                    "prompt_tokens": 5,
                    "completion_tokens": 5,
                    "predicted_per_second": 100.0,
                    "prompt_per_second": 1000.0,
                    "draft_n": 0,
                    "draft_n_accepted": 0,
                }

            fake_sandbox = {"kind": "docker", "binary": "docker", "image": "python:3.12-slim"}
            prior_path = os.path.join(td, "prior_sample.json")
            sample_args = SimpleNamespace(
                url="http://127.0.0.1:8080", model="qwen4", candidate_id="qwen4",
                mode="direct", reasoning_effort="none", datasets=sample_path,
                n_he=20, n_gsm=20, full=False, max_tokens=128, thinking=False, label="sample-40",
                reuse_results="", model_sig="model:abc", binary_sig="binary:def", template_sig="template:ghi",
                min_combined_pct=50.0,
            )
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=fake_sandbox), \
                 mock.patch.object(eval_suite, "run_humaneval_isolated", return_value=(True, None)), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=fake_chat):
                s_sample = eval_suite.evaluate(sample_args, report=lambda *a, **k: None)
            self.assertEqual(s_sample["status"], "PASS")
            self.assertIs(s_sample["promotion_eligible"], True)
            self.assertEqual(s_sample["expected_tasks"], 40)
            self.assertEqual(len(live_calls), 41)  # 1 warmup + 40 tasks
            with open(prior_path, "w", encoding="utf-8") as f:
                json.dump(s_sample, f)

            live_calls.clear()
            full_args = SimpleNamespace(**{**sample_args.__dict__, "full": True, "label": "full-464", "reuse_results": prior_path})
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=fake_sandbox), \
                 mock.patch.object(eval_suite, "run_humaneval_isolated", return_value=(True, None)), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=fake_chat):
                s_full = eval_suite.evaluate(full_args, report=lambda *a, **k: None)
            self.assertEqual(os.path.basename(s_full["datasets_path"]), "datasets_full.json")
            self.assertEqual(s_full["expected_tasks"], 464)
            self.assertEqual(s_full["humaneval_total"], 164)
            self.assertEqual(s_full["gsm8k_total"], 300)
            self.assertEqual(s_full["reused_tasks"], 40)
            self.assertEqual(len(live_calls), 425)  # 1 warmup + 424 new tasks
            self.assertNotEqual(s_sample["dataset_sig"], s_full["dataset_sig"])

    def test_stale_package_manifest_cannot_mask_middle_byte_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            s1 = os.path.join(td, "model-00001-of-00002.gguf")
            s2 = os.path.join(td, "model-00002-of-00002.gguf")
            data1 = bytearray(b"A" * (2 * 1024 * 1024))
            with open(s1, "wb") as f:
                f.write(data1)
            with open(s2, "wb") as f:
                f.write(b"B" * 4096)
            orig_sha1 = eval_suite._stream_sha256(s1)
            orig_st = os.stat(s1)
            manifest = {
                "schema_version": 2,
                "shard1_transfer_ready": True,
                "shard1": {"filename": os.path.basename(s1), "bytes": orig_st.st_size, "sha256": orig_sha1},
                "checks": {"sha256_computed": True},
            }
            with open(f"{s1}.package.json", "w", encoding="utf-8") as mf:
                json.dump(manifest, mf)

            sig_before = eval_suite.compute_model_sig(s1)
            # Mutate a single middle byte while preserving exact file size and mtime
            data1[len(data1) // 2] = ord("Z")
            with open(s1, "wb") as f:
                f.write(data1)
            os.utime(s1, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))

            sig_after = eval_suite.compute_model_sig(s1)
            self.assertNotEqual(sig_before, sig_after)

    def test_unthresholded_zero_score_never_passes_and_thresholded_fails(self):
        with tempfile.TemporaryDirectory() as td:
            ds_path = os.path.join(td, "datasets.json")
            with open(ds_path, "w", encoding="utf-8") as f:
                json.dump({
                    "humaneval": [{"task_id": "HE/0", "prompt": "def f():\n", "test": "assert f() == 1", "entry_point": "f"}],
                    "gsm8k": [{"id": "GSM/0", "question": "1+1?", "answer": "2"}],
                }, f)

            fake_sandbox = {"kind": "docker", "binary": "docker", "image": "python:3.12-slim"}

            def wrong_chat(*_a, **_k):
                return {"content": "wrong", "reasoning": "", "completion_tokens": 2, "prompt_tokens": 4,
                        "predicted_per_second": 50.0, "prompt_per_second": 500.0, "draft_n": 0, "draft_n_accepted": 0, "wall_s": 0.01}

            # 1. Omitted min_combined_pct with 0.0% score must be INCOMPLETE + promotion_eligible=False + exit 2
            args_unthresh = SimpleNamespace(
                url="http://127.0.0.1:8080", model="qwen4", candidate_id="qwen4",
                mode="direct", reasoning_effort="none", datasets=ds_path,
                n_he=1, n_gsm=1, full=False, max_tokens=64, thinking=False, label="zero-unthresh",
                reuse_results="", model_sig="model:abc", binary_sig="binary:def", template_sig="template:ghi",
                min_combined_pct=None,
            )
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=fake_sandbox), \
                 mock.patch.object(eval_suite, "run_humaneval_isolated", return_value=(False, "AssertionError")), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=wrong_chat):
                s0 = eval_suite.evaluate(args_unthresh, report=lambda *a, **k: None)
            self.assertEqual(s0["combined_pct"], 0.0)
            self.assertEqual(s0["status"], "INCOMPLETE")
            self.assertIs(s0["promotion_eligible"], False)
            st0, _, rc0 = gateway_cli.classify_quality_status({"status": "completed", "result": s0})
            self.assertEqual((st0, rc0), ("INCOMPLETE", 2))

            # 2. Explicit min_combined_pct=90.0 with 0.0% score must be FAIL + promotion_eligible=False + exit 1
            args_thresh = SimpleNamespace(**{**args_unthresh.__dict__, "min_combined_pct": 90.0})
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=fake_sandbox), \
                 mock.patch.object(eval_suite, "run_humaneval_isolated", return_value=(False, "AssertionError")), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=wrong_chat):
                s1 = eval_suite.evaluate(args_thresh, report=lambda *a, **k: None)
            self.assertEqual(s1["status"], "FAIL")
            self.assertIs(s1["promotion_eligible"], False)
            st1, _, rc1 = gateway_cli.classify_quality_status({"status": "completed", "result": s1})
            self.assertEqual((st1, rc1), ("FAIL", 1))

    def test_exact_integer_threshold_comparison_and_nan_rejection(self):
        # 450/464 = 96.98276% rounds to 97.0% for display, but MUST FAIL against threshold 97.0
        job_450 = {
            "status": "completed",
            "result": {
                "status": "PASS",
                "complete": True,
                "expected_tasks": 464,
                "completed_tasks": 464,
                "error_tasks": 0,
                "humaneval_pass": 160,
                "humaneval_total": 164,
                "gsm8k_pass": 290,
                "gsm8k_total": 300,
                "combined_pct": 97.0,
                "min_combined_pct": 97.0,
                "promotion_eligible": True,
            },
        }
        st, reason, rc = gateway_cli.classify_quality_status(job_450, min_combined_pct=97.0)
        self.assertEqual((st, rc), ("FAIL", 1))
        self.assertIn("450/464", reason)

        # NaN / inf / out-of-range thresholds must NEVER pass
        for bad in (float("nan"), float("inf"), -1.0, 100.1):
            st_b, _, rc_b = gateway_cli.classify_quality_status(
                {"status": "completed", "result": {"status": "PASS", "complete": True, "expected_tasks": 40, "completed_tasks": 40, "error_tasks": 0, "humaneval_pass": 0, "humaneval_total": 20, "gsm8k_pass": 0, "gsm8k_total": 20, "combined_pct": 0.0, "min_combined_pct": bad}},
                min_combined_pct=bad,
            )
            self.assertEqual((st_b, rc_b), ("INCOMPLETE", 2))

        # Gateway Workbench must reject NaN/out-of-range min_combined_pct with HTTP 400
        with tempfile.TemporaryDirectory() as td:
            wb = control.Workbench(gateway.Child(), lambda: {"m1": {"id": "m1"}}, 262144, "http://127.0.0.1:8099", os.path.join(td, "r.jsonl"), None)
            for bad in (float("nan"), float("inf"), -0.1, 101.0):
                code, resp = wb.start("quality-test", {"model": "m1", "min_combined_pct": bad})
                self.assertEqual(code, 400)
                self.assertIn("min_combined_pct", resp["error"])

    def test_unknown_identity_refuses_reuse_and_unsafe_local_cannot_qualify_promotion(self):
        with tempfile.TemporaryDirectory() as td:
            ds_path = os.path.join(td, "datasets.json")
            prior_path = os.path.join(td, "prior.json")
            with open(ds_path, "w", encoding="utf-8") as f:
                json.dump({
                    "humaneval": [{"task_id": "HumanEval/0", "prompt": "def add(a, b):\n", "test": "def check(fn):\n    assert fn(1, 2) == 3\n", "entry_point": "add"}],
                    "gsm8k": [{"id": "gsm8k/0", "question": "2+2?", "answer": "4"}],
                }, f)

            calls = []
            def fake_chat(base_url, prompt, system, **kwargs):
                calls.append(prompt)
                content = "```python\ndef add(a, b):\n    return a + b\n```" if "def add" in prompt else "#### 4"
                return {
                    "content": content, "wall_s": 0.05, "prompt_tokens": 5, "completion_tokens": 5,
                    "predicted_per_second": 50.0, "prompt_per_second": 500.0, "draft_n": 0, "draft_n_accepted": 0,
                }

            # 1) Unknown identity field refuses reuse even when prior file has identical "unknown" strings
            unknown_args = SimpleNamespace(
                url="http://127.0.0.1:8080", model="qwen4", candidate_id="qwen4",
                mode="direct", reasoning_effort="none", datasets=ds_path,
                n_he=1, n_gsm=1, max_tokens=128, thinking=False, label="unk",
                reuse_results="", model_sig="model:unknown", binary_sig="binary:bin1", template_sig="template:tpl1",
                allow_unsafe_local_exec=True,
            )
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=fake_chat):
                s_unk1 = eval_suite.evaluate(unknown_args, report=lambda *a, **k: None)
            with open(prior_path, "w", encoding="utf-8") as f:
                json.dump(s_unk1, f)
            self.assertEqual(eval_suite.load_reuse_index(prior_path), {})

            calls.clear()
            unknown_args2 = SimpleNamespace(**{**unknown_args.__dict__, "reuse_results": prior_path})
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=fake_chat):
                s_unk2 = eval_suite.evaluate(unknown_args2, report=lambda *a, **k: None)
            self.assertEqual(s_unk2["reused_tasks"], 0)
            self.assertEqual(len(calls), 3)  # warmup + 2 live tasks

            # 2) Unsafe local exec (v2-unsafe-local) sets promotion_eligible=False and NEVER qualifies as PASS
            self.assertEqual(s_unk1["scorer_version"], eval_suite.SCORER_VERSION_UNSAFE_LOCAL)
            self.assertIs(s_unk1["unsafe_local_exec"], True)
            self.assertIs(s_unk1["promotion_eligible"], False)
            self.assertEqual(s_unk1["status"], "UNSAFE_DEBUG_ONLY")

            st, reason, rc = gateway_cli.classify_quality_status({"status": "completed", "result": s_unk1})
            self.assertEqual((st, rc), ("UNSAFE_DEBUG_ONLY", 2))
            self.assertIn("not promotion-eligible", reason)

            # Even if a spoofed result tried to claim status="PASS" with scorer_version="v2-unsafe-local", cli refuses PASS
            spoofed = {
                "status": "completed",
                "result": {
                    "status": "PASS", "complete": True, "expected_tasks": 40, "completed_tasks": 40,
                    "error_tasks": 0, "humaneval_total": 20, "gsm8k_total": 20, "combined_pct": 100.0,
                    "scorer_version": "v2-unsafe-local", "unsafe_local_exec": True, "promotion_eligible": False,
                },
            }
            st2, _, rc2 = gateway_cli.classify_quality_status(spoofed)
            self.assertEqual((st2, rc2), ("UNSAFE_DEBUG_ONLY", 2))

    def test_humaneval_sandbox_refuses_silent_fallback_without_os_sandbox(self):
        # 1. Direct scorer refuses when no OS sandbox is available and allow_unsafe_local_exec=False
        with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None):
            with self.assertRaises(eval_suite.SandboxUnavailableError) as ctx:
                eval_suite.run_humaneval_isolated(
                    "def add(a, b):\n", "def check(fn):\n    assert fn(1, 2) == 3\n", "add",
                    "```python\ndef add(a, b):\n    return a + b\n```",
                )
            self.assertEqual(str(ctx.exception), eval_suite.SANDBOX_MISSING_REASON)

        # 2. evaluate() returns explicit INCOMPLETE with exact reason and makes zero LLM calls
        with tempfile.TemporaryDirectory() as td:
            ds_path = os.path.join(td, "datasets.json")
            with open(ds_path, "w", encoding="utf-8") as f:
                json.dump({
                    "humaneval": [{"task_id": "HumanEval/0", "prompt": "def add(a, b):\n", "test": "def check(fn):\n    assert fn(1, 2) == 3\n", "entry_point": "add"}],
                    "gsm8k": [],
                }, f)
            args = SimpleNamespace(
                url="http://127.0.0.1:8080", model="qwen4", candidate_id="qwen4",
                mode="direct", reasoning_effort="none", datasets=ds_path,
                n_he=1, n_gsm=0, max_tokens=128, thinking=False, label="sandbox-check",
                reuse_results="",
            )
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=AssertionError("must not call LLM without sandbox")):
                summary = eval_suite.evaluate(args, report=lambda *a, **k: None)
            self.assertEqual(summary["status"], "INCOMPLETE")
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["reason"], eval_suite.SANDBOX_MISSING_REASON)

            # cli.classify_quality_status surfaces that exact reason with exit code 2
            st, reason, rc = gateway_cli.classify_quality_status({"status": "completed", "result": summary})
            self.assertEqual((st, rc), ("INCOMPLETE", 2))
            self.assertEqual(reason, eval_suite.SANDBOX_MISSING_REASON)

        # 3. Docker command builder enforces unprivileged, read-only, network-disabled limits
        cmd = eval_suite.build_docker_sandbox_cmd("/tmp/work", {"kind": "docker", "binary": "docker", "image": "python:3.12-slim"})
        for flag in ("--rm", "--network", "none", "--read-only", "--cap-drop", "ALL", "--user", "65534:65534", "--memory", "256m", "--cpus", "1"):
            self.assertIn(flag, cmd)

    def test_humaneval_isolated_subprocess_minimal_env_timeout_cleanup(self):
        prompt = "def leak():\n"
        test = "def check(fn):\n    assert fn() is None\n"
        code = "```python\nimport os\ndef leak():\n    return os.environ.get('Q4_UNITTEST_SECRET')\n```"
        with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None), \
             mock.patch.dict(os.environ, {"Q4_UNITTEST_SECRET": "top-secret-value"}):
            passed, err = eval_suite.run_humaneval_isolated(
                prompt, test, "leak", code, timeout=3.0, allow_unsafe_local_exec=True,
            )
        self.assertTrue(passed, f"Secret leaked into isolated subprocess: {err}")

        before = set(os.listdir(tempfile.gettempdir()))
        with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None):
            passed_to, err_to = eval_suite.run_humaneval_isolated(
                "def hang():\n",
                "def check(fn):\n    fn()\n",
                "hang",
                "```python\nimport time\ndef hang():\n    time.sleep(5)\n```",
                timeout=0.3,
                allow_unsafe_local_exec=True,
            )
        after = set(os.listdir(tempfile.gettempdir()))
        self.assertFalse(passed_to)
        self.assertIn("timeout", err_to or "")
        self.assertEqual([f for f in (after - before) if f.startswith("q4_he_")], [])

    def test_quality_gate_sandbox_configured_and_compute_docker_batch(self):
        # Fails if this PC has neither local Docker nor the off-PC compute-pool HumanEval scorer wired up.
        has_local_docker = bool(eval_suite.shutil.which("docker"))
        compute_cmd = eval_suite._find_compute_cmd()
        scorer_script = eval_suite._humaneval_scorer_script()
        self.assertTrue(
            has_local_docker or (compute_cmd is not None and scorer_script is not None),
            "Quality gate cannot score HumanEval: neither local Docker nor compute-pool scorer (tools/humaneval_sandbox.ts) is available",
        )
        if scorer_script:
            with open(scorer_script, encoding="utf-8") as sf:
                src = sf.read()
            for token in ("--network", '"none"', "--read-only", "--cap-drop", '"ALL"', "65534:65534", "forceRemoveContainer"):
                self.assertIn(token, src)
            self.assertNotIn("/srv/qwen4", src)

        # Fallback from missing local docker -> compute-pool probe; rejects unverified network isolation.
        with mock.patch.object(eval_suite.shutil, "which", return_value=None), \
             mock.patch.object(eval_suite, "_detect_compute_pool_sandbox", return_value={"kind": "compute-docker", "host": "build-box", "image": "python:3.12-slim"}) as m_pool:
            sb = eval_suite.detect_humaneval_sandbox()
        self.assertEqual(sb["kind"], "compute-docker")
        m_pool.assert_called_once()

        def fake_probe_unverified(cmd, **_kw):
            out_idx = cmd.index("--out") + 1
            cwd_idx = cmd.index("--cwd") + 1
            with open(os.path.join(cmd[cwd_idx], cmd[out_idx]), "w", encoding="utf-8") as f:
                json.dump({"ok": True, "docker_version": "29.10.1", "network_disabled_verified": False}, f)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with mock.patch.object(eval_suite, "_find_compute_cmd", return_value=["compute"]), \
             mock.patch.object(eval_suite.subprocess, "run", side_effect=fake_probe_unverified):
            self.assertIsNone(eval_suite._detect_compute_pool_sandbox())

        # Batch mode scores all HumanEval tasks in ONE compute-docker call and marks promotion_eligible=True.
        with tempfile.TemporaryDirectory() as td:
            ds_path = os.path.join(td, "datasets.json")
            with open(ds_path, "w", encoding="utf-8") as f:
                json.dump({
                    "humaneval": [
                        {"task_id": "HumanEval/0", "prompt": "def add(a, b):\n", "test": "def check(fn):\n    assert fn(1, 2) == 3\n", "entry_point": "add"},
                        {"task_id": "HumanEval/1", "prompt": "def mul(a, b):\n", "test": "def check(fn):\n    assert fn(2, 3) == 6\n", "entry_point": "mul"},
                    ],
                    "gsm8k": [{"task_id": "GSM8K/0", "question": "What is 2+2?", "answer": "4"}],
                }, f)
            args = SimpleNamespace(
                url="http://127.0.0.1:8080", model="qwen4", candidate_id="qwen4",
                mode="direct", reasoning_effort="none", datasets=ds_path,
                n_he=2, n_gsm=1, max_tokens=128, thinking=False, label="batch-check",
                reuse_results="", min_combined_pct=90.0,
            )
            fake_sb = {
                "kind": "compute-docker", "compute_cmd": ["compute"], "scorer_script": scorer_script,
                "image": "python:3.12-slim", "host": "build-box", "docker_version": "29.10.1",
            }
            def fake_chat(_url, prompt, *_a, **_kw):
                content = "#### 4" if "2+2" in prompt else "```python\ndef f(a, b): return a + b\n```"
                return {"content": content, "wall_s": 0.1, "prompt_tokens": 10, "completion_tokens": 10,
                        "predicted_per_second": 50.0, "prompt_per_second": 500.0, "draft_n": 0, "draft_n_accepted": 0}
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=fake_sb), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=fake_chat), \
                 mock.patch.object(eval_suite, "run_humaneval_batch", return_value=[(True, None), (True, None)]) as m_batch:
                summary = eval_suite.evaluate(args, report=lambda *a, **k: None)
            m_batch.assert_called_once()
            self.assertEqual(len(m_batch.call_args[0][0]), 2)
            self.assertEqual(summary["status"], "PASS")
            self.assertTrue(summary["promotion_eligible"])
            self.assertEqual(summary["sandbox"], "compute-docker")
            self.assertEqual(summary["sandbox_host"], "build-box")
            self.assertEqual(summary["sandbox_network"], "none")

    def test_gsm8k_not_blocked_by_missing_humaneval_sandbox(self):
        with tempfile.TemporaryDirectory() as td:
            ds_path = os.path.join(td, "datasets.json")
            with open(ds_path, "w", encoding="utf-8") as f:
                json.dump({
                    "humaneval": [{"task_id": "HumanEval/0", "prompt": "def add(a, b):\n", "test": "def check(fn):\n    assert fn(1, 2) == 3\n", "entry_point": "add"}],
                    "gsm8k": [{"task_id": "GSM8K/0", "question": "What is 6*7?", "answer": "42"}],
                }, f)

            def fake_chat(_url, prompt, *_a, **_kw):
                if "Complete the following Python function" in prompt:
                    raise AssertionError("must not generate HumanEval answers when sandbox is missing")
                return {"content": "#### 42", "wall_s": 0.1, "prompt_tokens": 10, "completion_tokens": 5,
                        "predicted_per_second": 60.0, "prompt_per_second": 500.0, "draft_n": 0, "draft_n_accepted": 0}

            # 1. GSM8K-only run skips sandbox detection entirely and PASSES.
            gsm_only = SimpleNamespace(
                url="http://127.0.0.1:8080", model="qwen4", candidate_id="qwen4",
                mode="direct", reasoning_effort="none", datasets=ds_path,
                n_he=0, n_gsm=1, max_tokens=128, thinking=False, label="gsm-only",
                reuse_results="", min_combined_pct=90.0,
            )
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", side_effect=AssertionError("GSM8K must not probe HE sandbox")), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=fake_chat):
                s_gsm = eval_suite.evaluate(gsm_only, report=lambda *a, **k: None)
            self.assertEqual(s_gsm["status"], "PASS")
            self.assertTrue(s_gsm["promotion_eligible"])
            self.assertEqual((s_gsm["gsm8k_pass"], s_gsm["gsm8k_total"]), (1, 1))

            # 2. Combined run without HE sandbox still scores GSM8K while keeping overall gate INCOMPLETE.
            mixed = SimpleNamespace(
                url="http://127.0.0.1:8080", model="qwen4", candidate_id="qwen4",
                mode="direct", reasoning_effort="none", datasets=ds_path,
                n_he=1, n_gsm=1, max_tokens=128, thinking=False, label="mixed-no-sb",
                reuse_results="", min_combined_pct=90.0,
            )
            with mock.patch.object(eval_suite, "detect_humaneval_sandbox", return_value=None), \
                 mock.patch.object(eval_suite, "chat_completion", side_effect=fake_chat):
                s_mix = eval_suite.evaluate(mixed, report=lambda *a, **k: None)
            self.assertEqual(s_mix["status"], "INCOMPLETE")
            self.assertFalse(s_mix["promotion_eligible"])
            self.assertEqual(s_mix["reason"], eval_suite.SANDBOX_MISSING_REASON)
            self.assertEqual((s_mix["gsm8k_pass"], s_mix["gsm8k_total"]), (1, 1))
            self.assertEqual(s_mix["error_tasks"], 1)


class TestGatewayTimelineLogging(_GatewayLogIsolationMixin, unittest.TestCase):
    def test_gateway_log_isolation_leaves_live_gateway_log_untouched(self):
        live_log = os.path.join(ROOT, "bench", "logs", "gateway.log")
        before = (os.stat(live_log).st_size, os.stat(live_log).st_mtime_ns) if os.path.isfile(live_log) else None
        gateway.log("isolated mocked m1 qwen4-test entry")
        self.assertTrue(os.path.isfile(os.path.join(self._gw_log_td.name, "gateway.log")))
        after = (os.stat(live_log).st_size, os.stat(live_log).st_mtime_ns) if os.path.isfile(live_log) else None
        self.assertEqual(before, after)

    def test_chat_timing_records_ram_floor_load_kind_and_failed_attempts(self):
        ct = control.ChatTiming("xhigh")
        self.assertEqual(ct.stats["ram_guard_floor_gib"], float(engine_guard.MIN_FREE_RAM_GIB))
        ct.record_attempt("hot_standby_load", "failed_fallback", reason="boom", load_kind="hot_standby")
        ct.ready("cold", load_kind="process_cold")
        stats = ct.finish()
        self.assertEqual(stats["load"], "cold")
        self.assertEqual(stats["load_kind"], "process_cold")
        self.assertEqual(len(stats["attempts"]), 1)
        self.assertEqual(stats["attempts"][0]["outcome"], "failed_fallback")

        # Guard refusal during acquire records guard_refused attempt + outcome
        ch = gateway.Child()
        fake_cps = {
            "qwen4-test": {
                "id": "qwen4-test",
                "backend": "polystrata",
                "name": "Test",
                "binary": "b",
                "model": "m",
                "config": "c.json",
            }
        }
        ct_refused = control.ChatTiming("xhigh")
        with mock.patch.object(gateway, "checkpoints", return_value=fake_cps), \
             mock.patch.object(gateway, "check", side_effect=gateway.GuardError("only 4.0 GiB RAM free (need 8.0)")):
            err = ch.acquire("qwen4-test", timing=ct_refused)
        self.assertIn("only 4.0 GiB RAM free", err)
        fin = ct_refused.finish()
        self.assertEqual(fin["outcome"], "guard_refused")
        self.assertEqual(fin["ram_guard_floor_gib"], float(engine_guard.MIN_FREE_RAM_GIB))
        self.assertEqual(fin["attempts"][-1]["outcome"], "guard_refused")
        self.assertEqual(fin["attempts"][-1]["load_kind"], "process_cold")

        # Hot-standby -> warm load_kind transitions
        ch2 = gateway.Child()
        ch2.proc = FakeProc(alive=True)
        ch2.id = "qwen4-test"
        ch2.backend = "polystrata"
        ch2.loaded_id = None

        class DummyWatchdog:
            def __init__(self, proc, **_):
                self.proc = proc
                self.reason = None
            def stop(self):
                pass

        ct_hs = control.ChatTiming("xhigh")
        ct_warm = control.ChatTiming("xhigh")
        with mock.patch.object(gateway, "checkpoints", return_value=fake_cps), \
             mock.patch.object(gateway, "check", return_value=45), \
             mock.patch.object(gateway, "Watchdog", DummyWatchdog), \
             mock.patch.object(ch2, "_poly_post", return_value=(200, {"ok": True})):
            self.assertIsNone(ch2.acquire("qwen4-test", timing=ct_hs))
            self.assertIsNone(ch2.acquire("qwen4-test", timing=ct_warm))
        self.assertEqual(ct_hs.finish()["load_kind"], "hot_standby")
        self.assertEqual(ct_warm.finish()["load_kind"], "warm")


class TestGptqResumeAndShellIntegrity(unittest.TestCase):
    def test_gptq_resume_does_not_skip_when_out_missing_with_stale_log(self):
        from colab import gptq_quant
        try:
            import gguf
            import numpy as np
        except ImportError:
            self.skipTest('gguf or numpy not installed in current Python')

        class _FakeTensor:
            def __init__(self, arr):
                self.arr = np.asarray(arr, dtype=np.float32)

            def to(self, _dev):
                return self

            def view(self, *shape):
                return _FakeTensor(self.arr.reshape(*shape))

            def repeat_interleave(self, repeats, dim):
                return _FakeTensor(np.repeat(self.arr, repeats, axis=dim))

            def cpu(self):
                return self

            def numpy(self):
                return self.arr

            def min(self):
                return float(self.arr.min())

            def median(self):
                return float(np.median(self.arr))

            def __getitem__(self, item):
                return _FakeTensor(self.arr[item])

        class _FakeCodec:
            qtype = gptq_quant.T.Q6_K
            block_bytes = 210
            sub = 16

            def scales(self, blocks):
                return np.ones((len(blocks), 16), dtype=np.float32)

            def pack(self, blocks, _idx, _sg):
                out = blocks.copy()
                out[:, 0] ^= 0x11
                return out

        fake_torch = SimpleNamespace(
            from_numpy=lambda arr: _FakeTensor(arr),
            cuda=SimpleNamespace(is_available=lambda: False),
        )

        with tempfile.TemporaryDirectory() as td:
            q8_p = os.path.join(td, 'q8.gguf')
            ud_p = os.path.join(td, 'ud.gguf')
            out_p = os.path.join(td, 'out.gguf')
            hdump = os.path.join(td, 'hdump')
            os.makedirs(hdump, exist_ok=True)

            # Synthetic 1-expert, 1x256 Q8_0 (q8) and Q6_K (ud) tensors so GGUF shape is [256, 1, 1]
            arr_q8 = gguf.quants.quantize(np.full((1, 1, 256), 1.0, dtype=np.float32), gptq_quant.T.Q8_0)
            arr_ud = np.zeros((1, 1, 210), dtype=np.uint8)
            for p, arr, qtype in ((q8_p, arr_q8, gptq_quant.T.Q8_0), (ud_p, arr_ud, gptq_quant.T.Q6_K)):
                w = gguf.GGUFWriter(p, arch='qwen4')
                w.add_tensor('blk.0.ffn_gate_exps.weight', arr, raw_dtype=qtype)
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()

            # Synthetic non-empty Hessian dumps for layer 0
            rec_in = 2 * 8 + 2 * 2048
            rec_dn = 2 * 1 + 2 * 512
            with open(os.path.join(hdump, 'L0_in.bin'), 'wb') as f:
                f.write(b'\x00' * (rec_in * 2))
            with open(os.path.join(hdump, 'L0_down.bin'), 'wb') as f:
                f.write(b'\x00' * (rec_dn * 2))

            recipe_key, _ = gptq_quant.compute_recipe_key(
                q8_p, ud_p, hdump, [0], ['gate'], 0.01, 256.0, 'random', calib_id='calib-test'
            )

            # Seed a stale <out>.log matching the EXACT recipe_key while --out does NOT exist
            with open(out_p + '.log', 'w', encoding='utf-8') as lf:
                lf.write(f'blk.0.ffn_gate_exps.weight F32 recipe={recipe_key} damp 0.01 prior 256.0 held random: stale\n')
            self.assertFalse(os.path.exists(out_p))

            # Direct helper check: missing --out + stale .log MUST NOT resume or skip
            st_dry = gptq_quant.prepare_resume_state(
                out_p, ud_p, out_p + '.gptq.json', recipe_key, resume=True, dry=True
            )
            self.assertFalse(st_dry['can_resume'])
            self.assertEqual(st_dry['reason'], 'out_missing')
            self.assertEqual(st_dry['done_tensors'], set())

            # Full end-to-end main() check with mocked GPTQ math (zero GPU / zero torch)
            with mock.patch.object(gptq_quant, 'torch', fake_torch), \
                 mock.patch.object(gptq_quant, 'CODECS', {gptq_quant.T.Q6_K: _FakeCodec()}), \
                 mock.patch.object(gptq_quant, 'expert_H', return_value=(_FakeTensor(np.ones((1, 256, 256))), _FakeTensor([10.0]), np.zeros((1, 256)), np.zeros((1, 1), dtype=np.int64))), \
                 mock.patch.object(gptq_quant, 'q8_dequant_batch', return_value=_FakeTensor(np.ones((1, 1, 256)))), \
                 mock.patch.object(gptq_quant, 'upper_chol_inv', return_value=_FakeTensor(np.ones((1, 256, 256)))), \
                 mock.patch.object(gptq_quant, 'gptq', return_value=(_FakeTensor(np.ones((1, 1, 256))), _FakeTensor(np.zeros((1, 1, 256))), _FakeTensor(np.zeros((1, 1, 32))))), \
                 mock.patch.object(gptq_quant, 'out_err', return_value=0.01):
                argv = [
                    '--q8', q8_p, '--ud', ud_p, '--hdump', hdump, '--out', out_p,
                    '--layers', '0-0', '--kinds', 'gate', '--device', 'cpu',
                    '--calib-id', 'calib-test', '--resume', '--no-eval-unsloth',
                ]
                # Run 1: --out missing + stale .log -> MUST quantize (0 resumed)
                m1 = gptq_quant.main(argv)
                self.assertEqual(m1['quantized_count'], 1)
                self.assertEqual(m1['resumed_count'], 0)
                self.assertTrue(m1['complete'])
                self.assertTrue(os.path.isfile(out_p))

                # Run 2: --out exists AND matches recipe_key -> SHOULD resume (1 resumed, 0 quantized)
                m2 = gptq_quant.main(argv)
                self.assertEqual(m2['quantized_count'], 0)
                self.assertEqual(m2['resumed_count'], 1)

                # Run 3: delete --out while leaving stale .log and .gptq.json -> MUST NOT skip!
                os.unlink(out_p)
                m3 = gptq_quant.main(argv)
                self.assertEqual(m3['quantized_count'], 1)
                self.assertEqual(m3['resumed_count'], 0)

                # Run 4: recipe_key changed (--damp 0.5) while --out exists -> MUST restart cleanly (0 resumed)
                m4 = gptq_quant.main(argv + ['--damp', '0.5'])
                self.assertEqual(m4['quantized_count'], 1)
                self.assertEqual(m4['resumed_count'], 0)

                # Run 5: same-length corrupted output tensor byte with matching manifest & .log -> MUST reject & re-quantize
                m5_base = gptq_quant.main(argv)
                self.assertEqual(m5_base['quantized_count'], 1)
                self.assertEqual(m5_base['resumed_count'], 0)
                orig_tsha = m5_base['completed_tensors']['blk.0.ffn_gate_exps.weight']
                self.assertEqual(len(orig_tsha), 64)

                r_out = gguf.GGUFReader(out_p)
                t_info = [t for t in r_out.tensors if t.name == 'blk.0.ffn_gate_exps.weight'][0]
                t_off, t_nbytes = int(t_info.data_offset), int(t_info.n_bytes)
                gptq_quant._close_gguf_reader(r_out)
                del r_out
                gc.collect()

                # Flip 1 byte inside the tensor (exact same file length; manifest & .log still match recipe_key)
                orig_size = os.path.getsize(out_p)
                with open(out_p, 'r+b') as f:
                    f.seek(t_off + t_nbytes // 2)
                    b0 = f.read(1)
                    f.seek(t_off + t_nbytes // 2)
                    f.write(bytes([b0[0] ^ 0xFF]))
                self.assertEqual(os.path.getsize(out_p), orig_size)

                st_corrupt = gptq_quant.prepare_resume_state(
                    out_p, ud_p, out_p + '.gptq.json', recipe_key, resume=True, dry=True
                )
                self.assertFalse(st_corrupt['can_resume'])
                self.assertEqual(st_corrupt['reason'], 'tensor_sha256_mismatch')
                self.assertEqual(st_corrupt['done_tensors'], set())
                self.assertIn('blk.0.ffn_gate_exps.weight', st_corrupt['corrupted_tensors'])

                m5_repaired = gptq_quant.main(argv)
                self.assertEqual(m5_repaired['quantized_count'], 1)
                self.assertEqual(m5_repaired['resumed_count'], 0)
                self.assertTrue(m5_repaired['complete'])
                self.assertEqual(m5_repaired['completed_tensors']['blk.0.ffn_gate_exps.weight'], orig_tsha)

                # Subsequent clean resume after repair succeeds (0 quantized, 1 resumed)
                m5_resumed = gptq_quant.main(argv)
                self.assertEqual(m5_resumed['quantized_count'], 0)
                self.assertEqual(m5_resumed['resumed_count'], 1)
            gc.collect()

    def test_gptq_middle_byte_mutation_in_3mib_input_invalidates_recipe_and_resume(self):
        from colab import gptq_quant
        try:
            import gguf
            import numpy as np
        except ImportError:
            self.skipTest('gguf or numpy not installed in current Python')

        class _FakeTensor:
            def __init__(self, arr):
                self.arr = np.asarray(arr, dtype=np.float32)

            def to(self, _dev):
                return self

            def view(self, *shape):
                return _FakeTensor(self.arr.reshape(*shape))

            def repeat_interleave(self, repeats, dim):
                return _FakeTensor(np.repeat(self.arr, repeats, axis=dim))

            def cpu(self):
                return self

            def numpy(self):
                return self.arr

            def min(self):
                return float(self.arr.min())

            def median(self):
                return float(np.median(self.arr))

            def __getitem__(self, item):
                return _FakeTensor(self.arr[item])

        class _FakeCodec:
            qtype = gptq_quant.T.Q6_K
            block_bytes = 210
            sub = 16

            def scales(self, blocks):
                return np.ones((len(blocks), 16), dtype=np.float32)

            def pack(self, blocks, _idx, _sg):
                out = blocks.copy()
                out[:, 0] ^= 0x22
                return out

        fake_torch = SimpleNamespace(
            from_numpy=lambda arr: _FakeTensor(arr),
            cuda=SimpleNamespace(is_available=lambda: False),
        )

        with tempfile.TemporaryDirectory() as td:
            q8_p = os.path.join(td, 'q8.gguf')
            ud_p = os.path.join(td, 'ud.gguf')
            out_p = os.path.join(td, 'out.gguf')
            hdump = os.path.join(td, 'hdump')
            os.makedirs(hdump, exist_ok=True)

            arr_q8 = gguf.quants.quantize(np.full((1, 1, 256), 1.0, dtype=np.float32), gptq_quant.T.Q8_0)
            arr_ud = np.zeros((1, 1, 210), dtype=np.uint8)
            for p, arr, qtype in ((q8_p, arr_q8, gptq_quant.T.Q8_0), (ud_p, arr_ud, gptq_quant.T.Q6_K)):
                w = gguf.GGUFWriter(p, arch='qwen4')
                w.add_tensor('blk.0.ffn_gate_exps.weight', arr, raw_dtype=qtype)
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()

            # 3 MiB input without any .sha256 sidecar (strictly larger than 2 MiB head+tail window)
            l0_in = os.path.join(hdump, 'L0_in.bin')
            l0_dn = os.path.join(hdump, 'L0_down.bin')
            size_3mib = 3 * 1024 * 1024
            with open(l0_in, 'wb') as f:
                f.write(b'\x00' * size_3mib)
            with open(l0_dn, 'wb') as f:
                f.write(b'\x00' * (2 * (2 * 1 + 2 * 512)))
            self.assertFalse(os.path.exists(l0_in + '.sha256'))

            k1, meta1 = gptq_quant.compute_recipe_key(
                q8_p, ud_p, hdump, [0], ['gate'], 0.01, 256.0, 'random', calib_id='calib-3mib'
            )
            self.assertNotIn('edge_sha256', meta1['hdump']['dumps']['L0_in.bin'])
            self.assertEqual(len(meta1['hdump']['dumps']['L0_in.bin']['sha256']), 64)

            with mock.patch.object(gptq_quant, 'torch', fake_torch), \
                 mock.patch.object(gptq_quant, 'CODECS', {gptq_quant.T.Q6_K: _FakeCodec()}), \
                 mock.patch.object(gptq_quant, 'expert_H', return_value=(_FakeTensor(np.ones((1, 256, 256))), _FakeTensor([10.0]), np.zeros((1, 256)), np.zeros((1, 1), dtype=np.int64))), \
                 mock.patch.object(gptq_quant, 'q8_dequant_batch', return_value=_FakeTensor(np.ones((1, 1, 256)))), \
                 mock.patch.object(gptq_quant, 'upper_chol_inv', return_value=_FakeTensor(np.ones((1, 256, 256)))), \
                 mock.patch.object(gptq_quant, 'gptq', return_value=(_FakeTensor(np.ones((1, 1, 256))), _FakeTensor(np.zeros((1, 1, 256))), _FakeTensor(np.zeros((1, 1, 32))))), \
                 mock.patch.object(gptq_quant, 'out_err', return_value=0.01):
                argv = [
                    '--q8', q8_p, '--ud', ud_p, '--hdump', hdump, '--out', out_p,
                    '--layers', '0-0', '--kinds', 'gate', '--device', 'cpu',
                    '--calib-id', 'calib-3mib', '--resume', '--no-eval-unsloth',
                ]
                m1 = gptq_quant.main(argv)
                self.assertEqual(m1['quantized_count'], 1)
                self.assertEqual(m1['resumed_count'], 0)

                # Mutate 1 byte right in the middle (1.5 MiB offset, outside 1 MiB head/tail) without sidecar
                with open(l0_in, 'r+b') as f:
                    f.seek(size_3mib // 2)
                    f.write(b'\x7F')
                self.assertEqual(os.path.getsize(l0_in), size_3mib)
                self.assertFalse(os.path.exists(l0_in + '.sha256'))

                k2, meta2 = gptq_quant.compute_recipe_key(
                    q8_p, ud_p, hdump, [0], ['gate'], 0.01, 256.0, 'random', calib_id='calib-3mib'
                )
                self.assertNotEqual(k1, k2)
                self.assertNotEqual(
                    meta1['hdump']['dumps']['L0_in.bin']['sha256'],
                    meta2['hdump']['dumps']['L0_in.bin']['sha256'],
                )

                # Resume MUST be invalidated by the new recipe_key
                st_mut = gptq_quant.prepare_resume_state(
                    out_p, ud_p, out_p + '.gptq.json', k2, resume=True, dry=True
                )
                self.assertFalse(st_mut['can_resume'])
                self.assertEqual(st_mut['reason'], 'recipe_mismatch')
                self.assertEqual(st_mut['done_tensors'], set())

                m2 = gptq_quant.main(argv)
                self.assertEqual(m2['recipe_key'], k2)
                self.assertEqual(m2['quantized_count'], 1)
                self.assertEqual(m2['resumed_count'], 0)
            gc.collect()

    def test_shell_scripts_pin_revisions_and_use_cached_sha256_integrity(self):
        import re
        import shutil
        import subprocess

        with open(os.path.join(ROOT, 'colab', 'job_obl_h100_gptq.sh'), encoding='utf-8') as f:
            colab_sh = f.read()
        with open(os.path.join(ROOT, 'vps', 'job_obl_q6_97plus.sh'), encoding='utf-8') as f:
            vps_sh = f.read()

        # Verify colab script pins llama.cpp commit SHA, pip versions, HF Q8 revision + SHA-256, and all 3 calibration datasets
        self.assertRegex(colab_sh, r'LLAMA_CPP_COMMIT="\$\{LLAMA_CPP_COMMIT:-[0-9a-f]{40}\}"')
        self.assertRegex(colab_sh, r'HF_Q8_REVISION="\$\{HF_Q8_REVISION:-[0-9a-f]{40}\}"')
        self.assertRegex(colab_sh, r'EXPECTED_Q8_SHA256="\$\{EXPECTED_Q8_SHA256:-[0-9a-f]{64}\}"')
        self.assertRegex(colab_sh, r'CALIB_WIKITEXT_REVISION="\$\{CALIB_WIKITEXT_REVISION:-[0-9a-f]{40}\}"')
        self.assertRegex(colab_sh, r'CALIB_CODEPARROT_REVISION="\$\{CALIB_CODEPARROT_REVISION:-[0-9a-f]{40}\}"')
        self.assertRegex(colab_sh, r'CALIB_GSM8K_REVISION="\$\{CALIB_GSM8K_REVISION:-[0-9a-f]{40}\}"')
        self.assertIn("load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='train', streaming=True, revision=wiki_rev)", colab_sh)
        self.assertIn("load_dataset('codeparrot/codeparrot-clean-valid', split='train', streaming=True, revision=code_rev)", colab_sh)
        self.assertIn("load_dataset('openai/gsm8k', 'main', split='train', revision=gsm_rev)", colab_sh)
        self.assertIn("'calib_sha256': calib_sha", colab_sh)
        self.assertIn("'dataset_revisions':", colab_sh)
        self.assertIn('purge_rejected_gptq_output "gptq_${cand}" "$gptq_out"', colab_sh)
        self.assertIn('--revision "$HF_Q8_REVISION"', colab_sh)
        self.assertIn('huggingface_hub==${PIP_HUGGINGFACE_HUB_VERSION}', colab_sh)
        self.assertIn('datasets==${PIP_DATASETS_VERSION}', colab_sh)
        self.assertIn('gguf==${PIP_GGUF_VERSION}', colab_sh)
        self.assertNotIn('git clone --depth 1 https://github.com/ggml-org/llama.cpp', colab_sh)
        self.assertNotIn('Q8_BYTES', colab_sh)
        self.assertNotIn('IMAT_BYTES', colab_sh)

        # Verify vps script uses cached_sha256 instead of size-only fingerprints & aligns with #19
        self.assertIn('cached_sha256()', vps_sh)
        self.assertIn('cached_sha256()', colab_sh)
        self.assertNotIn('Q8_SIZE=', vps_sh)
        self.assertNotIn('IMAT_SIZE=', vps_sh)
        self.assertNotIn('DONOR_SIZE=', vps_sh)
        self.assertIn('shard1_transfer_ready', vps_sh)

        # Exercise the real bash cached_sha256 + stage_mark_done + stage_is_valid helpers if bash is installed
        bash_exe = shutil.which('bash')
        for cand in (r'C:\Program Files\Git\bin\bash.exe', r'C:\Program Files\Git\usr\bin\bash.exe'):
            if not bash_exe and os.path.isfile(cand):
                bash_exe = cand
        if not bash_exe:
            return

        def extract_fn(src: str, name: str) -> str:
            m = re.search(rf'^{name}\(\)\s*\{{.*?\nPY\n\}}', src, flags=re.M | re.S)
            self.assertIsNotNone(m, f'Function {name} not found')
            return m.group(0)

        for label, src, uses_stage_key_arg in (
            ('colab', colab_sh, True),
            ('vps', vps_sh, False),
        ):
            fn_block = '\n\n'.join([
                extract_fn(src, 'cached_sha256'),
                extract_fn(src, 'stage_is_valid'),
                extract_fn(src, 'stage_mark_done'),
            ])
            with tempfile.TemporaryDirectory() as td:
                td_posix = td.replace('\\', '/')
                py_exe = sys.executable.replace('\\', '/')
                if uses_stage_key_arg:
                    mark_cmd = 'stage_mark_done "s1" "key123" "$F"'
                    check_cmd = 'stage_is_valid "s1" "key123" "$F"'
                else:
                    mark_cmd = 'stage_mark_done "s1" "$F"'
                    check_cmd = 'stage_is_valid "s1" "$F"'
                probe = f"""set -euo pipefail
python3() {{ "{py_exe}" "$@"; }}
RUN_ID="test-run"
RECIPE_KEY="key123"
STAGE_DIR="{td_posix}/stages"
CACHED_SHA256_MIN_BYTES=0
mkdir -p "$STAGE_DIR"
{fn_block}
F="{td_posix}/artifact.bin"
printf 'AAAAAAAA' > "$F"
H1=$(cached_sha256 "$F")
[ -f "${{F}}.sha256" ]
{mark_cmd}
{check_cmd}
# Same-size replacement MUST change cached_sha256 and invalidate stage_is_valid
printf 'BBBBBBBB' > "$F"
H2=$(cached_sha256 --exact "$F")
[ "$H1" != "$H2" ]
if {check_cmd}; then
  echo "FAIL: same-size replacement passed stage_is_valid" >&2
  exit 1
fi
# Truncated output MUST also invalidate stage_is_valid
printf 'AAAA' > "$F"
if {check_cmd}; then
  echo "FAIL: truncated output passed stage_is_valid" >&2
  exit 1
fi
echo "OK_{label}"
"""
                res = subprocess.run([bash_exe, '-c', probe], capture_output=True, text=True, timeout=15)
                self.assertEqual(res.returncode, 0, f'{label} bash probe failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}')
                self.assertIn(f'OK_{label}', res.stdout)

        # Also exercise colab purge_rejected_gptq_output: purges damaged completed outputs, preserves valid running mid-run state
        m_purge = re.search(r'^purge_rejected_gptq_output\(\)\s*\{.*?\n\}', colab_sh, flags=re.M | re.S)
        self.assertIsNotNone(m_purge, 'purge_rejected_gptq_output not found')
        with tempfile.TemporaryDirectory() as td:
            td_posix = td.replace('\\', '/')
            py_exe = sys.executable.replace('\\', '/')
            purge_probe = f"""set -euo pipefail
python3() {{ "{py_exe}" "$@"; }}
STAGE_DIR="{td_posix}/stages"
mkdir -p "$STAGE_DIR"
{m_purge.group(0)}
OUT="{td_posix}/model.gguf"
# Case 1: rejected completed output (.done.json exists) -> MUST purge output + manifest + log + sidecar + done marker
printf 'CORRUPT' > "$OUT"
printf 'stale' > "${{OUT}}.sha256"
printf '{{"complete":true,"status":"complete"}}' > "${{OUT}}.gptq.json"
printf 'logline\\n' > "${{OUT}}.log"
printf '{{"ok":true}}' > "${{STAGE_DIR}}/gptq_q6.done.json"
purge_rejected_gptq_output "gptq_q6" "$OUT"
[ ! -e "$OUT" ] && [ ! -e "${{OUT}}.sha256" ] && [ ! -e "${{OUT}}.gptq.json" ] && [ ! -e "${{OUT}}.log" ] && [ ! -e "${{STAGE_DIR}}/gptq_q6.done.json" ]
# Case 2: legitimate mid-run crash (no .done.json, manifest status=running & complete=false) -> MUST preserve for verified --resume
printf 'PARTIAL' > "$OUT"
printf '{{"complete":false,"status":"running"}}' > "${{OUT}}.gptq.json"
printf 'logline\\n' > "${{OUT}}.log"
purge_rejected_gptq_output "gptq_q6" "$OUT"
[ -f "$OUT" ] && [ -f "${{OUT}}.gptq.json" ] && [ -f "${{OUT}}.log" ]
echo "OK_PURGE"
"""
            res_p = subprocess.run([bash_exe, '-c', purge_probe], capture_output=True, text=True, timeout=15)
            self.assertEqual(res_p.returncode, 0, f'purge probe failed:\nSTDOUT:{res_p.stdout}\nSTDERR:{res_p.stderr}')
            self.assertIn('OK_PURGE', res_p.stdout)


class TestTelemetryHubAndGatewayCapture(_GatewayLogIsolationMixin, unittest.TestCase):
    def test_backfill_collector_parses_results_and_runs_idempotently(self):
        with tempfile.TemporaryDirectory() as td:
            res_p = os.path.join(td, 'results.jsonl')
            runs_p = os.path.join(td, 'runs.jsonl')
            with open(res_p, 'w', encoding='utf-8') as f:
                f.write(json.dumps({
                    'label': '01_baseline',
                    'model': 'qwen4-iq4xs',
                    'micro_decode_tps': 42.5,
                    'micro_prefill_tps': 1200.0,
                    'load_s': 4.2,
                }) + '\n')
                f.write(json.dumps({
                    'label': 'qwen4-09 eval',
                    'model': 'qwen4-09-obl-iq4-poly-q8ple',
                    'eval': {
                        'humaneval_pass': 18,
                        'humaneval_total': 20,
                        'gsm8k_pass': 20,
                        'gsm8k_total': 20,
                        'combined_pct': 95.0,
                        'avg_decode_tps': 83.3,
                        'avg_prefill_tps': 206.9,
                        'status': 'PASSED',
                    },
                    'ts': '2026-12-05T11:08:43',
                }) + '\n')
                f.write(json.dumps({
                    'model': 'qwen4-jonslatest',
                    'chat_timing': {
                        'load': 'cold',
                        'ready_s': 3.25,
                        'prefill_s': 8.13,
                        'new_prompt_tokens': 16354,
                        'prompt_tokens': 16354,
                        'completion_tokens': 96,
                        'first_reasoning_s': 11.83,
                        'first_answer_or_tool_s': 12.8,
                        'decode_tps': 78.4,
                        'mtp_accepted': 80,
                        'mtp_drafted': 96,
                        'wall_s': 13.4,
                        'outcome': 'completed',
                        'at': 1796502700.0,
                    },
                }) + '\n')
            with open(runs_p, 'w', encoding='utf-8') as f:
                f.write(json.dumps({
                    'run_id': 'colab-h100-1',
                    'host': 'colab',
                    'kind': 'kld',
                    'model_id': 'OBLITERATED-Q6-97Plus',
                    'kld_mean': 0.02147,
                    'same_top_p': 95.404,
                    'cu_used': 4.5,
                    'ts': '2026-12-05T12:00:00',
                }) + '\n')

            from pathlib import Path
            inf, runs = telemetry_mod.collect_backfill_records(
                results_path=Path(res_p),
                runs_path=Path(runs_p),
            )
            self.assertEqual(len(inf), 1)
            self.assertEqual(len(runs), 3)
            self.assertEqual(inf[0]['id'], 'results-L3')
            self.assertEqual(inf[0]['mtp_accepted'], 80)
            self.assertEqual(inf[0]['mtp_drafted'], 96)
            self.assertAlmostEqual(inf[0]['prefill_tps'], 2011.6, places=1)
            self.assertEqual(runs[0]['run_id'], 'results-L1')
            self.assertLess(runs[0]['ts_ms'], runs[1]['ts_ms'])
            self.assertEqual(runs[1]['kind'], 'eval')
            self.assertEqual(runs[1]['score_pct'], 95.0)
            self.assertEqual(runs[2]['run_id'], 'colab-h100-1')
            self.assertEqual(runs[2]['host'], 'colab')

    def test_chat_timing_in_flight_mtp_and_non_blocking_bridge(self):
        ct = control.ChatTiming('xhigh')
        ct.ready('cold', load_kind='hot_standby')
        ct.feed(
            b'data: {"choices": [{"delta": {"reasoning_content": "plan"}}]}\n'
            b'data: {"choices": [{"delta": {"content": "done"}}], "usage": {"prompt_tokens": 1200, "completion_tokens": 64}, '
            b'"timings": {"prompt_ms": 600.0, "prompt_n": 1200, "prompt_per_second": 2000.0, '
            b'"predicted_ms": 800.0, "predicted_n": 64, "predicted_per_second": 80.0, '
            b'"draft_n_accepted": 48, "draft_n": 60}}\n'
            b'data: [DONE]\n'
        )
        snap = ct.in_flight_snapshot('req-1', 'qwen4-jonslatest', '/v1/chat/completions')
        self.assertEqual(snap['model_id'], 'qwen4-jonslatest')
        self.assertEqual(snap['gen_tokens'], 64)
        self.assertEqual(snap['decode_tps'], 80.0)
        stats = ct.finish()
        self.assertEqual(stats['mtp_accepted'], 48)
        self.assertEqual(stats['mtp_drafted'], 60)
        self.assertEqual(stats['decode_ms'], 800.0)

        # Non-streaming JSON response parsing
        ct_json = control.ChatTiming('xhigh')
        ct_json.ready('warm')
        ct_json.feed_json(json.dumps({
            'choices': [{'message': {'content': 'hello'}}],
            'usage': {'prompt_tokens': 50, 'completion_tokens': 12},
            'timings': {'prompt_ms': 40.0, 'prompt_n': 50, 'predicted_ms': 150.0, 'predicted_per_second': 80.0},
        }).encode('utf-8'))
        self.assertTrue(ct_json.completed)
        self.assertEqual(ct_json.finish()['decode_tps'], 80.0)

        # Workbench in_flight status & non-blocking TelemetryBridge
        with tempfile.TemporaryDirectory() as td:
            wb = control.Workbench(gateway.Child(), lambda: {}, 262144, 'http://127.0.0.1:8099', os.path.join(td, 'r.jsonl'), None)
            wb.register_in_flight('r1', 'qwen4-jonslatest', '/v1/chat/completions', ct)
            st = wb.status()
            self.assertEqual(len(st['in_flight']), 1)
            self.assertEqual(st['in_flight'][0]['request_id'], 'r1')
            ev = telemetry_mod.chat_timing_to_inference_event('qwen4-jonslatest', stats, event_id='live-r1')
            wb.finish_in_flight('r1', last_event=ev)
            st2 = wb.status()
            self.assertEqual(st2['in_flight'], [])
            self.assertEqual(st2['last_inference']['id'], 'live-r1')

            bridge = gateway.TelemetryBridge(wb.status, root=ROOT)
            self.assertTrue(bridge.enqueue_inference(ev))
            payload = bridge.build_snapshot_payload()
            self.assertEqual(payload['source'], 'gateway.py')
            self.assertIn('workbench', payload['raw'])
            self.assertEqual(payload['raw']['workbench']['last_inference']['id'], 'live-r1')


class TestMultiChatAndTruthfulTelemetry(unittest.TestCase):
    def test_failed_attempts_and_retry_chain_correlation(self):
        import time
        with tempfile.TemporaryDirectory() as td:
            res_p = os.path.join(td, 'results.jsonl')
            wb = control.Workbench(
                gateway.Child(), lambda: {}, 266240, 'http://127.0.0.1:8099', res_p, None
            )
            t0 = time.time() - 30.0
            # Simulate 4x 503 guard_refused/busy over 16 seconds
            for i, (outcome, dt) in enumerate([
                ('guard_refused', 0.0),
                ('guard_refused', 4.0),
                ('busy', 9.0),
                ('guard_refused', 15.0),
            ]):
                st = {
                    'outcome': outcome,
                    'error': f'failed attempt {i + 1}',
                    'wall_s': 0.06,
                    'at': t0 + dt + 0.06,
                }
                wb.correlate_chat_attempt('qwen4-jonslatest', st, http_status=503)
                wb.record_chat('qwen4-jonslatest', st)

            # Eventual 200 completion starting at t0 + 16.0s, taking 11.6s to first reasoning and 14.3s wall
            ok_stats = {
                'load': 'cold',
                'load_kind': 'hot_standby',
                'ready_s': 3.1,
                'first_reasoning_s': 11.6,
                'first_answer_or_tool_s': 13.2,
                'wall_s': 14.3,
                'prompt_tokens': 16349,
                'new_prompt_tokens': 16349,
                'completion_tokens': 168,
                'decode_tps': 61.4,
                'outcome': 'completed',
                'active_chats': 2,
                'at': t0 + 16.0 + 14.3,
            }
            wb.correlate_chat_attempt('qwen4-jonslatest', ok_stats, http_status=200)
            wb.record_chat('qwen4-jonslatest', ok_stats)

            # All 5 rows (4 failures + 1 success) MUST be persisted in results.jsonl
            with open(res_p, encoding='utf-8') as fh:
                rows = [json.loads(ln) for ln in fh if ln.strip()]
            self.assertEqual(len(rows), 5)
            self.assertEqual([r['chat_timing']['outcome'] for r in rows], [
                'guard_refused', 'guard_refused', 'busy', 'guard_refused', 'completed'
            ])
            self.assertEqual(ok_stats['retry_count'], 4)
            self.assertAlmostEqual(ok_stats['retry_wait_s'], 16.0, delta=0.02)
            self.assertAlmostEqual(ok_stats['user_perceived_first_reasoning_s'], 27.6, delta=0.02)
            self.assertAlmostEqual(ok_stats['user_perceived_wall_s'], 30.3, delta=0.02)

            # D1 event conversion carries additive retry & concurrency fields
            ev = telemetry_mod.chat_timing_to_inference_event('qwen4-jonslatest', ok_stats, event_id='live-ok')
            self.assertEqual(ev['http_status'], 200)
            self.assertEqual(ev['active_chats'], 2)
            self.assertEqual(ev['retry_count'], 4)
            self.assertAlmostEqual(ev['retry_wait_ms'], 16000.0, delta=25.0)
            self.assertAlmostEqual(ev['user_perceived_first_reasoning_ms'], 27600.0, delta=25.0)
            self.assertAlmostEqual(ev['user_perceived_wall_ms'], 30300.0, delta=25.0)

            # Workbench.status().concurrency reports 503 count and last_retry_chain
            status = wb.status()
            conc = status['concurrency']
            self.assertEqual(conc['recent_503_count_15m'], 4)
            self.assertIsNotNone(conc['last_retry_chain'])
            self.assertEqual(conc['last_retry_chain']['retry_count'], 4)
            self.assertAlmostEqual(conc['last_retry_chain']['retry_wait_s'], 16.0, delta=0.02)

            # Next turn with zero preceding errors starts clean (retry_count=0)
            ok2 = {
                'load': 'warm',
                'ready_s': 0.0,
                'first_reasoning_s': 0.6,
                'wall_s': 2.0,
                'outcome': 'completed',
                'at': t0 + 35.0,
            }
            wb.correlate_chat_attempt('qwen4-jonslatest', ok2, http_status=200)
            self.assertEqual(ok2['retry_count'], 0)
            self.assertEqual(ok2['retry_wait_s'], 0.0)
            self.assertEqual(ok2['user_perceived_first_reasoning_s'], 0.6)
            self.assertEqual(ok2['user_perceived_wall_s'], 2.0)

            # Proxy error and client_disconnected are also persisted without corrupting chat_timings
            for outcome, code in (('proxy_error', 502), ('client_disconnected', 499)):
                err_st = {'outcome': outcome, 'error': outcome, 'wall_s': 1.5, 'at': t0 + 40.0}
                wb.correlate_chat_attempt('qwen4-jonslatest', err_st, http_status=code)
                wb.record_chat('qwen4-jonslatest', err_st)
            self.assertEqual(wb.chat_timings['qwen4-jonslatest']['cold']['outcome'], 'completed')

    def test_concurrency_polling_schema_and_parked_conversations(self):
        with tempfile.TemporaryDirectory() as td:
            ch = gateway.Child()
            ch.proc = FakeProc(alive=True)
            ch.id = 'qwen4-09-obl-iq4-poly-q8ple'
            ch.loaded_id = 'qwen4-09-obl-iq4-poly-q8ple'
            ch.backend = 'polystrata'
            ch.active = 2
            wb = control.Workbench(
                ch, lambda: {}, 266240, 'http://127.0.0.1:8099', os.path.join(td, 'r.jsonl'), None
            )
            fake_metrics = {
                'live': {
                    'parallel': 4,
                    'queued': 1,
                    'waiting': 0,
                    'slots': [
                        {'slot': 0, 'state': 'decoding', 'prompt_tokens': 16384, 'cached_tokens': 16000,
                         'generated': 42, 'elapsed_s': 2.4, 'tok_s': 58.2},
                        {'slot': 1, 'state': 'reading', 'prompt_tokens': 8192, 'cached_tokens': 0,
                         'prompt_read': 4096, 'generated': 0, 'elapsed_s': 1.1, 'tok_s': None},
                        {'slot': 2, 'state': 'idle', 'held_tokens': 4096},
                        {'slot': 3, 'state': 'idle', 'held_tokens': 0},
                    ],
                },
                'conversation_cache': {
                    'parked': 2,
                    'last_tokens': 12000,
                    'bytes': 512 * 1024 * 1024,
                },
            }
            with mock.patch.object(wb, '_fetch_backend_json', return_value=fake_metrics):
                st = wb.status()
            conc = st['concurrency']
            self.assertEqual(conc['active_chats'], 2)
            self.assertEqual(conc['max_batch_slots'], 4)
            self.assertEqual(conc['queued_chats'], 1)
            self.assertEqual(conc['parked_conversations'], 2)
            self.assertEqual(conc['parked_tokens'], 12000)
            self.assertEqual(conc['parked_mib'], 512.0)
            self.assertEqual(len(conc['slots']), 4)
            self.assertEqual(conc['slots'][0]['slot_id'], 0)
            self.assertEqual(conc['slots'][0]['phase'], 'decoding')
            self.assertEqual(conc['slots'][0]['cached_tokens'], 16000)
            self.assertEqual(conc['slots'][0]['gen_tokens'], 42)
            self.assertEqual(conc['slots'][0]['decode_tps'], 58.2)
            self.assertEqual(conc['slots'][1]['phase'], 'prefilling')
            self.assertEqual(conc['slots'][2]['phase'], 'idle')
            self.assertEqual(conc['slots'][2]['cached_tokens'], 4096)

    def test_live_chat_unload_protection_and_force_override(self):
        import time
        with tempfile.TemporaryDirectory() as td:
            ch = gateway.Child()
            ch.proc = FakeProc(alive=True)
            ch.id = 'qwen4-09-obl-iq4-poly-q8ple'
            ch.loaded_id = 'qwen4-09-obl-iq4-poly-q8ple'
            ch.backend = 'polystrata'
            wb = control.Workbench(
                ch, lambda: {}, 266240, 'http://127.0.0.1:8099', os.path.join(td, 'r.jsonl'), None
            )

            # 1) Active chat -> unload refused with HTTP 409
            ch.active = 1
            code, resp = wb.start('unload', {})
            self.assertEqual(code, 409)
            self.assertIn('active', resp['error'])

            # 2) Chat just finished (<60s grace window) -> unload refused with HTTP 409
            ch.release(is_chat=True)
            self.assertEqual(ch.active, 0)
            code2, resp2 = wb.start('unload', {})
            self.assertEqual(code2, 409)
            self.assertIn('grace', resp2['error'])

            # 3) Explicit force=true overrides protection and unloads cleanly
            with mock.patch.object(ch, 'stop') as mock_unload:
                code3, _ = wb.start('unload', {'force': True})
                self.assertEqual(code3, 202)
                deadline = time.time() + 5.0
                while time.time() < deadline:
                    st = wb.status()
                    if st['job'] and st['job']['status'] != 'running':
                        break
                    time.sleep(0.02)
                self.assertEqual(wb.status()['job']['status'], 'completed')
                mock_unload.assert_called_once()

            # 4) After grace window expires, unload without force is allowed
            ch.last_chat_finished_mono = time.monotonic() - (gateway.CHAT_UNLOAD_GRACE_S + 5.0)
            self.assertIsNone(ch.check_unload_allowed(force=False))

    def test_polystrata_config_with_batch_and_log_validates(self):
        cfg = gateway.load_and_validate_config(gateway.CONFIG, root=ROOT)
        self.assertIn('checkpoints', cfg)
        poly_cfg_path = os.path.join(ROOT, 'tools', 'qwen4-gateway', 'polystrata-obliterated-iq4.json')
        with open(poly_cfg_path, encoding='utf-8') as f:
            poly_cfg = json.load(f)
        gateway.validate_polystrata_config(poly_cfg, source='polystrata-obliterated-iq4.json')
        self.assertIn('log', poly_cfg)
        self.assertIn('--batch', poly_cfg['args'])
        self.assertIn('--conversation-cache-mib', poly_cfg['args'])


class TestDevVelocityTooling(unittest.TestCase):
    def test_rtx3070_runs_only_inside_a_compute_lease(self):
        # no local lock or queue: on this PC a bench runs inside `compute run --need rtx3070` or not at all
        with self.assertRaises(engine_proc.GuardError) as ctx:
            engine_proc.require_rtx3070('unit', env={}, is_windows=True)
        self.assertIn('compute run --need rtx3070', str(ctx.exception))
        with self.assertRaises(engine_proc.GuardError):   # a CPU or Colab lease is not the 3070's
            engine_proc.require_rtx3070('unit', env={'COMPUTE_JOB_ID': 'j1', 'COMPUTE_PLACE': 'vps'}, is_windows=True)
        engine_proc.require_rtx3070('unit', env={}, is_windows=False)   # a cloud VM: always fine
        lease = {'COMPUTE_JOB_ID': 'j1', 'COMPUTE_PLACE': 'pc:gpu'}
        bounds = (mock.patch.object(engine_proc.pc_bounds, 'query_gpu_summary', return_value={'vram_total_mib': 8192.0}),
                  mock.patch.object(engine_proc.pc_bounds, 'query_wddm', return_value={'ok': True, 'spill': False}),
                  mock.patch.object(engine_proc.pc_bounds, 'query_free_ram_gib', return_value=12.0))
        with bounds[0], bounds[1], bounds[2], mock.patch.object(engine_proc, '_bounds_ok_at', -1e9), \
             mock.patch.object(engine_proc.pc_bounds, 'evaluate', return_value=['free RAM 12.0 GiB < 20 GiB']):
            with self.assertRaises(engine_proc.GuardError) as ctx:
                engine_proc.require_rtx3070('unit', env=lease, is_windows=True)
            self.assertIn('free RAM', str(ctx.exception))
        with bounds[0], bounds[1], bounds[2], mock.patch.object(engine_proc, '_bounds_ok_at', -1e9), \
             mock.patch.object(engine_proc.pc_bounds, 'evaluate', return_value=['desktop VRAM 900 MiB > 800 MiB']):
            engine_proc.require_rtx3070('unit', env=lease, is_windows=True)   # desktop apps' VRAM is only reported

    def test_build_poly_env_and_cmake_args(self):
        sys.path.insert(0, os.path.join(ROOT, 'tools'))
        import build_poly
        from pathlib import Path
        engine_src = build_poly.resolve_engine_src(build_poly.DEFAULT_POLY_ROOT)
        self.assertTrue((engine_src / 'CMakeLists.txt').exists())
        env, sccache = build_poly.build_msvc_cuda_env(use_sccache=True, base_dir=engine_src)
        self.assertIn('CUDA_PATH', env)
        self.assertGreaterEqual(build_poly.recommend_jobs(), 2)
        args = build_poly.cmake_configure_args(engine_src, engine_src / 'build_test', env, sccache, build_tests=False)
        self.assertIn('-DCMAKE_CUDA_ARCHITECTURES=86', args)
        self.assertIn('-DSTRATA_BUILD_TESTS=OFF', args)
        if sccache is not None:
            self.assertTrue(any('CMAKE_CUDA_COMPILER_LAUNCHER=' in a for a in args))
            # direct mode re-checked another worktree's headers and linked stale objects (segfault at load)
            self.assertEqual(env.get('SCCACHE_DIRECT'), 'false')

    def test_build_puts_the_cuda_runtime_beside_the_exe(self):
        # a clean build dir had no cudart/cublas, so the gateway's engine died with 0xC0000135
        sys.path.insert(0, os.path.join(ROOT, 'tools'))
        import build_poly
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            cu_bin, out = Path(d, 'bin'), Path(d, 'build')
            cu_bin.mkdir(); out.mkdir()
            for n in ('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll', 'nvblas64_12.dll', 'cufft64_11.dll'):
                Path(cu_bin, n).write_bytes(b'x')
            self.assertEqual(build_poly.copy_cuda_runtime(cu_bin, out), ['cublas64_12.dll', 'cublasLt64_12.dll', 'cudart64_12.dll'])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ['cublas64_12.dll', 'cublasLt64_12.dll', 'cudart64_12.dll'])

    def test_engine_guard_decides_who_holds_the_card_by_measurement_not_name(self):
        """Replays 2026-12-08 8:04 PM: ArkAscendedServer.exe (no VRAM, no GPU load) parked the model for 4 h by name.
        Measured, it never touches the card; the ARK client and Jon's own game do, whatever they are called."""
        names = {101: 'ArkAscendedServer.exe', 102: 'ArkAscended.exe', 103: 'notagame.exe', 104: 'chrome.exe',
                 105: 'dwm.exe', 4: 'System', 900: 'strata-poly.exe', 106: 'llama-quantize.exe'}

        class P:
            def __init__(self, pid):
                self.pid = pid
            name = lambda self: names[self.pid]  # noqa: E731
            parents = lambda self: []  # noqa: E731
            parent = lambda self: None  # noqa: E731

        snap = lambda *rows: {pid: {'vram_mib': v, 'engines': e} for pid, v, e in rows}  # noqa: E731
        server = (101, 0.0, {})                       # a dedicated server: CPU only
        quantize = (106, 0.0, {})                     # CPU work named like an engine
        desktop = [(104, 227.0, {'3D': 0.7, 'VideoDecode': 30.0}), (105, 397.0, {'3D': 0.1}), (4, 4.0, {'Copy': 15.1})]
        ours = (900, 6426.0, {'3D': 96.7})
        client = (102, 3300.0, {'3D': 60.0})          # the ARK client an agent test launches
        light_game = (103, 600.0, {'3D': 35.0})       # Jon's own game, small but rendering
        fake_vm = SimpleNamespace(available=32 * 2**30)
        with mock.patch.object(engine_guard, 'gpu_stats', return_value=(45, 5, 500, 20.0)), \
             mock.patch.object(engine_guard.psutil, 'virtual_memory', return_value=fake_vm), \
             mock.patch.object(engine_guard.psutil, 'process_iter', return_value=[]), \
             mock.patch.object(engine_guard.psutil, 'pid_exists', return_value=True), \
             mock.patch.object(engine_guard.psutil, 'Process', side_effect=P), \
             mock.patch.object(engine_guard.os, 'name', 'posix'):
            def holder(*rows, own=(900,)):
                with mock.patch.object(engine_guard, 'tenants_snapshot', return_value=snap(*rows)):
                    try:
                        engine_guard.check(before_launch=True, own_pids=own)
                        return None
                    except engine_guard.CardTaken as taken:
                        return taken
            self.assertIsNone(holder(server, quantize, ours, *desktop))  # Dec 8: the model stays loaded
            taken = holder(server, client, ours, *desktop)
            self.assertEqual((taken.pid, taken.name), (102, 'ArkAscended.exe'))
            self.assertIn('60% GPU load, 3300 MiB VRAM', str(taken))
            self.assertEqual(holder(light_game, ours, *desktop).pid, 103)  # Jon's game wins at 600 MiB
            self.assertEqual(holder(ours, *desktop, own=()).pid, 900)      # someone else's engine holds it
            with mock.patch.object(engine_guard, 'tenants_snapshot', return_value=None):
                self.assertEqual(engine_guard.check(before_launch=True), 45)  # no counters, idle card: free

    def test_colab_allocate_prefers_cli_start_over_browser_tab(self):
        fake_args = SimpleNamespace(
            session='test_l4', gpu='L4', high_ram=True, browser=False, cli_only=False,
            notebook_url=None, tab=None, close_tab=False, no_adopt=False, run_id='rid-cli-1', timeout=120,
        )
        fake_status = {'ok': True, 'gpu': {'name': 'NVIDIA L4', 'vram_total_mib': 23034}}
        with mock.patch.object(colab_job, '_snapshot_cu_balance', return_value=1000.0), \
             mock.patch.object(colab_job, '_try_cli_allocate', return_value={'ok': True, 'status': 'allocated', 'transport': 'cli'}) as m_cli, \
             mock.patch.object(colab_job, 'query_session_status', return_value=fake_status), \
             mock.patch.object(colab_job, 'append_run_record'), \
             mock.patch.object(colab_job.shutil, 'which', side_effect=AssertionError('should not invoke browser when CLI start succeeds')):
            rc = colab_job.cmd_allocate(fake_args)
        self.assertEqual(rc, 0)
        m_cli.assert_called_once()

    def test_docs_sync_passes_live_and_catches_seeded_drift(self):
        sys.path.insert(0, os.path.join(ROOT, 'tools'))
        import check_docs_sync
        from pathlib import Path
        # 1) Live docs must pass cleanly with zero drift
        live_errors = check_docs_sync.run_all_checks(Path(ROOT))
        self.assertEqual(live_errors, [], f'Live doc drift detected: {live_errors}')

        # 2) Seeded missing path in a doc must fail naming the doc file
        with tempfile.TemporaryDirectory() as td:
            bad_doc = Path(td) / 'FAKE_MAP.md'
            bad_doc.write_text('Use `tools/deleted_nonexistent_script.py` to build.\n', encoding='utf-8')
            path_errs = check_docs_sync.check_doc_paths(bad_doc, root=Path(ROOT), poly_root=Path(ROOT) / 'research' / 'external' / 'PolyStrata')
            self.assertEqual(len(path_errs), 1)
            self.assertIn('tools/deleted_nonexistent_script.py', path_errs[0])

        # 3) Seeded latest config drift (--batch changed from 3 -> 5) must fail naming STATE.md
        cfg = {'args': ['--batch', '5', '--ram-experts-mib', '99999', '--vram-reserve-mib', '640']}
        cfg_errs = check_docs_sync.check_latest_config_sync(
            state_text='`--batch 3 --ram-experts-mib 16384`',
            map_text='`--vram-reserve-mib 640`, `--ram-experts-mib 16384`',
            cfg=cfg,
        )
        self.assertTrue(any('STATE.md' in e and '--batch 5' in e for e in cfg_errs))
        self.assertTrue(any('docs/POLYSTRATA_MAP.md' in e and '--ram-experts-mib 99999' in e for e in cfg_errs))

    def test_readme_names_latest_and_one_name_check_catches_drift(self):
        sys.path.insert(0, os.path.join(ROOT, 'tools'))
        import check_docs_sync
        from pathlib import Path
        root = Path(ROOT)
        readme = (root / 'README.md').read_text(encoding='utf-8')
        cps = json.loads((root / 'tools' / 'qwen4-gateway' / 'checkpoints.json').read_text(encoding='utf-8'))
        head = check_docs_sync.engine_branch_head(root / 'research' / 'external' / 'PolyStrata')
        self.assertEqual(check_docs_sync.check_readme_latest(readme, cps, head), [])

        # latest moved to another checkpoint without updating README.md
        moved = json.loads(json.dumps(cps))
        for c in moved['checkpoints']:
            c['latest'] = c['id'] == 'qwen4-10-obl-q4-hq-poly'
            if c['latest']:
                c['engine_commit'] = 'd20ad2a'
        errs = check_docs_sync.check_readme_latest(readme, moved, None)
        self.assertTrue(any(e.startswith('README.md: "- Checkpoint:"') and 'qwen4-10-obl-q4-hq-poly' in e for e in errs), errs)
        self.assertTrue(any(e.startswith('README.md: "- Model file:"') and 'Q4-HQ' in e for e in errs), errs)

        # the engine branch moved forward but checkpoints.json / README.md still name the old commit
        errs = check_docs_sync.check_readme_latest(readme, cps, 'abcdef0123456789')
        self.assertTrue(any('engine_commit' in e and '`abcdef0`' in e for e in errs), errs)
        # the engine branch was renamed away
        errs = check_docs_sync.check_readme_latest(readme, cps, '')
        self.assertTrue(any('jonslatest' in e and 'missing' in e for e in errs), errs)
        # two checkpoints marked latest
        two = json.loads(json.dumps(cps))
        for c in two['checkpoints']:
            c['latest'] = True
        self.assertTrue(check_docs_sync.check_readme_latest(readme, two, None)[0].startswith('tools/qwen4-gateway/checkpoints.json: exactly one'))
        # README section deleted
        errs = check_docs_sync.check_readme_latest(readme.replace('## What latest is right now', '## Now'), cps, None)
        self.assertTrue(errs and 'README.md: missing' in errs[0], errs)

        # the retired name coming back in any of the four docs fails with file:line
        errs = check_docs_sync.check_one_name({'STATE.md': '# State\n## Flagship (`ollama/qwen4-jonslatest`)\n', 'README.md': 'latest\n'})
        self.assertEqual(len(errs), 1)
        self.assertTrue(errs[0].startswith('STATE.md:2: says "flagship"') and 'qwen4-jonslatest' in errs[0], errs)
        # each retired goal, mode switch and model id fails too; the current bar and history-free lines pass
        bad = {'AGENTS.md': 'Quality: 97%+ Same top-p vs Q8_0\n', 'README.md': 'loaded until `game-mode`\n',
               'STATE.md': 'fallback `qwen4-08-obl-iq4-uva-mtp`\n', 'CREDITS.md': 'goal 97% top-p\n'}
        errs = check_docs_sync.check_one_name(bad)
        self.assertEqual(len(errs), 4, errs)
        self.assertTrue(any('KLD vs BF16' in e for e in errs), errs)
        self.assertEqual(check_docs_sync.check_one_name({'STATE.md': 'KLD <= ~0.025; 95.21% Same top-p; GPQA 87.4%\n'}), [])
        # the dashboard's facts file: retired goal and an engine line that disagrees with latest's BasinKV both fail
        cfg = {'basinkv': True, 'basinkv_index': 'quest', 'basinkv_kv_quant': 'int8'}
        errs = check_docs_sync.check_dashboard_facts({'goals': {'quality': '97%+ Same top-p vs Q8_0'},
                                                     'latest': {'engine': 'BasinKV (sphere/wht_int4)'}}, cfg)
        self.assertEqual(len(errs), 3, errs)
        self.assertEqual(check_docs_sync.check_dashboard_facts({'goals': {'quality': 'KLD <= ~0.025'},
                                                               'latest': {'engine': 'BasinKV quest int8'}}, cfg), [])

    def test_every_polystrata_checkpoint_serves_with_latests_settings(self):
        # a candidate served with other BasinKV/sampling than latest mixes the model's effect with the settings' (2026-12-06:
        # dp4bit and q4-hq still ran sphere/wht_int4 2048/8 with no sampling); only the model and its memory sizes may differ,
        # plus the settings a checkpoint names in "tests_settings" (an A/B arm of latest's own settings, e.g. BasinKV off)
        shared = ('basinkv', 'basinkv_resident', 'basinkv_cap', 'basinkv_index', 'basinkv_kv_quant',
                  'reasoning_effort', 'preserve_thinking', 'sampling')
        gw = os.path.join(ROOT, 'tools', 'qwen4-gateway')
        with open(os.path.join(gw, 'checkpoints.json'), encoding='utf-8') as f:
            cps = json.load(f)['checkpoints']
        latest = next(c for c in cps if c.get('latest'))
        with open(os.path.join(ROOT, latest['config']), encoding='utf-8') as f:
            cfg = json.load(f)
        want = {k: cfg.get(k) for k in shared}
        for c in cps:
            if c.get('backend') != 'polystrata' or c is latest:
                continue
            with open(os.path.join(ROOT, c['config']), encoding='utf-8') as f:
                cfg = json.load(f)
            skip = set(c.get('tests_settings', ()))
            got = {k: cfg.get(k) for k in shared if not any(k.startswith(t) for t in skip)}
            self.assertEqual(got, {k: v for k, v in want.items() if k in got}, f"{c['config']} ({c['id']}) serves with other settings than latest's "
                                        f"{latest['config']}: copy latest's {', '.join(shared)}")

    def test_structural_invariants_pass_live_and_catch_regressions(self):
        sys.path.insert(0, os.path.join(ROOT, 'tools'))
        import check_invariants
        from pathlib import Path
        live_errs = check_invariants.run_all_invariants(Path(ROOT))
        self.assertEqual(live_errs, [], f'Live structural invariants failed: {live_errs}')

        with tempfile.TemporaryDirectory() as td:
            fake = Path(td)
            (fake / 'colab').mkdir()
            (fake / 'colab' / 'job_bad.sh').write_text('#!/bin/bash\necho missing checks\n', encoding='utf-8')
            errs = check_invariants.check_colab_scripts(fake)
            self.assertTrue(any('set -euo pipefail' in e for e in errs))
            self.assertTrue(any('preflight' in e for e in errs))

    def test_ab_verify_rejects_divergent_outputs(self):
        sys.path.insert(0, os.path.join(ROOT, 'bench'))
        import ab_verify
        same = ab_verify.verify_identical_output('hello world', 'hello world', base_tokens=2, cand_tokens=2)
        self.assertTrue(same.comparable)
        self.assertTrue(same.exact_match)

        diff = ab_verify.verify_identical_output('hello world', 'different text', base_tokens=2, cand_tokens=2)
        self.assertFalse(diff.comparable)
        self.assertIn('NON-COMPARABLE', diff.reason)

        forced = ab_verify.verify_identical_output('a', 'b', base_tokens=1024, cand_tokens=1024, forced_tokens=True)
        self.assertTrue(forced.comparable)

    def test_remote_status_non_empty_timeout_and_fan_speed(self):
        with mock.patch.object(remote_status, 'collect_local', side_effect=TimeoutError()), \
             mock.patch.object(remote_status, 'collect_colab', return_value={'probe_status': 'idle'}), \
             mock.patch.object(remote_status, 'collect_vps', return_value={'probe_status': 'idle'}):
            res = remote_status.gather_all(timeout=5)
        self.assertEqual(res['summary']['local'], 'error')
        self.assertIn('TimeoutError', res['local']['error'])

    def test_colab_wait_via_file_api_survives_transient_miss_and_reads_exit(self):
        seq = [
            None,  # transient poll miss — must retry instead of pruning/crashing
            {'ok': True, 'active_job': {'run_id': 'r1', 'status': 'running', 'stage': 'gptq', 'exit_path': '/content/logs/r1.exit'}, 'log_tail': ['layer 1']},
            {'ok': True, 'active_job': {'run_id': 'r1', 'status': 'completed', 'stage': 'done', 'exit_path': '/content/logs/r1.exit'}, 'log_tail': ['done']},
        ]
        exits = [None, '0\n']
        with mock.patch.object(colab_job, '_query_session_status_file_api', side_effect=seq), \
             mock.patch.object(colab_job, '_download_small_text', side_effect=exits), \
             mock.patch.object(colab_job.time, 'sleep'), \
             mock.patch.object(colab_job, '_exec_remote_py', side_effect=AssertionError('must not hold colab exec websocket')):
            rc, st = colab_job._wait_via_file_api('qwen4_l4', poll_s=5, run_id='r1')
        self.assertEqual(rc, 0)
        self.assertTrue(st['ok'])

    def test_colab_gpu_cascade_and_drive_cache_helper(self):
        self.assertEqual(colab_job._expand_gpu_cascade('auto'), ['H100', 'A100', 'G4', 'L4'])
        self.assertEqual(colab_job._expand_gpu_cascade('a100,l4'), ['A100', 'L4'])
        from pathlib import Path
        self.assertTrue((Path(ROOT) / 'colab' / 'drive_cache.sh').is_file())



class TestPolyBenchRepeatable(unittest.TestCase):
    """The engine writes its expert uses back into --expert-profile on exit: a bench run handed the live profile
    changes the gateway's placement and every later run's expert order, so pinned A/Bs never repeat.  Every bench
    launcher passes bench/scratch_profile.py's copy instead."""

    def test_scratch_copy_leaves_the_live_profile_alone(self):
        from bench import scratch_profile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            live = Path(d) / 'live.eprof'
            live.write_bytes(b'0 0 64211\n0 1 77976\n')
            args = ['--model', 'm.gguf', '--expert-profile', str(live)]
            copy = Path(scratch_profile.with_scratch_eprof(args)[3])
            self.assertNotEqual(copy.resolve(), live.resolve())
            copy.write_bytes(b'changed by the engine')
            self.assertEqual(live.read_bytes(), b'0 0 64211\n0 1 77976\n')
            copy.unlink()
        self.assertIsNone(scratch_profile.scratch_eprof(None))

    def test_every_launcher_hands_the_engine_a_copy(self):
        from pathlib import Path
        from bench import decode_probe
        from tools import poly_bench
        from bench import scratch_profile
        live = Path(ab_unified_poly.DEFAULT_EPROF).resolve()
        cmds = {
            'decode_probe': decode_probe.latest_cmd('strata-poly.exe', 'latest'),
            'ab_unified_poly': ab_unified_poly.build_arm_command(2048, Path('m.gguf'), str(live)),
        }
        try:  # needs PolyStrata's tokenizer (research/external), not in a bare checkout
            from bench import bench_poly_loop_adaptive
            cmds['bench_poly_loop_adaptive'] = bench_poly_loop_adaptive.build_cmd()
        except ModuleNotFoundError:
            pass
        for name, cmd in cmds.items():
            prof = Path(cmd[cmd.index('--expert-profile') + 1]).resolve()
            self.assertNotEqual(prof, live, f'{name} passes the live profile: use bench/scratch_profile.py')
            prof.unlink(missing_ok=True)
        self.assertEqual(Path(poly_bench.scratch_eprof.__code__.co_filename).resolve(),
                         Path(scratch_profile.scratch_eprof.__code__.co_filename).resolve())

    def test_chats_raise_when_the_engine_output_ends_early(self):
        from bench import multichat_drive
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=iter(['T 5\n', 'BADM 0 1\n', 'BT 0 6\n']))
        with self.assertRaisesRegex(RuntimeError, 'unfinished: 2 of 2'):
            multichat_drive.chats(proc, [[1, 2], [3, 4]], 8)



class TestLatestEngineSingleSource(unittest.TestCase):
    """Every bench/Colab launcher starts strata-poly with latest's exact args and env from tools/latest_engine.py
    (the gateway's own PolyStrata engine_args), so none can drift from what Jon runs (16 had, 2026-12-06)."""

    @staticmethod
    def _engine():
        from tools import latest_engine
        try:
            latest_engine.args()
        except ModuleNotFoundError as exc:   # PolyStrata terminal not on this machine
            raise unittest.SkipTest(f'PolyStrata terminal missing: {exc}')
        return latest_engine

    def test_no_launcher_copies_latest_flags_or_env(self):
        import re
        import subprocess
        from pathlib import Path
        from tools import latest_engine
        cfg = latest_engine.config()
        flags = ['--' + k.replace('_', '-') for k in cfg if k.startswith('basinkv_')]
        pats = [re.compile(re.escape(f) + r'\b') for f in flags]
        for k, v in latest_engine.env().items():
            k, v = re.escape(k), re.escape(v)
            pats.append(re.compile(rf"""["']{k}["']\s*:\s*["']{v}["']|\b{k}\s*=\s*["']{v}["']|["']{k}={v}["']"""))
            pats.append(re.compile(rf'(?m)^[^#\n]*\b{k}={v}\b'))   # shell: KEY=VAL / env KEY=VAL / export
        # colab/frontier_eval_launch.json is latest's launch record as written by latest_engine at 34a6698, frozen on
        # purpose so an exam in progress keeps one engine path while latest is promoted under it (not a hand copy).
        allowed = {'tools/latest_engine.py', 'tools/test_tooling.py', 'colab/frontier_eval_launch.json'}
        files = subprocess.run(['git', 'ls-files', 'bench', 'colab', 'tools'], cwd=ROOT, capture_output=True,
                               text=True, check=True).stdout.split()
        bad = []
        for rel in files:
            if rel in allowed or rel.startswith('tools/qwen4-gateway/') and rel.endswith('.json'):
                continue
            if not rel.endswith(('.py', '.sh', '.ps1', '.js', '.ts', '.json', '.toml', '.yaml', '.yml', '.bat', '.cmd')):
                continue
            path = os.path.join(ROOT, rel)
            if not os.path.isfile(path) or os.path.getsize(path) > 2_000_000:
                continue
            text = Path(path).read_text(encoding='utf-8', errors='replace')
            pyish = rel.endswith(('.py', '.js', '.ts', '.json', '.toml', '.yaml', '.yml'))
            for pat in pats[:len(flags)] + [p for i, p in enumerate(pats[len(flags):]) if not (pyish and i % 2)]:
                m = pat.search(text)
                if m:
                    bad.append(f'{rel}: {m.group(0)!r}')
                    break
        self.assertEqual(bad, [], "these files copy latest's BasinKV flags or STRATA_* env by hand: start from "
                         'tools/latest_engine.py (command()/env(); Colab VM scripts: the staged latest_launch.json '
                         'with latest_engine.load_record()/shape()) and keep only deliberate overrides on top')

    def test_paired_proof_decodes_as_served(self):
        """the proof's decode step takes latest's slot count and env (follow_ab --as-served), never its own: it ran
        --batch 3 while latest served --batch 4 (Lead 2026-12-09 05:53, follow_ab/20261209-054155.json)"""
        from pathlib import Path
        ts = Path(ROOT, 'bench', 'paired_proof.ts').read_text(encoding='utf-8')
        code = '\n'.join(ln for ln in ts.splitlines() if not ln.lstrip().startswith('//'))
        self.assertIn('"--as-served"', code)
        self.assertNotRegex(code, r'--batch \d')
        fa = Path(ROOT, 'bench', 'follow_ab.py').read_text(encoding='utf-8')
        self.assertIn("latest_engine.flag_value(latest_engine.args(), '--batch')", fa)

    def test_paired_proof_runs_a_cold_table_first_chat(self):
        """a promotion cannot pass with a 20 s PLE table read: each arm's first chat also runs with the table out of the
        file cache and the engine started at Low disk priority, as Task Scheduler starts the gateway (2026-12-09)"""
        from pathlib import Path
        ts = Path(ROOT, 'bench', 'paired_proof.ts').read_text(encoding='utf-8')
        self.assertIn('"2:0:plecoldlow"', ts)
        self.assertIn('pleColdMed <= firstChatMax', ts)
        rfc = Path(ROOT, 'bench', 'reload_first_chat.py').read_text(encoding='utf-8')
        self.assertIn('with disk_priority(rec["launch_io"]):', rfc)

    def test_shape_helpers(self):
        from tools import latest_engine as le
        a = ['--model', 'm', '--serve', '--batch', '3', '--window', '4', '--vram-pool', '--expert-profile', 'p']
        self.assertEqual(le.drop(a, '--batch', '--serve', '--vram-pool'),
                         ['--model', 'm', '--window', '4', '--expert-profile', 'p'])
        self.assertEqual(le.override(a, ['--window', '1', '--no-draft', '--batch', '0']),
                         ['--model', 'm', '--serve', '--batch', '0', '--window', '1', '--vram-pool',
                          '--expert-profile', 'p', '--no-draft'])
        self.assertEqual(le.shape(a, model='M', expert_profile='P', solo=True),
                         ['--model', 'M', '--serve', '--window', '4', '--vram-pool', '--expert-profile', 'P'])

    def test_launchers_build_the_gateways_command(self):
        """Each PC launcher's built command = the gateway's engine command (PolyStrata server.engine_args on latest's
        config, the call the gateway's server.py child makes) apart from the overrides it declares."""
        le = self._engine()
        from pathlib import Path
        cfg = le.config()
        gw = list(le._server().engine_args(cfg, cfg['exe'], announce=False))
        self.assertIn('--basinkv', gw)
        model = le.flag_value(gw, '--model')

        def norm(cmd):   # the profile path is a per-run scratch copy by design
            cmd = list(cmd)
            if '--expert-profile' in cmd:
                cmd[cmd.index('--expert-profile') + 1] = '<eprof>'
            return cmd

        def expect(**kw):
            return norm(['B'] + le.shape(gw, **kw))

        from tools import poly_bench
        from bench import decode_probe, check_batch_local, build_dp_quants
        from bench.coldload import ab_coldload
        got = {
            'poly_bench': (poly_bench.build_strata_cmd('B', model, Path('e'), []), expect()),
            'poly_bench --chats': (poly_bench.build_strata_cmd('B', model, Path('e'), [], batch=4),
                                   expect(extra=['--batch', '4'])),
            'poly_bench --dflash2': (poly_bench.build_strata_cmd('B', model, Path('e'), ['--window', '8'], disable_batch=True),
                                     expect(extra=['--batch', '0', '--window', '8'])),
            'decode_probe latest': (decode_probe.latest_cmd('B', 'latest'), expect()),
            'decode_probe solo': (decode_probe.latest_cmd('B', 'solo'), expect(solo=True)),
            'check_batch_local --live': (['B'] + check_batch_local.engine_args(3, Path('e'), True),
                                         expect(without=('--serve',), extra=['--max-context', '8192', '--batch', '3'])),
            'ab_coldload': (['B'] + ab_coldload.latest_args(), expect()),
            'ab_unified_poly': (ab_unified_poly.build_arm_command(2048, model, 'e', 'B'),
                                expect(solo=True, extra=['--prompt-batch', '2048'])),
            'build_dp_quants smoke': (['B'] + build_dp_quants.poly_smoke_cmd(model, 16384)[1:],
                                      expect(solo=True, extra=['--ram-experts-mib', '16384'])),
        }
        try:  # needs PolyStrata's tokenizer (research/external), not in a bare checkout
            from bench import bench_poly_loop_adaptive
            got['bench_poly_loop_adaptive'] = (['B'] + bench_poly_loop_adaptive.build_cmd()[1:],
                                               expect(model=bench_poly_loop_adaptive.MODEL, solo=True,
                                                      extra=['--prompt-batch', '2048']))
        except ModuleNotFoundError:
            pass
        for name, (cmd, want) in got.items():
            prof = le.flag_value(cmd, '--expert-profile')
            self.assertEqual(norm(cmd), want, name)
            if prof and prof not in ('e', le.flag_value(gw, '--expert-profile')) and Path(prof).parent == Path(tempfile.gettempdir()):
                Path(prof).unlink(missing_ok=True)
        from bench import cold_start, stagger_probe  # noqa: F401  (they start from poly_bench.build_strata_cmd)
        env = le.env()
        self.assertEqual(decode_probe.LATEST_ENV, env)
        for name, e in {'cold_start': cold_start.ENGINE_ENV, 'ab_coldload': ab_coldload.ENV,
                        'build_dp_quants': build_dp_quants.SMOKE_ENV}.items():
            self.assertEqual({k: e.get(k) for k in env}, env, name)
        self.assertEqual({k: ab_unified_poly.ARMS[-1][2].get(k) for k in env}, env, 'ab_unified_poly all_pb4096 = latest')

    def test_colab_record_round_trip(self):
        """A prep's latest_launch.json carries the gateway's args and env; VM scripts shape them with VM paths."""
        le = self._engine()
        with tempfile.TemporaryDirectory() as d:
            rec = le.load_record(le.stage(d))
        self.assertEqual(rec['args'], le.args())
        self.assertEqual(rec['env'], le.env())
        self.assertEqual(rec['config'], le.config())
        vm = le.shape(rec['args'], model='/content/pb/model/m.gguf', expert_profile='/content/pb/run.eprof')
        self.assertEqual(le.flag_value(vm, '--model'), '/content/pb/model/m.gguf')
        self.assertEqual(le.drop(vm, '--model', '--expert-profile'), le.drop(le.args(), '--model', '--expert-profile'))

def load_tests(loader, tests, pattern):
    # next-wave quant/heal tools and Colab milestones; their torch tests skip here and run under tools/venv
    from tools import test_nextwave, test_prebuilt
    tests.addTests(loader.loadTestsFromModule(test_nextwave))
    tests.addTests(loader.loadTestsFromModule(test_prebuilt))
    from tools import test_hw_predict   # engine work counters -> predicted 3070 time
    tests.addTests(loader.loadTestsFromModule(test_hw_predict))
    return tests


class TestNoLocalQueueAndWddm(unittest.TestCase):
    """Track I (2026-12-07): the 3070 takes final checks only (no long local queues), WDDM spill is measured, and
    remote waits stream one connection to the job's real end instead of re-run polling loops."""

    def _rows(self, engine_ded, engine_shared, adapter_ded, adapter_shared):
        L = 'luid_0x00000000_0x0000c9fd_phys_0'
        mib = 2**20
        return [
            {'p': f'\\\\pc\\gpu process memory(pid_14540_{L})\\dedicated usage', 'v': engine_ded * mib},
            {'p': f'\\\\pc\\gpu process memory(pid_14540_{L})\\shared usage', 'v': engine_shared * mib},
            {'p': f'\\\\pc\\gpu process memory(pid_900_{L})\\dedicated usage', 'v': 300 * mib},
            {'p': f'\\\\pc\\gpu process memory(pid_900_{L})\\shared usage', 'v': 20 * mib},
            {'p': f'\\\\pc\\gpu adapter memory({L})\\dedicated usage', 'v': adapter_ded * mib},
            {'p': f'\\\\pc\\gpu adapter memory({L})\\shared usage', 'v': adapter_shared * mib},
            {'p': '\\\\pc\\gpu adapter memory(luid_0x00000000_0x0000fb7a_phys_0)\\shared usage', 'v': 0.0},
        ]

    def test_engine_shared_usage_is_pinned_memory_not_a_spill(self):
        from tools import pc_bounds
        names = {'14540': 'strata-poly', '900': 'chrome'}
        w = pc_bounds.summarize_wddm(self._rows(6346, 1264, 7204, 1317), names, 8192.0)
        self.assertTrue(w['ok'])
        self.assertEqual((w['engine_dedicated_mib'], w['engine_pinned_mib']), (6346.0, 1264.0))
        self.assertFalse(w['spill'])
        self.assertEqual(w['spill_mib'], 0.0)
        self.assertEqual(w['top_shared_apps'][0]['app'], 'chrome')
        gpu = {'vram_used_mib': 7000.0, 'temp_c': 60.0}
        self.assertEqual(pc_bounds.evaluate(gpu, w, 30.0), [])

    def test_full_card_is_a_spill_and_over_bound(self):
        from tools import pc_bounds
        w = pc_bounds.summarize_wddm(self._rows(7800, 1500, 8150, 1900), {'14540': 'strata-poly'}, 8192.0)
        self.assertTrue(w['spill'])
        self.assertEqual(w['spill_mib'], 1900.0)
        out = pc_bounds.evaluate({'vram_used_mib': 8100.0, 'temp_c': 60.0}, w, 30.0)
        self.assertTrue(any('WDDM spill' in v for v in out), out)
        self.assertFalse(pc_bounds.summarize_wddm([], {}, 8192.0)['ok'])

    def test_gateway_refuses_to_load_on_a_spill_and_no_local_queue_exists(self):
        for gone in ('bench/gpu_guard.py', 'bench/gpu_lock.py', 'bench/.gpu_pause'):
            self.assertFalse(os.path.exists(os.path.join(ROOT, gone)), gone)
        # the card's dedicated use within pc_bounds.SPILL_HEADROOM_MIB of its 8,192 MiB (nvidia-smi memory.used)
        with mock.patch.object(engine_guard.os, 'name', 'nt'), \
             mock.patch.object(engine_guard, '_vram_total_mib', return_value=8192.0), \
             mock.patch.object(engine_guard, 'tenants_snapshot', return_value={}), \
             mock.patch.object(engine_guard, 'gpu_stats', return_value=(45, 5, 8150, 20.0)):
            with self.assertRaises(engine_guard.GuardError) as ctx:
                engine_guard.check(before_launch=True)
        self.assertIn('WDDM spill', str(ctx.exception))

    def test_colab_wait_survives_poll_exceptions_and_keeps_waiting_while_session_listed(self):
        running = {'ok': True, 'active_job': {'run_id': 'r1', 'status': 'running', 'stage': 'train'}, 'log_tail': ['step 1']}
        done = {'ok': True, 'active_job': {'run_id': 'r1', 'status': 'completed', 'stage': 'done', 'exit_code': 0}}
        seq = [RuntimeError('Connection was lost.')] + [None] * 6 + [running, done]
        with mock.patch.object(colab_job, '_query_session_status_file_api', side_effect=seq), \
             mock.patch.object(colab_job, '_download_small_text', return_value=None), \
             mock.patch.object(colab_job, '_session_listed', return_value=True) as listed, \
             mock.patch.object(colab_job, '_send_kernel_keepalive', return_value=True), \
             mock.patch.object(colab_job.time, 'sleep'), \
             mock.patch('sys.stdout', io.StringIO()):
            rc, st = colab_job._wait_via_file_api('qwen4_l4', poll_s=5, run_id='r1')
        self.assertEqual(rc, 0)
        listed.assert_called_once_with('qwen4_l4')

    def test_colab_wait_fails_fast_when_session_is_gone_and_shows_the_job_error(self):
        with mock.patch.object(colab_job, '_query_session_status_file_api', return_value=None), \
             mock.patch.object(colab_job, '_session_listed', return_value=False), \
             mock.patch.object(colab_job.time, 'sleep'), \
             mock.patch('sys.stdout', io.StringIO()):
            rc, st = colab_job._wait_via_file_api('gone_vm', poll_s=5, run_id='r1')
        self.assertEqual(rc, 1)
        self.assertEqual(st['probe_status'], 'gone')
        failed = {'ok': True, 'active_job': {'run_id': 'r1', 'status': 'failed', 'stage': 'train', 'progress': 'exited rc=1',
                                             'log_path': '/content/logs/r1.log'}}
        out = io.StringIO()
        args = SimpleNamespace(session='qwen4_t4', poll=5, run_id='r1', remote_dir='/content', _t0=1.0, _cu_start=0.0)
        with mock.patch.object(colab_job, '_acquire_wait_lock', return_value=None), \
             mock.patch.object(colab_job, '_release_wait_lock'), \
             mock.patch.object(colab_job, '_snapshot_cu_balance', return_value=0.0), \
             mock.patch.object(colab_job, '_wait_via_file_api', return_value=(1, failed)), \
             mock.patch.object(colab_job, '_download_small_text', return_value='ok\nTraceback\nCUDA error: out of memory\n'), \
             mock.patch.object(colab_job, 'append_run_record'), \
             mock.patch('sys.stdout', out):
            self.assertEqual(colab_job.cmd_wait(args), 1)
        text = out.getvalue()
        self.assertIn('CUDA error: out of memory', text)
        self.assertIn('summary wait rc=1 status=failed stage=train', text)

    def test_remote_follow_script_and_verdict(self):
        from tools import remote_follow as rf
        script = rf.remote_script('/srv/qwen4/logs/x.log', match="vps_fetch 'q'", exit_file='/srv/qwen4/logs/x.exit')
        self.assertIn('tail -n 20 -F --pid="$pid"', script)
        self.assertIn("pgrep -o -f -- 'vps_fetch '\"'\"'q'\"'\"''", script)
        self.assertNotIn('\r', script)
        v = rf.Verdict(None, 'Traceback')
        for line in ('REMOTE_FOLLOW_PID 42', 'step 1'):
            self.assertIsNone(v.feed(line))
        self.assertEqual(v.feed('Traceback (most recent call last):')[0], 1)
        v = rf.Verdict('DONE', None)
        for line in ('REMOTE_FOLLOW_PID 42', 'step 1', 'REMOTE_FOLLOW_END'):
            v.feed(line)
        self.assertEqual(v.finish()[0], 1)   # ended before --until
        v = rf.Verdict(None, None)
        for line in ('REMOTE_FOLLOW_PID 42', 'x', 'REMOTE_FOLLOW_END', 'REMOTE_FOLLOW_EXIT 7'):
            v.feed(line)
        self.assertEqual(v.finish(), (7, 'job exited 7 (exit file)'))
        v = rf.Verdict(None, None)
        v.feed('REMOTE_FOLLOW_NOPROC')
        v.feed('REMOTE_FOLLOW_END')
        self.assertEqual(v.finish()[0], 2)

    def test_gcp_launch_writes_an_exit_file_and_quotes_env(self):
        from colab import gcp
        s = gcp.launch_script('job_x.sh', 'job_x_gcp_1', {'RUN_ID': 'job_x_gcp_1', 'A': "b c'd"})
        self.assertIn('echo $? > /content/logs/job_x_gcp_1.exit', s)
        self.assertIn("A='b c'\"'\"'d'", s)
        self.assertIn('< /dev/null &', s)
        self.assertNotIn('\r', s)

class TestFrontierEvalLoopReplay(unittest.TestCase):
    """Evals keep the thinking, and `frontier_eval.py loops` replays it through the server's own loop check."""

    def _rows(self):
        varied = " ".join(f"step{i} gives value{i * 7 % 101}." for i in range(1200))
        passage = "wait, let me recheck the modular count again because the residue might be off by one here. "
        return [
            {"id": "loop", "correct": False, "reasoning": varied + " " + passage * 400},
            {"id": "fine", "correct": True, "reasoning": varied * 2},
            {"id": "old", "correct": False, "answer_tail": "x"},
        ]

    def test_loops_flags_repeated_passages_only(self):
        from bench import frontier_eval
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "aime25.jsonl"), "w", encoding="utf-8") as f:
                for r in self._rows():
                    f.write(json.dumps(r) + "\n")
            with mock.patch("sys.stdout", io.StringIO()):
                (s,) = frontier_eval.loops(SimpleNamespace(dir=d, detector=None))
        self.assertEqual([x["id"] for x in s["flagged_wrong"]], ["loop"])
        self.assertEqual(s["flagged_correct"], [])
        self.assertEqual(s["no_reasoning_saved"], 1)
        self.assertLess(s["flagged_wrong"][0]["at_char"], s["flagged_wrong"][0]["of_chars"])

    def test_eval_record_keeps_thinking(self):
        from bench import frontier_eval
        body = {"choices": [{"message": {"content": "A", "reasoning_content": "think"}, "finish_reason": "stop"}],
                "usage": {}}
        resp = mock.MagicMock()
        resp.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
        with mock.patch("urllib.request.urlopen", return_value=resp):
            r = frontier_eval.chat("http://x", "m", "q", "xhigh", 10, {})
        self.assertEqual((r["content"], r["reasoning"]), ("A", "think"))


_STANDIN_ENGINE = r'''
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
loaded = [True]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        self._send(200, {"status": "ok", "loaded": loaded[0]})
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if b"slow answer" in body:
            __import__("time").sleep(1.5)
        if self.path.startswith("/v1/unload"):
            loaded[0] = False
            return self._send(200, {"status": "not loaded"})
        if self.path.startswith("/v1/load"):
            loaded[0] = True
            return self._send(200, {"status": "loaded"})
        self._send(200, {"id": "x", "object": "chat.completion", "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                         "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''

# The real gateway process (HTTP server, Child, threads, broker registration) with the stand-ins a CPU-only test
# needs: the GPU readings (a cool idle card, per-process use from <logdir>/card.json) and the engine (PolyStrata's
# /health, /v1/load, /v1/unload and chat).
_GATEWAY_RUNNER = r'''
import json, os, subprocess, sys
gw_dir, logdir, engine = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, gw_dir)
import engine_guard, gateway
card = os.path.join(logdir, "card.json")  # who is on the card, as the test sets it (the real counters read this PC)
engine_guard.tenants_snapshot = lambda: ({int(k): v for k, v in json.load(open(card)).items()}
                                         if os.path.exists(card) else {})
idle_card = lambda: (45, 0, 500, 0.0)
engine_guard.gpu_stats = idle_card
gateway.gpu_stats = idle_card
engine_guard.pc_bounds.query_wddm = lambda total: {"ok": True, "spill": False}
engine_guard.pc_bounds.query_gpu_summary = lambda: {"vram_total_mib": 8192.0}
gateway.LOGDIR = logdir
gateway.start_collectors = lambda: None
def spawn(self, cid, c, lazy=False):
    self.proc = subprocess.Popen([sys.executable, engine, str(gateway.CHILD)])
    self.id, self.backend = cid, "polystrata"
gateway.Child._spawn_polystrata = spawn
gateway.main()
'''


class TestCardTenancy(_GatewayLogIsolationMixin, unittest.TestCase):
    """The gateway as the RTX 3070's resident tenant: yield with who and since when, refuse chats at once, reload alone."""

    @staticmethod
    def _free_port():
        import socket
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            return s.getsockname()[1]

    @staticmethod
    def _http(method, url, body=None, timeout=30):
        import urllib.error
        import urllib.request
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b'{}')
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b'{}')

    def _wait_until(self, what, fn, deadline_s=20.0):
        import time
        end = time.monotonic() + deadline_s
        while time.monotonic() < end:
            try:
                if fn():
                    return
            except OSError:
                pass
            time.sleep(0.05)
        self.fail(f'timed out waiting for {what}')

    def _start_gateway(self):
        """the real gateway process against a stand-in broker and engine; returns (base url, its folder, registrations)"""
        import subprocess
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import psutil

        td = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__('shutil').rmtree(td, ignore_errors=True))
        for name in ('engine.exe', 'model.gguf'):
            open(os.path.join(td, name), 'w').close()
        with open(os.path.join(td, 'poly.json'), 'w') as f:
            json.dump({'exe': 'strata-poly.exe', 'args': []}, f)
        with open(os.path.join(td, 'checkpoints.json'), 'w') as f:
            json.dump({'checkpoints': [{'id': 'qwen4-standin', 'name': 'Stand-in', 'backend': 'polystrata', 'latest': True,
                                        'binary': os.path.join(td, 'engine.exe'), 'model': os.path.join(td, 'model.gguf'),
                                        'config': os.path.join(td, 'poly.json')}]}, f)
        engine = os.path.join(td, 'engine.py')
        runner = os.path.join(td, 'runner.py')
        with open(engine, 'w') as f:
            f.write(_STANDIN_ENGINE)
        with open(runner, 'w') as f:
            f.write(_GATEWAY_RUNNER)

        registered = []

        class Broker(BaseHTTPRequestHandler):  # the stand-in compute broker: takes the tenant's registration
            def log_message(self, *a):
                pass

            def do_POST(self):
                registered.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                self.send_response(200)
                self.send_header('Content-Length', '2')
                self.end_headers()
                self.wfile.write(b'{}')

        broker = ThreadingHTTPServer(('127.0.0.1', 0), Broker)
        threading.Thread(target=broker.serve_forever, daemon=True).start()
        self.addCleanup(broker.server_close)
        self.addCleanup(broker.shutdown)

        port, child_port = self._free_port(), self._free_port()
        env = dict(os.environ, QWEN4_GATEWAY_PORT=str(port), QWEN4_GATEWAY_CHILD_PORT=str(child_port),
                   QWEN4_DASHBOARD_REDIRECT_PORT='0', QWEN4_DASHBOARD_PUSH_DISABLED='1',
                   QWEN4_GATEWAY_CHECKPOINTS=os.path.join(td, 'checkpoints.json'),
                   QWEN4_COMPUTE_BROKER=f'http://127.0.0.1:{broker.server_address[1]}')
        gw = subprocess.Popen([sys.executable, runner, os.path.join(ROOT, 'tools', 'qwen4-gateway'), td, engine],
                              env=env, cwd=td, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def teardown():
            try:
                kids = psutil.Process(gw.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                kids = []
            for p in kids + [gw]:
                try:
                    p.kill()
                except Exception:
                    pass
            gw.wait(timeout=10)
        self.addCleanup(teardown)

        base = f'http://127.0.0.1:{port}'
        self._wait_until('the model loaded at gateway start', lambda: self._running(base) == 'qwen4-standin')
        return base, td, registered

    def _running(self, base):
        return self._http('GET', f'{base}/health', timeout=2)[1].get('running')

        self.assertEqual(registered[0][0], '/tenants/register')
        self.assertEqual(registered[0][1]['tier'], 'resident')
        self.assertEqual(registered[0][1]['yieldUrl'], f'{base}/internal/compute/yield')

    def test_broker_yield_refuses_chats_with_holder_and_resume_reloads_without_a_chat(self):
        import threading
        import time
        base, td, registered = self._start_gateway()
        running = lambda: self._running(base)  # noqa: E731
        holder = 'ArkAscended.exe test from other-project (stand-in tenant)'
        st, out = self._http('POST', f'{base}/internal/compute/yield',
                             {'reason': 'job:other-project', 'summary': holder, 'urgent': False, 'graceMs': 2000})
        self.assertEqual(st, 200, out)
        self.assertTrue(out['parked'] and out['vramFree'], out)
        self.assertEqual(out['how'], 'unloaded to hot standby')

        card = self._http('GET', f'{base}/admin/status')[1]['card']
        self.assertEqual((card['state'], card['holder'], card['tenancy']), ('parked', holder, 'compute broker'))
        self.assertIn('since', card)

        t0 = time.monotonic()
        st, out = self._http('POST', f'{base}/v1/chat/completions',
                             {'model': 'qwen4-jonslatest', 'messages': [{'role': 'user', 'content': 'hi'}]})
        refused_s = time.monotonic() - t0
        self.assertEqual(st, 503)
        self.assertIn(holder, out['error']['message'])
        self.assertIn('loads again by itself', out['error']['message'])
        self.assertLess(refused_s, 1.0)

        st, out = self._http('POST', f'{base}/internal/compute/resume',
                             {'reason': 'card-free', 'previousHolder': 'ArkAscended.exe'})
        self.assertEqual(st, 202, out)
        self._wait_until('the model back with no chat sent', lambda: running() == 'qwen4-standin', 10)
        card = self._http('GET', f'{base}/admin/status')[1]['card']
        self.assertEqual(card['state'], 'loaded')
        self.assertIsNone(card['last_resume']['error'])
        # a non-urgent yield with a chat in flight: new chats are refused at once, the running answer finishes, then
        # the card is freed (engine idle, so to hot standby)
        slow = {}
        chat = threading.Thread(target=lambda: slow.update(r=self._http('POST', f'{base}/v1/chat/completions', {
            'model': 'qwen4-jonslatest', 'messages': [{'role': 'user', 'content': 'slow answer'}]})))
        chat.start()
        self._wait_until('the slow chat on the engine',
                         lambda: self._http('GET', f'{base}/admin/status')[1]['active_requests'] == 1, 5)
        t0 = time.monotonic()
        yielded = {}
        y = threading.Thread(target=lambda: yielded.update(r=self._http('POST', f'{base}/internal/compute/yield', {
            'reason': 'job:x', 'summary': 'a second stand-in tenant', 'urgent': False, 'graceMs': 5000})))
        y.start()
        self._wait_until('the park', lambda: self._http('GET', f'{base}/admin/status')[1]['card']['state'] == 'parked', 5)
        st, out = self._http('POST', f'{base}/v1/chat/completions',
                             {'model': 'qwen4-jonslatest', 'messages': [{'role': 'user', 'content': 'hi'}]})
        self.assertEqual(st, 503)  # refused during the grace, not queued behind it
        chat.join(10)
        y.join(10)
        self.assertEqual(slow['r'][0], 200)  # the answer in flight finished
        self.assertEqual(yielded['r'][1]['how'], 'unloaded to hot standby')
        self.assertGreater(yielded['r'][1]['freedMs'], 700)   # it waited for the answer ...
        self.assertLess(time.monotonic() - t0, 4.5)            # ... not for the whole grace
        with open(os.path.join(td, 'gateway.log'), encoding='utf-8') as f:
            gwlog = f.read()
        for line in ('card taken by ' + holder, 'yielded the RTX 3070 in', 'card free -> qwen4-standin ready in'):
            self.assertIn(line, gwlog)

    def test_broker_resume_refuses_to_load_beside_a_program_on_the_card(self):
        """2:05 AM 2026-12-09: a resume call loaded 6.5 GB beside an ARK test for 8 s. A resume is not proof the card is
        free: the gateway looks first and answers 409 with who is on it, and loads on a later resume once it is free."""
        import subprocess
        base, td, _ = self._start_gateway()
        st, out = self._http('POST', f'{base}/internal/compute/yield',
                             {'reason': 'job:x', 'summary': 'stand-in job', 'urgent': True, 'graceMs': 0})
        self.assertEqual(st, 200, out)
        sitter = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
        self.addCleanup(lambda: sitter.poll() is None and sitter.kill())
        card = os.path.join(td, 'card.json')
        with open(card, 'w') as f:  # the broker thinks the card is free; it measures 60% load and 3.3 GB by another program
            json.dump({sitter.pid: {'vram_mib': 3300.0, 'engines': {'3D': 60.0}}}, f)
        st, out = self._http('POST', f'{base}/internal/compute/resume', {'reason': 'card-free', 'previousHolder': 'x'})
        self.assertEqual(st, 409, out)
        self.assertEqual((out['ok'], out['refused'], out['loading']), (False, True, None))
        self.assertIn(f'(pid {sitter.pid}', out['holder'])
        self.assertIn('60% GPU load, 3300 MiB VRAM', out['reason'])
        self.assertIsNone(self._running(base))
        self.assertEqual(self._http('GET', f'{base}/admin/status')[1]['card']['state'], 'parked')
        os.remove(card)  # the program left: the broker's next resume loads the model
        st, out = self._http('POST', f'{base}/internal/compute/resume', {'reason': 'card-free'})
        self.assertEqual(st, 202, out)
        self._wait_until('the model back', lambda: self._running(base) == 'qwen4-standin', 10)
        with open(os.path.join(td, 'gateway.log'), encoding='utf-8') as f:
            self.assertIn('compute broker resume refused:', f.read())

    def test_local_fallback_holds_the_card_for_a_whole_compute_rtx3070_lease(self):
        class P:
            def __init__(self, pid, name, cmd, parents=()):
                self.pid, self.info, self._name, self._cmd, self._parents = pid, {'name': name, 'pid': pid}, name, cmd, parents
            name = lambda self: self._name  # noqa: E731
            cmdline = lambda self: self._cmd  # noqa: E731
            parents = lambda self: list(self._parents)  # noqa: E731
        lease = P(8884, 'node.exe', ['node', 'compute.mjs', 'run', '--need', 'rtx3070', '--', 'bun', 'bench/ram_slope.ts'])
        # the pool's shorthand an ARK test used live (2:05 AM): no `run`, `--gpu=3070!`
        ark_lease = P(41060, 'node.exe', ['node', 'compute.mjs', '--gpu=3070!', '--', 'bun', 'client-seed/prove-join-and-bench.ts'])
        self.assertTrue(engine_guard._is_rtx3070_lease(ark_lease))
        self.assertFalse(engine_guard._is_rtx3070_lease(P(1, 'node.exe', ['node', 'compute.mjs', 'ps'])))
        engine = P(52416, 'strata-poly.exe', ['strata-poly.exe'], parents=(P(1, 'python.exe', ['python', 'poly_bench.py']), lease))
        fake_vm = SimpleNamespace(available=40 * 2**30)
        with mock.patch.object(engine_guard, 'gpu_stats', return_value=(45, 5, 500, 20.0)), \
             mock.patch.object(engine_guard.psutil, 'virtual_memory', return_value=fake_vm), \
             mock.patch.object(engine_guard.os, 'name', 'posix'):
            busy_engine = {52416: {'vram_mib': 6206.0, 'engines': {'3D': 95.0}}}
            # between its engines (only the lease process is there), and while one runs (found by its GPU load):
            # the lease's pid is the holder either way
            for procs, snap in (([lease], {}), ([], busy_engine)):
                with mock.patch.object(engine_guard.psutil, 'process_iter', return_value=procs), \
                     mock.patch.object(engine_guard, 'tenants_snapshot', return_value=snap), \
                     mock.patch.object(engine_guard.psutil, 'pid_exists', return_value=True), \
                     mock.patch.object(engine_guard.psutil, 'Process', side_effect=lambda pid: engine):
                    with self.assertRaises(engine_guard.CardTaken) as ctx:
                        engine_guard.check(before_launch=True)
                self.assertEqual(ctx.exception.pid, 8884)
                self.assertIn('bench/ram_slope.ts', ctx.exception.holder)
            with mock.patch.object(engine_guard.psutil, 'process_iter', return_value=[lease]):
                self.assertEqual(engine_guard.check(before_launch=False, tenancy=False), 45)  # the broker decides

    def test_local_fallback_parks_on_the_holder_and_reloads_on_its_exit(self):
        import subprocess
        import threading
        holder = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
        self.addCleanup(lambda: holder.poll() is None and holder.kill())
        fake_cps = {'qwen4-standin': {'id': 'qwen4-standin', 'name': 'S', 'binary': 'b', 'model': 'm',
                                      'backend': 'polystrata', 'config': 'c.json'}}
        card = {'error': engine_guard.CardTaken('using the RTX 3070 (60% GPU load, 3300 MiB VRAM)', 'StandIn.exe',
                                                holder.pid, 'bun client-seed/verify-launch.ts')}

        def fake_check(*a, **k):  # the card as the test sets it
            if card['error']:
                raise card['error']
            return 45
        self.enterContext(mock.patch.object(gateway, 'QUIET_S', 0.0))
        ch = gateway.Child()
        self.addCleanup(ch._stop_event.set)
        ct = control.ChatTiming('xhigh')
        resumed = threading.Event()
        with mock.patch.object(gateway, 'checkpoints', return_value=fake_cps), \
             mock.patch.object(gateway, 'check', side_effect=fake_check) as chk:
            err = ch.acquire('qwen4-standin', timing=ct)
            self.assertIn('StandIn.exe (pid', err)
            self.assertIn('verify-launch.ts', err)
            self.assertEqual(ct.stats['outcome'], 'card_parked')
            calls = chk.call_count
            self.assertIn('loads again by itself', ch.acquire('qwen4-standin'))
            self.assertEqual(chk.call_count, calls)  # a parked gateway answers a chat without probing anything
            with mock.patch.object(ch, 'acquire', side_effect=lambda cid: resumed.set()):
                card['error'] = None
                holder.stdin.close()  # the holder exits: that event wakes the comeback at once
                self.assertTrue(resumed.wait(10))
                for t in threading.enumerate():  # let resume() finish its log line inside this test's log folder
                    if t.name == 'card-comeback':
                        t.join(10)
        self.assertIsNone(ch.parked)
        self.assertIn('StandIn.exe', ch.last_resume['previous_holder'])
        self.assertIn('exited', ch.last_resume['why'])

        # a holder already gone (seen live 01:05: a leftover engine exited at once): the chat is still refused and
        # the model is not reported ready; the comeback loads it once the card reads free
        gone = subprocess.Popen([sys.executable, '-c', 'pass'])
        gone.wait()
        card['error'] = engine_guard.CardTaken('using the RTX 3070', 'Gone.exe', gone.pid)
        ch2, came_back = gateway.Child(), threading.Event()
        self.addCleanup(ch2._stop_event.set)

        def once(*a, **k):
            err, card['error'] = card['error'], None
            if err:
                raise err
            return 45
        with mock.patch.object(gateway, 'checkpoints', return_value=fake_cps), \
             mock.patch.object(gateway, 'check', side_effect=once), \
             mock.patch.object(ch2, 'resume', side_effect=lambda *a, **k: (setattr(ch2, 'parked', None), came_back.set())):
            err = ch2.acquire('qwen4-standin')
            self.assertTrue(came_back.wait(10))
        self.assertIn('Gone.exe', err or '')

        # a bench that unloads the model inside its compute lease: the model is parked on that lease, not left off
        ch3 = gateway.Child()
        with mock.patch.object(gateway, 'check', side_effect=engine_guard.CardTaken('compute rtx3070 job', 'job', holder.pid)), \
             mock.patch.object(ch3, '_come_back'), mock.patch.object(ch3, '_wake_on_exit'):
            self.assertIsNone(ch3.unload_idle(force=True))
        self.assertEqual(ch3.card_status()['state'], 'parked')

        # an unload with nobody on the card is someone wanting the model off: it stays off until the next chat, even
        # when a tenant takes the card right after (2:22 AM: an ARK lease 3 s later turned it into a park and a reload)
        ch4, stopped = gateway.Child(), []

        def later_taken(*a, **k):
            if stopped:
                raise engine_guard.CardTaken('compute rtx3070 job', 'ark-join', holder.pid)
            return 45
        real_stop = ch4.stop
        with mock.patch.object(gateway, 'check', side_effect=later_taken), \
             mock.patch.object(ch4, 'stop', side_effect=lambda: (stopped.append(1), real_stop())), \
             mock.patch.object(ch4, '_come_back'), mock.patch.object(ch4, '_wake_on_exit'):
            self.assertIsNone(ch4.unload_idle(force=True))
        status = ch4.card_status()
        self.assertEqual(status['state'], 'off')
        self.assertIn('loads again on the next chat', status['reason'])
        # a stop in progress reads as the unload, not as a crash
        ch4.proc, ch4._stopping = SimpleNamespace(poll=lambda: 1), True
        self.assertIn('unloaded on request', ch4.card_status()['reason'])

    def test_a_relaunching_holder_does_not_get_the_model_loaded_between_its_launches(self):
        """2026-12-09 1:59 AM: an ARK test relaunched ArkAscended.exe with 3 s gaps and the model reloaded in each gap."""
        import threading
        import time as _t
        fake_cps = {'qwen4-standin': {'id': 'qwen4-standin', 'name': 'S', 'binary': 'b', 'model': 'm',
                                      'backend': 'polystrata', 'config': 'c.json'}}
        card = {'holder': engine_guard.CardTaken('using the RTX 3070', 'ArkAscended.exe', None)}
        loads = []

        def fake_check(*a, **k):
            if card['holder']:
                raise card['holder']
            return 45
        ch = gateway.Child()
        self.addCleanup(ch._stop_event.set)
        with mock.patch.object(gateway, 'QUIET_S', 0.6), mock.patch.object(gateway, 'COMEBACK_LOOK_S', 0.05), \
             mock.patch.object(gateway, 'checkpoints', return_value=fake_cps), \
             mock.patch.object(gateway, 'check', side_effect=fake_check), \
             mock.patch.object(ch, 'acquire', side_effect=lambda cid, **k: loads.append(_t.monotonic())):
            ch.park('ArkAscended.exe: using the RTX 3070', 'ArkAscended.exe (pid 1)', 'local', cid='qwen4-standin')
            for _ in range(3):                      # three launches, 0.2 s apart (a 3 s gap at 1/15 scale)
                card['holder'] = None
                _t.sleep(0.2)
                card['holder'] = engine_guard.CardTaken('using the RTX 3070', 'ArkAscended.exe', None)
                _t.sleep(0.2)
            self.assertEqual(loads, [])             # never loaded between launches
            freed = _t.monotonic()
            card['holder'] = None
            for t in threading.enumerate():
                if t.name == 'card-comeback':
                    t.join(5)
        self.assertEqual(len(loads), 1)
        self.assertGreaterEqual(loads[0] - freed, 0.6)  # only after the card read free for the whole quiet window

    def test_cli_restart_waits_for_the_old_gateway_before_starting_the_task(self):
        """2026-12-09 1:54 AM: a start sent before the old gateway exited was ignored and Jon's endpoint was down 90 s."""
        order = []
        owner = SimpleNamespace(pid=17460, kill=lambda: order.append('kill'), wait=lambda timeout: order.append('exited'))
        listen = SimpleNamespace(laddr=SimpleNamespace(port=11435), status='LISTEN', pid=17460)
        health = iter([OSError('down'), {'status': 'ok'}])

        def fake_request(url, payload, timeout):
            if url.endswith('/admin/status'):
                return {'active_requests': self._active}
            item = next(health)
            if isinstance(item, Exception):
                raise item
            return item
        import psutil
        with mock.patch.object(gateway_cli, '_request_json', side_effect=fake_request), \
             mock.patch.object(psutil, 'net_connections', return_value=[listen]), \
             mock.patch.object(psutil, 'Process', return_value=owner), \
             mock.patch('subprocess.run', side_effect=lambda *a, **k: order.append('start')), \
             mock.patch.object(gateway_cli.time, 'sleep'):
            self._active = 1
            self.assertEqual(gateway_cli.restart_gateway('http://127.0.0.1:11435'), 1)  # a chat in flight
            self.assertEqual(order, [])
            self._active = 0
            self.assertEqual(gateway_cli.restart_gateway('http://127.0.0.1:11435'), 0)
        self.assertEqual(order, ['kill', 'exited', 'start'])

    def test_a_load_is_ready_only_once_the_model_file_is_back_in_ram(self):
        """2026-12-09 3:06 AM: after a tenant's RAM use pushed the model file out of Windows' file cache, "ready" came
        in 13 s but a chat at +5 s took 23.8 s to first reasoning (7.3 s at +150 s): the engine faulted ~15 GB of experts
        back from the drive page by page with the card idle. A load now reads the file back at full speed beside the
        engine's own load and is ready only when that read is done."""
        import threading
        import time
        td = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__('shutil').rmtree(td, ignore_errors=True))
        model = os.path.join(td, 'model-00001-of-00002.gguf')
        with open(model, 'wb') as f:
            f.write(b'x' * (1 << 20))
        cps = {'qwen4-standin': {'id': 'qwen4-standin', 'name': 'S', 'binary': 'b', 'model': model,
                                 'backend': 'polystrata', 'config': 'c.json'}}
        read = {}

        def slow_read(paths, threads=0, stop=None):
            time.sleep(0.4)   # the drive
            read.update(paths=paths, done=time.monotonic())
            return {'total_bytes': 1 << 20, 'bytes': 1 << 20, 'probe_s': 0.0, 'seconds': 0.4, 'gb_s': 0.0,
                    'stopped': False}
        ch = gateway.Child()
        self.addCleanup(ch._stop_event.set)
        ch.id, ch.backend, ch.loaded_id = 'qwen4-standin', 'polystrata', None   # hot standby: process up, model off
        ch.proc = SimpleNamespace(poll=lambda: None, pid=0)
        with mock.patch.object(gateway, 'checkpoints', return_value=cps), \
             mock.patch.object(gateway, 'check', return_value=45), \
             mock.patch.object(__import__('file_warm'), 'warm', side_effect=slow_read), \
             mock.patch.object(ch, 'new_watchdog', return_value=None), \
             mock.patch.object(ch, '_poly_post', return_value=(200, {})):
            self.assertIsNone(ch.acquire('qwen4-standin'))
            ready_at = time.monotonic()
        self.assertEqual(read.get('paths'), [model])
        self.assertLessEqual(read['done'], ready_at)   # ready came after the read, not before it
        self.assertEqual(ch.loaded_id, 'qwen4-standin')
        self.assertFalse([t for t in threading.enumerate() if t.name == 'file-warm'])

    def test_safety_stop_says_why_and_comes_back_when_it_clears(self):
        """A heat or RAM stop used to leave the model off until a chat came: now it is parked with the reason and loads
        again once two looks in a row (2 s apart; 75 C for a heat stop) read clear."""
        import threading
        fake_cps = {'qwen4-standin': {'id': 'qwen4-standin', 'name': 'S', 'binary': 'b', 'model': 'm',
                                      'backend': 'polystrata', 'config': 'c.json'}}
        looks = []

        def hot_then_cool(*a, **k):
            looks.append(k.get('resume'))
            if len(looks) <= 2:
                raise engine_guard.GuardError('GPU at 82C (limit 80C)')
            return 70
        ch, back = gateway.Child(), threading.Event()
        self.addCleanup(ch._stop_event.set)
        with mock.patch.object(gateway, 'checkpoints', return_value=fake_cps), \
             mock.patch.object(gateway, 'check', side_effect=hot_then_cool), \
             mock.patch.object(ch, 'resume', side_effect=lambda *a, **k: (setattr(ch, 'parked', None), back.set())):
            err = ch.acquire('qwen4-standin')
            self.assertIn('is off for safety: GPU at 82C (limit 80C)', err)
            status = ch.card_status()
            self.assertEqual((status['state'], status['source']), ('parked', 'safety'))
            self.assertIn('since', status)
            self.assertTrue(back.wait(15))
        self.assertTrue(all(looks[1:]))  # every look after the stop asks for the cooler resume limit


class TestSlowReadSnapshot(unittest.TestCase):
    """A chat whose prompt read ran over ~2x the curve for its size leaves a card snapshot in bench/logs/slow_read/
    (slow_read.py; 2026-12-09 04:32: 18,993 tokens in 36.1 s against ~8.3 s expected)."""

    def setUp(self):
        import slow_read
        self.sr = slow_read
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)

    def test_the_curve(self):
        self.assertAlmostEqual(self.sr.expected_read_s(16384), 6.3, delta=0.1)
        self.assertAlmostEqual(self.sr.expected_read_s(2671), 2.06, delta=0.1)
        self.assertAlmostEqual(self.sr.expected_read_s(18993), 8.35, delta=0.2)
        self.assertTrue(self.sr.is_slow(36.12, 18993))     # 04:32
        self.assertTrue(self.sr.is_slow(6.59, 3946))       # its next turn, still in the slow minute
        self.assertFalse(self.sr.is_slow(9.17, 18907))     # a normal 19K first chat (5:26 AM)
        self.assertFalse(self.sr.is_slow(30.0, 176))       # a title chat: no curve below two calls
        self.assertFalse(self.sr.is_slow(None, None))

    def test_a_slow_read_writes_the_snapshot_and_a_normal_one_does_not(self):
        sr = self.sr.SlowReads(out_dir=self.td.name, later_s=None, wait=True, own_fn=lambda: {os.getpid()})
        fake_card = {'pstate': 'P2', 'pcie.link.gen.current': '1', 'pcie.link.gen.max': '4'}
        with mock.patch.object(self.sr, 'card', return_value=fake_card), \
             mock.patch.object(self.sr, 'tenants', return_value={'processes': []}), \
             mock.patch.object(self.sr, 'engine_reads', return_value=['strata-poly: read 16384 tokens in 29444 ms']):
            self.assertIsNone(sr.check({'new_prompt_tokens': 18907, 'prefill_s': 9.2}))
            self.assertEqual(os.listdir(self.td.name), [])
            path = sr.check({'new_prompt_tokens': 18993, 'prefill_s': 36.12, 'first_reasoning_s': 42.3},
                            lambda: {'since_our_last_engine_left_s': 7.0})
            self.assertIsNone(sr.check({'new_prompt_tokens': 3946, 'prefill_s': 6.59}))   # one pair per 5 min
        with open(path, encoding='utf-8') as f:
            rec = json.load(f)
        self.assertEqual(rec['slow_read']['new_prompt_tokens'], 18993)
        self.assertEqual(rec['since_our_last_engine_left_s'], 7.0)
        self.assertEqual(rec['card']['pcie.link.gen.current'], '1')
        self.assertIn('engine_reads', rec)
        self.assertEqual(len(os.listdir(self.td.name)), 1)

    def test_the_gateway_and_its_engines_read_at_normal_disk_priority(self):
        """Task Scheduler starts the gateway at Low disk priority and the engine inherits it: a cold first chat's PLE
        layer waited 20.4-33.6 s for its random pages instead of ~1.8 s (2026-12-09). main() puts it back first."""
        with open(os.path.join(ROOT, 'tools', 'qwen4-gateway', 'gateway.py'), encoding='utf-8') as f:
            src = f.read()
        main = src[src.index('def main():'):]
        self.assertLess(main.index('normal_disk_priority()'), main.index('with Server('))
        self.assertIn('NtSetInformationProcess(ctypes.c_void_p(-1), 33', src)

    def test_a_low_disk_priority_is_shouted_in_every_load_line(self):
        with open(os.path.join(ROOT, 'tools', 'qwen4-gateway', 'gateway.py'), encoding='utf-8') as f:
            src = f.read()
        self.assertIn('low_disk_note(disk_priorities(self.own_pids()))', src)
        self.assertIn("'disk_priority': disk_priorities(child.own_pids())", src)

    def test_the_live_gateway_and_engine_read_at_normal_disk_priority(self):
        """the scheduled task's settings are part of latest: whenever a gateway runs on this PC, it and every engine read
        at Normal disk priority (a re-created task or launcher at Low brought a cold first chat's 30 s back, 2026-12-09)"""
        if os.name != 'nt':
            self.skipTest('Windows only')
        import ctypes
        from ctypes import wintypes
        import psutil
        nt, k32 = ctypes.WinDLL('ntdll'), ctypes.WinDLL('kernel32')
        k32.OpenProcess.restype = wintypes.HANDLE
        seen, low = [], []
        for p in psutil.process_iter(['pid', 'name', 'cmdline']):
            name, cmd = (p.info['name'] or '').lower(), ' '.join(p.info['cmdline'] or [])
            if not (name.startswith('strata-poly') or ('python' in name and 'gateway.py' in cmd)):
                continue
            h = k32.OpenProcess(0x1000, False, p.info['pid'])
            if not h:
                continue
            v, r = ctypes.c_ulong(2), ctypes.c_ulong(0)
            ok = nt.NtQueryInformationProcess(wintypes.HANDLE(h), 33, ctypes.byref(v), 4, ctypes.byref(r)) == 0
            k32.CloseHandle(wintypes.HANDLE(h))
            if ok:
                seen.append(p.info['pid'])
                if v.value < 2:
                    low.append(f'{name} pid {p.info["pid"]}: I/O priority {v.value}')
        if not seen:
            self.skipTest('no gateway or engine running')
        self.assertEqual(low, [], 'below Normal disk priority: restart the gateway (gateway.py normal_disk_priority()) '
                         'and check the scheduled task; LOG 2026-12-09 6:35 AM')

    def test_the_gateway_checks_every_chat(self):
        with open(os.path.join(ROOT, 'tools', 'qwen4-gateway', 'gateway.py'), encoding='utf-8') as f:
            src = f.read()
        self.assertIn('slow_reads.check(stats, card_history)', src)
        self.assertIsInstance(gateway.slow_reads, self.sr.SlowReads)


if __name__ == '__main__':
    unittest.main(verbosity=2)

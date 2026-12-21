"""Tests for the next-wave quality pipeline and Colab milestone checkpoints.

Torch-dependent tests run under tools/venv (which has torch); `python -m unittest tools/test_tooling.py` loads
this module too and skips them when torch is missing.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'colab'))
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src' / 'llama.cpp-59b716523' / 'gguf-py'))

try:
    import torch
except ImportError:
    torch = None
import numpy as np

HAS_TORCH = torch is not None


def _write_gguf(path, tensors, arch='qwen4', kv=None):
    import gguf
    w = gguf.GGUFWriter(str(path), arch=arch)
    for k, (v, vt) in (kv or {}).items():
        w.add_key_value(k, v, vt)
    for name, arr, qtype in tensors:
        w.add_tensor(name, arr, raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _iq4xs_template(W):
    """IQ4_XS blocks for W [E, R, C] with every sub-block scale = d (ls = 33) and d = max|w| / 127 per block."""
    E, R, C = W.shape
    blocks = W.reshape(-1, 256)
    out = np.zeros((len(blocks), 136), dtype=np.uint8)
    d = (np.abs(blocks).max(1) / 127.0).astype(np.float16)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = np.array([0xAA, 0xAA], dtype=np.uint8)  # high 2 bits of ls=33 (=2) for all 8 sub-blocks
    out[:, 4:8] = 0x11                                   # low nibbles of ls=33 (=1)
    return out.reshape(E, R, C // 256 * 136)


@unittest.skipUnless(HAS_TORCH, 'torch not installed in this Python (run under tools/venv)')
class GPTQv2Tests(unittest.TestCase):
    def test_shifted_target_is_the_asymmetric_least_squares_solution(self):
        import gptqv2_quant as g2
        rng = np.random.default_rng(1)
        X = rng.standard_normal((400, 24))
        Xs = X * 1.1 + 0.05 * rng.standard_normal((400, 24))
        W = rng.standard_normal((5, 24))
        H = torch.tensor(Xs.T @ Xs)[None]
        G = torch.tensor(Xs.T @ (X - Xs))[None]
        Wp = g2.shifted_target(torch.tensor(W)[None], H, G, 1.0)[0].numpy()
        Z, *_ = np.linalg.lstsq(Xs, X @ W.T, rcond=None)
        np.testing.assert_allclose(Wp, Z.T, rtol=1e-8, atol=1e-8)
        np.testing.assert_array_equal(g2.shifted_target(torch.tensor(W)[None], H, G, 0.0)[0].numpy(), W)

    def test_pairing_follows_routing(self):
        import gptqv2_quant as g2
        ids_t = np.array([[0, 1], [2, 3]])
        ids_s = np.array([[1, 0], [2, 5]])
        tok, ex = g2.pair_in_rows(ids_t, ids_s)
        self.assertEqual(sorted(zip(tok.tolist(), ex.tolist())), [(0, 0), (0, 1), (1, 2)])
        rt, rs, ex_dn = g2.pair_down_rows(ids_t.reshape(-1), ids_s.reshape(-1), n_used=2)
        self.assertEqual(sorted(zip(rt.tolist(), rs.tolist(), ex_dn.tolist())), [(0, 1, 0), (1, 0, 1), (2, 2, 2)])
        with self.assertRaises(ValueError):
            g2.pair_in_rows(ids_t, ids_s[:1])

    def test_end_to_end_beats_plain_gptq_on_asymmetric_error_and_resumes(self):
        import gguf
        import gptqv2_quant as g2
        T = gguf.GGMLQuantizationType
        rng = np.random.default_rng(0)
        n_exp, ff, d, n_tok = 16, 4, 2048, 640
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            Wg = rng.standard_normal((n_exp, ff, d)).astype(np.float32) * 0.02
            Wd = rng.standard_normal((n_exp, d, 512)).astype(np.float32) * 0.02
            q8 = [('blk.0.ffn_gate_exps.weight', gguf.quants.quantize(Wg, T.Q8_0), T.Q8_0),
                  ('blk.0.ffn_down_exps.weight', gguf.quants.quantize(Wd, T.Q8_0), T.Q8_0)]
            _write_gguf(td / 'q8.gguf', q8)
            Wg_q8 = gguf.quants.dequantize(q8[0][1], T.Q8_0).reshape(Wg.shape)
            Wd_q8 = gguf.quants.dequantize(q8[1][1], T.Q8_0).reshape(Wd.shape)
            ud = [('blk.0.ffn_gate_exps.weight', _iq4xs_template(Wg_q8), T.IQ4_XS),
                  ('blk.0.ffn_down_exps.weight', _iq4xs_template(Wd_q8), T.IQ4_XS)]
            _write_gguf(td / 'ud-00001-of-00002.gguf', ud)

            # Teacher inputs with a few strong directions; the student sees them scaled and shifted, as a
            # quantized upstream would, and routes 10% of tokens differently.
            basis = rng.standard_normal((8, d))
            X = (rng.standard_normal((n_tok, 8)) @ basis + 0.1 * rng.standard_normal((n_tok, d))).astype(np.float32)
            Xs = (X * 1.02 + 0.02 * basis[0]).astype(np.float32)
            ids_t = np.stack([rng.choice(n_exp, 8, replace=False) for _ in range(n_tok)])
            ids_s = ids_t.copy()
            for t in rng.choice(n_tok, n_tok // 10, replace=False):
                ids_s[t] = rng.choice(n_exp, 8, replace=False)
            Dt = (rng.standard_normal((n_tok * 8, 4)) @ rng.standard_normal((4, 512))
                  + 0.1 * rng.standard_normal((n_tok * 8, 512))).astype(np.float32)
            # The student's down input for (token, expert) tracks the teacher's for the same pair; a pair only the
            # student routes gets its own activation.
            Ds = np.empty_like(Dt)
            for r in range(n_tok * 8):
                t, e = divmod(r, 8)
                hit = np.nonzero(ids_t[t] == ids_s[t, e])[0]
                src = Dt[t * 8 + hit[0]] if len(hit) else rng.standard_normal(512).astype(np.float32)
                Ds[r] = 0.98 * src + 0.02 * src[::-1]
            for name, ids, Xin, Dn in (('teacher', ids_t, X, Dt), ('student', ids_s, Xs, Ds)):
                hd = td / name
                hd.mkdir()
                with open(hd / 'L0_in.bin', 'wb') as f:
                    for t in range(n_tok):
                        f.write(ids[t].astype(np.int16).tobytes())
                        f.write(Xin[t].astype(np.float16).tobytes())
                with open(hd / 'L0_down.bin', 'wb') as f:
                    for r in range(n_tok * 8):
                        f.write(np.int16(ids[r // 8, r % 8]).tobytes())
                        f.write(Dn[r].astype(np.float16).tobytes())

            reports = {}
            for alpha in ('0', '1'):
                out = td / f'out{alpha}-00001-of-00002.gguf'
                out.write_bytes((td / 'ud-00001-of-00002.gguf').read_bytes())
                argv = ['--q8', str(td / 'q8.gguf'), '--ud', str(td / 'ud-00001-of-00002.gguf'),
                        '--hdump-teacher', str(td / 'teacher'), '--hdump-student', str(td / 'student'),
                        '--out', str(out), '--layers', '0-0', '--kinds', 'gate,down', '--device', 'cpu',
                        '--asym-alpha', alpha, '--damp', '0.01', '--prior', '16', '--held-frac', '0.25', '--check']
                g2.main(argv)
                man = json.loads(Path(str(out) + '.gptqv2.L0-0.json').read_text())
                self.assertTrue(man['complete'])
                reports[alpha] = {r['tensor']: r for r in man['report']}
                if alpha == '1':
                    before = out.read_bytes()
                    g2.main(argv)  # resume: every tensor verified by sha256 and skipped
                    self.assertEqual(out.read_bytes(), before)
                    man2 = json.loads(Path(str(out) + '.gptqv2.L0-0.json').read_text())
                    self.assertEqual(man2['report'], [])
            for name in reports['1']:
                asym, plain = reports['1'][name]['err_gptqv2'], reports['0'][name]['err_gptqv2']
                self.assertLess(asym, plain * 0.9, f'{name}: GPTQv2 {asym:.5f} not below plain GPTQ {plain:.5f}')
                self.assertLess(asym, reports['1'][name]['err_template'], name)
            # --dry reports held-out error without touching or requiring --out
            dry_out = td / 'dry_unused-00001-of-00002.gguf'
            dry_rep = g2.main(['--q8', str(td / 'q8.gguf'), '--ud', str(td / 'ud-00001-of-00002.gguf'),
                               '--hdump-teacher', str(td / 'teacher'), '--hdump-student', str(td / 'student'),
                               '--out', str(dry_out), '--layers', '0-0', '--kinds', 'gate', '--device', 'cpu',
                               '--asym-alpha', '1', '--damp', '0.01', '--prior', '16', '--held-frac', '0.25', '--dry'])
            self.assertFalse(dry_out.exists())
            self.assertEqual(len(dry_rep), 1)
            self.assertLess(dry_rep[0]['err_gptqv2'], dry_rep[0]['err_template'])
            gc.collect()


class EBSSSelectTests(unittest.TestCase):
    def test_selection_fills_experts_the_corpus_starves(self):
        import ebss_select as es
        rng = np.random.default_rng(3)
        n_exp, layers, sep = 32, 2, 1
        docs, rows = [], []
        for i in range(120):
            self_doc = i % 3 == 0
            n = int(rng.integers(40, 80))
            # corpus text only reaches the first 12 experts; self-sampled text reaches all of them
            hi = n_exp if self_doc else 12
            for _ in range(n + sep):
                rows.append([rng.choice(hi, 8, replace=False) for _ in range(layers)])
            docs.append({'text': f'doc{i}', 'source': 'self' if self_doc else 'corpus', 'n_tokens': n})
        ids = np.array(rows, dtype=np.int16).transpose(1, 0, 2)  # [layers, tokens, 8]
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            for L in range(layers):
                ids[L].tofile(td / f'L{L}_ids.bin')
            (td / 'pool.jsonl').write_text('\n'.join(json.dumps(d) for d in docs), encoding='utf-8')
            rep = es.main(['--pool', str(td / 'pool.jsonl'), '--ids-dir', str(td), '--n-exp', str(n_exp),
                           '--budget-tokens', '1500', '--min-rows', '20', '--sep-tokens', str(sep),
                           '--out', str(td / 'calib.txt'), '--report', str(td / 'rep.json'),
                           '--hotness-out', str(td / 'hot.json')])
            self.assertGreater(rep['coverage_selected']['min'], 20)
            hot = json.loads((td / 'hot.json').read_text(encoding='utf-8'))
            self.assertEqual(sorted(hot), ['0', '1'])
            self.assertTrue(all(8 / n_exp < v <= 1.0 for v in hot.values()), hot)
            self.assertEqual(rep['coverage_random_corpus']['min'], 0)
            self.assertLessEqual(rep['selected_tokens'], 1500 * 1.02)
            self.assertGreater(rep['tokens_by_source'].get('self', 0), rep['tokens_by_source'].get('corpus', 0))
            self.assertTrue((td / 'calib.txt').read_text(encoding='utf-8').startswith('doc'))

    def test_span_check_rejects_out_of_sync_pool(self):
        import ebss_select as es
        with self.assertRaises(ValueError):
            es.doc_spans([100, 100], 1, n_rows=50_000)


class StitchEvoTests(unittest.TestCase):
    def _fixture(self, td):
        import gguf
        T = gguf.GGMLQuantizationType
        rng = np.random.default_rng(5)
        experts = [f'blk.{L}.ffn_{k}_exps.weight' for L in range(3) for k in ('gate', 'up', 'down')]
        per = {T.Q8_0: 34 * 8, T.Q6_K: 210, T.IQ4_XS: 136}  # bytes per 256 weights
        def raw(qt, fill=None):
            a = rng.integers(0, 255, size=(4, 2, per[qt]), dtype=np.uint8)
            return a if fill is None else np.full_like(a, fill)
        base = [(n, raw(T.Q8_0), T.Q8_0) for n in experts]
        base += [('token_embd.weight', np.ones((8, 256), dtype=np.float32), T.F32),
                 ('per_layer_token_embd.weight', np.ones((16, 256), dtype=np.float32), T.F32)]
        _write_gguf(td / 'base.gguf', base, kv={'general.name': ('fixture', gguf.GGUFValueType.STRING)})
        for qt, lv in ((T.IQ4_XS, 'IQ4_XS'), (T.Q6_K, 'Q6_K')):
            _write_gguf(td / f'src_{lv}.gguf', [(n, raw(qt, fill=7), qt) for n in experts] + base[-2:])
        return experts

    def test_stitch_takes_each_expert_from_its_level_and_splits_off_ple(self):
        import gguf
        import gguf_stitch as gs
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            experts = self._fixture(td)
            for lv in ('IQ4_XS', 'Q6_K'):
                gs.bank(str(td / f'src_{lv}.gguf'), str(td / f'bank_{lv}.gguf'))
            banks = gs.Banks(str(td / 'base.gguf'), {'IQ4_XS': str(td / 'bank_IQ4_XS.gguf'),
                                                     'Q6_K': str(td / 'bank_Q6_K.gguf')})
            genome = {n: ('IQ4_XS', 'Q6_K', 'Q8_0')[i % 3] for i, n in enumerate(experts)}
            out = str(td / 'cand-00001-of-00002.gguf')
            banks.stitch(genome, out)
            shard2 = gs.ple_shard(str(td / 'base.gguf'), str(td / 'cand'))
            r1 = gguf.GGUFReader(out)
            got = {t.name: gs.level_name(t) for t in r1.tensors}
            self.assertNotIn(gs.PLE_TENSOR, got)
            self.assertEqual({n: got[n] for n in experts}, genome)
            self.assertEqual(r1.fields['split.no'].contents(), 0)
            self.assertEqual(r1.fields['split.count'].contents(), 2)
            # upstream llama.cpp refuses shard 1 without the pair's total tensor count
            self.assertEqual(r1.fields['split.tensors.count'].contents(), len(r1.tensors) + 1)
            self.assertEqual(r1.fields['general.name'].contents(), 'fixture')
            r2 = gguf.GGUFReader(shard2)
            self.assertEqual([t.name for t in r2.tensors], [gs.PLE_TENSOR])
            self.assertEqual(r2.fields['split.no'].contents(), 1)
            on_disk = sum(int(t.data.nbytes) for t in r1.tensors)
            self.assertEqual(banks.core_bytes(genome), on_disk)
            # strip_core removes PLE and sets split.tensors.count = core + 1
            stripped = str(td / 'stripped-00001-of-00002.gguf')
            gs.strip_core(str(td / 'base.gguf'), stripped)
            rs = gguf.GGUFReader(stripped)
            self.assertNotIn(gs.PLE_TENSOR, [t.name for t in rs.tensors])
            self.assertEqual(rs.fields['split.no'].contents(), 0)
            self.assertEqual(rs.fields['split.count'].contents(), 2)
            self.assertEqual(rs.fields['split.tensors.count'].contents(), len(rs.tensors) + 1)
            del r1, r2, rs, banks
            gc.collect()

    def test_package_lets_the_vps_splice_mtp_into_a_stitched_shard(self):
        # The pinned Q8_0 has no blk.40.* MTP layer, so the job's shard 1 needs it spliced in on the VPS, which
        # needs a package manifest saying what the PLE tensor was.
        import gguf
        import gguf_stitch as gs
        import strip_ple_shard as sps
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            experts = self._fixture(td)
            gs.bank(str(td / 'src_IQ4_XS.gguf'), str(td / 'bank_IQ4_XS.gguf'))
            banks = gs.Banks(str(td / 'base.gguf'), {'IQ4_XS': str(td / 'bank_IQ4_XS.gguf')})
            out = str(td / 'cand-00001-of-00002.gguf')
            banks.stitch({n: 'IQ4_XS' for n in experts}, out)
            shard2 = gs.ple_shard(str(td / 'base.gguf'), str(td / 'cand'))
            pkg = gs.package(out, shard2)
            self.assertEqual(json.loads(Path(pkg).read_text())['shard1']['sha256'], sps.sha256_file(out))
            donor = td / 'donor.gguf'
            _write_gguf(donor, [('blk.40.nextn.eh_proj.weight', np.full((4, 256), 2.0, dtype=np.float32),
                                 gguf.GGMLQuantizationType.F32)])
            full = str(td / 'full-00001-of-00002.gguf')
            info = sps.strip_ple_shard(out, full, splice_donor=str(donor), src_manifest=pkg, expected_splice_count=1)
            self.assertEqual(info['spliced'], 1)
            v = sps.verify_package_manifest(full + '.package.json', ple_shard=shard2, splice_donor=str(donor))
            self.assertIs(v['package_ready'], True)  # the PLE identity written by package matches shard 2
            del banks
            gc.collect()

    def test_search_keeps_budget_improves_and_resumes(self):
        import evopress_search as ev
        import gguf_stitch as gs
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            experts = self._fixture(td)
            for lv in ('IQ4_XS', 'Q6_K'):
                gs.bank(str(td / f'src_{lv}.gguf'), str(td / f'bank_{lv}.gguf'))
            banks = gs.Banks(str(td / 'base.gguf'), {'IQ4_XS': str(td / 'bank_IQ4_XS.gguf'),
                                                     'Q6_K': str(td / 'bank_Q6_K.gguf')})
            levels = ['IQ4_XS', 'Q6_K', 'Q8_0']
            low = banks.core_bytes({n: 'IQ4_XS' for n in experts})
            budget = low + 4 * (banks.tensor_bytes(experts[0], 'Q6_K') - banks.tensor_bytes(experts[0], 'IQ4_XS'))
            # Non-additive fitness: layer 2's down tensor matters most, and only helps when its layer's gate is
            # raised with it, which a per-tensor proxy cannot see.
            def fake_fit(genome, chunks):
                lv = {n: levels.index(genome[n]) for n in experts}
                kld = 1.0 - 0.3 * lv['blk.2.ffn_down_exps.weight'] * (1 + lv['blk.2.ffn_gate_exps.weight'])
                kld -= 0.01 * sum(lv.values())
                self.assertLessEqual(banks.core_bytes(genome), budget)
                return {'kld': kld, 'same_top_p': None}
            start = ev.seed_genome(banks, levels, budget, {'0': 0.9, '1': 0.5, '2': 0.1})
            self.assertEqual(start['blk.0.ffn_down_exps.weight'], 'Q6_K')  # hottest layer raised first
            state_path = str(td / 'state.json')
            s1 = ev.search(banks, levels, budget, fake_fit, generations=3, offspring=6, chunks_fast=1,
                           chunks_full=2, seed=1, state_path=state_path, start_genome=start, log=lambda _: None)
            s2 = ev.search(banks, levels, budget, fake_fit, generations=40, offspring=6, chunks_fast=1,
                           chunks_full=2, seed=1, state_path=state_path, start_genome=start, log=lambda _: None)
            self.assertEqual(len(s2['history']), 40)  # resumed after generation 3, not restarted
            self.assertEqual(s2['history'][:3], s1['history'])
            self.assertLess(s2['parent_fit']['kld'], fake_fit(start, 2)['kld'])
            self.assertNotEqual(s2['parent']['blk.2.ffn_down_exps.weight'], 'IQ4_XS')
            # A DP plan seeds the search: the largest one under budget, its blk.40 MTP entries dropped
            # (the pinned Q8_0 has no MTP layer), then hotness raises fill what budget is left.
            rest = [n for n in experts if n != 'blk.1.ffn_down_exps.weight']
            plans = {'small': {'routed_experts_by_type': {'IQ4_XS': experts}},
                     'fits': {'routed_experts_by_type': {'Q6_K': ['blk.1.ffn_down_exps.weight',
                                                                  'blk.40.ffn_down_exps.weight'], 'IQ4_XS': rest}},
                     'too_big': {'routed_experts_by_type': {'Q8_0': experts}}}
            plan_path = td / 'plan.json'
            plan_path.write_text(json.dumps({'plans': plans}))
            key, g = ev.plan_genome(str(plan_path), banks, levels, budget)
            self.assertEqual(key, 'fits')
            self.assertEqual(g['blk.1.ffn_down_exps.weight'], 'Q6_K')
            seeded = ev.seed_genome(banks, levels, budget, {'0': 0.9}, start=g)
            self.assertEqual(seeded['blk.1.ffn_down_exps.weight'], 'Q6_K')
            self.assertEqual(seeded['blk.0.ffn_down_exps.weight'], 'Q6_K')  # hottest layer raised next
            self.assertLessEqual(banks.core_bytes(seeded), budget)
            self.assertIsNone(ev.plan_genome(str(plan_path), banks, ['IQ4_XS', 'Q8_0'], low - 1))
            del banks
            gc.collect()


class QuantTradeoffTests(unittest.TestCase):
    def test_model_reproduces_the_measured_builds(self):
        import quant_tradeoff as qt
        self.assertAlmostEqual(qt.kld('gguf', 6.877), 0.0223, places=4)   # DP-Q6Q8-29G
        dp29 = qt.speed(6.877, qt.LIVE_BW_GBS)
        self.assertAlmostEqual(dp29['tok_s'], 37.2, delta=1.0)            # Track D: 37.2 tok/s, 513 MB/token
        self.assertAlmostEqual(dp29['ram_mb_per_token'], 513, delta=15)
        self.assertAlmostEqual(qt.speed(6.877, qt.LIVE_BW_GBS)['hit_pct'], 40.2, delta=0.3)
        self.assertAlmostEqual(qt.kld('gguf', qt.bits_for('gguf', qt.BAR)), qt.BAR, places=6)
        by_label = {row[0]: row for row in qt.MEASURED_CPU_DP}
        self.assertAlmostEqual(by_label['budget_a (DP-4bit-20G)'][3], 0.045058, places=6)
        self.assertAlmostEqual(by_label['budget_b (DP-24G)'][3], 0.033230, places=6)
        self.assertAlmostEqual(by_label['DP-Q6Q8-29G (smart)'][3], 0.024007, places=6)


@unittest.skipUnless(HAS_TORCH, 'torch not installed in this Python (run under tools/venv)')
class ToyPipelineE2ETests(unittest.TestCase):
    """Toy-size end-to-end test off-GPU: exercises strip-core -> ple-shard -> ebss_select -> gptqv2 --dry ->
    gptqv2 --check -> package -> poly_kld.py scoring, plus colab/gcp.py project default and job script parity."""

    def test_gcp_default_project_and_job_script_invariants(self):
        import colab.gcp as gcp_mod
        self.assertEqual(gcp_mod.PROJECT, '<gcp-project>')
        sh = (ROOT / 'colab' / 'job_gptqv2_ebss_a100.sh').read_text(encoding='utf-8')
        # Student dump must pass $COMMON (same offload flags as teacher dump and KLD gate)
        self.assertIn('"$B/llama-imatrix" \\\n        -m "$out_s1" -f "$W/calib_ebss.txt" $COMMON', sh)
        self.assertIn('PLE="$W/ple-Q8_0-00002-of-00002.gguf"', sh)
        self.assertIn('EARLY_STOP_DELTA', sh)
        self.assertIn('KEEP_SHARD_MAX_KLD', sh)

    def test_toy_direct_dp_gptqv2_and_poly_kld_end_to_end(self):
        import gguf
        import gguf_stitch as gs
        import gptqv2_quant as g2
        import ebss_select as es
        sys.path.insert(0, str(ROOT / 'research' / 'external' / 'PolyStrata' / 'tools'))
        import poly_kld

        T = gguf.GGMLQuantizationType
        rng = np.random.default_rng(7)
        n_exp, ff, d, n_tok = 8, 2, 2048, 320
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # 1. Toy monolithic Q8_0 model (2 layers + token_embd + PLE) and DP-quantized monolithic candidate
            q8_tensors, dp_tensors = [], []
            for L in range(2):
                Wg = rng.standard_normal((n_exp, ff, d)).astype(np.float32) * 0.02
                Wu = rng.standard_normal((n_exp, ff, d)).astype(np.float32) * 0.02
                Wd = rng.standard_normal((n_exp, d, 512)).astype(np.float32) * 0.02
                for kind, W in (('gate', Wg), ('up', Wu), ('down', Wd)):
                    name = f'blk.{L}.ffn_{kind}_exps.weight'
                    q8_raw = gguf.quants.quantize(W, T.Q8_0)
                    q8_tensors.append((name, q8_raw, T.Q8_0))
                    W_dq = gguf.quants.dequantize(q8_raw, T.Q8_0).reshape(W.shape)
                    dp_tensors.append((name, _iq4xs_template(W_dq), T.IQ4_XS))
            emb = np.ones((8, 256), dtype=np.float32)
            ple = np.ones((16, 256), dtype=np.float32)
            for arr_list in (q8_tensors, dp_tensors):
                arr_list.append(('token_embd.weight', emb, T.F32))
                arr_list.append((gs.PLE_TENSOR, ple, T.F32))
            q8_mono = td / 'q8_mono.gguf'
            dp_mono = td / 'dp_mono.gguf'
            _write_gguf(q8_mono, q8_tensors, kv={'general.name': ('toy-q8', gguf.GGUFValueType.STRING)})
            _write_gguf(dp_mono, dp_tensors, kv={'general.name': ('toy-dp', gguf.GGUFValueType.STRING)})

            # 2. Extract shared PLE shard 2 and strip-core shard 1 (exact direct-DP path)
            ple_s2 = Path(gs.ple_shard(str(q8_mono), str(td / 'ple')))
            tmpl_s1 = td / 'tmpl-00001-of-00002.gguf'
            gs.strip_core(str(dp_mono), str(tmpl_s1))
            out_s1 = td / 'out-00001-of-00002.gguf'
            out_s1.write_bytes(tmpl_s1.read_bytes())

            # 3. Toy EBSS routing selection across 2 layers
            ids_dir = td / 'ids'
            ids_dir.mkdir()
            docs = []
            rows_all = []
            for i in range(40):
                n = 20
                for _ in range(n + 1):
                    rows_all.append([rng.choice(n_exp, 8, replace=False) for _ in range(2)])
                docs.append({'text': f'sample doc {i}', 'source': 'self' if i % 2 == 0 else 'corpus', 'n_tokens': n})
            (td / 'pool.jsonl').write_text('\n'.join(json.dumps(x) for x in docs), encoding='utf-8')
            ids_arr = np.array(rows_all, dtype=np.int16).transpose(1, 0, 2)
            for L in range(2):
                ids_arr[L].tofile(ids_dir / f'L{L}_ids.bin')
            ebss_rep = es.main(['--pool', str(td / 'pool.jsonl'), '--ids-dir', str(ids_dir), '--n-exp', str(n_exp),
                                '--budget-tokens', '300', '--min-rows', '10', '--sep-tokens', '1',
                                '--out', str(td / 'calib_ebss.txt'), '--report', str(td / 'ebss_report.json'),
                                '--hotness-out', str(td / 'hotness.json')])
            self.assertGreater(ebss_rep['selected_tokens'], 200)

            # 4. Toy teacher + student Hessian dumps for layers 0-1
            for side in ('hd_t', 'hd_s'):
                (td / side).mkdir()
            for L in range(2):
                X = (rng.standard_normal((n_tok, d)) * 0.5).astype(np.float32)
                Xs = (X * 1.03 + 0.01 * rng.standard_normal((n_tok, d))).astype(np.float32)
                ids_t = np.stack([rng.choice(n_exp, 8, replace=False) for _ in range(n_tok)])
                ids_s = ids_t.copy()
                Dt = (rng.standard_normal((n_tok * 8, 512)) * 0.5).astype(np.float32)
                Ds = (Dt * 0.99 + 0.01 * rng.standard_normal((n_tok * 8, 512))).astype(np.float32)
                for side, ids_x, Xin, Dn in (('hd_t', ids_t, X, Dt), ('hd_s', ids_s, Xs, Ds)):
                    with open(td / side / f'L{L}_in.bin', 'wb') as f:
                        for t in range(n_tok):
                            f.write(ids_x[t].astype(np.int16).tobytes())
                            f.write(Xin[t].astype(np.float16).tobytes())
                    with open(td / side / f'L{L}_down.bin', 'wb') as f:
                        for r in range(n_tok * 8):
                            f.write(np.int16(ids_x[r // 8, r % 8]).tobytes())
                            f.write(Dn[r].astype(np.float16).tobytes())

            # 5. Layer-0 --dry diagnostic + full 2-layer GPTQv2 rewrite with --check
            dry_rep = g2.main(['--q8', str(q8_mono), '--ud', str(tmpl_s1), '--hdump-teacher', str(td / 'hd_t'),
                               '--hdump-student', str(td / 'hd_s'), '--out', str(out_s1), '--layers', '0-0',
                               '--kinds', 'gate,down', '--device', 'cpu', '--damp', '1.0', '--prior', '16',
                               '--asym-alpha', '1.0', '--chunk', '8', '--dry'])
            self.assertEqual(len(dry_rep), 2)
            g2.main(['--q8', str(q8_mono), '--ud', str(tmpl_s1), '--hdump-teacher', str(td / 'hd_t'),
                     '--hdump-student', str(td / 'hd_s'), '--out', str(out_s1), '--layers', '0-1',
                     '--kinds', 'gate,up,down', '--device', 'cpu', '--damp', '1.0', '--prior', '16',
                     '--asym-alpha', '1.0', '--chunk', '8', '--check'])
            man = json.loads(Path(str(out_s1) + '.gptqv2.L0-1.json').read_text())
            self.assertTrue(man['complete'])
            self.assertEqual(len(man['completed_tensors']), 6)
            for row in man['report']:
                self.assertLess(row['err_gptqv2'], row['err_template'])

            # 6. Package manifest verification against PLE shard 2
            pkg = gs.package(str(out_s1), str(ple_s2))
            pkg_data = json.loads(Path(pkg).read_text())
            self.assertTrue(pkg_data['shard1_transfer_ready'])
            self.assertEqual(pkg_data['shard1']['tensor_count'], 7)

            # 7. PolyStrata poly_kld.py scorer verification on synthetic logits + llama.cpp KLD base
            n_ctx, n_vocab, n_chunk = 16, 48, 2
            rows_per_chunk = n_ctx - 1 - n_ctx // 2
            logits_base = rng.normal(0, 2, size=(n_chunk, rows_per_chunk, n_vocab)).astype(np.float32)
            tokens = rng.integers(0, n_vocab, size=(n_chunk, n_ctx))
            base_kld = td / 'base.kld'
            _write_kl_base(base_kld, logits_base, tokens, n_ctx)
            logits_cand = (logits_base + 0.05 * rng.normal(size=logits_base.shape)).astype(np.float32)
            res = poly_kld.score(poly_kld.Base(base_kld), logits_cand.reshape(-1, n_vocab), n_chunk)
            self.assertGreater(res['kld'], 0.0)
            self.assertLess(res['kld'], 0.05)
            self.assertGreater(res['same_top_pct'], 80.0)
            gc.collect()


class MilestoneTests(unittest.TestCase):
    def test_follower_reports_events_once_and_pulls_only_local(self):
        from colab import sync_checkpoint as sc
        events = [
            {'event': 'recorded', 'seq': 1, 'name': 'hdump', 'bytes': 2e9, 'local': False, 'files': []},
            {'event': 'recorded', 'seq': 2, 'name': 'model', 'bytes': 1e9, 'local': True, 'job_name': 'j',
             'files': [{'path': '/content/out/model.safetensors', 'bytes': 1, 'sha256': '0' * 64}]},
            {'event': 'drive_synced', 'seq': 1, 'name': 'hdump'},
        ]
        pulls = []
        with mock.patch.object(sc, 'milestone_events', return_value=events), \
                mock.patch.object(sc, 'pull', side_effect=lambda s, rec: pulls.append(rec['name']) or {'ok': True}):
            f = sc.MilestoneFollower('sess', 'run1')
            msgs = f.poll({'milestone_seq': 2})
            self.assertEqual(pulls, ['model'])
            self.assertTrue(any('hdump #1: drive_synced' in m for m in msgs))
            self.assertTrue(f._copies_pending())  # model is still copying to Drive
            again = f.poll({'milestone_seq': 2})
            self.assertEqual(again, [])
            self.assertEqual(pulls, ['model'])
        summary = sc.summarize(events)
        self.assertEqual(summary['hdump']['drive'], 'drive_synced')
        self.assertEqual(summary['model']['drive'], 'copying')

    def test_follower_ignores_runs_without_milestones(self):
        from colab import sync_checkpoint as sc
        with mock.patch.object(sc, 'milestone_events') as me:
            self.assertEqual(sc.MilestoneFollower('s', None).poll({'run_id': 'r'}), [])
            me.assert_not_called()

    def test_mount_drive_times_out_when_stdout_stalls(self):
        import io
        import time as _t
        from colab import sync_checkpoint as sc

        class StalledPipe(io.StringIO):
            def __iter__(self):
                return self

            def __next__(self):
                _t.sleep(5.0)
                raise StopIteration

        fake_proc = mock.MagicMock()
        fake_proc.stdout = StalledPipe()
        fake_proc.stdin = io.StringIO()
        fake_proc.poll.return_value = None
        fake_proc.wait.return_value = -1
        t0 = _t.monotonic()
        with mock.patch.object(sc, 'drive_mounted', return_value=False), \
                mock.patch.object(sc.subprocess, 'Popen', return_value=fake_proc):
            res = sc.mount_drive('sess', timeout_s=1)
        elapsed = _t.monotonic() - t0
        self.assertFalse(res['ok'])
        self.assertTrue(res['timed_out'])
        self.assertLess(elapsed, 3.0)
        fake_proc.kill.assert_called()

    def test_remote_posix_undoes_git_bash_rewrite(self):
        from colab import job
        root = 'C:/Program Files/Git/'
        shard = '/content/out/Qwen4-GPTQv2-EBSS-22G-00001-of-00002.gguf'
        self.assertEqual(job.remote_posix('C:/Program Files/Git' + shard, root), shard)
        self.assertEqual(job.remote_posix('C:\\Program Files\\Git\\content\\out', root), '/content/out')
        self.assertEqual(job.remote_posix('C:/Program Files/Git/a;C:/Program Files/Git/b', root), '/a:/b')
        for keep in (shard, '2e-4', '-ncmoe 8', 'C:/Users/x/model.gguf', ''):  # public-leak: ok (made-up path)
            self.assertEqual(job.remote_posix(keep, root), keep)
        with mock.patch.object(job, '_msys_root', return_value=root):
            seen = {}
            parser = job.build_parser()
            ns = parser.parse_args(['pack-run', 's', 'x.sh', '--env', f'STUDENT_SHARD1=C:/Program Files/Git{shard}',
                                    '--env', 'LR=2e-4', '--remote-dir', 'C:/Program Files/Git/content'])
            with mock.patch.object(job, 'build_parser') as bp:
                ns.func = lambda a: seen.update(env=a.env, rd=a.remote_dir) or 0
                bp.return_value.parse_args.return_value = ns
                job.main([])
            self.assertEqual(seen['env'], [f'STUDENT_SHARD1={shard}', 'LR=2e-4'])
            self.assertEqual(seen['rd'], '/content')

    def test_pack_run_bundles_milestone_tools(self):
        from colab import job
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / 'job_x.sh'
            script.write_text('#!/bin/bash\nset -euo pipefail\n', encoding='utf-8')
            tar = Path(td) / 'b.tar.gz'
            extra = [job.HERE / 'milestone.py', job.HERE / 'lib_job.sh']
            packed = job.build_bundle_tar_gz(script, extra, tar)
            self.assertIn('milestone.py', packed)
            self.assertIn('lib_job.sh', packed)

    @unittest.skipIf(os.name == 'nt', 'milestone.py runs on Colab Linux VMs (/proc); covered on Linux')
    def test_milestone_record_sync_restore(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / 'content' / 'logs').mkdir(parents=True)
            (td / 'drive').mkdir()
            (td / 'content' / 'a.bin').write_bytes(os.urandom(4096))
            env = dict(os.environ, MILESTONE_CONTENT_DIR=str(td / 'content'), MILESTONE_DRIVE_ROOT=str(td / 'drive'),
                       RUN_ID='r', JOB_NAME='j')
            ms = str(ROOT / 'colab' / 'milestone.py')
            subprocess.run([sys.executable, ms, 'record', 'm', str(td / 'content' / 'a.bin'), '--key', 'k', '--sync'],
                           env=env, check=True)
            (td / 'content' / 'a.bin').unlink()
            self.assertNotEqual(subprocess.run([sys.executable, ms, 'restore', 'm', '--key', 'other'], env=env).returncode, 0)
            subprocess.run([sys.executable, ms, 'restore', 'm', '--key', 'k'], env=env, check=True)
            self.assertTrue((td / 'content' / 'a.bin').is_file())


def _random_blocks(qtype_id, n, rng):
    """Random block bytes with sane fp16 scale fields, so every dequantized value is finite."""
    import qah_kl_heal as qh
    bb, _, offs = qh.BLOCKS[qtype_id]
    raw = rng.integers(0, 256, size=(n, bb), dtype=np.uint8)
    for o in offs:
        raw[:, o:o + 2] = rng.uniform(0.001, 0.02, size=(n, 1)).astype(np.float16).view(np.uint8)
    return raw


def _write_kl_base(path, logits, tokens, n_ctx):
    """A llama-perplexity --kl-divergence-base file, written the way tools/perplexity/perplexity.cpp does."""
    n_chunk, n_vocab = tokens.shape[0], logits.shape[-1]
    nv = 2 * ((n_vocab + 1) // 2) + 4
    with open(path, 'wb') as f:
        f.write(b'_logits_')
        f.write(np.array([n_ctx, n_vocab, n_chunk], dtype=np.int32).tobytes())
        f.write(tokens.astype(np.int32).tobytes())
        for c in range(n_chunk):
            rows = np.zeros((logits.shape[1], nv), dtype=np.uint16)
            for r, lg in enumerate(logits[c]):
                mx, mn = lg.max(), max(lg.min(), lg.max() - 16)
                lse = np.log(np.exp(lg - mx).sum())
                scale = np.float32((mx - mn) / 65535)
                rows[r, :4] = np.array([scale, mn - mx - lse], dtype=np.float32).view(np.uint16)
                rows[r, 4:4 + n_vocab] = np.where(lg > mn, np.rint((lg - mn) / scale), 0).astype(np.uint16)
            f.write(rows.tobytes())


@unittest.skipUnless(HAS_TORCH, 'needs torch (run under tools/venv)')
class QAHTests(unittest.TestCase):
    def test_gpu_dequant_matches_gguf_reference_for_every_healer_type(self):
        import qah_kl_heal as qh
        from gguf.quants import dequantize
        import gguf
        rng = np.random.default_rng(0)
        for qt in qh.BLOCKS:
            raw = _random_blocks(qt, 64, rng)
            ref = dequantize(raw.reshape(-1), gguf.GGMLQuantizationType(qt)).reshape(-1)
            got = qh.dequant(torch.from_numpy(raw), qt).numpy()
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7, err_msg=gguf.GGMLQuantizationType(qt).name)

    def test_fold_moves_each_block_scale_by_its_multiplier(self):
        import qah_kl_heal as qh
        rng = np.random.default_rng(1)
        for qt, (bb, per, _) in qh.BLOCKS.items():
            raw = _random_blocks(qt, 8 * qh.QK // per, rng)
            delta = rng.uniform(-0.1, 0.1, size=8)
            before = qh.dequant(torch.from_numpy(raw), qt).numpy().reshape(8, qh.QK)
            after = qh.dequant(torch.from_numpy(qh.fold(raw, qt, delta)), qt).numpy().reshape(8, qh.QK)
            # fp16 rounding of the new scale(s): Q5_K's d*q - dmin*m can cancel, so bound by the block's magnitude
            err = np.abs(after - before * (1 + delta)[:, None]).max(1)
            self.assertTrue((err <= 2e-3 * np.abs(before).max(1)).all(), (qt, err))
            with self.assertRaises(ValueError):
                qh.fold(raw, qt, delta[:4])

    def test_topk_reads_llama_kl_base_and_swaps_in_bos(self):
        import qah_kl_heal as qh
        rng = np.random.default_rng(2)
        n_ctx, n_vocab, n_chunk, k = 16, 50, 3, 5
        rows = n_ctx - 1 - n_ctx // 2
        logits = rng.normal(0, 3, size=(n_chunk, rows, n_vocab)).astype(np.float32)
        tokens = rng.integers(0, n_vocab, size=(n_chunk, n_ctx))
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            _write_kl_base(td / 'b.kld', logits, tokens, n_ctx)
            meta = qh.topk_from_kl_base(str(td / 'b.kld'), k, td / 'part_000', True, 7)
            self.assertEqual((meta['rows'], meta['first']), (rows, n_ctx // 2))
            data = qh.TopK(td)
            tok, ids, lp, tail = data.get(1)
            self.assertEqual(tok[0], 7)
            np.testing.assert_array_equal(tok[1:], tokens[1, 1:])
            true = logits[1] - np.log(np.exp(logits[1] - logits[1].max(1, keepdims=True)).sum(1, keepdims=True)) - logits[1].max(1, keepdims=True)
            np.testing.assert_array_equal(np.sort(ids, 1), np.sort(np.argsort(-true, 1)[:, :k], 1))
            np.testing.assert_allclose(lp, np.take_along_axis(true, ids, 1), atol=2e-3)
            self.assertTrue((np.diff(lp, axis=1) <= 0).all())
            rest = np.log(1 - np.exp(lp).sum(1))
            np.testing.assert_allclose(tail, rest, atol=5e-3)
            del data, tok, ids, lp, tail
            gc.collect()  # Windows keeps memmapped files locked until they are released

    def test_topk_kl_is_a_lower_bound_that_is_exact_with_one_tail_token(self):
        import qah_kl_heal as qh
        g = torch.Generator().manual_seed(3)
        V = 40
        t = torch.log_softmax(torch.randn(6, V, generator=g) * 2, -1)
        s = torch.randn(6, V, generator=g) * 2
        full = (t.exp() * (t - torch.log_softmax(s, -1))).sum(-1)
        for k in (V - 1, 8):
            lp, ids = t.topk(k, -1)
            rest = t.clone().scatter(-1, ids, float('-inf'))
            kl = qh.topk_kl(s, ids, lp, torch.logsumexp(rest, -1))
            if k == V - 1:
                torch.testing.assert_close(kl, full, rtol=1e-5, atol=1e-6)
            self.assertTrue((kl <= full + 1e-6).all())

    def test_streamed_layer_backward_equals_full_autograd(self):
        import qah_kl_heal as qh
        torch.manual_seed(4)
        n_layers, d = 5, 12

        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(d, d) / d ** 0.5, requires_grad=False)
                self.delta = torch.zeros(d, requires_grad=True)

            def forward(self, h):
                return h + torch.tanh(h @ (self.w * (1 + self.delta)[:, None]))

        layers = [Toy() for _ in range(n_layers)]
        h0s = [torch.randn(3, d) for _ in range(2)]
        target = [torch.randn(3, d) for _ in range(2)]

        def loss_of(i, h):
            return ((h - target[i]) ** 2).mean() / len(h0s)

        full = 0
        for i, h in enumerate(h0s):
            for m in layers:
                h = m(h)
            full = full + loss_of(i, h)
        full.backward()
        ref = [m.delta.grad.clone() for m in layers]
        for m in layers:
            m.delta.grad = None
        got = {}
        losses = qh.stream_step(n_layers, lambda l: layers[l], lambda l, m: None, lambda m, l, i, h: m(h), h0s,
                                loss_of, lambda l, m: got.__setitem__(l, m.delta.grad.clone()))
        self.assertAlmostEqual(sum(losses), float(full.detach()), places=5)
        for l in range(n_layers):
            torch.testing.assert_close(got[l], ref[l], rtol=1e-5, atol=1e-7)

    def test_layout_check_finds_the_hf_arrangement_and_rejects_other_weights(self):
        import qah_kl_heal as qh
        g = torch.Generator().manual_seed(5)
        E, F, D = 4, 3, 5
        gg = {'gate': torch.randn(E, F, D, generator=g), 'up': torch.randn(E, F, D, generator=g),
              'down': torch.randn(E, D, F, generator=g)}
        hf = {'gate_up_proj': torch.cat([gg['gate'], gg['up']], 1).transpose(1, 2).contiguous(),
              'down_proj': gg['down'].clone()}
        lay = qh.pick_layout(hf, gg)
        self.assertEqual(lay, {'gate_up_proj': 'cat_gu_T', 'down_proj': 'id'})
        np.testing.assert_array_equal(qh.assemble(lay['gate_up_proj'], 'gate_up', gg).numpy(), hf['gate_up_proj'].numpy())
        with self.assertRaises(RuntimeError):
            qh.pick_layout({'down_proj': torch.randn(E, D, F, generator=g)}, gg)

    def test_healed_experts_build_weights_once_per_forward_and_train_the_multipliers(self):
        import qah_kl_heal as qh
        rng = np.random.default_rng(6)
        E, F, D = 2, 1, 256  # one 256-weight block per expert row

        class Experts(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_up_proj = torch.nn.Parameter(torch.empty(E, 2 * F, D))
                self.down_proj = torch.nn.Parameter(torch.empty(E, D, F))

            def forward(self, x):
                return sum(torch.relu(x @ self.gate_up_proj[e].t()).sum(-1, keepdim=True) @ self.down_proj[e].t()
                           for e in range(E))

        mod = Experts()
        builds = []
        st = qh.HealedExperts.install(mod, ['gate_up_proj', 'down_proj'], {'gate_up_proj': 'cat_gu', 'down_proj': 'id'}, 0)
        self.assertEqual(list(mod.parameters()), [])
        orig_build = type(mod)._heal_build
        type(mod)._heal_build = lambda self: builds.append(1) or orig_build(self)
        for k, shape in (('gate', (E, F, D)), ('up', (E, F, D)), ('down', (E, D, F))):
            n_blocks = int(np.prod(shape)) // 32
            st['raw'][k] = torch.from_numpy(_random_blocks(qh.Q8_0, n_blocks, rng))
            st['qtype'][k], st['shape'][k] = qh.Q8_0, shape
        st['dtype'] = torch.float32
        st['delta'] = {k: torch.zeros(int(np.prod(st['shape'][k])) // qh.QK, requires_grad=True) for k in qh.EXPERT_KINDS}
        out = mod(torch.randn(3, D))
        self.assertEqual(len(builds), 1)
        out.sum().backward()
        self.assertTrue(all(st['delta'][k].grad is not None and st['delta'][k].grad.abs().sum() > 0
                            for k in qh.EXPERT_KINDS))


def _has(*mods):
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in mods)


@unittest.skipUnless(HAS_TORCH and _has('transformers', 'accelerate', 'safetensors'),
                     'needs torch + transformers + accelerate (run under tools/venv)')
class QAHTinyQwen4Tests(unittest.TestCase):
    def test_real_qwen4_classes_train_in_bf16_and_fold(self):
        """check -> train -> fold on a random 2-layer Qwen4 (PLE, hyper-connections, both attention kinds) in bf16,
        the dtype the Colab run uses: the head once loaded as float32 and failed its matmul there, after 20+ minutes
        of setup and teacher logits (tools/qah_tiny.py builds the inputs)."""
        import qah_tiny
        import qah_kl_heal as qh
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            qah_tiny.build(out, n_chunk=6, n_ctx=32)
            res = qah_tiny.run(out, steps=2, dtype='bf16', batch=2, lr=1e-2)
            self.assertIn('best_val_kl', res)
            ck = torch.load(out / 'state.pt', map_location='cpu', weights_only=True)
            self.assertEqual(ck['step'], 2)
            self.assertTrue(any(float(d.abs().max()) > 0 for d in ck['delta'].values()))
            # the healed file is the student with each block scale moved by the best state's multiplier
            best = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)['delta']
            st, he = qh.expert_tensors(str(out / 'student.gguf')), qh.expert_tensors(str(out / 'healed.gguf'))
            raw = qh.tensor_raw(st[(0, 'gate')])[0]
            np.testing.assert_array_equal(qh.tensor_raw(he[(0, 'gate')])[0],
                                          qh.fold(raw, qh.Q8_0, best['0.gate'].float().numpy()))
            del st, he, raw
            gc.collect()  # GGUFReader memmaps hold the files open on Windows

    def test_self_teacher_scores_its_own_experts_at_zero_and_the_student_heals(self):
        """The 2026-12-06 run's teacher came from another engine, so Q8_0's own experts as the student still scored
        KL 0.155 and healing fitted the engine gap. With `teacher` (this tool's forward, Q8_0 experts) the same check
        must read ~0, and the scale-noised student must start above it and come down."""
        import qah_tiny
        import qah_kl_heal as qh
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            qah_tiny.build(out, n_chunk=6, n_ctx=32)
            res = qah_tiny.run_self(out, steps=3, dtype='bf16', batch=2, lr=3e-2, slim=True)
            self.assertEqual(sorted(res['dropped']), ['model.language_model.layers.1.mlp.experts.down_proj',
                                                      'model.language_model.layers.1.mlp.experts.gate_up_proj'])
            self.assertLess(res['sanity_val_kl'], 1e-4, res)
            self.assertGreater(res['student_val_kl'], 100 * max(res['sanity_val_kl'], 1e-6), res)
            self.assertLess(res['best_val_kl'], res['student_val_kl'], res)
            m = json.loads((out / 'self_topk' / 'part_000' / 'meta.json').read_text())
            self.assertEqual((m['n_chunk'], m['first'], m['rows']), (6, 4, 27))
            self.assertTrue((out / 'snaps' / 'snap_0002.pt').is_file())
            snap = torch.load(out / 'snaps' / 'snap_0002.pt', map_location='cpu', weights_only=True)
            self.assertEqual(snap['delta']['0.gate'].dtype, torch.float16)
            gc.collect()


if __name__ == '__main__':
    unittest.main()

"""Drive prebuilt cache (colab/prebuilt.py, lib_job.sh helpers): a stale or corrupt artifact is never restored."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'colab'))
import prebuilt as pb  # noqa: E402


class PrebuiltCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.drive, self.content = t / 'drive', t / 'content'
        self.drive.mkdir()
        self.content.mkdir()
        self.patches = [mock.patch.object(pb, 'DRIVE_ROOT', self.drive),
                        mock.patch.object(pb, 'CACHE', self.drive / 'qwen4_cache' / 'v1'),
                        mock.patch.object(pb, 'CONTENT', self.content),
                        mock.patch.object(pb, 'CHUNK', 1 << 20)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def _file(self, n=(3 << 20) + 123):
        f = self.content / 'm.bin'
        f.write_bytes(os.urandom(n))
        return f, hashlib.sha256(f.read_bytes()).hexdigest()

    def test_blob_roundtrip_is_chunk_verified(self):
        f, sha = self._file()
        self.assertEqual(pb.save_blob(f, 'm', sha)['event'], 'saved')
        self.assertEqual(len(pb.blob_meta(sha)['chunks']), 4)
        dst = self.content / 'out' / 'm.bin'
        self.assertEqual(pb.main(['fetch', str(dst), '--sha', sha, '--source', 'drive']), 0)
        self.assertEqual(dst.read_bytes(), f.read_bytes())
        self.assertEqual(pb.sidecar_sha(dst), sha)

    def test_corrupt_drive_blob_is_a_miss_and_retired(self):
        f, sha = self._file()
        pb.save_blob(f, 'm', sha)
        b = pb.blob_path(sha)
        data = bytearray(b.read_bytes())
        data[len(data) // 2] ^= 1
        b.write_bytes(bytes(data))
        dst = self.content / 'out' / 'm.bin'
        self.assertEqual(pb.main(['fetch', str(dst), '--sha', sha, '--source', 'drive']), 1)
        self.assertFalse(dst.exists())
        self.assertIsNone(pb.blob_meta(sha))  # retired, so the next save replaces it

    def test_wrong_sha_never_reaches_drive(self):
        f, _ = self._file()
        ev = pb.save_blob(f, 'm', '0' * 64)
        self.assertEqual(ev['event'], 'sha_mismatch')
        self.assertTrue(Path(str(f) + '.BAD').exists())
        self.assertEqual(list((pb.CACHE / 'blobs').glob('*')), [])

    def test_build_ref_roundtrip_and_other_key_misses(self):
        src = self.content / 'src'
        (src / 'build' / 'bin').mkdir(parents=True)
        (src / 'build' / 'bin' / 'llama-server').write_text('x')
        (src / 'build' / 'CMakeFiles').mkdir()
        (src / 'build' / 'CMakeFiles' / 'junk').write_text('j')
        (src / 'a.o').write_text('o')
        self.assertEqual(pb.main(['put', 'llama.cpp', 'k1', str(src), '--exclude', 'CMakeFiles', '--exclude', '*.o',
                                  '--sync', '--recipe', json.dumps({'archs': '86-real'})]), 0)
        dst = self.content / 'dst'
        self.assertEqual(pb.main(['get', 'llama.cpp', 'k1', str(dst)]), 0)
        got = sorted(p.relative_to(dst).as_posix() for p in dst.rglob('*') if p.is_file())
        self.assertEqual(got, ['.prebuilt.json', 'build/bin/llama-server'])
        self.assertEqual(pb.main(['get', 'llama.cpp', 'k2', str(self.content / 'dst2')]), 1)

    def test_fetch_reads_from_the_faster_measured_source(self):
        cache = pb.CACHE
        cache.mkdir(parents=True)
        rows = [{'source': 'drive', 'mb_per_s': 90}, {'source': 'hf', 'mb_per_s': 400}, {'source': 'hf', 'mb_per_s': 350}]
        (cache / 'speeds.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
        self.assertEqual(pb.faster_source(), 'hf')
        rows.append({'source': 'drive', 'mb_per_s': 900})
        rows.append({'source': 'drive', 'mb_per_s': 800})
        (cache / 'speeds.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
        self.assertEqual(pb.faster_source(), 'drive')


class JobsUseThePrebuiltCacheTest(unittest.TestCase):
    """Every lib_job.sh-era job gets llama.cpp, the Q8_0 and pinned pip deps through the cached helpers."""

    def test_no_job_builds_llama_cpp_or_downloads_q8_by_hand(self):
        bad = []
        for p in sorted((ROOT / 'colab').glob('job_*.sh')):
            text = p.read_text(encoding='utf-8')
            if 'source /content/lib_job.sh' not in text:
                continue
            if re.search(r'cmake\s+-S\s+/content/llama\.cpp|git -C /content/llama\.cpp fetch', text):
                bad.append(f'{p.name}: builds llama.cpp by hand; call llama_cpp_ensure (colab/lib_job.sh)')
            if re.search(r'hf download[^\n]*Q8_0', text):
                bad.append(f'{p.name}: downloads a Q8_0 by hand; use fetch_pinned / fetch_blob (colab/lib_job.sh)')
            if re.search(r'^\s*pip install -q "huggingface_hub==', text, re.M):
                bad.append(f'{p.name}: pip installs pinned deps by hand; use pip_ensure (colab/lib_job.sh)')
        self.assertEqual(bad, [])

    def test_pack_run_bundles_prebuilt(self):
        src = (ROOT / 'colab' / 'job.py').read_text(encoding='utf-8')
        self.assertIn("HERE / 'prebuilt.py'", src)


if __name__ == '__main__':
    unittest.main(verbosity=2)

"""tools/hw_predict.py: engine counter lines in, predicted time and bound out; two runs' counts compared."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import hw_predict  # noqa: E402

# the engine's own line (engine/src/poly/main.cpp prints it after DONE with STRATA_COUNTERS=1)
LINE = ('strata counters: {"event": "request", "prompt_tokens": 1000, "reused": 0, "read": 1000, "generated": 100, '
        '"prompt_ms": 500.0, "decode_ms": 2000.0, "drafts_offered": 50, "drafts_accepted": 40, "experts_vram": 1, '
        '"experts_cpu": 1, "wall_s": 2.6, "os_read_bytes": 0, "os_faults": 3, "phases": {'
        '"prefill": {"vram_read_dense": 2000000000, "flops_tc": 6000000000000, "rows": 1000, "calls": 1}, '
        '"decode": {"vram_read_dense": 100000000000, "host_read_cpu_experts": 70000000000, "syncs": 4000, '
        '"launches": 30000, "rows": 50, "calls": 50}, '
        '"verify": {"vram_read_dense": 50000000000, "rows": 100, "calls": 50}}}')


class HwPredict(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((ROOT / "tools/hw_specs/rtx3070_3900x.json").read_text(encoding="utf-8"))

    def test_reads_the_engine_line(self):
        ev = hw_predict.parse_counters("noise\n" + LINE + "\nstrata serve: x\n")
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["phases"]["decode"]["syncs"], 4000)

    def test_phase_time_and_bound(self):
        p = hw_predict.predict_event(hw_predict.parse_counters(LINE)[0], self.spec)
        h = hw_predict.hw(self.spec)
        dec = p["phases"]["decode"]
        # 70 GB through the RAM dwarfs everything else in decode: the DDR4 is its bound
        self.assertEqual(dec["bound"], "DDR4 (CPU experts)")
        want = max(100e9 / (h["vram_gbs"] * 1e9), 30000 * h["launch_s"]) + 4000 * h["sync_s"] + 70e9 / (h["ram_gbs"] * 1e9)
        self.assertAlmostEqual(dec["s"], want, places=3)
        self.assertEqual(p["phases"]["prefill"]["bound"], "VRAM/compute (dense)")
        self.assertEqual(p["per_token"]["decode"]["accepted_per_verify_step"], 0.8)

    def test_every_spec_has_what_the_model_needs(self):
        for f in (ROOT / "tools/hw_specs").glob("*.json"):
            h = hw_predict.hw(json.loads(f.read_text(encoding="utf-8")))
            self.assertTrue(all(v >= 0 for v in h.values()), f.name)

    def test_match_flags_different_work(self):
        a = hw_predict.parse_counters(LINE)
        b = json.loads(json.dumps(a))
        self.assertTrue(hw_predict.match(a, b)["same_within_tol"])
        b[0]["phases"]["decode"]["host_read_cpu_experts"] = 72_000_000_000
        r = hw_predict.match(a, b)
        self.assertFalse(r["same_within_tol"])
        self.assertEqual(r["differs"][0]["field"], "host_read_cpu_experts")


if __name__ == "__main__":
    unittest.main()

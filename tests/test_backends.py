# -*- coding: utf-8 -*-
"""Tests for the optional backend adapters and the RTKLIB CSV contract."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
import sys

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from beidou_ics import backends, detector, gnss


def _installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class BackendTests(unittest.TestCase):
    def test_rule_layer_rejects_unknown_backend(self):
        with self.assertRaises(ValueError):
            detector.rule_layer(
                np.zeros(3, dtype=bool),
                np.zeros(3, dtype=bool),
                np.zeros(3, dtype=bool),
                backend="unknown",
            )

    @unittest.skipUnless(_installed("nonconform"), "nonconform is not installed")
    def test_nonconform_pvalues_match_reference(self):
        rng = np.random.default_rng(7)
        cal = rng.normal(size=300)
        test = np.concatenate([rng.normal(size=40), rng.normal(2.5, 0.8, size=20)])
        got = backends.nonconform_pvalues(cal, test, alpha=0.10, seed=42)
        want = detector.conformal_pvalues(cal, test)
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12)

    @unittest.skipUnless(_installed("rtamt"), "rtamt is not installed")
    def test_rtamt_rule_layer_matches_reference(self):
        rng = np.random.default_rng(11)
        n = 240
        fused = rng.random(n) < 0.12
        beh = rng.random(n) < 0.20
        tim = rng.random(n) < 0.18
        ref_level, ref_stats = detector.rule_layer(fused, beh, tim)
        got_level, got_stats = detector.rule_layer(fused, beh, tim, backend="rtamt")
        np.testing.assert_array_equal(got_level, ref_level)
        self.assertEqual(got_stats, ref_stats)

    @unittest.skipUnless(_installed("rtamt"), "rtamt is not installed")
    def test_rtamt_rule_layer_start_boundary(self):
        # A true run at the beginning must not become L2 before k samples.
        fused = np.array([True, True, True, False, True, True, True], dtype=bool)
        beh = np.zeros_like(fused)
        tim = np.zeros_like(fused)
        ref_level, _ = detector.rule_layer(fused, beh, tim)
        got_level, _ = detector.rule_layer(fused, beh, tim, backend="rtamt")
        np.testing.assert_array_equal(got_level, ref_level)
        self.assertEqual(int(ref_level[0]), 1)
        self.assertEqual(int(ref_level[1]), 1)
        self.assertEqual(int(ref_level[2]), 2)

    def test_rtklib_csv_loader_and_features(self):
        sample = ROOT / "examples" / "rtklib_timing_sample.csv"
        time_s, clk, cn0, pr = gnss.load_rtklib_timing_csv(sample)
        self.assertEqual(time_s.size, 12)
        self.assertTrue(np.all(np.diff(time_s) > 0))
        features = gnss.build_rtklib_timing_features(
            sample, train_idx=range(8), base_std=(0.20, 0.50, 0.30)
        )
        self.assertEqual(features.shape, (12, 6))
        self.assertTrue(np.isfinite(features).all())

    def test_rtklib_csv_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("time,clk_bias\n0,0.1\n1,0.2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                gnss.load_rtklib_timing_csv(path)


if __name__ == "__main__":
    unittest.main()

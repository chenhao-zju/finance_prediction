"""Exercise the monthly transition and paired archives without GPU or market data."""

import hashlib
import json
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from online import Moments, maturity, start, following
from ablation import report


class Updates(unittest.TestCase):
    def test_maturity(self):
        k = np.array([64 * start("2021-02-28T23:29")])
        boundary = start("2021-03")
        self.assertTrue(
            maturity(k, np.array([0.1]), np.array([boundary - 1]), "2021-02").all()
        )
        for bad in (boundary, boundary + 1, k[0] // 64):
            with self.assertRaises(ValueError):
                maturity(k, np.array([0.1]), np.array([bad]), "2021-02")
        self.assertEqual(following("2021-12"), "2022-01")

    def test_initial_state_and_rolling_windows(self):
        stub = types.ModuleType("join")
        stub.np = np
        with patch.dict(sys.modules, join=stub):
            more = runpy.run_path(
                str(ROOT / "runtime/tmp/qrestore18_locked_a/selection.py")
            )["more"]
        state = Moments(ROOT / "checkpoints/online.npz")
        with np.load(ROOT / "checkpoints/deploy_state.npz") as ref:
            for value, key in zip(state.fit(more), ["W", "crossW"]):
                np.testing.assert_allclose(value, ref[key], rtol=1e-9, atol=1e-11)
        total = state.total.copy()
        six, cross = np.eye(291), np.eye(14)
        with self.assertRaises(ValueError):
            state.advance("2021-03", six, cross)
        for i in range(1, 8):
            state.advance(state.next, six * i, cross * i)
        np.testing.assert_allclose(sum(state.recent), 27 * six)
        np.testing.assert_allclose(sum(state.cross), 18 * cross)
        np.testing.assert_allclose(state.total, total + 28 * six)
        with self.assertRaises(ValueError):
            state.advance("2021-08", six, cross)

    def test_paired_archives(self):
        folder = ROOT / "results"
        moments = json.loads((folder / "monthly_moments.json").read_text())
        with np.load(folder / "frozen_monthly.npz") as left, np.load(
            folder / "predictions.npz"
        ) as right:
            for name in ("timestamp_minute", "symbol_id", "symbols"):
                np.testing.assert_array_equal(left[name], right[name])
            k = left["timestamp_minute"] * 64 + left["symbol_id"]
            a, b = left["prediction"], right["prediction"]
            self.assertEqual(len(k), len(a))
            self.assertEqual(len(a), len(b))
            self.assertTrue(np.isfinite(a).all())
            i = 0
            for m in sorted(moments):
                row = moments[m]
                j = i + row["rows"]
                self.assertEqual(
                    hashlib.sha256(k[i:j].astype("i8").tobytes()).hexdigest(),
                    row["keys"],
                )
                self.assertEqual(
                    hashlib.sha256(a[i:j].tobytes()).hexdigest(), row["frozen_hash"]
                )
                if not i:
                    np.testing.assert_array_equal(a[:j], b[:j])
                i = j
            self.assertEqual(i, len(k))
        result = report(moments)
        self.assertAlmostEqual(result["pooled"]["delta_ic"], 0.00695470315, places=10)
        self.assertEqual(result["improved"], 31)
        self.assertLess(result["year"]["2021"]["delta_ic"], 0)

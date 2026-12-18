"""Small, offline checks. No market files, CUDA, or access to the original server required."""

from pathlib import Path
import sys
import unittest
import tempfile
import numpy as np
import json
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import predict

spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts/test.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def span(start, n):
    return predict.minute(start) + np.arange(n)


class Contract(unittest.TestCase):
    def test_short_and_long_break(self):
        t = np.r_[
            span("2021-01-04T10:00", 15),
            span("2021-01-04T10:30", 16),
            span("2021-01-04T21:00", 32),
        ]
        c = 1 + np.arange(len(t)) / 100.0
        y, b, m = ev.targets(t, c)
        self.assertEqual((b, m), (60, 0))
        self.assertAlmostEqual(y[0], 0.30)
        self.assertTrue(np.isnan(y[1:31]).all())
        self.assertAlmostEqual(y[31], c[61] / c[31] - 1)

    def test_midnight_is_not_a_break(self):
        y, b, m = ev.targets(span("2021-01-04T23:53", 31), np.ones(31))
        self.assertEqual((y[0], b, m), (0, 30, 0))

    def test_missing_close(self):
        c = np.ones(64)
        c[31] = np.nan
        y, b, m = ev.targets(span("2021-01-04T09:00", 64), c)
        self.assertEqual((b, m), (30, 2))
        self.assertTrue(np.isnan(y[[1, 31]]).all())

    def test_zero_kept_and_nan_only_mask(self):
        q = ev.metrics(np.array([0.0, 1.0, 100.0]), np.array([1.0, 2.0, np.nan]))
        self.assertEqual(q["valid"], 2)
        self.assertAlmostEqual(q["ic"], 2 / np.sqrt(5))
        self.assertEqual(q["zero_rate"], 0.5)
        self.assertIsNone(ev.metrics(np.ones(1), np.array([np.nan]))["ic"])

    def test_end_is_inclusive(self):
        a, b = predict.bounds("2021-01-01", "2021-01-01")
        self.assertEqual(b - a, 1440)
        a, b = predict.bounds("2021-01-01T09:00", "2021-01-01T09:00")
        self.assertEqual(b - a, 1)

    def test_archive_and_universe(self):
        f = ROOT / "results/predictions.npz"
        self.assertEqual(
            predict.sha(f), (ROOT / "results/predictions.sha256").read_text().strip()
        )
        with np.load(f) as z:
            self.assertEqual(len(z["prediction"]), 11571174)
            self.assertEqual(z["symbols"].tolist(), predict.NAMES)
            self.assertEqual(len(predict.NAMES), 51)
            self.assertTrue(np.isfinite(z["prediction"]).all())
            self.assertTrue(
                (np.diff(z["timestamp_minute"] * 64 + z["symbol_id"]) > 0).all()
            )
            self.assertEqual(z["timestamp_minute"][-1], predict.LAST)

    def test_complete_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            for name in predict.NAMES:
                (raw / (name + ".csv")).write_text(
                    "Time,Close\n2021-03-01 09:00:00.753,1\n"
                )
            lo = predict.minute("2021-03-01T09:00")
            for n in [51, 50]:
                f = raw / (str(n) + ".npz")
                np.savez(
                    f,
                    timestamp_minute=np.full(n, lo),
                    symbol_id=np.arange(n),
                    symbols=predict.NAMES,
                    prediction=np.ones(n),
                )
                if n == 51:
                    self.assertEqual(ev.score(f, raw, lo, lo + 1)["boundary"], 51)
                else:
                    with self.assertRaises(ValueError):
                        ev.score(f, raw, lo, lo + 1)


if __name__ == "__main__":
    unittest.main()

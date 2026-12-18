"""Historical paired IC and a descriptive circular month-block bootstrap."""

import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def ic(x):
    return x[..., :2] / np.sqrt(x[..., 2:4] * x[..., 4:5])


def report(data):
    months = sorted(data)
    if months != list(
        np.arange("2018-01", "2021-03", dtype="datetime64[M]").astype(str)
    ):
        raise ValueError("Expected all 38 published months in chronological order")
    rows = [data[m] for m in months]
    stats = np.array([r["dot"] + r["energy"] + [r["target"]] for r in rows])
    counts = np.array([[r["rows"], r["valid"]] for r in rows])

    def aggregate(indices):
        a, b = ic(stats[indices].sum(0))
        n, v = counts[indices].sum(0)
        return dict(rows=int(n), valid=int(v), frozen=a, online=b, delta_ic=b - a)

    monthly = {m: aggregate([i]) for i, m in enumerate(months)}
    annual = {
        yr: aggregate([i for i, m in enumerate(months) if m.startswith(yr)])
        for yr in sorted({m[:4] for m in months})
    }
    # Both arms use the same months in the same order. Pool dot products, not ICs.
    n = len(months)
    starts = np.random.default_rng(2017).integers(0, n, size=(10000, (n + 2) // 3))
    idx = ((starts[..., None] + np.arange(3)) % n).reshape(len(starts), -1)[:, :n]
    boot = ic(stats[idx].sum(1))
    interval = np.quantile(boot[:, 1] - boot[:, 0], [0.025, 0.975])
    d = np.array([r["delta_ic"] for r in monthly.values()])
    pooled = aggregate(slice(None))
    return dict(
        pooled=pooled,
        relative_ic=pooled["delta_ic"] / pooled["frozen"],
        after_first_update=aggregate(slice(1, None)),
        improved=int(sum(d > 0)),
        tied=int(sum(d == 0)),
        worse=int(sum(d < 0)),
        bootstrap=dict(
            method="circular paired months",
            block=3,
            replicates=len(starts),
            seed=2017,
            delta_ic_percentile_95=interval.tolist(),
        ),
        year=annual,
        month=monthly,
    )


def verify_raw(directory, result):
    from test import score
    from predict import bounds

    shared = {}
    for arm, file in [("frozen", "frozen_monthly.npz"), ("online", "predictions.npz")]:
        metrics = score(
            ROOT / "results" / file,
            directory,
            *bounds("2018-01-01", "2021-02-02T02:29"),
            shared,
        )["results"]
        for m, row in result["month"].items():
            got = metrics["month"][m]
            if (got["rows"], got["valid"]) != (row["rows"], row["valid"]):
                raise ValueError(f"{m} coverage mismatch")
            np.testing.assert_allclose(
                got["ic"], row[arm], rtol=0, atol=1e-9, err_msg=m + " " + arm
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        help="Also reconstruct labels and verify both released archives",
    )
    args = parser.parse_args()
    result = report(json.loads((ROOT / "results/monthly_moments.json").read_text()))
    if args.raw:
        verify_raw(args.raw, result)
    print(json.dumps(result, indent=2, allow_nan=False))

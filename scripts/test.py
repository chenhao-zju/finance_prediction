"""Lock forecasts, check every raw key, then score once. No training or selection."""

import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from predict import bounds, options, generate, NAMES, sha, LAST


def targets(times, close):
    """The contract calendar chains short breaks and resets at day/night transitions."""
    t = np.asarray(times, dtype=np.int64)
    c = np.asarray(close, dtype=np.float64)
    if not (len(t) == len(c) and np.all(np.diff(t) > 0)):
        raise ValueError("Duplicate or unordered minutes")
    segment = (t - 360) // 720
    indices = np.flatnonzero(segment[30:] == segment[:-30])
    y = np.full(len(t), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        y[indices] = c[indices + 30] / c[indices] - 1.0
    if np.isinf(y).any():
        raise ValueError("Infinite target. Check raw prices.")
    return y, len(t) - len(indices), int(np.isnan(y[indices]).sum())


def metrics(a, y):
    take = ~np.isnan(y)
    n = int(take.sum())
    a = np.asarray(a[take], dtype=np.float64)
    y = y[take]
    row = dict(rows=len(take), valid=n)
    if not n:
        return dict(
            row, ic=None, mse=None, r2=None, mae=None, zero_rate=None, sign_match=None
        )
    denom = math.sqrt(float((a @ a) * (y @ y)))
    mse = float(np.mean((a - y) ** 2))
    var = float(y.var())
    return dict(
        row,
        ic=float(a @ y) / denom if denom else None,
        mse=mse,
        r2=1 - mse / var if var else None,
        mae=float(abs(a - y).mean()),
        zero_rate=float((a == 0).mean()),
        sign_match=float(np.mean(np.sign(a) == np.sign(y))),
    )


def plot(months, file):
    points = [(m, v["ic"]) for m, v in months.items() if v["ic"] is not None]
    if not points:
        return
    low = min([0] + [v for _, v in points])
    high = max([0.01] + [v for _, v in points])
    X = lambda i: 80 + 840 * i / max(1, len(points) - 1)
    Y = lambda v: 268 - 212 * (v - low) / (high - low)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 325" font-family="sans-serif" font-size="13" fill="#163548">',
        '<rect width="980" height="325" fill="white"/>',
        '<text x="28" y="27" font-size="19">Monthly pooled IC</text>',
    ]
    for v in np.linspace(low, high, 5):
        svg.append(
            f'<text x="12" y="{Y(v)+4}">{v:.4f}</text><path d="M80 {Y(v)} H930" stroke="#d3e4e8"/>'
        )
    xy = " ".join(f"{X(i)},{Y(v)}" for i, (_, v) in enumerate(points))
    svg.append(
        f'<polyline fill="none" stroke="#007565" stroke-width="2" points="{xy}"/>'
    )
    for i, (m, v) in enumerate(points):
        svg.append(
            f'<circle cx="{X(i)}" cy="{Y(v)}" r="3" fill="#007565"><title>{m} {v:.8f}</title></circle>'
        )
        if i % max(1, math.ceil(len(points) / 10)) == 0:
            svg.append(f'<text text-anchor="middle" x="{X(i)}" y="296">{m}</text>')
    file.write_text("\n".join(svg + ["</svg>"]))


def score(path, raw, lo, hi):
    before = sha(path)
    with np.load(path, allow_pickle=False) as z:
        if z["symbols"].tolist() != NAMES:
            raise ValueError("Symbol universe/order mismatch")
        t = z["timestamp_minute"].astype("i8")
        sid = z["symbol_id"].astype("i8")
        p = z["prediction"]
    if not (
        len(t) == len(sid) == len(p)
        and len(t)
        and np.isfinite(p).all()
        and (np.diff(t * 64 + sid) > 0).all()
        and (sid >= 0).all()
        and (sid < 51).all()
        and lo <= t[0] <= t[-1] < hi
    ):
        raise ValueError("Invalid rows or date bounds")
    y = np.full(len(t), np.nan)
    counts = {}
    boundary = missing = 0
    for i, name in enumerate(NAMES):
        d = pd.read_csv(
            raw / (name + ".csv"),
            usecols=["Time", "Close"],
            float_precision="round_trip",
        )
        tm = d.Time.str[:16].to_numpy("datetime64[m]").astype("i8")
        mask = (tm >= lo) & (tm < hi)
        index = np.flatnonzero(sid == i)
        if not np.array_equal(t[index], tm[mask]):
            raise ValueError(
                f"Coverage mismatch for {name}. Every raw minute needs one prediction."
            )
        y[index], b, m = targets(tm[mask], d.Close.to_numpy(float)[mask])
        counts[name] = len(index)
        boundary += b
        missing += m
    if sha(path) != before:
        raise ValueError("Forecasts changed during scoring")

    def group(unit):
        periods = t.astype("datetime64[m]").astype("datetime64[" + unit + "]")
        return {
            str(m): metrics(p[periods == m], y[periods == m])
            for m in np.unique(periods)
        }

    pooled = metrics(p, y)
    months = group("M")
    v = np.array([a["ic"] for a in months.values() if a["ic"] is not None])
    pooled.update(
        monthly_mean=float(v.mean()) if len(v) else None,
        monthly_std=float(v.std()) if len(v) else None,
        icir=float(v.mean() / v.std()) if len(v) > 1 and v.std() > 0 else None,
    )
    return dict(
        sha256=before,
        boundary=boundary,
        missing=missing,
        counts=counts,
        results=dict(year=group("Y"), month=months, pooled=pooled),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    parser.add_argument(
        "--predictions", type=Path, help="Only score this previously issued file"
    )
    args = parser.parse_args()
    lo, hi = bounds(args.start, args.end)
    if not args.raw:
        parser.error("--raw is required for scoring")
    if args.predictions and (args.head or args.archive):
        parser.error("Use a single prediction source")
    directory = args.out
    directory.mkdir(parents=True, exist_ok=False)
    f = args.predictions
    if not f:
        args.out = directory / "predictions.npz"
        generate(args)
        f = args.out
    report = score(f, args.raw, lo, hi)
    report.update(
        start=args.start,
        end=args.end,
        first_source=(
            "saved"
            if args.predictions
            else ("archive" if args.archive else "chronological")
        ),
    )
    (directory / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    plot(report["results"]["month"], directory / "monthly_ic.svg")
    for key, row in list(report["results"]["year"].items()) + [
        ("pooled", report["results"]["pooled"])
    ]:
        print(key, row)


if __name__ == "__main__":
    main()

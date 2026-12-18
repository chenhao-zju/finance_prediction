"""Lock forecasts, check every raw key, then score once. No test-score selection."""

import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from predict import bounds, options, generate, NAMES, sha, minute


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


def score(path, raw, lo, hi, paired=None):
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
    if paired:
        if not (np.array_equal(t, paired["t"]) and np.array_equal(sid, paired["sid"])):
            raise ValueError("Both arms must use identical keys")
        y, counts = paired["y"], paired["counts"]
        boundary, missing = paired["boundary"], paired["missing"]
    else:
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
        if paired is not None:
            paired.update(
                t=t, sid=sid, y=y, counts=counts, boundary=boundary, missing=missing
            )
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
        first=str(np.datetime64(int(t[0]), "m")),
        last=str(np.datetime64(int(t[-1]), "m")),
        after_first_update=metrics(
            p[t >= minute("2021-03-01")], y[t >= minute("2021-03-01")]
        ),
        boundary=boundary,
        missing=missing,
        counts=counts,
        results=dict(year=group("Y"), month=months, pooled=pooled),
    )


def comparison(frozen, online):
    def delta(a, b):
        if (a["rows"], a["valid"]) != (b["rows"], b["valid"]):
            raise ValueError("Unmatched evaluation sets")
        inc = None if a["ic"] is None or b["ic"] is None else b["ic"] - a["ic"]
        return dict(
            rows=a["rows"],
            valid=a["valid"],
            frozen=a["ic"],
            online=b["ic"],
            delta_ic=inc,
        )

    left, right = frozen["results"], online["results"]
    result = dict(
        first=online["first"],
        last=online["last"],
        pooled=delta(left["pooled"], right["pooled"]),
        after_first_update=delta(
            frozen["after_first_update"], online["after_first_update"]
        ),
    )
    for period in ["year", "month"]:
        result[period] = {
            m: delta(a, right[period][m]) for m, a in left[period].items()
        }
    wins = [
        x["delta_ic"]
        for m, x in result["month"].items()
        if m >= "2021-03" and x["delta_ic"] is not None
    ]
    result.update(months_after_update=len(wins), improved=sum(v > 0 for v in wins))
    return result


def compare(args, lo, hi):
    paths = generate(args, paired=True)
    shared = {}
    reports = {}
    for n, path in paths.items():
        report = score(path, args.raw, lo, hi, shared)
        report.update(start=args.start, end=args.end, mode=n)
        reports[n] = report
        (path.parent / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        plot(report["results"]["month"], path.parent / "monthly_ic.svg")
    diff = comparison(**reports)
    (args.out / "comparison.json").write_text(
        json.dumps(diff, indent=2, allow_nan=False)
    )
    print("Paired IC", diff["pooled"], "after first update", diff["after_first_update"])
    if not diff["months_after_update"]:
        print("No scorable March 2021 or later observations. Online effect unmeasured.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser, testing=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    parser.add_argument(
        "--predictions", type=Path, help="Only score this previously issued file"
    )
    args = parser.parse_args()
    lo, hi = bounds(args.start, args.end)
    if not args.raw:
        parser.error("--raw is required for scoring")
    if args.mode != "frozen" and (
        args.archive or args.predictions or hi <= minute("2021-02-01")
    ):
        parser.error(
            "Use --mode online/compare with raw data from February 2021 onward"
        )
    if args.predictions and (args.head or args.archive):
        parser.error("Use a single prediction source")
    directory = args.out
    directory.mkdir(parents=True, exist_ok=False)
    if args.mode == "compare":
        return compare(args, lo, hi)
    f = args.predictions
    if not f:
        args.out = directory / "predictions.npz"
        generate(args)
        f = args.out
    report = score(f, args.raw, lo, hi)
    report.update(
        start=args.start,
        end=args.end,
        mode=args.mode if not args.predictions and not args.archive else None,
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

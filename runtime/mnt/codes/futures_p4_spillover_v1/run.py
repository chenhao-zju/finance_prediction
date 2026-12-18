"""Paired Ridge replay of lagged directed futures spillovers."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 15)
LOOKBACK_MINUTES = 730 * 1440
RIDGE = 0.05
GROUPS = tuple(set(g.split()) for g in (
    'RB HC I J JM ZC SF SM', 'SC FU BU TA MA PP L V EG RU NR EB SA UR',
    'CU AL ZN PB NI SN SS', 'AU AG', 'A B M Y P OI RM RR',
    'C CS JD AP CJ CF CY SR SP FG FB',
))


def minute(value):
    return pd.Timestamp(value).value // 60_000_000_000


def load_symbol(path, stop):
    frame = pd.read_csv(path, usecols=['Time', 'Close'])
    parse_options = {'format': 'mixed'} if int(pd.__version__.split('.')[0]) >= 2 else {}
    dates = pd.to_datetime(frame.Time, **parse_options)
    t = dates.dt.floor('min').astype('int64').to_numpy() // 60_000_000_000
    if len(t) == 0 or not (np.diff(t) > 0).all():
        raise ValueError(f'Unsorted, duplicate, or empty minute series: {path}')
    keep = t < stop
    return make_series(t[keep], frame.Close.to_numpy(dtype=np.float64)[keep])


def make_series(t, price):
    tod = t % 1440
    night = (tod >= 1080) | (tod < 480)
    block = np.where(night, ((t - 720) // 1440) * 2 + 1, (t // 1440) * 2)
    valid = np.isfinite(price) & (price > 0)
    ret = np.full((len(t), len(HORIZONS)), np.nan, dtype=np.float32)
    for j, lag in enumerate(HORIZONS):
        past = t.searchsorted(t - lag)
        use = (t[past] == t - lag) & (block[past] == block) & valid[past] & valid
        ret[use, j] = price[use] / price[past[use]] - 1
    label = np.full(len(t), np.nan, dtype=np.float32)
    end = np.full(len(t), -1, dtype=np.int64)
    rows = np.flatnonzero((block[:-30] == block[30:]) & valid[:-30] & valid[30:])
    label[rows] = price[rows + 30] / price[rows] - 1
    end[rows] = t[rows + 30]
    return t, ret, label, end


def make_panel(series):
    clock = np.unique(np.concatenate([series_t for series_t, *_ in series]))
    panel = np.full((len(clock), len(series), len(HORIZONS)), np.nan, dtype=np.float32)
    for i, (series_t, ret, *_ ) in enumerate(series):
        panel[clock.searchsorted(series_t), i] = ret
    return clock, panel


def design(t, own_ret, sid, symbols, clock, panel):
    # Peer returns end at exactly t-1. Missing values carry a separate mask.
    prev = np.minimum(clock.searchsorted(t - 1), len(clock) - 1)
    peer = panel[prev]
    peer[clock[prev] != t - 1] = np.nan
    peer[:, sid] = np.nan
    columns = [np.nan_to_num(own_ret), np.isfinite(own_ret)]
    sector = next((g for g in GROUPS if symbols[sid] in g), set())
    for ids in (np.arange(len(symbols)) != sid, [s in sector for s in symbols]):
        group = peer[:, ids]
        count = np.isfinite(group).sum(axis=1)
        mean = np.divide(np.nansum(group, axis=1), count, out=np.zeros(count.shape), where=count > 0)
        columns.extend((mean, np.log1p(count)))
    control = np.column_stack(columns).astype(np.float32)
    full = np.column_stack((*columns, np.nan_to_num(peer).reshape(len(t), -1),
                            np.isfinite(peer).reshape(len(t), -1))).astype(np.float32)
    return control, full


def fit_predict(x, y, future):
    if len(y) < 1000:
        return np.zeros(len(future))
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(x.std(axis=0, dtype=np.float64), 1e-8).astype(np.float32)
    ym = y.mean(dtype=np.float64)
    gram = np.zeros((x.shape[1], x.shape[1]), np.float64)
    response = np.zeros(x.shape[1], np.float64)
    for left in range(0, len(y), 8192):
        index = slice(left, left + 8192)
        train = np.clip((x[index] - mean) / scale, -12, 12)
        gram += train.T @ train
        response += train.T @ (y[index] - ym)
    beta = np.linalg.solve(gram / len(y) + RIDGE * np.eye(x.shape[1]), response / len(y))
    return ym + np.clip((future - mean) / scale, -12, 12) @ beta


def score(a, y):
    valid = np.isfinite(y)
    a, y = a[valid].astype(np.float64), y[valid].astype(np.float64)
    aa, ay, yy = a @ a, a @ y, y @ y
    return dict(n=len(y), aa=float(aa), ay=float(ay), yy=float(yy),
                ic=float(ay / np.sqrt(aa * yy)) if aa > 0 and yy > 0 else None)


def annual_prediction(year, symbols, series, clock, panel):
    rows = []
    cutoffs = [minute(f'{year}-{month:02d}-01') for month in (1, 4, 7, 10)]
    year_end = minute(f'{year + 1}-01-01')
    for cutoff, stop in zip(cutoffs, cutoffs[1:] + [year_end]):
        for sid, (t, ret, label, end) in enumerate(series):
            left, middle, right = t.searchsorted([cutoff - LOOKBACK_MINUTES, cutoff, stop])
            if middle == right:
                continue
            train = np.flatnonzero(np.isfinite(label[left:middle]) & (end[left:middle] < cutoff)) + left
            test = np.arange(middle, right)
            idx = np.r_[train, test]
            x0, x1 = design(t[idx], ret[idx], sid, symbols, clock, panel)
            n = len(train)
            pred0 = fit_predict(x0[:n], label[train], x0[n:])
            pred1 = fit_predict(x1[:n], label[train], x1[n:])
            assert np.isfinite(pred0).all() and np.isfinite(pred1).all()
            y = np.where(end[test] < year_end, label[test], np.nan)
            rows.append((t[test] * 64 + sid, y, pred0, pred1))
    keys, labels, control, directed = (np.concatenate(col) for col in zip(*rows))
    order = np.argsort(keys)
    keys = keys[order]
    assert (np.diff(keys) > 0).all()
    return keys, labels[order], control[order], directed[order]


def aligned_baseline(archive, year, symbols, keys):
    reference = []
    predictions = []
    for name in sorted(archive.namelist()):
        if not (name.startswith(f'{year}-') and name.endswith('.npz')):
            continue
        with np.load(io.BytesIO(archive.read(name))) as part:
            np.testing.assert_array_equal(part['symbols'], symbols)
            reference.append(part['timestamp_minute'].astype(np.int64) * 64 + part['symbol_id'])
            predictions.append(part['quarterly_equal'])
    if not reference:
        return None
    reference = np.concatenate(reference)
    order = np.argsort(reference)
    np.testing.assert_array_equal(keys, reference[order])
    return np.concatenate(predictions)[order]


def development_baseline(root, year, symbols, keys):
    path = root / str(year) / 'quarter_adapter.npz'
    with np.load(path) as part:
        np.testing.assert_array_equal(part['symbols'], symbols)
        reference = part['timestamp_minute'].astype(np.int64) * 64 + part['symbol_id']
        order = np.argsort(reference)
        np.testing.assert_array_equal(keys, reference[order])
        return part['baseline'][order]


def diagnostics(base, full, y):
    mask = np.isfinite(y)
    a, b, y = base[mask].astype(np.float64), full[mask].astype(np.float64), y[mask].astype(np.float64)
    aa = a @ a
    if aa <= 0 or y @ y <= 0:
        return {}
    residual = b - ((a @ b) / aa) * a
    orthogonal = score(residual, y)['ic'] or 0.
    baseline = score(a, y)['ic']
    return {'orthogonal_ic': orthogonal, 'two_direction_oracle_ic': float(np.hypot(baseline, orthogonal)),
            'orthogonal_ic_required': float(np.sqrt(max(0., 0.1**2 - baseline**2)))}


def evaluate(year, symbols, series, clock, panel, archive, dev_dir):
    keys, y, control, directed = annual_prediction(year, symbols, series, clock, panel)
    if year < 2018:
        base = development_baseline(dev_dir, year, symbols, keys) if dev_dir is not None else None
    else:
        base = aligned_baseline(archive, year, symbols, keys)
        if base is None:
            raise ValueError(f'No archived baseline for {year}')
    if base is None:
        return dict(rows=len(keys), control=score(control, y), directed=score(directed, y))
    control_blend = (base + control) / 2
    directed_blend = (base + directed) / 2
    moments = dict(rows=len(keys), control=score(control, y), directed=score(directed, y),
                   baseline=score(base, y), control_blend=score(control_blend, y),
                   directed_blend=score(directed_blend, y), diagnostic=diagnostics(base, directed, y))
    expected = {2018: (3419412, 2918841, 0.066899365), 2019: (3852582, 3259107, 0.062203369),
                2020: (3915511, 3305493, 0.062840838), 2021: (383669, 319785, 0.057503399)}
    if year in expected:
        rows, scored, baseline_ic = expected[year]
        assert (moments['rows'], moments['baseline']['n']) == (rows, scored), moments
        np.testing.assert_allclose(moments['baseline']['ic'], baseline_ic, atol=2e-7, rtol=0)
    t = keys // 64
    monthly = {}
    for month in range(1, 13):
        start = minute(f'{year}-{month:02d}-01')
        stop = minute(pd.Timestamp(f'{year}-{month:02d}-01') + pd.offsets.MonthBegin())
        left, right = t.searchsorted([start, stop])
        if left < right:
            section = slice(left, right)
            monthly[f'{year}-{month:02d}'] = score(directed_blend[section], y[section])
    moments['monthly_directed_blend'] = monthly
    return moments


def development_gate(folds):
    differences = [row['directed_blend']['ic'] - row['baseline']['ic'] for row in folds]
    matched = [row['directed_blend']['ic'] - row['control_blend']['ic'] for row in folds]
    return dict(passed=bool(min(differences) > 0 and min(matched) > 0 and np.mean(differences) >= 0.003),
                quarterly_increment=differences, matched_increment=matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('baseline_zip', type=Path)
    parser.add_argument('dev_baseline_dir', type=Path, help='P3 folder holding annual quarter_adapter NPZs')
    parser.add_argument('result', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--replay-target', action='store_true')
    modes.add_argument('--diagnostic-replay', action='store_true',
                       help='Score fixed target forecasts without promoting them')
    args = parser.parse_args()
    result = {'development': {}, 'target': {}, 'diagnostic_replay': args.diagnostic_replay}
    dev_dir = args.dev_baseline_dir
    if args.diagnostic_replay and not all((dev_dir / str(y) / 'quarter_adapter.npz').is_file()
                                          for y in (2016, 2017)):
        dev_dir = None
    with ZipFile(args.baseline_zip) as archive:
        example = next(n for n in sorted(archive.namelist()) if n.endswith('.npz'))
        with np.load(io.BytesIO(archive.read(example))) as part:
            symbols = part['symbols'].tolist()
        if len(symbols) != 51 or len(set(symbols)) != 51:
            raise ValueError('Expected the existing 51-product research panel')
        stop = minute('2022-01-01' if (args.replay_target or args.diagnostic_replay) else '2018-01-01')
        series = [load_symbol(args.raw / f'{symbol}.csv', stop) for symbol in symbols]
        clock, panel = make_panel(series)
        for year in (2016, 2017):
            row = evaluate(year, symbols, series, clock, panel, archive, dev_dir)
            result['development'][year] = row
            print(json.dumps({year: row}), flush=True)
        result['gate'] = (development_gate(result['development'].values()) if dev_dir is not None
                          else {'passed': False, 'reason': 'Development baseline predictions unavailable'})
        args.result.write_text(json.dumps(result, indent=2) + '\n')
        if args.diagnostic_replay or (args.replay_target and result['gate']['passed']):
            for year in (2018, 2019, 2020, 2021):
                row = evaluate(year, symbols, series, clock, panel, archive, dev_dir)
                result['target'][year] = row
                print(json.dumps({year: row}), flush=True)
                args.result.write_text(json.dumps(result, indent=2) + '\n')
            pooled = {}
            for field in ('baseline', 'control_blend', 'directed_blend'):
                rows = [row[field] for row in result['target'].values()]
                total = {key: sum(row[key] for row in rows) for key in ('n', 'aa', 'ay', 'yy')}
                pooled[field] = dict(total, ic=total['ay'] / np.sqrt(total['aa'] * total['yy']))
            result['pooled'] = pooled
            result['all_historical_periods_above_0_1'] = all(
                row['directed_blend']['ic'] > 0.1 for row in result['target'].values()
            )
            args.result.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()

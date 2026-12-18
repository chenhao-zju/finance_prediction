"""Matched comparison of marginal statistics and joint price/open-interest shocks."""
import json
from pathlib import Path
import sys

from numba import njit
import numpy as np
import pandas as pd

from replay_curvature import BOUNDARY
from replay_clocked_shocks import own_shocks, sector_ids
from replay_latent_price import sha
from replay_joint import load_data, module_at, paths, read


NAMES = ('p316', 'marginal', 'joint', 'joint_increment', 'joint_half')
N_MARGINAL = 12
N_JOINT = 6
P299 = Path('/mnt/codes/futures_p299_native_peer_position_breadth_v1/replay.py')
P304 = Path('/mnt/codes/futures_p304_native_label_uniqueness_v1/replay.py')


@njit
def moments(price, flow, out):
    if not np.isfinite(price + flow):
        return
    up = price >= .5
    down = price <= -.5
    adding = flow >= .03
    reducing = flow <= -.03
    out[0] = 1.
    out[1] = price
    out[2] = price * price
    out[3] = flow
    out[4] = flow * flow
    out[5] = price * flow
    out[6] = abs(price)
    out[7] = abs(flow)
    out[8] = up
    out[9] = down
    out[10] = adding
    out[11] = reducing
    out[12] = up and adding
    out[13] = up and reducing
    out[14] = down and adding
    out[15] = down and reducing
    if (up or down) and (adding or reducing):
        start = 16 if up else 18
        out[start] = abs(price * flow)
        out[start + 1] = out[start]**2


@njit
def aggregate(raw, time, product, sectors, allowed):
    """Compute the leave-one-out distribution on exact earlier-minute panels."""
    count_sector = int(sectors.max()) + 1
    market = count_sector
    marginal = np.zeros((len(time), 4 * N_MARGINAL), dtype=np.float32)
    joint = np.zeros((len(time), 4 * N_JOINT), dtype=np.float32)
    eligible = np.zeros(len(time), dtype=np.bool_)
    individual = np.zeros((len(sectors), 2, 20))
    sums = np.zeros((count_sector + 1, 2, 20))
    last = -1
    for i, t in enumerate(time):
        if not allowed[t]:
            continue
        if t != last:
            sums[:] = 0.
            individual[:] = 0.
            for j, industry in enumerate(sectors):
                for h in range(2):
                    v = individual[j, h]
                    moments(raw[t, j, h, 0], raw[t, j, h, 1], v)
                    sums[market, h] += v
                    sums[industry, h] += v
            last = t
        sid = product[i]
        for h in range(2):
            own = individual[sid, h]
            for g in range(2):
                group = market if g == 0 else sectors[sid]
                a = sums[group, h] - own
                n = a[0]
                minimum = 5 if g == 0 else 2
                if n < minimum:
                    continue
                eligible[i] = True
                m = (h * 2 + g) * N_MARGINAL
                j = (h * 2 + g) * N_JOINT
                marginal[i, m] = n / len(sectors)
                marginal[i, m+1:m+N_MARGINAL] = a[1:N_MARGINAL] / n
                joint[i, j:j+4] = a[12:16] / n
                for side in range(2):
                    q = 16 + 2 * side
                    if a[q] > 1.e-12:
                        joint[i, j+4+side] = a[q+1] / a[q]**2
    return marginal, joint, eligible


def verify_aggregate():
    source = np.full((3, 7, 2, 2), np.nan, dtype=np.float32)
    source[0, :, 0] = [(1., .2), (1., .2), (1., -.2), (-1., .2), (-1., -.2), (0., 0.), (2., .2)]
    sectors = np.zeros(7, dtype=np.int64)
    args = (np.array([0, 1]), np.array([0, 0]), sectors, np.array([True, False, True]))
    base, joint, allowed = aggregate(source, *args)
    np.testing.assert_array_equal(allowed, [True, False])
    np.testing.assert_allclose(joint[0, :6], [2/6, 1/6, 1/6, 1/6, 6/16, .5], atol=1e-6)
    source[0, 0, 0] = [-6., -.9]
    source[1:] = 1000.
    for a, b in zip((base, joint, allowed), aggregate(source, *args)):
        np.testing.assert_allclose(a, b, atol=1.e-7)


def collect(raw, clocks, symbols, fields):
    wanted = clocks - 1
    x = np.full((len(clocks), len(symbols), 2, 2), np.nan, dtype=np.float32)
    parse = {'format': 'mixed'} if int(pd.__version__.split('.')[0]) >= 2 else {}
    columns = ('Close', 'Volume', 'Open Interest')
    files = []
    for i, name in enumerate(symbols):
        path = raw / (name + '.csv')
        frame = pd.read_csv(path, usecols=['Time', *columns])
        t = pd.to_datetime(frame.Time, **parse).to_numpy(dtype='datetime64[m]')
        minute = t.astype(np.int64)
        where = minute.searchsorted(wanted).clip(max=len(minute)-1)
        found = minute[where] == wanted
        bars = [frame[k].to_numpy(np.float64) for k in columns]
        f = fields(minute, *bars, own_shocks(t, bars[0]))
        if i < 2:
            cut = minute.searchsorted(np.datetime64('2019-01', 'm').astype(np.int64))
            old = [v[:cut] for v in bars]
            np.testing.assert_array_equal(f[:cut], fields(minute[:cut], *old, own_shocks(t[:cut], old[0])))
        x[found, i] = f[where[found]]
        files.append(str(path))
        print('JOINT RAW', name, int(found.sum()), flush=True)
    return x, sorted(files)


def fit(keys, y, end, state, base, own, risk, marginal, joint, eligible):
    import lightgbm as lgb

    clock = keys // 64
    dates = clock.astype('datetime64[m]').astype('datetime64[M]')
    phase = (2. * np.pi * (clock % 1440)) / 1440.
    context = np.column_stack((keys % 64, state % 4, np.sin(phase), np.cos(phase),
                               (base/risk).clip(-12., 12.))).astype(np.float32)
    hashed = (keys.astype(np.uint64)*np.uint64(0xd6e8feb86659fd93)) >> 32
    sampled = (hashed % 40 == 0) & eligible
    corr = np.zeros((len(keys), 2))
    params = dict(objective='regression', learning_rate=.045, num_leaves=18, min_data_in_leaf=450,
                  lambda_l2=32., verbosity=-1, num_threads=4, force_col_wise=True,
                  deterministic=True, seed=317)
    columns = (0, 1, 2, 3, 4, 5, 6, 11, 12, 17, 18, 23, 24, 29, 30, 35, 36)
    def data(rows, expanded):
        shared = (context[rows], own[np.ix_(rows, columns)], marginal[rows])
        return np.column_stack((*shared, joint[rows]) if expanded else shared)
    folds = {}
    for date in np.unique(dates)[6::3]:
        cutoff = int((date-1).astype('datetime64[m]').astype(np.int64))
        training = np.flatnonzero(sampled & (dates >= date-16) & (dates < date-1) & (end < cutoff))
        active = np.flatnonzero(eligible & (dates >= date) & (dates < date+3))
        assert len(training) > 20000
        p = base[training]
        scale = (p @ y[training]) / (p @ p)
        assert scale > .05
        target = ((y[training]/scale-p)/risk[training]).clip(-3., 3.)
        weights = (risk[training]/np.median(risk[training])).clip(.5, 3.)
        trees = []
        for i, expanded in enumerate((False, True)):
            dataset = lgb.Dataset(data(training, expanded), label=target, weight=weights,
                                  categorical_feature=[0, 1])
            model = lgb.train(params, dataset, num_boost_round=64)
            trees.append(model.num_trees())
            for start in range(0, len(active), 64000):
                use = active[start:start+64000]
                corr[use, i] = .2 * risk[use] * model.predict(data(use, expanded), num_threads=4)
        folds[str(date)] = dict(rows=len(training), cutoff=cutoff, last=int(end[training].max()),
                               trees=trees, scored=len(active))
        print('JOINT FIT', date, len(training), len(active), trees, flush=True)
    return dates, corr, folds


def main(raw, logs, out):
    verify_aggregate()
    p316 = paths(logs, 'p316_native_peer_factor_exact')
    proof = read(p316 / 'results.json')
    a, b = (p316 / (name + '_increment.npz') for name in ('factor', 'peer'))
    assert [sha(a), sha(b)] == proof['exports_sha256']
    keys, y, end, state, symbols, base = load_data(logs)
    valid = np.isfinite(y)
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as z:
        np.testing.assert_array_equal(x['keys'], keys[valid])
        np.testing.assert_array_equal(z['keys'], keys[valid])
        base[valid] += .5 * x['increment'] + z['increment']
    owns = module_at('p304_features', P304)
    sh = module_at('p299_price_inventory', P299)
    short, risk, _, native = owns.collect(raw, keys, y, end, symbols)
    origin = read(paths(logs, 'p310_native_factor_supervision') / 'results.json')
    assert native == origin['inputs'] and sha(P304) == origin['feature_sha256']
    key = keys[valid]
    clocks, time = np.unique(key // 64, return_inverse=True)
    visible = ((sh.block(clocks-1) == sh.block(clocks)) &
               ((clocks-1 >= BOUNDARY) == (clocks >= BOUNDARY)))
    panel, paths_used = collect(raw, clocks, symbols, sh.fields)
    assert paths_used == native
    market, joint, eligible = aggregate(panel, time, key % 64, sector_ids(symbols), visible)
    del panel, time
    target, baseline = y[valid], base[valid]
    dates, scores, folds = fit(key, target, end[valid], state[valid], baseline, short[valid],
                               risk[valid], market, joint, eligible)
    months = {}
    for date in np.unique(dates):
        use = dates == date
        p, t = baseline[use], target[use]
        u, v = scores[use].T
        eligible_month = eligible[use]
        picks = np.column_stack((p, p+u, p+v, p+.5*(v-u), p+.5*v, t))
        g = picks.T @ picks
        saved = proof['monthly'][str(date)]
        assert len(p) == saved['labels']
        expected = np.asarray(saved['gram'])
        np.testing.assert_allclose(g[(0,0,-1),(0,-1,-1)], expected[(4,4,-1),(4,-1,-1)],
                                  rtol=4e-11, atol=3e-12)
        months[str(date)] = dict(labels=len(p), supported=int(eligible_month.sum()),
                                 label_energy_supported=float(np.square(t[eligible_month].astype(np.float64)).sum()),
                                 gram=g.tolist())
    report = dict(names=NAMES, monthly=months, folds=folds, inputs=native,
                  p316_sha256=sha(p316 / 'results.json'), feature_sha256=sha(P304),
                  position_sha256=sha(P299), source_sha256=sha(Path(__file__)))
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temp.replace(out)
    print('COMPLETE', len(months), len(key), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

"""Train direct native return trees with and without historical time robustness."""
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from replay_daily_peers import incumbent
from replay_eras import features, hash_keys, native_labels, session
from replay_joint import module_at, read
from replay_joint_position import P304
from replay_joint_recent import save
from replay_latent_price import sha
from replay_overlap_projection import COLUMNS
from replay_projection_loss import anchor_data

START = np.datetime64('2018-01', 'M')
WINDOWS = (24, 60)
SAMPLE = 64
ROUNDS = 64
TEMPERATURE = 12.
NAMES = ('p386', 'recent_pooled', 'long_pooled', 'long_shuffled_robust', 'long_temporal_robust', 'target')


def history(raw, keys, target, observed_end, symbols, recipe):
    old = []
    score = np.empty((len(keys), len(COLUMNS) + 5), np.float32)
    scale = np.empty(len(keys), np.float32)
    files = []
    key_products = keys % 64
    final_cut = int(np.datetime64('2020-12', 'm').astype(np.int64))
    sample_floor = int((START - WINDOWS[-1] - 1).astype('datetime64[m]').astype(np.int64))
    for i, symbol in enumerate(symbols):
        path = raw / (symbol + '.csv')
        raw_file = pd.read_csv(path, usecols=['Time', *recipe.FIELDS])
        opts = {'format':'mixed'} if int(pd.__version__.split('.')[0]) >= 2 else {}
        clock = pd.to_datetime(raw_file.Time, **opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        bars = [raw_file[k].to_numpy(np.float64) for k in recipe.FIELDS]
        absolute = clock * 64 + i
        wanted = np.flatnonzero(key_products == i)
        lookup = clock.searchsorted(keys[wanted] // 64)
        np.testing.assert_array_equal(absolute[lookup], keys[wanted])
        y, end = native_labels(clock, bars[3], recipe.block(clock))
        np.testing.assert_array_equal(y[lookup], target[wanted])
        np.testing.assert_array_equal(end[lookup], observed_end[wanted])
        official = np.zeros(len(clock), bool)
        official[lookup] = True
        before_2018 = clock < int(START.astype('datetime64[m]').astype(np.int64))
        trainable = (before_2018 & (end < int(START.astype('datetime64[m]').astype(np.int64)))) | official
        hashed = (hash_keys(absolute) >> np.uint64(32)) % SAMPLE == 0
        rows = np.flatnonzero(trainable & np.isfinite(y) & (clock >= sample_floor) & (end < final_cut) & hashed)
        merged = np.union1d(rows, lookup)
        matrix, risk = recipe.features(clock, bars, merged)
        vectors = features(absolute[merged], risk, matrix[:, COLUMNS])
        official_places = merged.searchsorted(lookup)
        train_places = merged.searchsorted(rows)
        score[wanted], scale[wanted] = vectors[official_places], risk[official_places]
        old.append((absolute[rows], y[rows], end[rows], risk[train_places], vectors[train_places]))
        if i < 2:
            cutoff = clock.searchsorted(int((START + 12).astype('datetime64[m]').astype(np.int64)))
            keep = merged < cutoff
            prefix, sig = recipe.features(clock[:cutoff], [b[:cutoff] for b in bars], merged[keep])
            np.testing.assert_array_equal(prefix[:, COLUMNS], matrix[keep][:, COLUMNS])
            np.testing.assert_array_equal(sig, risk[keep])
        files.append(str(path))
        print('ROBUST HISTORY INPUT', symbol, len(rows), len(lookup), flush=True)
    return tuple(np.concatenate(group) for group in zip(*old)), score, scale, sorted(files)


def permute_groups(group, keys, seed):
    tags = (keys % 64) * 2 + session(keys)
    sorted_ids = np.argsort(tags, kind='stable')
    cut = np.flatnonzero(np.diff(tags[sorted_ids])) + 1
    result = group.copy()
    rng = np.random.default_rng(seed)
    for rows in np.split(sorted_ids, cut):
        result[rows] = rng.permutation(group[rows])
    width = np.max(group) + 1
    np.testing.assert_array_equal(np.bincount(tags * width + group),
                                  np.bincount(tags * width + result))
    return result


def loss_parts(target, weight, group, temperature):
    """Relative group squared error with a loss at zero equal to one."""
    count = len(target)
    mass = np.bincount(group, weights=weight)
    prior = mass / mass.sum()
    group_energy = np.bincount(group, weights=weight * target**2)
    # Express each group's gradient on a comparable scale.
    group_energy = np.maximum(group_energy, .05 * mass)
    row_scale = weight / group_energy[group]

    def evaluate(pred):
        residual = pred - target
        loss = np.bincount(group, weights=row_scale * residual**2)
        if temperature:
            logits = temperature * loss + np.log(prior)
            peak = logits.max()
            norm = np.exp(logits - peak)
            alpha = norm / norm.sum()
            value = (peak + np.log(norm.sum())) / temperature
        else:
            alpha = prior
            value = alpha @ loss
        per = row_scale * alpha[group]
        gradient = 2. * count * per * residual
        # The diagonal includes the curvature induced by adapting group weights.
        hessian = (2. * count * per
                   * (1. + 2. * temperature * (1. - alpha[group]) * row_scale * residual**2))
        return float(value), gradient, hessian, prior, alpha, loss

    return evaluate


def verify():
    rng = np.random.default_rng(404)
    y = rng.normal(size=29)
    g = np.arange(len(y)) % 4
    w = rng.uniform(.5, 2., len(y))
    z = rng.normal(size=len(y)) * .15
    for tau in (0., TEMPERATURE):
        f = loss_parts(y, w, g, tau)
        _, a, b, _, _, _ = f(z)
        for j, eps in enumerate(np.eye(len(y)) * 1.e-5):
            up, down = f(z + eps), f(z - eps)
            np.testing.assert_allclose((up[0] - down[0]) / 2.e-5 * len(y), a[j], rtol=2.e-6)
            np.testing.assert_allclose((up[1][j] - down[1][j]) / 2.e-5, b[j], rtol=2.e-6)
        assert (b > 0.).all()


def fit(past, score, scale, keys):
    hkeys, target, end, risk, x = past
    monthly_fit = (hkeys // 64).astype('datetime64[m]').astype('datetime64[M]')
    monthly_score = (keys // 64).astype('datetime64[m]').astype('datetime64[M]')
    settings = dict(objective='none', learning_rate=.045, num_leaves=27, min_data_in_leaf=380,
                    lambda_l2=25., verbosity=-1, num_threads=4, force_col_wise=True,
                    deterministic=True, seed=404, boost_from_average=False)
    forecasts = np.empty((len(keys), 4), np.float64)
    output = {}
    for date in np.unique(monthly_score)[::3]:
        cutoff = int((date - 1).astype('datetime64[m]').astype(np.int64))
        mature = end < cutoff
        recent, long = (np.flatnonzero(mature & (monthly_fit >= date - months - 1))
                        for months in WINDOWS)
        assert len(long) >= len(recent) > 20000
        _eras, temporal = np.unique((date - 2 - monthly_fit[long]).astype(np.int64) // 12,
                                    return_inverse=True)
        placebo = permute_groups(temporal, hkeys[long], seed=int(date.astype(np.int64)))
        arms = ((recent, np.zeros(len(recent), int), 0.), (long, np.zeros(len(long), int), 0.),
                (long, placebo, TEMPERATURE), (long, temporal, TEMPERATURE))
        models, fold = [], []
        for rows, group, tau in arms:
            y = (target[rows].astype(np.float64) / risk[rows]).clip(-3., 3.)
            weights = (risk[rows].astype(np.float64) / np.median(risk[recent])).clip(.5, 3.)
            f = loss_parts(y, weights, group, tau)
            train_x = x[rows]

            def objective(p, dataset):
                value = f(p)
                return value[1], value[2]

            sample = lgb.Dataset(train_x, label=y, categorical_feature=[0, 1])
            model = lgb.train(settings, sample, fobj=objective, num_boost_round=ROUNDS)
            after = f(model.predict(train_x, raw_score=True, num_threads=4))
            models.append(model)
            fold.append(dict(rows=len(rows), first=int((hkeys[rows] // 64).min()),
                             last=int(end[rows].max()), pre2018=int((monthly_fit[rows] < START).sum()),
                             trees=model.num_trees(), empirical_mass=after[3].tolist(),
                             final_weights=after[4].tolist(), relative_loss=after[5].tolist()))
        selected = np.flatnonzero((monthly_score >= date) & (monthly_score < date + 3))
        for i in range(0, len(selected), 65000):
            rows = selected[i:i+65000]
            batch = score[rows]
            for j, model in enumerate(models):
                forecasts[rows, j] = scale[rows] * model.predict(batch, raw_score=True, num_threads=4)
        output[str(date)] = dict(cutoff=cutoff, scored=len(selected), arms=fold)
        print('ROBUST HISTORY FIT', date, len(recent), len(long), fold[-1]['pre2018'],
              fold[-1]['final_weights'], flush=True)
    return monthly_score, forecasts, output


def main(raw, logs, out):
    verify()
    keys, y, end, _, symbols, _ = anchor_data(logs)
    base, identity, anchor_hash, archive = incumbent(logs, keys, y)
    parent = logs / 'futures_p403_native_local_dynamics_v1' / 'results.json'
    proof = read(parent)
    assert proof['p386_sha256'] == anchor_hash and proof['key_sha256'] == identity
    recipe = module_at('p304_long_robust_history', P304)
    past, features_scored, risk, inputs = history(raw, keys, y, end, symbols, recipe)
    assert inputs == archive['inputs'] == proof['inputs']
    months, pred, folds = fit(past, features_scored, risk, keys)
    monthly = {}
    for month in np.unique(months):
        choose = months == month
        x = np.column_stack((base[choose], pred[choose], y[choose]))
        g = x.T @ x
        prior = proof['monthly'][str(month)]
        original = np.asarray(prior['gram']).sum(axis=0)[np.ix_([17, 23], [17, 23])]
        np.testing.assert_allclose(g[np.ix_([0, 5], [0, 5])], original, rtol=4.e-11, atol=3.e-12)
        assert len(x) == sum(prior['counts'])
        monthly[str(month)] = dict(labels=len(x), gram=g.tolist())
    save(out / 'results.json', dict(names=NAMES, monthly=monthly, folds=folds, inputs=inputs,
         key_sha256=identity, p386_sha256=anchor_hash, p403_sha256=sha(parent),
         temperature=TEMPERATURE, windows=WINDOWS, source_sha256=sha(Path(__file__))))
    print('COMPLETE NATIVE ROBUST HISTORY', len(monthly), len(keys), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

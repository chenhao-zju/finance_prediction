"""Recreate the archived P311 and P314 corrections and score fixed mixtures."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from replay_latent_price import sha


MODES = {
    'factor': ('p310_native_factor_supervision', 'replay_factor.py'),
    'peer': ('p314_native_peer_set', 'replay_peer_set.py'),
}
NAMES = ('p308', 'p311', 'p314', 'equal_mix', 'p314_plus_half_p311', 'sum')


def read(path):
    return json.loads(path.read_text())


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paths(logs, study):
    return logs / ('futures_' + study + '_v1')


def load_data(logs):
    a = paths(logs, 'p231_native_extrema_fusion') / 'row_forecasts.npz'
    b = paths(logs, 'p300_native_monthly_forecasts') / 'row_forecasts.npz'
    folder = paths(logs, 'p308_native_exact_complement')
    record = read(folder / 'results.json')
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as p:
        keys, y, end, state, symbols = (x[k] for k in ('keys', 'y', 'end', 'state', 'symbols'))
        np.testing.assert_array_equal(keys, p['keys'])
        base = p['prediction']
    known = np.isfinite(y)
    tree, route = (folder / p for p in ('tree_correction.npz', 'route_correction.npz'))
    assert sha(tree) == record['tree_export_sha256'] and sha(route) == record['route_export_sha256']
    with np.load(tree, allow_pickle=False) as x, np.load(route, allow_pickle=False) as z:
        np.testing.assert_array_equal(keys[known], x['keys'])
        np.testing.assert_array_equal(keys[known], z['keys'])
        base[known] += z['increment'] + .25 * x['increment']
    return keys, y, end, state, symbols, base


def factor_forecasts(raw, logs, data, recipe, old):
    from replay_clocked_shocks import sector_ids

    keys, y, end, state, symbols, base = data
    feature, feature_sha = recipe.native_recipe()
    assert feature_sha == old['feature_sha256']
    local, risk, _, files = feature.collect(raw, keys, y, end, symbols)
    assert files == old['inputs']
    t, sid, sector = keys // 64, keys % 64, sector_ids(symbols)
    heads, matched, mature = recipe.factor_targets(t, sid, sector, end,
                          (y / risk).clip(-8., 8.), (base / risk).clip(-8., 8.))
    lagged = recipe.preceding_features(t, sid, sector, local[:, [5, 23]])
    panel = np.column_stack((local, lagged))
    del local, lagged
    scores, folds = recipe.train(keys, y, end, base, risk, panel, state, heads, matched, mature)
    return scores, folds


def peer_forecasts(raw, logs, data, recipe, old):
    keys, y, end, state, symbols, base = data
    recipe.test_panel()
    panel = recipe.make_panel(raw, keys, y, end, symbols, recipe.load_features())
    assert panel[-1] == old['inputs'] and sha(recipe.P304) == old['feature_sha256']
    _, scores, folds = recipe.fit(keys, y, end, state, base, panel, recipe.sector_ids(symbols), 'cuda')
    return scores, folds


def branch(mode, raw, logs, out):
    study, name = MODES[mode]
    source = Path('/mnt/codes') / ('futures_' + study + '_v1') / name
    old = read(paths(logs, study) / 'results.json')
    assert sha(source) == old['source_sha256']
    recipe = module_at(study, source)
    data = load_data(logs)
    keys, y, _, _, _, base = data
    dates = (keys // 64).astype('datetime64[m]').astype('datetime64[M]')
    months = np.unique(dates)
    compute = factor_forecasts if mode == 'factor' else peer_forecasts
    scores, folds = compute(raw, logs, data, recipe, old)
    assert folds == old['folds']
    if mode == 'factor':
        selector = module_at('p311_selector', Path(__file__).with_name('p311_selector.py'))
        basis = np.eye(8)[[0, 4, 5, -1]]
        basis[1:3, 0] = -1.
        grams = np.asarray([basis @ np.asarray(old['monthly'][str(m)]['gram']) @ basis.T for m in months])
    good = np.isfinite(y)
    corrected = np.zeros(len(keys), dtype=np.float64)
    max_error = 0.
    for m in months:
        use = good & (dates == m)
        p = base[use]
        if mode == 'factor':
            h, f, g = scores[use].T
            market, industry = .5 * (f-h), .5 * (g-h)
            matrix = np.column_stack((p, p+h, p+f, p+g, p+market, p+industry, p+.5*(market+industry), y[use]))
            w = selector.estimate(grams, months, m)[1]
            corrected[use] = w[0] * market + w[1] * industry
        else:
            u, v = scores[use].T.astype(np.float64)
            corrected[use] = .5 * (v-u)
            matrix = np.column_stack((p, p+u, p+v, p+corrected[use], p+.5*v, y[use]))
        known = np.asarray(old['monthly'][str(m)]['gram'])
        result = matrix.T @ matrix
        # Small GPU reduction differences may change the final few bits.
        np.testing.assert_allclose(result, known, rtol=2e-7, atol=2e-10)
        max_error = max(max_error, float(np.max(np.abs(result - known))))
    target = out / (mode + '_increment.npz')
    temp = target.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez(f, keys=keys[good], increment=corrected[good], max_gram_error=max_error)
    temp.replace(target)
    print('VERIFIED', mode, int(good.sum()), max_error, flush=True)


def combine(raw, logs, out):
    keys, y, _, _, _, base = load_data(logs)
    good = np.isfinite(y)
    dates = (keys[good] // 64).astype('datetime64[m]').astype('datetime64[M]')
    base, y = base[good], y[good]
    sources = [out / (m + '_increment.npz') for m in MODES]
    max_error, delta = [], []
    for source in sources:
        with np.load(source, allow_pickle=False) as x:
            np.testing.assert_array_equal(x['keys'], keys[good])
            delta.append(x['increment'])
            max_error.append(float(x['max_gram_error']))
    stats = {}
    for date in np.unique(dates):
        use = dates == date
        p = base[use]
        a, b = (x[use] for x in delta)
        x = np.column_stack((p, p+a, p+b, p+.5*(a+b), p+.5*a+b, p+a+b, y[use]))
        stats[str(date)] = dict(gram=(x.T @ x).tolist(), labels=int(use.sum()),
                                cross=float(a @ b))
    report = dict(names=NAMES, monthly=stats, source_sha256=sha(Path(__file__)),
                  p311_selector_sha256=sha(Path(__file__).with_name('p311_selector.py')),
                  original_sha256=[sha(paths(logs,s) / 'results.json') for s,_ in MODES.values()],
                  exports_sha256=[sha(p) for p in sources], max_gram_error=max_error)
    temp = out / 'results.tmp'
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    temp.replace(out / 'results.json')
    print('COMPLETE', len(stats), int(good.sum()), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    args = list(map(Path, sys.argv[2:]))
    if mode == 'combine':
        combine(*args)
    else:
        branch(mode, *args)

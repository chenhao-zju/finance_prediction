"""Weight matured months by similarity of preceding forecast covariances."""
import json
from pathlib import Path

import numpy as np

from capacity import sha
from span import coefficients, ic, score, train


HERE = Path(__file__).resolve().parent
NAMES = ('equal', 'p241', 'recency', 'covariance_market', 'covariance_state',
         'half_covariance_state', 'uniform_matched', 'recency_full')


def features(g, count):
    """Signed co-movement and relative energy observable from forecasts alone."""
    d = np.diagonal(g, axis1=-2, axis2=-1).clip(min=1e-14)
    corr = g / np.sqrt(d[..., None, :] * d[..., :, None])
    i, j = np.tril_indices(7, -1)
    local = np.column_stack((np.log(d[:, 0] / count),
                             np.log(d[:, 1:] / d[:, :1]), corr[:, i, j]))
    market = g.sum(axis=0)
    dm = np.diag(market).clip(min=1e-14)
    pooled = np.r_[np.log(dm[0] / count), np.log(dm[1:] / dm[0]),
                   market[i, j] / np.sqrt(dm[i] * dm[j])]
    return pooled, local


def kernel(history, now):
    """A fixed 50% uniform mixture on a robustly normalized radial kernel."""
    center = np.median(history, axis=0)
    scale = np.maximum(np.quantile(history, .75, axis=0) - np.quantile(history, .25, axis=0), .05)
    # Cap single features so a single discontinuity cannot dominate the distance.
    delta = ((history - now) / scale).clip(-5., 5.)
    dist = np.mean(delta**2, axis=-1)
    similarity = np.exp(-.5 * (dist - dist.min()))
    return .5 + .5 * similarity / similarity.mean()


def combine(history, weight):
    energy = history[:, :, 0, 0].sum(axis=1)
    return np.einsum('m,mgij->gij', np.median(energy) * weight / energy, history)


def fit(g, market, equal):
    slope = market[0, 0, -1] / market[0, 0, 0]
    if slope <= .05:
        return equal
    common = train(market, equal[:1], slope, 4., .25)
    state = g.reshape(64, 4, 8, 8).sum(axis=0)
    local = train(state, np.broadcast_to(common, (4, 7)), slope, 10., .125)
    return train(g, local[np.arange(256) % 4], slope, 18., .075)


def recent_weights(ids):
    weight = 2. ** ((ids-ids[-1]) / 6.)
    return weight / weight.mean()


def recency_coefficients(gram, ids, equal, fallback):
    if len(ids) < 6:
        return fallback
    weighted = combine(gram[ids], recent_weights(ids))
    return fit(weighted, weighted.sum(axis=0, keepdims=True), equal)


def method(gram, month, scores, descriptors):
    base = coefficients(gram, month, month[scores])
    old, equal = base[6], base[0]
    all_ids = np.flatnonzero((month >= month[scores]-13) & (month < month[scores]-1))
    full = recency_coefficients(gram, all_ids, equal, old)
    ids = all_ids[all_ids > 0]
    if len(ids) < 6:
        return np.stack((equal, old, old, old, old, old, old, full)), None
    h = gram[ids]
    market, state = descriptors
    recency = recent_weights(ids)
    mw = kernel(market[ids-1], market[scores-1])
    sw = np.column_stack([kernel(state[ids-1, j], state[scores-1, j]) for j in range(4)])
    baseline = combine(h, recency)
    market_weighted = combine(h, mw)
    state_weighted = np.empty_like(market_weighted)
    for j in range(4):
        state_weighted[j::4] = combine(h, sw[:, j])[j::4]
    outputs = [fit(g, anchor.sum(axis=0, keepdims=True), equal)
               for g, anchor in ((baseline, baseline), (market_weighted, market_weighted),
                                 (state_weighted, market_weighted))]
    outputs.append(.5 * (old + outputs[2]))
    uniform = combine(h, np.ones(len(ids)))
    outputs.extend((fit(uniform, uniform.sum(axis=0, keepdims=True), equal), full))
    return np.stack([equal, old, *outputs]), dict(first=str(month[ids[0]]), last=str(month[ids[-1]]),
                    reference=str(month[scores-1]), count=len(ids),
                    effective_market=float(mw.sum()**2 / (mw @ mw)),
                    effective_state=(sw.sum(axis=0)**2 / np.square(sw).sum(axis=0)).tolist())


def main():
    fingerprint = HERE / 'fingerprints.json'
    source = HERE.parent / 'p242_native_neighbor_shrinkage' / 'monthly_moments.npz'
    previous = HERE.parent / 'p241_native_response_orthogonality' / 'server_results.json'
    source231 = HERE.parent / 'p231_native_extrema_fusion' / 'server_results.json'
    witness = HERE.parent / 'p238_native_horizon_response' / 'archive_verification.json'
    report, prior, proof, raw = (json.loads(f.read_text()) for f in (fingerprint, previous, witness, source231))
    assert report['source_sha256'] == sha(HERE / 'fingerprints.py') and report['witness_sha256'] == sha(witness)
    assert report['archive_sha256'] == [proof['source_archive_sha256'], proof['archive_sha256']]
    with np.load(source, allow_pickle=False) as data:
        month, gram = data['month'].astype('datetime64[M]'), data['gram']
    assert sorted(report['monthly']) == [str(m) for m in month]
    feat = []
    for m in month:
        d = report['monthly'][str(m)]
        assert (d['rows'] == raw['monthly'][str(m)]['rows'])
        g = np.array(d['gram'])
        np.testing.assert_array_equal(g, np.swapaxes(g, 1, 2))
        assert np.linalg.eigvalsh(g).min() >= -1e-10
        feat.append(features(g, d['rows']))
    f0, f1 = zip(*feat)
    descriptors = np.array(f0), np.array(f1)
    forecasts, fits = [], {}
    for ix, m in enumerate(month):
        coeff, info = method(gram, month, ix, descriptors)
        limited, _ = method(gram[:ix+1], month[:ix+1], ix, tuple(f[:ix] for f in descriptors))
        np.testing.assert_array_equal(coeff, limited)
        if info:
            fits[str(m)] = info
        forecasts.append(score(gram[ix], coeff))
    moments = np.array(forecasts)
    rng = np.random.default_rng(259)
    annual = {}
    for year in ('2018','2019','2020','2021'):
        values = moments[month.astype('datetime64[Y]') == np.datetime64(year,'Y')]
        point = ic(values.sum(axis=0))
        np.testing.assert_allclose(point[1], prior['annual'][year]['ic']['product_state_extended'], atol=2e-12)
        line = dict(ic=dict(zip(NAMES, point.tolist())))
        if len(values) == 12:
            draw = ((rng.integers(0,12,(20000,6,1)) + np.arange(2)) % 12).reshape(-1,12)
            resample = ic(values[draw].sum(axis=1))
            line['paired'] = {f'{NAMES[a]}_vs_{NAMES[b]}':dict(delta=float(point[a]-point[b]),
                              interval=np.quantile(resample[:,a]-resample[:,b],[.025,.975]).tolist())
                              for a,b in ((2,1),(3,1),(4,1),(5,1),(4,2),(2,6),(6,1),(7,1))}
        annual[year] = line
    monthly = {}
    for m, g in zip(month, moments):
        if np.any(g[:,2] <= 0.) or np.any(g[:,0] <= 0.):
            raise ValueError(f'Invalid forecast moments for {m}')
        monthly[str(m)] = dict(ic=dict(zip(NAMES, ic(g).tolist())), moments=g.tolist())
    out = dict(annual=annual, monthly=monthly, fits=fits, fingerprint_sha256=sha(fingerprint),
               source_sha256=sha(Path(__file__)), grams_sha256=sha(source), p241_sha256=sha(previous))
    (HERE / 'independent_audit.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

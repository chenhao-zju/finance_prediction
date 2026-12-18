"""Measure the archived native library in disjoint causal session-age slices."""
from pathlib import Path
import sys

import numpy as np

from export_library import summarize
from replay_curvature import BOUNDARY
from replay_daily_peers import incumbent
from replay_exact_reopen import collect, original_fit, narrowed
from replay_joint import module_at, paths, read
from replay_joint_position import P304
from replay_joint_recent import STUDIES, save
from replay_latent_price import sha
from replay_projection_loss import anchor_data

GROUPS = ('age_0_14', 'age_15_34_other', 'age_15_34_eligible', 'age_35_plus', 'invalid')


def session_age(clock, bars, rows, block):
    opening, high, low, close = bars[:4]
    valid = (np.isfinite(opening + high + low + close) & (low > 0.)
             & (low <= opening) & (opening <= high) & (low <= close) & (close <= high))
    phase = clock >= BOUNDARY
    cut = np.r_[True, (np.diff(clock) != 1) | (np.diff(block(clock)) != 0)
                | (np.diff(phase) != 0) | ~valid[:-1] | ~valid[1:]]
    position = np.arange(len(clock))
    age = position - np.maximum.accumulate(np.where(cut, position, 0))
    return np.where(valid[rows], age[rows], -1)


def collect_with_age(raw, keys, y, end, symbols, recipe):
    ids = keys % 64
    sequence = iter(entry for i in range(len(symbols)) for entry in ([i, None] if i < 2 else [i]))
    age = np.empty(len(keys), np.int32)
    panel = narrowed.panel
    last = None

    def with_age(clock, bars, rows, risk, block):
        nonlocal last
        product = next(sequence)
        result = panel(clock, bars, rows, risk, block)
        minute_age = session_age(clock, bars, rows, block)
        if product is None:
            np.testing.assert_array_equal(minute_age, last[:len(minute_age)])
        else:
            selected = np.flatnonzero(ids == product)
            np.testing.assert_array_equal(clock[rows], keys[selected] // 64)
            age[selected] = minute_age
            last = minute_age
        return result

    narrowed.panel = with_age
    try:
        features = collect(raw, keys, y, end, symbols, recipe)
    finally:
        narrowed.panel = panel
    assert next(sequence, -1) == -1
    return age, features


def archived_library(logs, keys, anchor, identity):
    parent = paths(logs, 'p357_native_joint_recent')
    area = paths(logs, 'p360_native_price_flow_loops')
    prior = paths(logs, 'p331_native_multiscale_detail')
    proof = read(parent / 'results.json')
    extra = read(area / 'p360_manifest.json')
    increment = prior / 'baseline_increment.npz'
    assert sha(increment) == read(prior / 'results.json')['baseline_export_sha256']
    with np.load(increment, allow_pickle=False) as data:
        assert str(data['source_sha256']) == proof['base_sha256']
        np.testing.assert_array_equal(keys, data['keys'])
        anchor += data['increment']
    branches = {}
    for name, manifest in dict(proof['provenance'], p360=extra).items():
        file = (area if name == 'p360' else parent) / (name + '_predictions.npy')
        assert manifest['key_sha256'] == identity and manifest['predictions_sha256'] == sha(file)
        branches[name] = np.load(file, mmap_mode='r', allow_pickle=False)
        assert len(branches[name]) == len(keys)
    return branches


def main(raw, logs, out):
    keys, target, end, state, symbols, anchor = anchor_data(logs)
    base, identity, base_hash, archive = incumbent(logs, keys, target)
    p384_path = logs / 'futures_p384_native_exact_group_library_v1' / 'results.json'
    p401_path = logs / 'futures_p401_native_exact_reopen_pair_v1' / 'results.json'
    old, pair = read(p384_path), read(p401_path)
    assert old['key_sha256'] == pair['key_sha256'] == identity
    assert pair['p386_sha256'] == base_hash and old['inputs'] == pair['inputs'] == archive['inputs']
    branches = archived_library(logs, keys, anchor, identity)
    recipe = module_at('p304_session_capacity', P304)
    age, (own, gap, risk, index, parts, eligible, inputs, extra) = collect_with_age(
        raw, keys, target, end, symbols, recipe)
    assert inputs == old['inputs'] and np.all((age[eligible] >= 15) & (age[eligible] <= 34))
    groups = np.select([age < 0, age < 15, eligible, age < 35], [4, 0, 2, 1], default=3)
    dates, original, _, _ = original_fit(keys, target, end, state, base, own, gap[:, :12],
                                         extra, risk, index, recipe.uniqueness)
    del extra
    dates_392, latest, _ = narrowed.fit(keys, target, end, state, base, own, gap, risk,
                                       index, parts, eligible, recipe.uniqueness)
    np.testing.assert_array_equal(dates, dates_392)
    names = old['names'][:-1] + ['p386', 'p391_middle', 'p392_late', 'target']
    months = {}
    grain = logs / 'futures_p384_native_exact_group_library_v1' / 'library.npz'
    assert sha(grain) == old['library_sha256']
    with np.load(grain, allow_pickle=False) as handle:
        legacy = handle['grams'].sum(axis=1)
    legacy_cols = np.r_[np.arange(17), len(names)-1]
    pair_cols = [17, 18, 19, 20]
    previous_cols = [0, 4, 6, 8]
    for i, month in enumerate(old['months']):
        chosen = dates == np.datetime64(month)
        columns = [anchor[chosen], branches['p345'][chosen]]
        for name in STUDIES:
            a, b, c = branches[name][chosen].T
            columns.extend((a, c-a, c-b))
        x = np.column_stack((*columns, branches['p360'][chosen], base[chosen],
                             np.where(eligible[chosen], original[chosen, 1], 0.),
                             latest[chosen, 1], target[chosen]))
        matrices, counts = summarize(x, groups[chosen], len(GROUPS))
        total = matrices.sum(axis=0)
        np.testing.assert_allclose(total[np.ix_(legacy_cols, legacy_cols)], legacy[i],
                                   atol=3.e-12, rtol=4.e-11)
        reference = pair['monthly'][month]
        for actual, key in ((total, 'gram'), (matrices[2], 'supported_gram')):
            expected = np.asarray(reference[key])[np.ix_(previous_cols, previous_cols)]
            np.testing.assert_allclose(actual[np.ix_(pair_cols, pair_cols)], expected,
                                       atol=3.e-12, rtol=4.e-11)
        assert counts.sum() == reference['labels'] and counts[2] == reference['support']
        months[month] = dict(counts=counts.tolist(), gram=matrices.tolist())
    save(out / 'results.json', dict(names=names, groups=GROUPS, monthly=months, inputs=inputs,
         key_sha256=identity, p384_sha256=sha(p384_path), p401_sha256=sha(p401_path),
         source_sha256=sha(Path(__file__))))
    print('COMPLETE NATIVE SESSION CAPACITY', len(months), len(keys), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

"""Train paired historical MLPs adding opening and traded-price features."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '/mnt/codes/futures_expanded2017_v1')
import run_expanded as engine
from prepare import session_keys
from market_inputs import build

ROOT = Path('/mnt/logs/futures_microstructure_v1')
MODELS = Path('/mnt/models/futures_microstructure_v1')
CACHE = Path('/mnt/datasets/futures_cache')
RAW = Path('/mnt/datasets/minDataSum')
FEATURES = ROOT/'features'
START = '2013-01-01'
STOP = '2018-01-01'
SEEDS = [17, 29]
COLUMNS = {
    'base': list(range(37)),
    'base_open': list(range(41)),
    'base_flow': list(range(37)) + list(range(41, 46)),
    'base_open_flow': list(range(46)),
}


def stage():
    import concurrent.futures
    FEATURES.mkdir(parents=True, exist_ok=True)
    metadata = sorted(p for p in CACHE.glob('*/meta.json'))
    assert len(metadata) == 51
    stop = engine.minute(STOP)

    def convert(meta):
        symbol = meta.parent.name
        source = RAW/(symbol + '.csv')
        dest = FEATURES/(symbol + '.npy')
        ts = np.load(meta.parent/'t.npy', mmap_mode='r')
        n = int(ts.searchsorted(stop))
        frame = pd.read_csv(source, nrows=n)
        t, x = build(frame, session_keys)
        np.testing.assert_array_equal(t, ts[:n])
        tmp = dest.with_suffix('.tmp')
        with tmp.open('wb') as handle:
            np.save(handle, x, allow_pickle=False)
        tmp.replace(dest)
        return symbol, dict(rows=n, finite=np.isfinite(x).sum(axis=0).tolist(),
                            sha256=engine.sha(dest))

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        result = dict(pool.map(convert, metadata))
    engine.dump(ROOT/'feature_manifest.json', dict(stopping_before=STOP,
                source_sha256=engine.sha(Path(__file__).with_name('market_inputs.py')), symbols=result))
    print('STAGED', len(result), sum(v['rows'] for v in result.values()), flush=True)


def train():
    import torch
    import run_context_ablation as dev
    manifest = json.loads((ROOT/'feature_manifest.json').read_text())
    assert manifest['stopping_before'] == STOP
    assert manifest['source_sha256'] == engine.sha(Path(__file__).with_name('market_inputs.py'))
    plan = dict(folds=[2016, 2017], train_start=START, eval_stop=STOP,
                seeds=SEEDS, epochs=[12], feature_columns=COLUMNS, config=engine.CFG,
                feature_manifest_sha256=engine.sha(ROOT/'feature_manifest.json'),
                source_sha256=engine.sha(Path(__file__)),
                gate='delta vs paired base >=0 in both folds and mean >=.003, '
                     'and exceeds previous expanding peer in both folds')
    if (ROOT/'plan.json').exists():
        assert json.loads((ROOT/'plan.json').read_text()) == plan
    else:
        engine.dump(ROOT/'plan.json', plan)
    engine.dump(ROOT/'environment.json', dict(pid=os.getpid(), torch=torch.__version__,
                                               gpu=torch.cuda.get_device_name(0)))
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    source = {}
    for symbol, info in manifest['symbols'].items():
        path = FEATURES/(symbol + '.npy')
        assert engine.sha(path) == info['sha256']
        source[symbol] = np.load(path, mmap_mode='r')

    def add_context(d):
        assert d['t'].max() < engine.minute(STOP)
        extra = np.empty((len(d['t']), 9), np.float32)
        for sid, symbol in enumerate(d['symbols']):
            mask = d['sid'] == sid
            extra[mask] = source[symbol][d['offset'][mask]]
        d['x'] = np.column_stack((d['x'], extra))

    engine.add_context = add_context
    dev.feature_indices = lambda kind: np.array(COLUMNS[kind])
    dev.ROOT, dev.MODELS = ROOT, MODELS
    dev.KINDS, dev.EPOCHS, dev.SEEDS = list(COLUMNS), [12], SEEDS
    result = {}
    for year in plan['folds']:
        result[str(year)] = dev.run_fold(year, plan)
        engine.dump(ROOT/'results.json', result)
    scores = {kind: [result[str(y)][kind + '_e12']['metrics']['ic'] for y in plan['folds']]
              for kind in COLUMNS}
    prior_peer = json.loads(Path('/mnt/logs/futures_context_ablation_v1/selection.json').read_text()
                           )['selected']['fold_ic']
    changes = {k: (np.array(v) - scores['base']).tolist() for k, v in scores.items() if k != 'base'}
    promoted = [k for k, d in changes.items()
                if min(d) >= 0 and np.mean(d) >= .003 and min(np.array(scores[k]) - prior_peer) >= 0]
    out = dict(scores=scores, delta_vs_base=changes, prior_peer=prior_peer,
               promoted=max(promoted, key=lambda k: np.mean(scores[k])) if promoted else None)
    engine.dump(ROOT/'selection.json', out)
    print('MICROSTRUCTURE_SELECTION', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['stage', 'train'])
    phase = parser.parse_args().phase
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (stage if phase == 'stage' else train)()

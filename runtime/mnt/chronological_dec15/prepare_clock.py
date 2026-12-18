import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

work = Path(__file__).resolve().parent
codes = Path('/mnt/codes')
logs = Path('/mnt/logs')
raw = Path('/mnt/datasets/minDataSum')
source = next(codes.glob('futures_p548_*'))
paths = re.findall(r'/mnt/codes/futures_[a-z0-9_]+', (source / 'run_server.sh').read_text())
sys.path[:0] = [str(source), *paths[::-1]]
import replay_full as full
import replay_eras as eras
from replay_overlap_projection import COLUMNS

recipe = full.BASE.module_at('clock_recipe', full.BASE.P304)
full.BASE.WINDOWS = full.patch.WINDOWS


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def build(clock, bars, rows, sid):
    matrix, scale = recipe.features(clock, bars, rows)
    key = clock[rows] * 64 + sid
    design = eras.features(key, scale, matrix[:, COLUMNS])
    board = full.BASE.pack(clock, bars, rows, recipe.BOUNDARY)
    return design, scale.astype('f4'), board


def main():
    symbols = sorted(path.stem for path in raw.glob('*.csv') if path.stem not in {'T','TF','TS','IF','IC','IH'})
    assert len(symbols) == 51
    with np.load('/tmp/endogenous_26254/verified_predictions.npz') as ref:
        np.testing.assert_array_equal(symbols, ref['symbols'])
        key = ref['timestamp_minute'].astype('i8') * 64 + ref['symbol_id']
        truth = ref['target']
    assert np.all(np.diff(key) > 0)
    np.save(work / 'key.npy', key)
    archive = {}
    def allocate(name, dtype, *shape):
        return np.lib.format.open_memmap(work / (name+'.npy'), mode='w+', dtype=dtype, shape=(len(key), *shape))
    design = allocate('design','f4',len(COLUMNS)+5)
    scale = allocate('scale','f4')
    boards = allocate('boards','f2',len(full.patch.WINDOWS),13)
    target = allocate('target','f4')
    end = allocate('end','i8')
    products = key % 64
    for sid, symbol in enumerate(symbols):
        path = raw / (symbol + '.csv')
        frame = pd.read_csv(path, usecols=['Time', *recipe.FIELDS])
        opts = {'format':'mixed'} if int(pd.__version__.split('.')[0]) >= 2 else {}
        clock = pd.to_datetime(frame.Time, **opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        bars = [frame[name].to_numpy(np.float64) for name in recipe.FIELDS]
        rows = np.flatnonzero(clock >= int(np.datetime64('2018-01-01','m').astype(int)))
        index = np.flatnonzero(products == sid)
        np.testing.assert_array_equal(clock[rows]*64 + sid, key[index])
        values = build(clock, bars, rows, sid)
        cut = rows[len(rows)//2]
        probe = rows[rows < cut][-512:]
        truncated = build(clock[:cut], [field[:cut] for field in bars], probe, sid)
        for original, prefix, buffer in zip(values, truncated, (design, scale, boards)):
            np.testing.assert_array_equal(original[np.searchsorted(rows,probe)],prefix)
            buffer[index] = original
        labels, last = eras.native_labels(clock, bars[3], recipe.block(clock))
        np.testing.assert_array_equal(labels[rows], truth[index])
        target[index], end[index] = labels[rows], last[rows]
        archive[symbol] = dict(rows=len(rows), prefix=len(probe), sha256=digest(path))
        print(symbol,len(rows),flush=True)
    assert len(key)==11571174 and np.isfinite(target).sum()==9803226
    (work / 'inputs.json').write_text(json.dumps(archive,indent=2))


if __name__ == '__main__':
    main()

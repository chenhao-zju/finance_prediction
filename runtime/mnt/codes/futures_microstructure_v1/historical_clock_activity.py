"""Paired historical screen for historical information at the same clock minute."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd

import historical_microstructure as base
from historical_tick import fit, gpu
from clock_activity import transform, NAMES

ROOT=Path('/mnt/logs/futures_clock_activity_v1')
FEATURES=ROOT/'features'
SOURCE_CODE=Path(__file__).with_name('clock_activity.py')
ENGINE=base.engine


def stage():
    FEATURES.mkdir(exist_ok=True)
    input_manifest=json.loads((base.ROOT/'feature_manifest.json').read_text())['symbols']

    def build(item):
        s, info = item
        f=pd.read_csv(base.RAW/f'{s}.csv',usecols=['Time','Open','High','Low','Close','Volume','Open Interest'],nrows=info['rows'])
        t=pd.to_datetime(f.Time).dt.floor('min').astype('int64').to_numpy()//60_000_000_000
        np.testing.assert_array_equal(t,np.load(base.CACHE/s/'t.npy',mmap_mode='r')[:len(t)])
        x=transform(f,base.session_keys)
        path=FEATURES/f'{s}.npy'
        with path.with_suffix('.tmp').open('wb') as h:
            np.save(h,x)
        path.with_suffix('.tmp').replace(path)
        return s,dict(rows=len(x),event_rows=int(np.isfinite(x[:,0]).sum()),sha256=ENGINE.sha(path))

    with ThreadPoolExecutor(max_workers=3) as pool:
        entries=dict(pool.map(build,input_manifest.items()))
    ENGINE.dump(FEATURES/'manifest.json',dict(entries=entries,features=NAMES,
                    code_sha256=ENGINE.sha(SOURCE_CODE)))
    print('STAGED',len(entries),sum(x['rows'] for x in entries.values()),
          sum(x['event_rows'] for x in entries.values()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['stage','fit','gpu'])
    args=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/f'{args.phase}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase=='stage':
            stage()
        elif args.phase=='fit':
            fit(ROOT,FEATURES,NAMES,SOURCE_CODE,'clock_activity')
        else:
            scores=json.loads((ROOT/'results.json').read_text())
            assert set(scores)=={'2016','2017'}
            changes=[s['clock_activity']['ic']-s['base']['ic'] for s in scores.values()]
            if min(changes)>0 and np.mean(changes) >= .001:
                gpu(ROOT,FEATURES,NAMES,'clock_activity')
            else:
                print('GPU_GATE_REJECTED',changes,flush=True)

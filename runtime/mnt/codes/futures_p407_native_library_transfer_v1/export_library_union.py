"""Join the frozen native rows into one exact phase and day/night library."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from export_library import summarize
from replay_daily_peers import incumbent
from replay_joint import module_at, read
from replay_joint_position import P304
from replay_joint_recent import STUDIES, save
from replay_latent_price import sha
from replay_projection_loss import anchor_data
from replay_session_capacity import GROUPS, archived_library, session_age

PATHS = ('futures_p384_native_exact_group_library_v1',
         'futures_p402_native_session_capacity_v1',
         'futures_p406_native_exact_factor_reopen_v1')


def phase(raw, keys, target, end, symbols, support, recipe):
    product = keys%64
    clock = keys//64
    age = np.empty(len(keys),np.int32)
    inputs = []
    for i,symbol in enumerate(symbols):
        path = raw/(symbol+'.csv')
        frame = pd.read_csv(path,usecols=['Time',*recipe.FIELDS[:4]])
        opts = {'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        t = pd.to_datetime(frame.Time,**opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        bars = [frame[k].to_numpy(np.float64) for k in recipe.FIELDS[:4]]
        selected = np.flatnonzero(product==i)
        rows = t.searchsorted(clock[selected])
        np.testing.assert_array_equal(t[rows],clock[selected])
        np.testing.assert_array_equal(t[rows+30],end[selected])
        np.testing.assert_array_equal((bars[3][rows+30]/bars[3][rows]-1.).astype(target.dtype),target[selected])
        age[selected] = session_age(t,bars,rows,recipe.block)
        if i<2:
            limit = t.searchsorted(int(np.datetime64('2019-01','m').astype(np.int64)))
            retain = rows<limit
            prefix = session_age(t[:limit],[column[:limit] for column in bars],rows[retain],recipe.block)
            np.testing.assert_array_equal(prefix,age[selected][retain])
        inputs.append(str(path))
    assert np.all((age[support]>=15)&(age[support]<=34))
    label = np.select([age<0,age<15,support,age<35],[4,0,2,1],default=3)
    time = clock%1440
    night = (time>=1080)|(time<480)
    return 2*label+night,sorted(inputs)


def main(raw,logs,out):
    keys,y,end,_,symbols,anchor = anchor_data(logs)
    base,identity,base_hash,archive = incumbent(logs,keys,y)
    paths = [logs/entry/'results.json' for entry in PATHS]
    old,phase_archive,exact = map(read,paths)
    for record in (old,phase_archive,exact):
        assert record['key_sha256']==identity and record['inputs']==archive['inputs']
    assert exact['p386_sha256']==base_hash
    assert phase_archive['groups']==list(GROUPS)
    stores = [paths[2].parent/p for p in ('reopen/reopen.npy','factor/factor.npy','reopen/support.npy')]
    assert [sha(p) for p in stores]==exact['row_artifact_sha256']
    reopen,new,support = (np.load(p,mmap_mode='r',allow_pickle=False) for p in stores)
    assert reopen.shape==(len(keys),2) and new.shape==(len(keys),5) and support.shape==keys.shape
    recipe = module_at('p304_frozen_library_union',P304)
    groups,inputs = phase(raw,keys,y,end,symbols,support,recipe)
    assert inputs==archive['inputs']
    branches = archived_library(logs,keys,anchor,identity)
    dates = (keys//64).astype('datetime64[m]').astype('datetime64[M]')
    names = old['names'][:-1]+exact['names']
    assert len(names)==26
    debug = []
    numbers = []
    overlap = np.r_[np.arange(20),25]
    previous = [0,1,2,3,4,5,6,7,8]
    new_cols = np.r_[np.arange(17,25),25]
    for month in old['months']:
        use = dates==np.datetime64(month)
        columns = [anchor[use],branches['p345'][use]]
        for name in STUDIES:
            a,b,c = branches[name][use].T
            columns.extend((a,c-a,c-b))
        x = np.column_stack((*columns,branches['p360'][use],base[use],reopen[use],new[use],y[use]))
        matrix,counts = summarize(x,groups[use],10)
        phase_matrix = matrix.reshape(5,2,26,26).sum(axis=1)
        collapsed = matrix.sum(axis=0)
        past = phase_archive['monthly'][month]
        ex = exact['monthly'][month]
        assert len(x)==sum(past['counts'])==ex['labels']
        assert counts[4:6].sum()==ex['support']
        np.testing.assert_array_equal(counts.reshape(5,2).sum(axis=1),past['counts'])
        np.testing.assert_allclose(phase_matrix[:,overlap[:,None],overlap],past['gram'],
                                   rtol=4.e-11,atol=3.e-12)
        for candidate,key in ((collapsed,'gram'),(phase_matrix[2],'supported_gram')):
            expected = np.asarray(ex[key])[np.ix_(previous,previous)]
            np.testing.assert_allclose(candidate[np.ix_(new_cols,new_cols)],expected,rtol=4.e-11,atol=3.e-12)
        debug.append(matrix)
        numbers.append(counts)
        print('LIBRARY UNION MONTH',month,len(x),flush=True)
    storage = out/'library.npz'
    np.savez_compressed(storage,grams=np.asarray(debug),counts=np.asarray(numbers))
    save(out/'results.json',dict(months=old['months'],labels=len(keys),names=names,
         groups=list(GROUPS),sessions=['day','night'],key_sha256=identity,inputs=inputs,
         parent_sha256=[sha(p) for p in paths],library_sha256=sha(storage),
         source_sha256=sha(Path(__file__))))
    print('COMPLETE EXACT NATIVE LIBRARY UNION',len(debug),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

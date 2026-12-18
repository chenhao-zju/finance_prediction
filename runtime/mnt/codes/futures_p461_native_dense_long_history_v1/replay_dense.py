"""Replay P459 with four times the nested training density."""
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np

import replay_long_multiscale as sparse


SAMPLE = 16
NAMES = ('dense_recent','dense_long','dense_rotated','dense_ordered')


def fit(past, score, scale, old_patch, score_patch, keys, reference):
    hkeys, target, end, risk, raw = past
    history = (hkeys//64).astype('datetime64[m]').astype('datetime64[M]')
    dates = (keys//64).astype('datetime64[m]').astype('datetime64[M]')
    density = sparse.historical.SAMPLE//SAMPLE
    assert density == 4
    settings = dict(objective='none', learning_rate=.045, num_leaves=27,
                    min_data_in_leaf=380*density, lambda_l2=25.*density,
                    verbosity=-1, num_threads=4, force_col_wise=True,
                    deterministic=True, seed=404, boost_from_average=False)
    hashes = sparse.hash_keys(hkeys)>>np.uint64(32)
    original = hashes % sparse.historical.SAMPLE == 0
    assert (hashes % SAMPLE == 0).all()
    predictions = np.empty((len(keys),len(NAMES)),np.float64)
    folds = {}
    for month in np.unique(dates)[::3]:
        cutoff = int((month-1).astype('datetime64[m]').astype(np.int64))
        mature = end < cutoff
        recent,long = (np.flatnonzero(mature & (history>=month-window-1))
                       for window in sparse.historical.WINDOWS)
        test = np.flatnonzero((dates>=month)&(dates<month+3))
        old = reference['folds'][str(month)]
        assert (original[recent].sum(),original[long].sum()) == (old['recent_rows'],old['long_rows'])
        assert len(test)==old['scored'] and cutoff==old['cutoff']
        typical = np.median(risk[recent])
        for arm, rows in enumerate((recent,long,long,long)):
            signal = (target[rows].astype(np.float64)/risk[rows]).clip(-3.,3.)
            prior = (risk[rows].astype(np.float64)/typical).clip(.5,3.)
            loss = sparse.historical.loss_parts(signal,prior,np.zeros(len(rows),int),0.)

            def objective(p, _):
                terms = loss(p)
                return terms[1], terms[2]

            x = raw[rows]
            if arm>=2:
                x = sparse.extended(x,old_patch[rows],hkeys[rows],arm)
            study = lgb.Dataset(x,label=signal,categorical_feature=[0,1])
            model = lgb.train(settings,study,fobj=objective,num_boost_round=sparse.historical.ROUNDS)
            assert model.num_trees() == 64
            for start in range(0,len(test),65000):
                part = test[start:start+65000]
                x = score[part]
                if arm>=2:
                    x = sparse.extended(x,score_patch[part],keys[part],arm)
                predictions[part,arm] = scale[part]*model.predict(x,raw_score=True,num_threads=4)
        folds[str(month)] = dict(cutoff=cutoff,recent_rows=len(recent),long_rows=len(long),
            latest=int(end[long].max()),before_2018=int((history[long]<np.datetime64('2018-01')).sum()),
            scored=len(test))
        print('DENSE HISTORY FIT',month,len(recent),len(long),flush=True)
    assert np.isfinite(predictions).all()
    return dates,predictions,folds


def join(raw,logs,out,dates,forecast,reference):
    old_archive = logs/'futures_p459_native_long_multiscale_history_v1/long_multiscale_moments.npz'
    assert sparse.sha(old_archive)==reference['archive_sha256']
    with np.load(old_archive,allow_pickle=False) as z:
        original,counts = z['grams'],z['counts']
    months = iter(enumerate(reference['months']))
    base = sparse.bank.summarize
    columns = np.r_[np.arange(25),29]
    matrices = []

    def summarize(rows,groups,size):
        i, month = next(months)
        scored = dates==np.datetime64(month,'M')
        joined = np.column_stack((rows[:,:-1],forecast[scored],rows[:,-1]))
        g,n = base(joined,groups,size)
        legacy = g[:,columns[:,None],columns]
        np.testing.assert_allclose(legacy,original[i][:,columns[:,None],columns],atol=3.e-12,rtol=4.e-11)
        np.testing.assert_array_equal(n,counts[i])
        matrices.append(g)
        return legacy,n

    run = out/'union_replay'
    run.mkdir(exist_ok=True)
    sparse.bank.summarize = summarize
    try:
        sparse.bank.main(raw,logs,run)
    finally:
        sparse.bank.summarize = base
    assert next(months,None) is None
    return np.asarray(matrices),counts


def density_comparison(result,reference):
    pairs = (('dense_ordered','dense_long','long_ordered','long_common'),
             ('dense_ordered','dense_rotated','long_ordered','long_rotated'),
             ('mature_joint','p406_fixed','mature_joint','p406_fixed'))
    dense = result['columns']
    old = reference['columns']
    months = result['months']
    m = np.asarray([result['monthly_moments'][k] for k in months])
    n = np.asarray([reference['monthly_moments'][k] for k in months])

    def ic(v):
        return v[...,1] / np.sqrt(v[...,0]*v[...,2])

    rng = np.random.default_rng(461)
    changes = {}
    for year in ('2018','2019','2020','2021'):
        use = np.array([k.startswith(year) for k in months])
        x,y = m[use],n[use]
        if len(x)==12:
            start = rng.integers(0,12,(20000,6))
        table = {}
        for a,b,c,d in pairs:
            u = x[:,[dense.index(a),dense.index(b)]]
            v = y[:,[old.index(c),old.index(d)]]
            delta = float(np.diff(ic(v.sum(axis=0)))[0]-np.diff(ic(u.sum(axis=0)))[0])
            entry = {'delta':delta}
            if len(x)==12:
                boot = lambda rows: np.diff(ic((rows[start]+rows[(start+1)%12]).sum(axis=1)),axis=1)[:,0]
                entry['paired_95'] = np.quantile(boot(v)-boot(u),[.025,.975]).tolist()
            table[a+'_minus_'+b] = entry
        changes[year] = table
    return changes


def main(raw,logs,out):
    sparse.verify()
    reference_path = logs/'futures_p459_native_long_multiscale_history_v1/results.json'
    reference = json.loads(reference_path.read_text())
    keys,y,end,_,symbols,_ = sparse.anchor_data(logs)
    _,identity,_,manifest = sparse.incumbent(logs,keys,y)
    recipe = sparse.module_at('p304_dense_long',sparse.P304)
    sampling = sparse.historical.SAMPLE
    sparse.historical.SAMPLE = SAMPLE
    try:
        old,score,scale,old_patch,score_patch,files = sparse.collect(raw,keys,y,end,symbols,recipe)
    finally:
        sparse.historical.SAMPLE = sampling
    assert files == reference['inputs'] == manifest['inputs'] and identity == reference['key_sha256']
    dates,forecasts,folds = fit(old,score,scale,old_patch,score_patch,keys,reference)
    del old,score,scale,old_patch,score_patch
    frames,count = join(raw,logs,out,dates,forecasts,reference)
    # Reuse P459's same three contrasts and rename the four absolute forecasts after scoring.
    result = sparse.audit(frames,count,reference['months'],sparse.NAMES)
    rename = dict(zip(sparse.NAMES,NAMES))
    result['columns'] = [rename.get(c,c) for c in result['columns']]
    result['floor'] = {rename.get(c,c): v for c,v in result['floor'].items()}
    for entry in result['annual'].values():
        for field in ('ic','paired_vs_p406'):
            if field in entry:
                entry[field] = {rename.get(c,c): v for c,v in entry[field].items()}
    result['density_comparison'] = density_comparison(result,reference)
    archive = out/'dense_moments.npz'
    np.savez_compressed(archive,grams=frames,counts=count)
    result.update(folds=folds,inputs=files,key_sha256=identity,sample_denominator=SAMPLE,
                  p459_sha256=sparse.sha(reference_path),source_sha256=sparse.sha(Path(__file__)),
                  archive_sha256=sparse.sha(archive))
    target = out/'results.json'
    staged = target.with_suffix('.tmp')
    staged.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    staged.replace(target)
    print('COMPLETE DENSE LONG HISTORY',result['floor'],flush=True)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))

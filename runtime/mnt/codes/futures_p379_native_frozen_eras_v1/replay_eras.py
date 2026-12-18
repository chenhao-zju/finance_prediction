"""Train two disjoint historic native experts before the first scored month."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay_joint import module_at, paths, read
from replay_joint_position import P304
from replay_joint_recent import save
from replay_latent_price import sha
from replay_magnitude import load_p360
from replay_overlap_projection import COLUMNS
from replay_projection_loss import anchor_data


NAMES = ('p360','early_era','late_era','era_average','era_consensus','target')
DATES = ('2014-01','2016-01','2017-12')
MINIMUM = 240


def stamp(value):
    return int(np.datetime64(value,'m').astype(np.int64))


def hash_keys(key):
    x = key.astype(np.uint64)*np.uint64(0xd6e8feb86659fd93)
    return (x^(x>>np.uint64(31)))*np.uint64(0x9e3779b185ebca87)


def native_labels(clock,close,block):
    valid = np.isfinite(close)&(close>0.)
    take = np.flatnonzero(valid[:-30]&valid[30:]&(block[:-30]==block[30:]))
    y = np.full(len(clock),np.nan,np.float32)
    end = np.full(len(clock),-1,np.int64)
    y[take] = close[take+30]/close[take]-1.
    end[take] = clock[take+30]
    return y,end


def raw_history(raw,keys,y,end,symbols,recipe):
    minimum,middle,maximum = map(stamp,DATES)
    official = np.empty((len(keys),len(COLUMNS)),np.float32)
    official_risk = np.empty(len(keys),np.float32)
    old = []
    whitelist = []
    for sid,symbol in enumerate(symbols):
        use = np.flatnonzero(keys%64==sid)
        file = raw/(symbol+'.csv')
        raw_file = pd.read_csv(file,usecols=['Time',*recipe.FIELDS])
        opts = {'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        clock = pd.to_datetime(raw_file.Time,**opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        bars = [raw_file[k].to_numpy(np.float64) for k in recipe.FIELDS]
        absolute = clock*64+sid
        take = clock.searchsorted(keys[use]//64)
        np.testing.assert_array_equal(absolute[take],keys[use])
        target,finish = native_labels(clock,bars[3],recipe.block(clock))
        np.testing.assert_array_equal(target[take],y[use])
        np.testing.assert_array_equal(finish[take],end[use])
        sampled = ((hash_keys(absolute)>>np.uint64(32))%16)==0
        past = (clock>=minimum)&(clock<maximum)&np.isfinite(target)&sampled
        past &= np.where(clock<middle,finish<middle,finish<maximum)
        past = np.flatnonzero(past)
        merged = np.r_[past,take]
        x,risk = recipe.features(clock,bars,merged)
        n = len(past)
        official[use],official_risk[use] = x[n:,COLUMNS],risk[n:]
        old.append((absolute[past],target[past],finish[past],risk[:n],x[:n,COLUMNS]))
        if sid<2:
            cut = clock.searchsorted(minimum)
            # A prefix ending before the first official score must preserve its historical inputs.
            stop = clock.searchsorted(maximum)
            a,b = recipe.features(clock[:stop],[p[:stop] for p in bars],past)
            assert not n or past[0]>=cut
            np.testing.assert_array_equal(a[:,COLUMNS],x[:n,COLUMNS])
            np.testing.assert_array_equal(b,risk[:n])
        whitelist.append(str(file))
        print('FROZEN ERA INPUT',symbol,len(past),len(take),flush=True)
    return [np.concatenate(p) for p in zip(*old)],official,official_risk,sorted(whitelist)


def session(keys):
    minute = (keys//64)%1440
    return ((minute>=1080)|(minute<480)).astype(np.int64)


def features(keys, risk, own):
    minute = (keys//64)%1440
    angle = (2.*np.pi/1440.)*minute
    return np.column_stack((keys%64,session(keys),np.sin(angle),np.cos(angle),np.log(risk),own)).astype(np.float32)


def matched(keys,earliest):
    groups = keys%64*2+session(keys)
    levels = np.unique(groups)
    active = np.zeros(128,bool)
    arms = ([],[])
    hashes = hash_keys(keys)
    for g in levels:
        left,right = (np.flatnonzero((groups==g)&test) for test in (earliest,~earliest))
        length = min(len(left),len(right))
        if length<MINIMUM:
            continue
        active[g] = True
        for out,arm in zip(arms,(left,right)):
            pick = np.argsort(hashes[arm],kind='stable')[:length]
            out.append(arm[pick])
    return tuple(np.sort(np.concatenate(r)) for r in arms),active


def consensus(first,second):
    average = .5*(first+second)
    agreement = np.signbit(first)==np.signbit(second)
    return average,np.where(agreement,average,.25*average)


def verify():
    t = np.arange(80)+stamp('2017-01-01')
    price = 10.+np.arange(len(t))*.02
    flag = np.r_[np.zeros(40,int),np.ones(40,int)]
    y,end = native_labels(t,price,flag)
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(y)),np.r_[0:10,40:50])
    np.testing.assert_array_equal(end[:10],t[30:40])
    a,b = consensus(np.array([1.,-2.,0.]),np.array([3.,3.,1.]))
    np.testing.assert_allclose(a,[2.,.5,.5])
    np.testing.assert_allclose(b,[2.,.125,.5])


def fit(history,keys,own,risk):
    import lightgbm as lgb

    k,y,end,vol,x = history
    lower,middle,upper = map(stamp,DATES)
    earlier = (k//64)<middle
    assert end[earlier].max()<middle and end[~earlier].max()<upper
    picked,capable = matched(k,earlier)
    counts = [np.bincount(k[w]%64*2+session(k[w]),minlength=128) for w in picked]
    np.testing.assert_array_equal(counts[0],counts[1])
    assert len(picked[0])>40000 and np.count_nonzero(capable)>30
    params = dict(objective='regression',learning_rate=.035,num_leaves=27,min_data_in_leaf=500,
                  lambda_l2=40.,verbosity=-1,num_threads=4,force_col_wise=True,deterministic=True,seed=379)
    models,eras = [],[]
    for i,rows in enumerate(picked):
        target = (y[rows]/vol[rows]).clip(-4.,4.)
        base = vol[rows]/np.median(vol[rows])
        weights = base.clip(.5,2.5)
        frame = lgb.Dataset(features(k[rows],vol[rows],x[rows]),label=target,weight=weights,
                            categorical_feature=[0,1])
        model = lgb.train(params,frame,num_boost_round=104)
        models.append(model)
        eras.append(dict(rows=len(rows),first_minute=int((k[rows]//64).min()),last_target=int(end[rows].max()),
                         cutoff=(middle,upper)[i],trees=model.num_trees(),group_counts=counts[i].tolist()))
        print('FROZEN ERA FIT',i,len(rows),eras[-1]['last_target'],flush=True)
    eligible = capable[keys%64*2+session(keys)]
    chosen = np.flatnonzero(eligible)
    forecasts = np.zeros((len(keys),4),np.float64)
    for i in range(0,len(chosen),64000):
        use = chosen[i:i+64000]
        data = features(keys[use],risk[use],own[use])
        a,b = (risk[use]*m.predict(data,num_threads=4) for m in models)
        mean,stable = consensus(a,b)
        forecasts[use] = np.column_stack((a,b,mean,stable))
    return forecasts,eligible,eras,int(earlier.sum()),int((~earlier).sum())


def main(raw,logs,directory):
    verify()
    keys,y,end,_,symbols,_ = anchor_data(logs)
    dates,base,identity,incumbent_sha = load_p360(logs,keys,y)
    recipe = module_at('p304_historic_transfer',P304)
    history,own,risk,inputs = raw_history(raw,keys,y,end,symbols,recipe)
    p324 = paths(logs,'p324_native_overlap_projection')/'results.json'
    assert inputs==read(p324)['inputs']
    pred,supported,eras,early_n,late_n = fit(history,keys,own,risk)
    area = read(paths(logs,'p360_native_price_flow_loops')/'overlay.json')['monthly']
    q = np.eye(4)[0]+.125*np.eye(4)[2]
    monthly = {}
    for date in np.unique(dates):
        month = str(date)
        select = dates==date
        rows = np.column_stack((base[select],pred[select],y[select]))
        gram = rows.T@rows
        previous = area[month]
        h = np.asarray(previous['gram'])
        np.testing.assert_allclose(gram[[0,0,-1],[0,-1,-1]],[q@h@q,q@h[:,-1],h[-1,-1]],
                                   atol=3.e-12,rtol=4.e-11)
        assert len(rows)==previous['labels']
        flag = select&supported
        monthly[month] = dict(labels=len(rows),gram=gram.tolist(),covered=int(flag.sum()),
                              covered_energy=float(np.square(y[flag].astype(np.float64)).sum()))
    save(directory/'results.json',dict(names=list(NAMES),inputs=inputs,monthly=monthly,eras=eras,
                key_sha256=identity,incumbent_overlay_sha256=incumbent_sha,p324_sha256=sha(p324),
                candidate_pre2018_rows=[early_n,late_n],earliest_allowed=stamp(DATES[0]),
                source_sha256=sha(Path(__file__))))
    print('COMPLETE NATIVE ERA TRANSFER',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

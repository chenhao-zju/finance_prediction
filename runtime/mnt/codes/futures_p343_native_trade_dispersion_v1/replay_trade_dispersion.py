"""Isolate volume-weighted within-minute trade-price variance bounds."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from bounds import turnover_scale
from replay_curvature import BOUNDARY
from replay_joint import module_at, paths, read
from replay_joint_position import P304
from replay_latent_price import sha
from replay_overlap_projection import COLUMNS, overlap_weights
from replay_projection_loss import anchor_data, projection

NAMES = ('p324', 'common', 'range_dispersion', 'trade_dispersion', 'dispersion_increment',
         'trade_half', 'increment_quarter')
WINDOWS = (4, 16, 48)
ROUNDS = 64


def dispersion_bounds(low, high, mean):
    """Variance inequalities in the same price unit as the supplied support."""
    symmetric = .25 * np.square(high-low)
    constrained = (high-mean) * (mean-low)
    return symmetric, constrained


def panels(time, bars, amount, at, risk, block):
    _, high, low, close, volume, _ = bars
    scale = np.full(len(time), np.nan)
    # Estimate turnover conversion separately on each side of the archive change.
    at_boundary = np.searchsorted(time, BOUNDARY)
    for rows in (slice(None, at_boundary), slice(at_boundary, None)):
        if len(time[rows]):
            scale[rows] = turnover_scale(time[rows], low[rows], high[rows], close[rows], volume[rows], amount[rows])
    base_ok = np.isfinite(low + high + close + volume + amount + scale)
    base_ok &= (low > 0.) & (low <= close) & (close <= high) & (volume > 0.) & (amount > 0.) & (scale > 0.)
    mean = np.divide(amount, volume*scale, out=np.full(len(time), np.nan), where=base_ok)
    tolerance = 2.e-7 * high
    available = base_ok & (mean >= low-tolerance) & (mean <= high+tolerance)
    good_close = np.isfinite(close) & (close > 0.)
    gap = np.r_[True, (np.diff(time) != 1) | (np.diff(block(time)) != 0)
                | ((time[1:] >= BOUNDARY) != (time[:-1] >= BOUNDARY))
                | ~good_close[1:] | ~good_close[:-1]]
    begin = np.maximum.accumulate(np.where(gap, np.arange(len(time)), 0))
    reference = np.where(good_close[begin], close[begin], 1.)
    mid = np.clip(mean, low, high)
    location = mid/reference-1.
    within_a, within_b = dispersion_bounds(low/reference, high/reference, mid/reference)
    assert np.all(within_b[available]>=0.) and np.all(within_b[available]<=within_a[available]+2.e-16)
    terms = np.column_stack((volume, volume*location, volume*np.square(location),
                             volume*within_a, volume*within_b, np.ones(len(time))))
    prefix = np.vstack((np.zeros(6), np.cumsum(np.where(available[:,None],terms,0.), axis=0)))
    shared = np.full((len(at),len(WINDOWS),3),np.nan,np.float32)
    alternatives = np.full((len(at),len(WINDOWS),2,2),np.nan,np.float32)
    for j, width in enumerate(WINDOWS):
        left = np.maximum(at-width+1,begin[at])
        sample = prefix[at+1] - prefix[left]
        use = (at-left+1==width) & (sample[:,5]>=max(3,(2*width+2)//3)) & (sample[:,0]>0.) & good_close[at]
        loc, moment, na, nb = (sample[use,1:5] / sample[use,:1]).T
        close_coordinate = close[at[use]] / reference[at[use]]
        scale_sq = np.square(risk[use] * close_coordinate)
        between = np.maximum(0.,moment-loc*loc)
        dist = np.clip(((1.+loc)/close_coordinate-1.)/risk[use],-8.,8.)
        shared[use,j] = np.column_stack((dist, np.log1p(np.minimum(100.,between/scale_sq)),
                                        sample[use,5]/width))
        for k, within in enumerate((na,nb)):
            within = np.maximum(within,0.)
            fraction = np.divide(within,within+between,out=np.zeros(len(within)),where=(within+between)>0.)
            alternatives[use,j,k] = np.column_stack((np.log1p(np.minimum(100.,within/scale_sq)),fraction*dist))
    return shared, alternatives


def verify(block):
    low = np.array([1.,1.,2.])
    high = np.array([5.,5.,2.])
    mean = np.array([2.,3.,2.])
    a,b = dispersion_bounds(low,high,mean)
    np.testing.assert_array_equal(a,[4.,4.,0.])
    np.testing.assert_array_equal(b,[3.,4.,0.])
    time = np.arange(600,670)
    volume = np.repeat(10.,len(time))
    close = np.repeat(102.,len(time))
    h,l = close+1.,close-1.
    h[:4],l[:4] = close[:4],close[:4]
    true_mean = close.copy()
    true_mean[4:] += .1
    bars = (close,h,l,close,volume,volume)
    amount = true_mean*volume*3.
    at = np.arange(len(time))
    z,r = panels(time,bars,amount,at,np.ones(len(time))*.001,block)
    assert np.isfinite(z[-1]).all() and np.isfinite(r[-1]).all()
    assert np.all(r[-1,:,1,0]<r[-1,:,0,0])
    for expected,seen in zip((z,r),panels(time[:55],tuple(a[:55] for a in bars),amount[:55],at[:55],
                                          np.ones(55)*.001,block)):
        np.testing.assert_array_equal(expected[:55],seen)


def collect(raw, keys, y, end, symbols, recipe):
    own = np.empty((len(keys),len(COLUMNS)),np.float32)
    common = np.empty((len(keys),len(WINDOWS)*3),np.float32)
    additional = np.empty((len(keys),len(WINDOWS),2,2),np.float32)
    risk = np.empty(len(keys),np.float32)
    index = np.empty(len(keys),np.int32)
    files = []
    for i, name in enumerate(symbols):
        take = np.flatnonzero(keys%64==i)
        path = raw/(name+'.csv')
        files.append(str(path))
        table = pd.read_csv(path,usecols=['Time','Amount',*recipe.FIELDS])
        options = {'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        time = pd.to_datetime(table.Time,**options).to_numpy(dtype='datetime64[m]').astype(np.int64)
        at = time.searchsorted(keys[take]//64)
        np.testing.assert_array_equal(time[at],keys[take]//64)
        bars = tuple(table[k].to_numpy(np.float64) for k in recipe.FIELDS)
        close = bars[3]
        np.testing.assert_array_equal(time[at+30],end[take])
        np.testing.assert_array_equal((close[at+30]/close[at]-1.).astype(y.dtype),y[take])
        x, rv = recipe.features(time,bars,at)
        amt = table.Amount.to_numpy(np.float64)
        z, group = panels(time,bars,amt,at,rv,recipe.block)
        if i<2:
            cut = time.searchsorted(int(np.datetime64('2019-01','m').astype(np.int64)))
            keep = at<cut
            short_bars = tuple(a[:cut] for a in bars)
            prefix, prefix_risk = recipe.features(time[:cut],short_bars,at[keep])
            np.testing.assert_array_equal(prefix,x[keep])
            np.testing.assert_array_equal(prefix_risk,rv[keep])
            for a,b in zip((z[keep],group[keep]),panels(time[:cut],short_bars,amt[:cut],at[keep],rv[keep],recipe.block)):
                np.testing.assert_array_equal(a,b)
        own[take], risk[take], index[take] = x[:,COLUMNS],rv,at
        common[take], additional[take] = z.reshape(len(take),-1),group
        print('DISPERSION INPUT',name,len(take),int(np.isfinite(z[:,0,0]).sum()),flush=True)
    return own,common,additional,risk,index,sorted(files)


def fit(keys,y,end,state,base,own,common,additional,risk,index,uniqueness):
    import lightgbm as lgb

    clock=keys//64
    dates=clock.astype('datetime64[m]').astype('datetime64[M]')
    phase=2.*np.pi*(clock%1440)/1440.
    symbol,state=keys%64,state%4
    group=symbol*4+state
    anchor=base/risk
    context=np.column_stack((symbol,state,np.sin(phase),np.cos(phase),anchor.clip(-12.,12.))).astype(np.float32)
    hashed=(keys.astype(np.uint64)*np.uint64(0xd6e8feb86659fd93))>>32
    support=np.isfinite(common[:,0])
    sampled=(hashed%32==0)&support
    res=np.zeros((len(keys),3))
    settings=dict(learning_rate=.045,num_leaves=18,min_data_in_leaf=450,lambda_l2=32.,objective='regression',
                  verbosity=-1,num_threads=4,force_col_wise=True,deterministic=True,seed=343)

    def design(rows, variant):
        shared = (context[rows],own[rows],common[rows])
        if variant:
            extra=additional[rows,:,variant-1,:].reshape(len(rows),-1)
            shared=(*shared,extra)
        return np.column_stack(shared)

    folds={}
    for date in np.unique(dates)[6::3]:
        cutoff=int((date-1).astype('datetime64[m]').astype(np.int64))
        available=(dates>=date-16)&(dates<date-1)&(end<cutoff)
        full=np.flatnonzero(available)
        ready=np.flatnonzero(available&sampled)
        out=np.flatnonzero((dates>=date)&(dates<date+3)&support)
        p=base[ready]
        slope=(p@y[ready])/(p@p)
        assert slope>.05 and len(ready)>8000
        raw=(y[ready]/slope-p)/risk[ready]
        primary=(risk[ready]/np.median(risk[ready])).clip(.5,3.).astype(np.float64)
        weight,_=overlap_weights(index,symbol,full,ready,primary,uniqueness)
        bounded=raw.clip(-3.,3.)
        project,_,_=projection(anchor[ready],group[ready],weight,120)
        target=bounded-project(bounded)
        models=[]
        for i in range(3):
            data=lgb.Dataset(design(ready,i),label=target,weight=weight,categorical_feature=[0,1])
            models.append(lgb.train(settings,data,num_boost_round=ROUNDS))
        for start in range(0,len(out),64000):
            rows=out[start:start+64000]
            for i,m in enumerate(models):
                res[rows,i]=.2*risk[rows]*m.predict(design(rows,i),num_threads=4)
        folds[str(date)]=dict(rows=len(ready),full_rows=len(full),cutoff=cutoff,last=int(end[ready].max()),
                              latest_full=int(end[full].max()),scored=len(out),trees=[m.num_trees() for m in models])
        print('DISPERSION FIT',date,len(ready),len(out),flush=True)
    return dates,res,folds,support


def main(raw,logs,out):
    archive=paths(logs,'p331_native_multiscale_detail')
    witness=read(archive/'results.json')
    p324=paths(logs,'p324_native_overlap_projection')/'results.json'
    earlier=read(p324)
    rows=archive/'baseline_increment.npz'
    assert sha(rows)==witness['baseline_export_sha256']
    keys,y,end,state,symbols,base=anchor_data(logs)
    with np.load(rows,allow_pickle=False) as stored:
        assert str(stored['source_sha256'])==sha(p324)==witness['p324_sha256']
        np.testing.assert_array_equal(stored['keys'],keys)
        base+=stored['increment']
    recipe=module_at('p304_trade_dispersion_inputs',P304)
    verify(recipe.block)
    own,common,additional,risk,index,files=collect(raw,keys,y,end,symbols,recipe)
    assert files==earlier['inputs']
    dates,pred,folds,support=fit(keys,y,end,state,base,own,common,additional,risk,index,recipe.uniqueness)
    monthly={}
    for date in np.unique(dates):
        use=dates==date
        p,t=base[use],y[use]
        a,b,c=pred[use].T
        x=np.column_stack((p,p+a,p+b,p+c,p+.5*(c-b),p+.5*c,p+.25*(c-b),t))
        g=x.T@x
        old=earlier['monthly'][str(date)]
        assert len(t)==old['labels']
        known=np.asarray(old['gram'])
        np.testing.assert_allclose(g[(0,0,-1),(0,-1,-1)],known[(8,8,-1),(8,-1,-1)],atol=3e-12,rtol=4e-11)
        selected=support[use]
        monthly[str(date)]=dict(labels=len(t),gram=g.tolist(),covered=int(selected.sum()),
                                covered_energy=float(np.square(t[selected].astype(np.float64)).sum()))
    report=dict(names=NAMES,monthly=monthly,folds=folds,inputs=files,p324_sha256=sha(p324),
                baseline_export_sha256=sha(rows),source_sha256=sha(Path(__file__)),
                turnover_source_sha256=sha(Path(sys.modules[turnover_scale.__module__].__file__)))
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(out)
    print('COMPLETE',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

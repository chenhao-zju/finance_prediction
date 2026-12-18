"""Fit a causal cross-product lead-lag network on completed native trading days."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay_curvature import BOUNDARY
from replay_day_paths import DAY_OFFSET, DAY_WIDTH, groups, panels
from replay_joint import module_at, paths, read
from replay_joint_position import P304
from replay_joint_recent import save
from replay_latent_price import sha
from replay_magnitude import NAMES as MAG_NAMES, amplitude, load_p360
from replay_overlap_projection import COLUMNS
from replay_projection_loss import anchor_data
from replay_trade_dispersion import fit

WINDOWS=(45,120)
NAMES=('p386','common','placebo','actual','actual_minus_placebo')
SWITCH_DAY=(BOUNDARY-DAY_OFFSET)//DAY_WIDTH


def lead_lag(response, fast, slow, today):
    ok_x=np.isfinite(fast)&np.isfinite(slow)
    ok_y=np.isfinite(response)
    y=np.where(ok_y,response,0.)
    n=ok_y.astype(np.float64).T@ok_x
    mask=np.eye(len(today),dtype=bool)
    available=np.isfinite(today)
    out=np.full((len(today),2),np.nan,np.float64)
    for i, lagged in enumerate((slow,fast)):
        x=np.where(ok_x,lagged,0.)
        overlap=ok_y.astype(np.float64).T@(x*x)+.8
        weights=(y.T@x)/overlap
        weights*=n/(n+25.)
        weights[mask|(n<20)|~available[None,:]]=0.
        weight_norm=np.abs(weights).sum(axis=1)
        np.divide(weights@np.where(available,today,0.),weight_norm,
                  out=out[:,i],where=weight_norm>0.)
    return out


def network(days, values, target):
    """At target day d only read daily summaries with day id strictly smaller than d."""
    features=np.full((len(target),values.shape[1],6),np.nan,np.float32)
    extra=np.full((len(target),values.shape[1],2,len(WINDOWS)),np.nan,np.float32)
    for early in (True,False):
        phase=(days<SWITCH_DAY) if early else (days>SWITCH_DAY)
        enough=np.isfinite(values[...,0]).sum(axis=1)>=8
        filtered=days[phase&enough]
        table=values[phase&enough]
        valid=np.isfinite(table)
        num=valid.sum(axis=1,keepdims=True)
        total=np.nansum(table,axis=1,keepdims=True)
        leave_one=(total-np.where(valid,table,0.))/np.maximum(num-valid,1)
        centered=np.where(valid,table-leave_one,np.nan)
        own_phase=(target<SWITCH_DAY) if early else (target>SWITCH_DAY)
        if not phase.any():
            continue
        for row in np.flatnonzero(own_phase):
            stop=int(filtered.searchsorted(target[row],side='left'))
            if stop<32 or target[row]-filtered[stop-1]>10:
                continue
            latest=centered[stop-1]
            features[row,:,:3]=latest
            features[row,:,3:]=(np.broadcast_to(total[stop-1]/np.maximum(num[stop-1],1),latest.shape))
            # Both estimates see the same response dates and predictor availability.
            # The matched control substitutes the sixth preceding active day for the first.
            for j,span in enumerate(WINDOWS):
                first=max(6,stop-span)
                extra[row,:,:,j]=lead_lag(centered[first:stop,:,0],centered[first-1:stop-1,:,1],
                                          centered[first-6:stop-6,:,1],latest[:,1])
    return features,extra


def verify():
    rng=np.random.default_rng(388)
    target=rng.normal(size=(150,10))
    placebo=rng.normal(size=(150,10))
    learned=rng.normal(size=(150,10))
    learned[:,1]=target[:,0]
    present=np.zeros(10)
    present[1]=1.
    test=lead_lag(target,learned,placebo,present)
    assert test[0,1]>.4 and abs(test[0,0])<.3
    p=np.arange(SWITCH_DAY-175,SWITCH_DAY-10)
    values=rng.normal(size=(len(p),10,3))
    asked=p[60:120]
    full=network(p,values,asked)
    limit=np.searchsorted(p,asked[-1])
    for seen,short in zip(full,network(p[:limit],values[:limit],asked)):
        np.testing.assert_array_equal(seen,short)


def collect(raw,keys,y,end,symbols,recipe):
    own=np.empty((len(keys),len(COLUMNS)),np.float32)
    daily_own=np.empty((len(keys),12),np.float32)
    risk=np.empty(len(keys),np.float32)
    position=np.empty(len(keys),np.int32)
    tables=[]
    files=[]
    for i,symbol in enumerate(symbols):
        path=raw/(symbol+'.csv')
        frame=pd.read_csv(path,usecols=['Time',*recipe.FIELDS])
        opts={'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        t=pd.to_datetime(frame.Time,**opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        bars=tuple(frame[k].to_numpy(np.float64) for k in recipe.FIELDS)
        select=np.flatnonzero(keys%64==i)
        at=t.searchsorted(keys[select]//64)
        np.testing.assert_array_equal(t[at],keys[select]//64)
        np.testing.assert_array_equal(t[at+30],end[select])
        c=bars[3]
        np.testing.assert_array_equal((c[at+30]/c[at]-1.).astype(y.dtype),y[select])
        x,r=recipe.features(t,bars,at)
        prior,_=panels(t,bars,at)
        _,d,_,summary,_,_=groups(t,bars)
        good=d!=SWITCH_DAY
        assert np.all(np.diff(d[good])>0)
        tables.append((d[good],summary[good][:,[0,2,1]]))
        own[select],daily_own[select],risk[select],position[select]=x[:,COLUMNS],prior.reshape(len(at),-1),r,at
        files.append(str(path))
        print('DAILY PEER INPUT',symbol,len(at),flush=True)
    all_days=np.unique(np.concatenate([d for d,_ in tables]))
    table=np.full((len(all_days),len(symbols),3),np.nan)
    for i,(d,x) in enumerate(tables):
        table[all_days.searchsorted(d),i]=x
    row_days=(keys//64-DAY_OFFSET)//DAY_WIDTH
    unique_days,location=np.unique(row_days,return_inverse=True)
    common,extra=network(all_days,table,unique_days)
    use=unique_days<unique_days[len(unique_days)//2]
    there=all_days<unique_days[len(unique_days)//2]
    for a,b in zip((common,extra),network(all_days[there],table[there],unique_days[use])):
        np.testing.assert_array_equal(a[use],b)
    x=common[location,keys%64]
    a=extra[location,keys%64][:,None]
    common=np.column_stack((x,daily_own))
    return own,common,a,risk,position,sorted(files)


def incumbent(logs,keys,y):
    dates,p,identity,hash360=load_p360(logs,keys,y)
    folder=logs/'futures_p386_native_day_magnitude_joint_v1'
    path=folder/'results.json'
    archive=read(path)
    assert identity==archive['key_sha256'] and hash360==archive['incumbent_overlay_sha256']
    arrays={}
    for arm in ('day','magnitude'):
        stored=folder/arm/'values.npy'
        assert sha(stored)==archive['provenance'][arm]['stored_values_sha256']
        arrays[arm]=np.load(stored,mmap_mode='r',allow_pickle=False)
    base=np.empty(len(keys))
    w=np.eye(8)[0]+.25*np.eye(8)[1]+np.eye(8)[4]+.25*np.eye(8)[6]
    for date in np.unique(dates):
        selected=dates==date
        scores=arrays['magnitude'][selected].astype(np.float64)
        scale=amplitude(np.ones(len(scores)),scores[:,1:],scores[:,0])[:,MAG_NAMES.index('permuted_-1')]
        b=(p[selected]+.25*arrays['day'][selected,1])*scale
        base[selected]=b
        g=np.asarray(archive['monthly'][str(date)]['gram'])
        target=y[selected].astype(np.float64)
        np.testing.assert_allclose([b@b,b@target,target@target],[w@g@w,w@g[:,-1],g[-1,-1]],
                                   rtol=4.e-11,atol=3.e-12)
    return base,identity,sha(path),archive


def main(raw,logs,out):
    verify()
    keys,y,end,state,symbols,_=anchor_data(logs)
    base,identity,upstream,archive=incumbent(logs,keys,y)
    recipe=module_at('p304_completed_peer_features',P304)
    own,common,extra,risk,index,files=collect(raw,keys,y,end,symbols,recipe)
    assert files==archive['inputs']
    # Equal feature support for both network variants and the common-only model.
    ready=np.isfinite(extra).all(axis=(1,2,3))&np.isfinite(common[:,0])
    common[~ready,0]=np.nan
    dates,pred,folds,support=fit(keys,y,end,state,base,own,common,extra,risk,index,recipe.uniqueness)
    np.testing.assert_array_equal(ready,support)
    np.testing.assert_array_equal(pred[~support],0.)
    monthly={}
    for date in np.unique(dates):
        use=dates==date
        a,b,c=pred[use].T
        target=y[use].astype(np.float64)
        x=np.column_stack((base[use],a,b,c,c-b,target))
        covered=support[use]
        monthly[str(date)]=dict(labels=len(target),gram=(x.T@x).tolist(),covered=int(covered.sum()),
                                 covered_energy=float(target[covered]@target[covered]))
    save(out/'results.json',dict(names=list(NAMES),monthly=monthly,folds=folds,inputs=files,key_sha256=identity,
         p386_sha256=upstream,trainer_sha256=sha(Path(sys.modules[fit.__module__].__file__)),source_sha256=sha(Path(__file__))))
    print('COMPLETE NATIVE DAILY PEER LEAD LAG',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

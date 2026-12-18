"""Test the ordering of raw price, volume and position summaries across completed days."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay_curvature import BOUNDARY
from replay_joint import module_at, paths, read
from replay_joint_position import P304
from replay_joint_recent import save
from replay_latent_price import sha
from replay_magnitude import load_p360
from replay_overlap_projection import COLUMNS
from replay_projection_loss import anchor_data
from replay_trade_dispersion import fit

WIDTHS=(4,12)
NAMES=('p360','unordered','rotated','chronological','chronological_minus_rotated')
DAY_WIDTH=1440
DAY_OFFSET=18*60


def groups(t,bars):
    o,h,l,c,v,oi=bars
    day=(t-DAY_OFFSET)//DAY_WIDTH
    phase=t>=BOUNDARY
    continuous=np.r_[False,(np.diff(t)==1)&(np.diff(day)==0)&(np.diff(phase)==0)]
    start=np.flatnonzero(np.r_[True,(np.diff(day)!=0)|(np.diff(phase)!=0)])
    count=np.diff(np.r_[start,len(t)])
    group=np.repeat(np.arange(len(start)),count)
    valid=np.isfinite(o+h+l+c)&(l>0.)&(l<=c)&(c<=h)&(l<=o)&(o<=h)
    oi_ok=np.isfinite(oi)&(oi>=0.)
    eligible=np.isfinite(v)&(v>0.)&valid
    ret=np.zeros(len(t))
    available=np.flatnonzero(continuous&valid&np.r_[False,valid[:-1]])
    ret[available]=np.log(c[available]/c[available-1])
    moves=np.where(eligible,np.sign(ret)*v,0.)
    vol=np.add.reduceat(np.where(eligible,v,0.),start)
    wanted=np.isfinite(vol)&(vol>0.)&(count>=75)
    last=start+count-1
    wanted &= valid[start]&valid[last]&oi_ok[start]&oi_ok[last]
    mx=np.maximum.reduceat(np.where(valid,h,-np.inf), start)
    mn=np.minimum.reduceat(np.where(valid,l,np.inf), start)
    den=np.ones(len(start))
    den[wanted]=np.maximum(np.log(mx[wanted]/mn[wanted]),1.e-6)
    x=np.full((len(start),5),np.nan)
    j=np.flatnonzero(wanted)
    x[j,0]=np.clip(np.add.reduceat(ret,start)[j]/den[j],-4.,4.)
    x[j,1]=np.clip((oi[last[j]]-oi[start[j]])/vol[j],-2.,2.)
    x[j,2]=np.add.reduceat(moves,start)[j]/vol[j]
    x[j,3]=np.log1p(1.e6*np.add.reduceat(ret*ret,start)[j])
    x[j,4]=np.clip((np.log(c[last[j]])-np.log(c[start[j]]))/den[j],-1.,1.)
    return group,day[start],phase[start],x,mx,mn


def panels(t,bars,at):
    group,day,phase,x,mx,mn=groups(t,bars)
    current=group[at]
    close=bars[3][at]
    common=np.full((len(at),len(WIDTHS),6),np.nan,np.float32)
    extra=np.full((len(at),len(WIDTHS),2,5),np.nan,np.float32)
    age=np.arange(len(day))
    for w,width in enumerate(WIDTHS):
        weight=np.exp2(-np.arange(width-1,-1,-1)/(width/3.))
        weight/=weight.sum()
        rotated=np.roll(weight,width//2)
        valid=age>=width
        now=age[valid]
        prior=now[:,None]-np.arange(width,0,-1)[None,:]
        sample=x[prior]
        ready=(np.isfinite(sample).all(axis=(1,2))&(phase[now]==phase[prior[:,0]])&
               (day[now]-day[prior[:,0]]<=2*width+12))
        index=now[ready]
        samples=sample[ready]
        plain=samples.mean(axis=1)
        standard=np.full((len(day),5),np.nan)
        standard[index]=plain
        common[:,w,:5]=standard[current]
        low=np.full(len(day),np.nan)
        high=low.copy()
        low[index]=np.min(mn[prior[ready]],axis=1)
        high[index]=np.max(mx[prior[ready]],axis=1)
        span=np.maximum(high[current]-low[current],5.e-7*close)
        common[:,w,5]=np.clip((2.*close-high[current]-low[current])/span,-5.,5.)
        for arm,coeff in enumerate((rotated,weight)):
            dev=np.full((len(day),5),np.nan)
            dev[index]=np.einsum('nwc,w->nc',samples,coeff)-plain
            extra[:,w,arm]=dev[current]
    return common,extra


def verify():
    days=22
    n=90
    t=((np.arange(days)+17000)*DAY_WIDTH+DAY_OFFSET)[:,None]+np.arange(n)[None,:]
    t=t.ravel()
    daily=np.repeat(np.arange(days),n)
    o=100.+.05*daily+np.tile(np.arange(n),days)*.001
    bars=(o,o+.001,o-.002,o+.0005,np.ones(len(t)),np.arange(len(t),dtype=float))
    at=np.arange(len(t))
    common,extra=panels(t,bars,at)
    assert not np.isfinite(common[4*n-1]).any()
    assert np.isfinite(common[12*n]).all() and np.isfinite(extra[12*n]).all()
    assert np.any(extra[12*n,0,0]!=extra[12*n,0,1])
    stop=17*n+10
    for full,partial in zip((common,extra),panels(t[:stop],tuple(a[:stop] for a in bars),at[:stop])):
        np.testing.assert_array_equal(full[:stop],partial)
    # All history descriptors are fixed within a day, except current price location.
    np.testing.assert_array_equal(common[15*n,:,:5],common[15*n+n-1,:,:5])
    np.testing.assert_array_equal(extra[15*n],extra[15*n+n-1])


def collect(raw, keys, y, end, symbols, recipe):
    own=np.empty((len(keys),len(COLUMNS)),np.float32)
    common=np.empty((len(keys),len(WIDTHS)*6),np.float32)
    extra=np.empty((len(keys),len(WIDTHS),2,5),np.float32)
    risk=np.empty(len(keys),np.float32)
    position=np.empty(len(keys),np.int32)
    files=[]
    for i,symbol in enumerate(symbols):
        path=raw/(symbol+'.csv')
        frame=pd.read_csv(path,usecols=['Time',*recipe.FIELDS])
        options={'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        t=pd.to_datetime(frame.Time,**options).to_numpy(dtype='datetime64[m]').view(np.int64)
        use=np.flatnonzero(keys%64==i)
        at=t.searchsorted(keys[use]//64)
        bars=tuple(frame[k].to_numpy(np.float64) for k in recipe.FIELDS)
        close=bars[3]
        np.testing.assert_array_equal(t[at],keys[use]//64)
        np.testing.assert_array_equal(t[at+30],end[use])
        np.testing.assert_array_equal((close[at+30]/close[at]-1.).astype(y.dtype),y[use])
        own_features,rv=recipe.features(t,bars,at)
        a,b=panels(t,bars,at)
        if i<2:
            stop=t.searchsorted(int(np.datetime64('2019-01','m').astype(np.int64)))
            before=at<stop
            for actual,prefix in zip((a,b),panels(t[:stop],tuple(v[:stop] for v in bars),at[before])):
                np.testing.assert_array_equal(actual[before],prefix)
        own[use],risk[use],position[use]=own_features[:,COLUMNS],rv,at
        common[use],extra[use]=a.reshape(len(use),-1),b
        files.append(str(path))
        print('COMPLETED DAY PATH INPUT',symbol,len(use),int(np.isfinite(a[:,0,0]).sum()),flush=True)
    return own,common,extra,risk,position,sorted(files)


def main(raw,logs,out):
    verify()
    keys,y,end,state,symbols,_=anchor_data(logs)
    dates,p,identity,incumbent_sha=load_p360(logs,keys,y)
    recipe=module_at('p304_completed_day_features',P304)
    own,shared,extra,risk,index,files=collect(raw,keys,y,end,symbols,recipe)
    prior=paths(logs,'p324_native_overlap_projection')/'results.json'
    assert read(prior)['inputs']==files
    fitted,q,folds,support=fit(keys,y,end,state,p,own,shared,extra,risk,index,recipe.uniqueness)
    np.testing.assert_array_equal(fitted,dates)
    np.testing.assert_array_equal(q[~support],0.)
    monthly={}
    for date in np.unique(dates):
        sel=dates==date
        a,b,c=q[sel].T
        t=y[sel].astype(np.float64)
        x=np.column_stack((p[sel],a,b,c,c-b,t))
        covered=support[sel]
        monthly[str(date)]=dict(labels=len(t),covered=int(covered.sum()),gram=(x.T@x).tolist(),
                                 covered_energy=float(t[covered]@t[covered]))
    save(out/'results.json',dict(names=list(NAMES),monthly=monthly,folds=folds,inputs=files,
         key_sha256=identity,incumbent_overlay_sha256=incumbent_sha,p324_sha256=sha(prior),
         trainer_sha256=sha(Path(sys.modules[fit.__module__].__file__)),source_sha256=sha(Path(__file__))))
    print('COMPLETE NATIVE COMPLETED DAY PATHS',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

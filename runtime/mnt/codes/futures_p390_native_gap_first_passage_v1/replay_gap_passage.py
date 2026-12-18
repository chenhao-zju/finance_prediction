"""Test the chronology of observed gap retracement after eligible reopenings."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

from replay_curvature import BOUNDARY
from replay_daily_peers import incumbent
from replay_joint import module_at
from replay_joint_position import P304
from replay_joint_recent import save
from replay_latent_price import sha
from replay_overlap_projection import COLUMNS
from replay_projection_loss import anchor_data
from replay_trade_dispersion import fit

NAMES=('p386','common','placebo','actual','actual_minus_placebo')
LEVELS=(.25,.5,1.)


@njit
def extract(t,opening,close,cuts,at,risk):
    common=np.full((len(at),12),np.nan,np.float32)
    extra=np.full((len(at),1,2,6),np.nan,np.float32)
    start,cursor=0,0
    for i in range(len(t)):
        if cuts[i]:
            start=i
        if cursor>=len(at) or at[cursor]!=i:
            continue
        row=cursor
        cursor+=1
        age=i-start
        if start==0 or age<4 or age>90 or not np.isfinite(risk[row]) or risk[row]<=0.:
            continue
        duration=t[start]-t[start-1]
        if duration<6 or duration>840 or (t[start]>=BOUNDARY)!=(t[start-1]>=BOUNDARY):
            continue
        gap=opening[start]-close[start-1]
        if not np.isfinite(gap) or abs(gap)<.15*opening[start]*risk[row] or opening[start]<=0.:
            continue
        p0=opening[start]
        achieved=(p0-close[i])/gap
        first_seen=np.full(3,-1,np.int64)
        last_seen=np.full(3,-1,np.int64)
        occupancy=np.zeros(3)
        smallest=achieved
        largest=achieved
        for j in range(start,i):
            value=(p0-close[j])/gap
            if not np.isfinite(value):
                break
            smallest=min(smallest,value)
            largest=max(largest,value)
            for k in range(3):
                if value>=LEVELS[k]:
                    if first_seen[k]<0:
                        first_seen[k]=j-start
                    last_seen[k]=j-start
                    occupancy[k]+=1.
        common[row,0]=min(8.,max(-8.,gap/(p0*risk[row])))
        common[row,1]=min(8.,max(-8.,achieved))
        common[row,2]=np.log1p(age)
        common[row,3]=np.log1p(duration)
        common[row,4]=min(8.,max(-8.,smallest))
        common[row,5]=min(8.,max(-8.,largest))
        for k in range(3):
            first,latest=first_seen[k],last_seen[k]
            common[row,6+k]=occupancy[k]/age
            common[row,9+k]=1.0 if achieved>=LEVELS[k] else 0.0
            if first>=0:
                extra[row,0,1,2*k]=(age-first)/age
                extra[row,0,1,2*k+1]=(age-latest)/age
                extra[row,0,0,2*k]=(latest+1)/age
                extra[row,0,0,2*k+1]=(first+1)/age
            else:
                # For unreached thresholds both encodings are zero. The terminal
                # close is represented identically by the common threshold flags.
                extra[row,0,:,2*k:2*k+2]=0.
    assert cursor==len(at)
    return common,extra


def panel(t,bars,at,risk,block):
    o,h,l,c=bars[:4]
    valid=np.isfinite(o+h+l+c)&(l>0.)&(l<=o)&(h>=o)&(l<=c)&(h>=c)
    phase=t>=BOUNDARY
    cuts=np.r_[True,(np.diff(t)!=1)|(np.diff(block(t))!=0)|(np.diff(phase)!=0)|~valid[1:]|~valid[:-1]]
    return extract(t,np.where(valid,o,np.nan),np.where(valid,c,np.nan),cuts,at,risk)


def verify(block):
    t=np.r_[np.arange(600,630),np.arange(646,680)]
    p=np.repeat(100.,len(t))
    p[30:35]=[104.,101.,103.,100.,104.]
    o=p.copy()
    o[30]=104.
    bars=(o,np.maximum(o,p)+.1,np.minimum(o,p)-.1,p,p,p)
    at=np.arange(len(t))
    px=np.full(len(t),.005)
    a,b=panel(t,bars,at,px,block)
    assert not np.isfinite(a[33]).any() and np.isfinite(a[34]).all()
    np.testing.assert_allclose(b[34,0,1,4:],[.25,.25])
    np.testing.assert_allclose(b[34,0,0,4:],[1.,1.])
    n=45
    for original,prefix in zip((a,b),panel(t[:n],tuple(z[:n] for z in bars),at[:n],px[:n],block)):
        np.testing.assert_array_equal(original[:n],prefix)


def collect(raw,keys,y,end,symbols,recipe):
    own=np.empty((len(keys),len(COLUMNS)),np.float32)
    common=np.empty((len(keys),12),np.float32)
    extra=np.empty((len(keys),1,2,6),np.float32)
    risk=np.empty(len(keys),np.float32)
    index=np.empty(len(keys),np.int32)
    files=[]
    for i,symbol in enumerate(symbols):
        path=raw/(symbol+'.csv')
        frame=pd.read_csv(path,usecols=['Time',*recipe.FIELDS])
        opts={'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        t=pd.to_datetime(frame.Time,**opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        bars=tuple(frame[k].to_numpy(np.float64) for k in recipe.FIELDS)
        which=np.flatnonzero(keys%64==i)
        at=t.searchsorted(keys[which]//64)
        close=bars[3]
        np.testing.assert_array_equal(t[at],keys[which]//64)
        np.testing.assert_array_equal(t[at+30],end[which])
        np.testing.assert_array_equal((close[at+30]/close[at]-1.).astype(y.dtype),y[which])
        x,r=recipe.features(t,bars,at)
        a,b=panel(t,bars,at,r,recipe.block)
        if i<2:
            n=t.searchsorted(int(np.datetime64('2019-01','m').astype(np.int64)))
            use=at<n
            for actual,prefix in zip((a,b),panel(t[:n],tuple(v[:n] for v in bars),at[use],r[use],recipe.block)):
                np.testing.assert_array_equal(actual[use],prefix)
        own[which],risk[which],index[which]=x[:,COLUMNS],r,at
        common[which],extra[which]=a,b
        files.append(str(path))
        print('GAP PASSAGE INPUT',symbol,len(at),int(np.isfinite(a[:,0]).sum()),flush=True)
    return own,common,extra,risk,index,sorted(files)


def main(raw,logs,out):
    keys,y,end,state,symbols,_=anchor_data(logs)
    base,identity,upstream,archive=incumbent(logs,keys,y)
    recipe=module_at('p304_gap_passage_features',P304)
    verify(recipe.block)
    own,common,extra,risk,index,files=collect(raw,keys,y,end,symbols,recipe)
    assert files==archive['inputs']
    dates,pred,folds,support=fit(keys,y,end,state,base,own,common,extra,risk,index,recipe.uniqueness)
    np.testing.assert_array_equal(pred[~support],0.)
    monthly={}
    for date in np.unique(dates):
        use=dates==date
        a,b,c=pred[use].T
        t=y[use].astype(np.float64)
        x=np.column_stack((base[use],a,b,c,c-b,t))
        covered=support[use]
        monthly[str(date)]=dict(labels=len(t),gram=(x.T@x).tolist(),covered=int(covered.sum()),
                                 covered_energy=float(t[covered]@t[covered]))
    save(out/'results.json',dict(names=list(NAMES),monthly=monthly,folds=folds,inputs=files,key_sha256=identity,
         p386_sha256=upstream,trainer_sha256=sha(Path(sys.modules[fit.__module__].__file__)),source_sha256=sha(Path(__file__))))
    print('COMPLETE NATIVE GAP FIRST PASSAGE',len(monthly),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

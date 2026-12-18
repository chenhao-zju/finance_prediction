"""Rebuild P263 and assess where a historical trend gate can help."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay_curvature import signal, weight_direction
from replay_covariance import recent_weights
from replay_latent_price import sha


NAMES=('p261','linear','cubic','p263','cubic_difference','fixed_half','global_gate','state_gate','strength_gate')
HORIZONS=(0,5,15,30)


def raw_features(raw,keys,y,end,symbols):
    features=np.empty((len(keys),12))
    parts=np.full((len(keys),3),np.nan)
    paths=[]
    for i,name in enumerate(symbols):
        path=raw/(name+'.csv')
        paths.append(str(path))
        rows=np.flatnonzero(keys%64==i)
        bars=pd.read_csv(path,usecols=['Time','Close'])
        parse={'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        time=pd.to_datetime(bars.Time,**parse).to_numpy(dtype='datetime64[m]').view(np.int64)
        close=bars.Close.to_numpy(np.float64)
        at=time.searchsorted(keys[rows]//64)
        np.testing.assert_array_equal(time[at],keys[rows]//64)
        features[rows]=signal(time,close)[at]
        valid=np.isfinite(y[rows])
        points=at[valid,None]+np.asarray(HORIZONS)[None]
        np.testing.assert_array_equal(time[points[:,-1]],end[rows][valid])
        prices=close[points]
        np.testing.assert_array_equal((prices[:,-1]/prices[:,0]-1).astype(y.dtype),y[rows][valid])
        parts[rows[valid]]=np.diff(prices,axis=1)/prices[:,:1]
        print('ATTRIBUTION RAW',name,int(valid.sum()),flush=True)
    return features,parts,paths


def trend_forecast(grams, months, m, group, x):
    idx=np.flatnonzero((months>=m-13)&(months<m-1))
    correction=np.zeros((len(x),3))
    if len(idx)>=6:
        hist=grams[idx]
        e=hist[:,:,0,0].sum(axis=1)
        h=np.einsum('m,mgij->gij',np.median(e)*recent_weights(idx)/e,hist)
        total=h.sum(axis=0)
        slope=total[0,-1]/total[0,0]
        pooled=h+.25*(h[:,0,0]/total[0,0])[:,None,None]*total
        if slope>.05:
            for j,w in enumerate((4,8,12)):
                weight=weight_direction(pooled,w,slope)[group]
                correction[:,j]=np.einsum('ij,ij->i',x[:,1:w+1],weight)
    return correction


def optimal_halfline(g, upper=1.25):
    """Maximize historical cosine along one bounded forecast increment."""
    pp,pd,py=g[0]
    dd,dy=g[1,1:]
    direction=dy*pp-py*pd
    slope=dy*pd-py*dd
    candidates=np.array([0.,upper,(-direction/slope) if slope<0. else 0.]).clip(0.,upper)
    var=pp+2.*candidates*pd+candidates**2*dd
    level=np.divide(py+candidates*dy,np.sqrt(np.maximum(var,1e-25)))
    return float(candidates[np.argmax(level)])


def coefficients(grams, months, month):
    arrived=(months>=month-13)&(months<month-1)
    if arrived.sum()<6:
        return np.zeros((3,8))
    hist=grams[arrived]
    e=hist[:,:,0,0].sum(axis=1)
    total=np.einsum('m,mgij->gij',recent_weights(np.flatnonzero(arrived))*np.median(e)/e,hist)
    market=total.sum(axis=0)
    global_=optimal_halfline(market)
    by_state=total.reshape(4,2,3,3).sum(axis=1)
    state=[]
    detail=[]
    for j,mom in enumerate(by_state):
        available=mom[0,0]>0.
        local=optimal_halfline(mom) if available else global_
        common=.5*global_+.5*local
        state.append(common)
        for g in total[2*j:2*j+2]:
            choice=optimal_halfline(g) if g[0,0]>0. else common
            detail.append(.6*common+.4*choice)
    return np.array((np.full(8,global_),np.repeat(state,2),detail))


def grouped_gram(p,group,width):
    blocks=[p[group==i] for i in range(width)]
    return np.array([x.T@x for x in blocks])


def replay(keys,y,base,state,fields,parts,official):
    month=(keys//64).astype('datetime64[m]').astype('datetime64[M]')
    dates,starts,counts=np.unique(month,return_index=True,return_counts=True)
    slices=[slice(lo,lo+n) for lo,n in zip(starts,counts)]
    raw=[]
    features=[]
    for s in slices:
        v=np.isfinite(y[s])
        x=np.column_stack((base[s][v],fields[s][v],y[s][v]))
        family=state[s][v]%4
        raw.append(grouped_gram(x,family,4))
        features.append((x,family,parts[s][v]))
    raw=np.array(raw)
    base_grams=[]
    forecasts=[]
    grouped=[]
    for m,(x,g,segments) in zip(dates,features):
        trend=trend_forecast(raw,dates,m,g,x)
        lin,cub,step=trend.T
        anchor,y=x[:,0],x[:,-1]
        g2=2*g+(np.max(np.abs(x[:,1:5]),axis=1)>=1.)
        m0=np.column_stack((anchor,anchor+lin,anchor+cub,anchor+step,anchor+.5*(cub-lin),y))
        ref=official[str(m)]
        np.testing.assert_allclose(m0.T@m0,ref['gram'],rtol=3e-11,atol=2e-12)
        base_grams.append(grouped_gram(np.column_stack((anchor,step,y)),g2,8))
        forecasts.append((m0,g2,step))
        # Trend group is observable at the forecast minute. Segment labels are
        # recorded for attribution only and never passed to the gate.
        grouped.append(grouped_gram(np.column_stack((anchor,anchor+step,segments,y)),g2,8))
    base_grams=np.array(base_grams)
    monthly={}
    for i,(m,(p,g,d),n) in enumerate(zip(dates,forecasts,counts)):
        w=coefficients(base_grams,dates,m)
        np.testing.assert_array_equal(w,coefficients(base_grams[:i+1],dates[:i+1],m))
        extras=p[:,[0]]+d[:,None]*np.column_stack((np.full(len(d),.5),w[:,g].T))
        all_=np.column_stack((p[:,:-1],extras,p[:,-1]))
        monthly[str(m)]=dict(rows=int(n),labels=len(p),gram=(all_.T@all_).tolist(),
                               grouped=grouped[i].tolist(),weights=w.tolist())
    return monthly


def main():
    raw,logs,out=map(Path,sys.argv[1:])
    base=logs/'futures_p231_native_extrema_fusion_v1'
    p261=logs/'futures_p261_native_recency_filter_v1'
    p263=logs/'futures_p263_native_trend_curvature_v1'/'results.json'
    source,forecast=base/'row_forecasts.npz',p261/'row_forecasts.npz'
    witness=json.loads((base/'archive_verification.json').read_text())
    export=json.loads(forecast.with_suffix('.json').read_text())
    parent=json.loads(p263.read_text())
    hashes=[sha(source),sha(forecast)]
    assert hashes==[witness['archive_sha256'],export['output_sha256']]==parent['archive_sha256']
    with np.load(source,allow_pickle=False) as a,np.load(forecast,allow_pickle=False) as b:
        keys,y,end,state,symbols=(a[k] for k in ('keys','y','end','state','symbols'))
        np.testing.assert_array_equal(keys,b['keys'])
        anchor=b['prediction']
    fields,parts,paths=raw_features(raw,keys,y,end,symbols)
    results=replay(keys,y,anchor,state,fields,parts,parent['monthly'])
    report=dict(names=NAMES,horizons=HORIZONS,monthly=results,inputs=sorted(paths),archive_sha256=hashes,
                source_sha256=sha(Path(__file__)),p263_sha256=sha(p263),
                trend_source_sha256=sha(Path(sys.modules[signal.__module__].__file__)))
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(out)
    print('COMPLETE',len(results),int(np.isfinite(y).sum()),flush=True)


if __name__=='__main__':
    main()

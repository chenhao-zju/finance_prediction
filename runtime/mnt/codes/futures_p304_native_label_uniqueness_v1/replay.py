"""Test label-overlap weighting against a matched powerful residual model."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay_curvature import BOUNDARY
from replay_latent_price import sha


NAMES = ('p295','residual_uniform','residual_unique','unique_increment','unique_half')
LAGS = (1,2,4,8,16,32,64)
FIELDS = ('Open','High','Low','Close','Volume','Open Interest')


def block(t):
    clock=t%1440
    return np.where((clock>=1080)|(clock<480),((t-720)//1440)*2+1,(t//1440)*2)


def window(x,first,last):
    c=np.r_[0.,np.cumsum(x)]
    return c[last]-c[first]


def features(t, bars, at):
    o,h,l,c,v,oi=bars
    valid=(np.isfinite(c+o+h+l))&(l>0.)&(l<=c)&(h>=c)&(l<=o)&(h>=o)
    cuts=np.r_[True,(np.diff(t)!=1)|(np.diff(block(t))!=0)|~valid[:-1]|~valid[1:]
               |((t[1:]>=BOUNDARY)!=(t[:-1]>=BOUNDARY))]
    group=np.cumsum(cuts)
    pc=np.log(np.where(valid,c,1.))
    ret=np.where(cuts,0.,np.r_[0.,np.diff(pc)])
    ups=np.sign(ret)
    body=np.where(valid,np.log(np.where(valid,c,1.)/np.where(valid,o,1.)),0.)
    bar_range=np.log(np.where(valid,h,1.)/np.where(valid,l,1.))
    median=np.sqrt(pd.Series(ret**2).shift().rolling(120,min_periods=20).mean()
                  .fillna(1e-7).to_numpy()).clip(1e-5,.02)
    volume=np.where(np.isfinite(v)&(v>=0.),v,0.)
    past=pd.Series(volume).shift().ewm(span=95,min_periods=20,adjust=False).mean().to_numpy()
    level=np.divide(volume,past,out=np.ones(len(v)),where=past>0.)
    lv=np.log1p(level.clip(0.,20.))-np.log(2.)
    change=np.r_[0.,np.diff(oi)]
    permitted=np.isfinite(change)&(abs(change)<=volume)&(volume>0.)&~cuts
    flow=np.divide(change,volume,out=np.zeros(len(v)),where=permitted)
    x=[body[at]/median[at],bar_range[at]/median[at],lv[at],flow[at],ret[at]/median[at]]
    for size in LAGS:
        prior=np.maximum(at-size,0)
        begin=np.maximum(at-size+1,0)
        end=at+1
        ready=(at>=size)&(group[prior]==group[at])
        sigma=median[at]*np.sqrt(size)
        movement=(pc[at]-pc[prior])/sigma
        energy=np.maximum(window(ret**2,begin,end),0.)/sigma**2
        imbalance=window(ups,begin,end)/size
        relative=window(lv,begin,end)/size
        pressure=window(ret*flow,begin,end)/sigma
        average=window(body,begin,end)/sigma
        for a in (movement,np.log1p(energy),imbalance,relative,pressure,average):
            x.append(np.where(ready,a,np.nan))
    return np.column_stack(x).clip(-8.,8.).astype(np.float32), (median[at]*np.sqrt(30.)).clip(.0004,.04)


def collect(raw,keys,y,end,symbols):
    panel=np.empty((len(keys),5+6*len(LAGS)),np.float32)
    risk=np.empty(len(keys),np.float32)
    index=np.empty(len(keys),np.int32)
    files=[]
    for i,name in enumerate(symbols):
        keep=np.flatnonzero(keys%64==i)
        csv=raw/(name+'.csv')
        files.append(str(csv))
        df=pd.read_csv(csv,usecols=['Time',*FIELDS])
        opt={'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        t=pd.to_datetime(df.Time,**opt).to_numpy(dtype='datetime64[m]').astype(np.int64)
        look=t.searchsorted(keys[keep]//64)
        np.testing.assert_array_equal(t[look],keys[keep]//64)
        bars=[df[k].to_numpy(np.float64) for k in FIELDS]
        path=look[np.isfinite(y[keep])]
        np.testing.assert_array_equal(t[path+30],end[keep][np.isfinite(y[keep])])
        np.testing.assert_array_equal((bars[3][path+30]/bars[3][path]-1.).astype(y.dtype),y[keep][np.isfinite(y[keep])])
        data,scale=features(t,bars,look)
        if i<2:
            cut=t.searchsorted(int(np.datetime64('2019-01','m').astype(np.int64)))
            before=look<cut
            a,b=features(t[:cut],[z[:cut] for z in bars],look[before])
            np.testing.assert_array_equal(a,data[before])
            np.testing.assert_array_equal(b,scale[before])
        panel[keep],risk[keep],index[keep]=data,scale,look
        print('OVERLAP RAW',name,len(keep),flush=True)
    return panel,risk,index,sorted(files)


def uniqueness(position,symbol):
    """Average inverse number of other eligible intervals sharing each return."""
    result=np.empty(len(position))
    for product in np.unique(symbol):
        mask=symbol==product
        location=position[mask].astype(np.int64)
        begins=location-location.min()+1
        ends=begins+30
        stop=int(ends.max())+1
        count=np.cumsum(np.bincount(begins,minlength=stop)-np.bincount(ends,minlength=stop))
        inverse=np.divide(1.,count,out=np.zeros(len(count)),where=count>0)
        integ=np.r_[0.,np.cumsum(inverse)]
        result[mask]=(integ[ends]-integ[begins])/30.
    assert np.all((result>0.)&(result<=1.+1e-12))
    return result


def train(keys,base,y,end,position,state,panel,risk):
    import lightgbm as lgb

    months=(keys//64).astype('datetime64[m]').astype('datetime64[M]')
    dates=np.unique(months)
    key_hash=(keys.astype(np.uint64)*np.uint64(0xd6e8feb86659fd93))>>32
    sample=(key_hash%12==0)&np.isfinite(y)
    phase=2*np.pi*((keys//64)%1440)/1440.
    x=np.column_stack((keys%64,state%4,np.sin(phase),np.cos(phase),base/risk,panel)).astype(np.float32)
    correction=np.zeros((len(keys),2))
    params=dict(objective='regression',learning_rate=.04,num_leaves=24,min_data_in_leaf=620,
                lambda_l2=32.,verbosity=-1,num_threads=4,force_col_wise=True,deterministic=True,seed=304)
    folds={}
    for m in dates[6::3]:
        cutoff=int((m-1).astype('datetime64[m]').astype(np.int64))
        train_rows=np.flatnonzero(sample&(months>=m-16)&(months<m-1)&(end<cutoff))
        assert len(train_rows)>20000
        a=base[train_rows]
        target=y[train_rows]
        slope=(a@target)/(a@a)
        assert slope>.05
        normalized=((target/slope-a)/risk[train_rows]).clip(-3.,3.)
        risky=(risk[train_rows]/np.median(risk[train_rows])).clip(.5,3.)
        unique=uniqueness(position[train_rows],keys[train_rows]%64)
        importance=risky*(unique/unique.mean()).clip(.45,2.)
        importance*=risky.sum()/importance.sum()
        scope=np.flatnonzero((months>=m)&(months<m+3))
        ntrees=[]
        for i,weights in enumerate((risky,importance)):
            model=lgb.train(params,lgb.Dataset(x[train_rows],label=normalized,weight=weights,
                               categorical_feature=[0,1]),num_boost_round=96)
            ntrees.append(model.num_trees())
            for s in np.array_split(scope,(len(scope)+99999)//100000):
                correction[s,i]=.2*risk[s]*model.predict(x[s],num_threads=4)
        phi=lambda w:float(w.sum()**2/(w@w))
        folds[str(m)]=dict(rows=len(train_rows),last=int(end[train_rows].max()),cutoff=cutoff,trees=ntrees,
                           uniqueness_mean=float(unique.mean()),quantiles=np.quantile(unique,[.1,.5,.9]).tolist(),
                           effective_rows=[phi(w) for w in (risky,importance)])
        print('OVERLAP FIT',m,len(train_rows),round(float(unique.mean()),4),flush=True)
    scores={}
    for m in dates:
        select=months==m
        use=select & np.isfinite(y)
        p=base[use]
        a,b=correction[use].T
        z=np.column_stack((p,p+a,p+b,p+.5*(b-a),p+.5*b,y[use]))
        scores[str(m)]=dict(gram=(z.T@z).tolist(),rows=int(select.sum()),labels=len(z))
    return scores,folds


def main(raw,logs,out):
    p231=logs/'futures_p231_native_extrema_fusion_v1'/'row_forecasts.npz'
    p300=logs/'futures_p300_native_monthly_forecasts_v1'/'row_forecasts.npz'
    proof=json.loads(p231.with_name('archive_verification.json').read_text())
    recorded=json.loads(p300.with_suffix('.json').read_text())
    hashes=[sha(p231),sha(p300)]
    assert hashes==[proof['archive_sha256'],recorded['output_sha256']]
    with np.load(p231,allow_pickle=False) as archive,np.load(p300,allow_pickle=False) as model:
        keys,y,end,state,symbols=(archive[k] for k in ('keys','y','end','state','symbols'))
        np.testing.assert_array_equal(keys,model['keys'])
        base=model['prediction']
    matrix,risk,position,files=collect(raw,keys,y,end,symbols)
    assert files==recorded['input_files']
    scores,folds=train(keys,base,y,end,position,state,matrix,risk)
    report=dict(names=NAMES,monthly=scores,folds=folds,archives=hashes,files=files,
                base_metadata_sha256=sha(p300.with_suffix('.json')),source_sha256=sha(Path(__file__)))
    temp=out.with_suffix('.tmp')
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temp.replace(out)
    print('COMPLETE',len(scores),int(np.isfinite(y).sum()),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

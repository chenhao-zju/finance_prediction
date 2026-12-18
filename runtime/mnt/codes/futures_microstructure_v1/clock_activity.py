"""Normalize activity against previously completed bars at the same clock minute."""
import numpy as np
import pandas as pd

NAMES=['vol_clock_z','range_clock_z','oi_clock_z','return_clock_z',
       'vol_clock_log_difference','clock_n','reversal_volume_clock','ret_volume_clock',
       'oi_return_clock','session_open_gap_scaled','session_return_scaled']


def old_clock_moments(series, clock, window=40, min_obs=12):
    g=series.groupby(clock,sort=False)
    prior=g.shift()
    h=prior.groupby(clock,sort=False).rolling(window,min_periods=min_obs)
    mean=h.mean().reset_index(level=0,drop=True).reindex(series.index)
    scale=h.std().reset_index(level=0,drop=True).reindex(series.index)
    return mean,scale


def transform(raw, session_keys):
    if not len(raw):
        return np.empty((0,len(NAMES)),np.float32)
    t=pd.to_datetime(raw.Time).dt.floor('min')
    clock=t.dt.hour*60+t.dt.minute
    blocks,_=session_keys(t)
    key=pd.Series(blocks,index=raw.index)
    logprice=np.log(raw[['Open','High','Low','Close']].where(lambda f:f.gt(0)))
    ret=logprice.Close - logprice.Close.groupby(key,sort=False).shift()
    rang=(logprice.High-logprice.Low).where(logprice.High>=logprice.Low)
    volume=np.log1p(raw.Volume.where(raw.Volume.ge(0)))
    oi=np.log1p(raw['Open Interest'].where(raw['Open Interest'].ge(0)))
    delta_oi=oi-oi.groupby(key,sort=False).shift()
    raw_cols=[volume,rang,delta_oi,ret]
    scales=[.05,1e-5,1e-5,1e-5]
    means,stds=zip(*(old_clock_moments(s,clock) for s in raw_cols))
    z=[((s-m)/v.clip(lower=floor)).clip(-12,12) for s,m,v,floor in zip(raw_cols,means,stds,scales)]
    i=np.arange(len(raw))
    first=np.maximum.accumulate(np.where(np.r_[True,np.diff(blocks)!=0],i,0))
    prior_c=np.where(first>0,logprice.Close.to_numpy()[(first-1).clip(min=0)],np.nan)
    o=logprice.Open.to_numpy()[first]
    c=logprice.Close.to_numpy()
    typical_range=means[1].to_numpy().clip(min=1e-5)
    clock_n=clock.groupby(clock,sort=False).cumcount().to_numpy()
    x=np.column_stack([*z,volume-means[0],np.log1p(clock_n),
                        -z[3]*z[0],ret*z[0],z[2]*z[3],
                        (o-prior_c)/typical_range,(c-o)/typical_range]).astype(np.float32)
    x[~np.isfinite(x)]=np.nan
    return x

import numpy as np
LAGS=[1,2,3,5,10,20]
FIELDS=['close_relative','open_relative','high_relative','low_relative','log_volume_change','log_oi_change','log_elapsed_minutes']
NAMES=[f'{field}_lag{lag}' for lag in LAGS for field in FIELDS]

def transform(data):
    n=len(data['close']);out=np.full((n,42),np.nan,np.float32);current=np.asarray(data['close'],np.float64)
    price=np.column_stack([data[k] for k in ['close','open','high','low']]).astype(np.float64)
    bad=(~np.isfinite(price).all(1))|(price<=0).any(1)|(price[:,2]<np.max(price,axis=1))|(price[:,3]>np.min(price,axis=1))
    price[bad,1:]=np.nan;price[~np.isfinite(price)|(price<=0)]=np.nan
    volume=np.asarray(data['volume'],np.float64);oi=np.asarray(data['oi'],np.float64)
    lv=np.where(volume>=0,np.log1p(np.maximum(volume,0)),np.nan);lo=np.where(oi>=0,np.log1p(np.maximum(oi,0)),np.nan)
    for k,lag in enumerate(LAGS):
        if n<=lag:continue
        dst=np.arange(lag,n);src=dst-lag;good=(data['block'][src]==data['block'][dst])&np.isfinite(current[dst])&(current[dst]>0);dst,src=dst[good],src[good]
        out[dst,k*7:k*7+4]=(price[src]/current[dst,None]-1).astype(np.float32)
        out[dst,k*7+4]=(lv[src]-lv[dst]).astype(np.float32);out[dst,k*7+5]=(lo[src]-lo[dst]).astype(np.float32);out[dst,k*7+6]=np.log1p(data['t'][dst]-data['t'][src]).astype(np.float32)
    return out

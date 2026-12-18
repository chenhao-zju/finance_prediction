"""Causal minute features and session-local 30-observation labels."""
import argparse, json, hashlib, time, os
from pathlib import Path
import numpy as np
import pandas as pd

EXCLUDED = {'T','TF','TS','IF','IC','IH'}
FEATURE_VERSION = 'v1-causal-session-30obs'


def session_keys(t):
    # Day block joins all day sub-sessions; night block joins both sides of midnight.
    night = (t.dt.hour >= 18) | (t.dt.hour < 8)
    day = t.dt.floor('D').astype('int64').to_numpy() // 86400000000000
    anchor = (t - pd.Timedelta(hours=12)).dt.floor('D').astype('int64').to_numpy() // 86400000000000
    return np.where(night, anchor * 2 + 1, day * 2).astype(np.int64), night.to_numpy()


def transform(df):
    t = pd.to_datetime(df['Time']).dt.floor('min')
    if t.isna().any() or t.duplicated().any() or not t.is_monotonic_increasing:
        raise ValueError('invalid / duplicate / unsorted minute timestamps')
    k, night = session_keys(t)
    block = pd.Series(k, index=df.index)
    c = pd.to_numeric(df['Close'], errors='coerce').where(lambda x: x.gt(0))
    o,h,l = [pd.to_numeric(df[x], errors='coerce').where(lambda x: x.gt(0)) for x in ['Open','High','Low']]
    bad_ohlc = h.lt(pd.concat([o,c,l],axis=1).max(axis=1)) | l.gt(pd.concat([o,c,h],axis=1).min(axis=1)) | df[['Open','High','Low','Close']].isna().any(axis=1) | df[['Open','High','Low','Close']].le(0).any(axis=1)
    o=o.mask(bad_ohlc);h=h.mask(bad_ohlc);l=l.mask(bad_ohlc)
    v = pd.to_numeric(df['Volume'],errors='coerce').where(lambda x: x.ge(0))
    oi = pd.to_numeric(df['Open Interest'],errors='coerce').where(lambda x: x.ge(0))
    lc = np.log(c)
    r = lc - lc.groupby(block,sort=False).shift(1)
    features = {}
    def put(name, x): features[name] = np.asarray(x, dtype=np.float32)
    def roll(x,w,operation,minp=None):
        obj=x.groupby(block,sort=False).rolling(w,min_periods=minp or max(2,w//4))
        return getattr(obj,operation)().reset_index(level=0,drop=True).reindex(df.index)
    for w in [1,3,5,10,15,30,60,120]:
        put('ret_%d'%w, lc-lc.groupby(block,sort=False).shift(w))
    for w in [5,15,30,60]:
        put('rv_%d'%w, np.sqrt(roll(r*r,w,'mean')))
    for w in [15,30,60]:
        put('price_deviation_%d'%w, lc-roll(lc,w,'mean'))
    put('bar_oc',np.log(c/o))
    put('bar_range',np.log(h/l))
    put('bar_location', ((c-l)/(h-l)).where(h.gt(l))-.5)
    lv=np.log1p(v); loi=np.log1p(oi)
    put('log_volume',lv);put('log_oi',loi)
    for w in [30,120]:
        put('volume_surprise_%d'%w,lv-roll(lv,w,'mean'))
    for w in [1,5,30]:
        put('oi_change_%d'%w,loi-loi.groupby(block,sort=False).shift(w))
    for w in [15,30]:
        put('signed_volume_%d'%w, roll(np.sign(r)*v,w,'sum')/(roll(v,w,'sum')+1.0))
    put('zero_volume',v.eq(0).astype(float))
    put('bad_ohlc',bad_ohlc.astype(float))
    put('bad_activity',df[['Volume','Amount','Open Interest']].lt(0).any(axis=1).astype(float))
    put('is_night',night.astype(float))
    minutes=t.dt.hour*60+t.dt.minute
    put('clock_sin',np.sin(2*np.pi*minutes/1440))
    put('clock_cos',np.cos(2*np.pi*minutes/1440))
    put('observations_since_start',np.log1p(block.groupby(block,sort=False).cumcount()))
    dt=t.diff().dt.total_seconds()/60
    put('gap_minutes',np.log1p(dt.clip(lower=0)))
    put('session_start',block.ne(block.shift()).astype(float))
    warm=block.groupby(block,sort=False).cumcount().to_numpy()
    put('history_short',warm<30)
    names=list(features)
    x=np.column_stack([features[n] for n in names]).astype(np.float32)
    future=c.groupby(block,sort=False).shift(-30)
    y=(future/c-1).to_numpy(dtype=np.float32)
    y[~np.isfinite(y)]=np.nan
    times=t.astype('int64').to_numpy()//60000000000
    ends=pd.Series(times).groupby(block,sort=False).shift(-30).fillna(-1).to_numpy(dtype=np.int64)
    quality=bad_ohlc.to_numpy(dtype=np.uint8) | (df[['Volume','Amount','Open Interest']].lt(0).any(axis=1).to_numpy(dtype=np.uint8)<<1)
    return dict(x=x,y=y,t=times,end=ends,block=k,close_valid=c.notna().to_numpy(),quality=quality),names


def run(data,cache,meta):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in Path(data).glob('*.csv') if p.stem not in EXCLUDED)
    if len(files)!=51: raise ValueError('Expected 51 included symbols, got %d'%len(files))
    summary={'version':FEATURE_VERSION,'excluded':sorted(EXCLUDED),'symbols':[],'features':None,'label_definition':'30 original observed rows inside date-anchored day or night block; short day breaks joined; no forward filling; minute-floor timestamps; per-bar data assumed available after bar completion','created_utc':pd.Timestamp.utcnow().isoformat()}
    for p in files:
        started=time.time(); dest=cache/p.stem;dest.mkdir(exist_ok=True)
        source_hash=hashlib.sha256(p.read_bytes()).hexdigest()
        if (dest/'meta.json').exists():
            m=json.load(open(dest/'meta.json'))
            required=['x','y','t','end','block','close_valid','quality']
            if m.get('version')==FEATURE_VERSION and m.get('source_sha256')==source_hash and all((dest/(key+'.npy')).exists() for key in required):
                summary['symbols'].append(m);summary['features']=m['features'];continue
        d=pd.read_csv(p)
        arrays,names=transform(d)
        for key,arr in arrays.items():np.save(dest/(key+'.npy'),arr,allow_pickle=False)
        ts=pd.to_datetime(d.Time).dt.floor('min')
        yy=arrays['y'];valid=np.isfinite(yy)
        gaps=np.diff(arrays['t']);same=np.diff(arrays['block'])==0
        m={'symbol':p.stem,'version':FEATURE_VERSION,'rows':len(d),'valid_labels':int(valid.sum()),'first':str(ts.iloc[0]),'last':str(ts.iloc[-1]),'features':names,'source_sha256':source_hash,'missing_close_rows':int((~arrays['close_valid']).sum()),'within_block_gap_gt1':int(((gaps>1)&same).sum()),'within_block_gap_gt180':int(((gaps>180)&same).sum()),'n_blocks':int(len(np.unique(arrays['block']))),'seconds':time.time()-started}
        (dest/'meta.json').write_text(json.dumps(m,indent=2)); summary['symbols'].append(m);summary['features']=names
        print(json.dumps({k:m[k] for k in ['symbol','rows','valid_labels','seconds']}),flush=True)
    Path(meta).write_text(json.dumps(summary,indent=2))
    print('PREPARE_COMPLETE',len(files),sum(s['rows'] for s in summary['symbols']),len(summary['features']),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',default='/mnt/datasets/minDataSum');a.add_argument('--cache',default=os.environ.get('FUTURES_CACHE','/mnt/datasets/futures_cache'));a.add_argument('--meta',default='/mnt/logs/futures_project/data_manifest.json');s=a.parse_args();run(s.data,s.cache,s.meta)

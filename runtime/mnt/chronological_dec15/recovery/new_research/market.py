"""Standalone causal price preparation. No training or score routines."""
from geometry import *
import os
BASE=ROOT.parent
RAW=Path('/mnt/datasets/minDataSum')
CACHE=Path('/tmp/monthly_market_complete')
def micro(t,d):
    c,o,h,l,v,amt,oi=[d[f].to_numpy('f8') for f in ['Close','Open','High','Low','Volume','Amount','Open Interest']]
    valid=np.isfinite(c)&(c>0)
    phase=(t-360)//720
    first=np.maximum.accumulate(np.where(np.r_[True,phase[1:]!=phase[:-1]],np.arange(len(t)),0))
    prev=np.maximum(np.arange(len(t))-1,0)
    p=pd.Series(np.log(np.where(valid,c,np.nan))).ffill().fillna(0.).to_numpy()
    ret=p-p[prev]
    mid=(np.log(np.where(h>0,h,np.nan))+np.log(np.where(l>0,l,np.nan)))/2
    span=np.log(np.where((h>0)&(l>0),h/np.maximum(l,1.e-10),np.nan))
    loc=p-mid
    vol=np.sqrt(pd.Series(ret*ret).rolling(120,min_periods=15).mean().shift().fillna(2.5e-7).clip(lower=1e-9)).to_numpy()
    unit=np.log(np.where((amt>0)&(v>0),amt/np.maximum(v,1.),np.nan))
    basis=pd.Series(unit-mid)
    dprice=basis-basis.shift().rolling(120,min_periods=30).median()
    ticket=loc-np.where(abs(dprice)<.005+2*span,dprice,0.)
    start=np.log(np.where(o[first]>0,o[first],np.nan))
    opening=start-p[prev[first]]
    jump=np.r_[0.,np.diff(t)]
    pressure=np.log1p(np.maximum(v,0.))
    flow=pressure-pd.Series(pressure).rolling(60,min_periods=5).mean().to_numpy()
    pos=(oi-oi[prev])/np.maximum(v,1.)
    tick=pd.Series(np.where((ret!=0)&(jump==1),abs(ret),np.nan)).rolling(180,min_periods=10).quantile(.1).to_numpy()
    offset=np.arange(len(t))-np.maximum.accumulate(np.where((ret!=0)|(jump!=1),np.arange(len(t)),0))
    def step(n):
        i=np.maximum(np.arange(len(t))-n,0)
        return np.where(first<=i,p-p[i],0.)
    A=[step(n) for n in (1,3,5,15,30,60)]
    f=np.column_stack([*A,p-start,opening,span,loc,ticket,vol,flow,np.clip(pos,-1,1),tick,
       np.log1p(offset),np.log1p(jump),np.sign(ret),np.sign(loc),np.sign(ticket),
       (p-np.log(np.where(o>0,o,np.nan))),np.where(valid,ret,0.)])
    f[:,:11]=f[:,:11].clip(-.08,.08)
    f[:,20:]=f[:,20:].clip(-.08,.08)
    return np.nan_to_num(f,nan=0,posinf=0,neginf=0).astype('f4')
def per(t,d):
    c=d.Close.to_numpy('f8')
    return np.column_stack((from_close(t,c),bars(t,d),micro(t,d)))
def generate(raw,work,stop,strict):
    work.mkdir(parents=True,exist_ok=False)
    meta=get(BASE.parent/'raw_manifest.json')
    names=sorted(meta)
    assert set(names)=={p.stem for p in raw.glob('*.csv')}-set('T TF TS IF IC IH'.split())
    limit=int((np.datetime64(stop,'D')+1).astype('datetime64[m]').astype(int))
    pieces=[];audit={}
    for sid,name in enumerate(names):
        f=raw/(name+'.csv');digest=sha(f)
        if strict:assert digest==meta[name]['sha256']
        d=pd.read_csv(f)
        t=d.Time.str[:16].to_numpy(dtype='datetime64[m]').astype('i8')
        assert np.all(np.diff(t)>0)
        last=t.searchsorted(limit);t=t[:last];d=d.iloc[:last]
        if last==0:continue
        x=per(t,d)
        cut=int(last*2//3)
        if cut>10:np.testing.assert_allclose(x[:cut],per(t[:cut],d.iloc[:cut]),rtol=1e-6,atol=1e-8)
        keep=t>=start('2014-01')
        pieces.append((t[keep]*64+sid,d.Close.to_numpy('f8')[keep],x[keep]))
        assert np.isfinite(x).all()
        audit[name]=dict(sha=digest,rows=int(keep.sum()),prefix=cut,nonpositive=int((d[['Open','High','Low','Close']]<=0).any(axis=1).sum()))
        print(name,len(t),flush=True)
    k,c,z=map(np.concatenate,zip(*pieces));del pieces
    ix=k.argsort();k=k[ix];c=c[ix];z=z[ix]
    assert np.all(np.diff(k)>0)
    t=k//64
    files={};m=t.astype('datetime64[m]').astype('datetime64[M]')
    for mo in np.unique(m):
        a,b=m.searchsorted([mo,mo+1]);rows=slice(a,b)
        file=work/(str(mo)+'.npz')
        with file.open('xb') as f:np.savez(f,k=k[rows],c=c[rows],r=z[rows,0],u=z[rows,1:10],micro=z[rows,10:])
        files[str(mo)]=dict(rows=int(b-a),sha=sha(file))
    hash_arr=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
    check=k>=start('2018-01')*64
    if strict:assert hash_arr(k[check])==get(BASE/'results.json')['keys']
    mask=(k>=start('2017-01')*64)&(k<start('2018-01')*64)
    check17=dict(keys=hash_arr(k[mask]),bars=hash_arr(z[mask,1:10]),realized=hash_arr(z[mask,0]))
    lock(work/'catalog.json',dict(raw=audit,files=files,names=names,dev=check17,
            program={x:sha(ROOT/x) for x in ['market.py','geometry.py','tape.py']}))
    print('ready',len(k),check17,flush=True)
if __name__=='__main__':generate(RAW,CACHE,'2021-02-02',True)

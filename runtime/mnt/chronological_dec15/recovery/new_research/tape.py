"""Calendar-ordered price changes represented only when observable. No forecast labels in design."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from flow import graph_stats,graphs,peers,start,sha,get,pack,lock,truth
def realised(t,y,e):
    ix=np.flatnonzero(np.isfinite(y))
    assert np.all(e[ix]>t[ix]) and np.all(np.diff(e[ix])>0)
    pos=np.searchsorted(t,e[ix])
    assert np.array_equal(t[pos],e[ix]) and np.all(pos==ix+30)
    assert np.array_equal((t[ix]-360)//720,(e[ix]-360)//720)
    # This is exactly the past 30 observation return at its closing minute.
    r=np.zeros(len(t),'f4')
    r[pos]=y[ix]
    return r
def from_close(t,c):
    phase=(t-360)//720
    valid=(c>0)&np.isfinite(c)
    ix=np.flatnonzero(valid[:-30]&valid[30:]&(phase[:-30]==phase[30:]))
    z=np.zeros(len(t),'f4')
    z[ix+30]=c[ix+30]/c[ix]-1
    return z
def past(t,r):
    # Decay and score windows are candidate inputs. All reductions here are one-sided.
    size=len(r);idx=np.arange(size)
    phase=(t-360)//720
    first=np.maximum.accumulate(np.where(np.r_[True,phase[1:]!=phase[:-1]],idx,0))
    age=idx-first
    z=np.clip(np.log1p(np.maximum(r,-.5)).astype(float),-.08,.08)
    def lag(a,h):
        j=np.maximum(0,idx-h)
        return np.where(idx>=h,a[j],0)
    def window(a,h):
        s=np.r_[0.,np.cumsum(a)]
        return (s[idx]-s[np.maximum(0,idx-h)])/np.maximum(1,np.minimum(idx,h))
    vol=np.sqrt(1e-7+window(z*z,1200))
    a=z/vol
    slow=window(a,120)
    drift=window(a,600)
    prior=window(a,30)
    dx=z-lag(z,1);dx[age<=30]=0
    shock=np.minimum(6,abs(a))
    actions=[z,lag(z,30),lag(z,60),lag(z,120),dx,z-lag(z,5),z-lag(z,15),
        prior*vol,slow*vol,drift*vol,(prior-slow)*vol,(slow-drift)*vol,
        np.sign(z)*vol,z*shock,z*(shock>2),np.tanh(a)*vol,vol*np.sign(prior),
        z*np.sign(prior*slow),z*(age<60),z*(phase%2),prior*vol*(phase%2)]
    return np.column_stack((*actions,vol,age)).astype('f4')
def build(k,moves):
    out=np.empty((len(k),23),'f4')
    order=np.argsort(k%64,kind='stable')
    for ix in np.split(order,np.cumsum(np.bincount(k%64,minlength=51))[:-1]):
        if len(ix)==0:continue
        x=past(k[ix]//64,moves[ix])
        cut=len(ix)*2//3
        if cut>100:np.testing.assert_allclose(past(k[ix[:cut]]//64,moves[ix[:cut]]),x[:cut],atol=1e-9)
        out[ix]=x
    return out
def encode(k,x,g):
    sd,graphs_=graphs(g)
    p=x[:,:21];v=x[:,21];age=x[:,22]
    clock=(k//64)%1440
    t=k//64;s=k%64
    sources=p[:,[0,1,2,4,5,6,7,8,9,12,13]]
    broad,near,partial=[peers(k,sources,sd,r) for r in graphs_]
    level=np.column_stack((p,broad,near,partial))
    edge=np.column_stack((sources-broad,sources-near,sources-partial))
    a=sources[:,0];n=near[:,0];b=broad[:,0]
    state=np.column_stack((a,n,b,a-n,a-b,partial[:,0],p[:,4:7],near[:,3:6]))
    risk=np.log(np.maximum(1e-5,v)/np.median(sd)).clip(-2,2)
    regime=[age<30,(age>=30)&(age<60),(clock>=1080)|(clock<360),
            (clock>=660)&(clock<690), (clock>=810)&(clock<840),np.sign(a*n),np.sign(n*b),
            np.minimum(abs(a)/v,4),np.minimum(abs(n)/v,4),risk]
    return np.column_stack((level,edge,*[state*z[:,None] for z in regime])).astype('f4')
def score(a,b):
    return float(a@b/np.sqrt(max((a@a)*(b@b),1e-25)))
def archive(path):
    with np.load(path) as z:
        k=z['timestamp_minute'].astype('i8')*64+z['symbol_id']
        y=z['target'].astype('f4');e=z['target_end_minute']
    assert (np.diff(k)>0).all()
    moves=np.zeros(len(k),'f4')
    order=np.argsort(k%64,kind='stable')
    for ix in np.split(order,np.cumsum(np.bincount(k%64,minlength=51))[:-1]):
        if len(ix):moves[ix]=realised(k[ix]//64,y[ix],e[ix])
    return k,y,e,moves


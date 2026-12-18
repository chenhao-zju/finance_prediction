"""Estimate asymmetric price discovery by lagged cross-products on prior, fully closed months."""
from afterbar_core import *
from frontier_dev import layout
from pairfilter_source import covariance,environment
from functools import lru_cache
from numba import njit
import math
INPUTS=['timinglead_source.py','pairfilter_source.py']
def changes(k,c,p,u):
    o,i,first,v=layout(k,c);prev=np.empty_like(i)
    prev[o]=o[np.maximum(i-1,first)]
    jump=np.empty_like(v);jump[o]=v-v[np.maximum(i-1,first)]
    consecutive=(prev!=np.arange(len(k)))&(k//64-k[prev]//64==1)
    h=p.astype(float);avg=u[:,1].astype(float)
    return np.column_stack((jump,jump+h-h[prev],jump-avg+avg[prev])),consecutive
def observe(k,c,p,u):
    x,ok=changes(k,c,p,u);a=x.clip(-.005,.005)
    times,idx=np.unique(k//64,return_inverse=True)
    values=np.zeros((3,len(times),51))
    values[:,idx,k%64]=(a*ok[:,None]).T
    measurements=[]
    for step in [1,5]:
        # Current minute t and the next observed step minutes are matched inside this closed month.
        at=times.searchsorted(times+step)
        forward=np.minimum(at,len(times)-1)
        same=(times[forward]==times+step)&((times-360)//720==(times[forward]-360)//720)
        for v in values:
            dest=v[forward[same]]
            measurements.append(dest.T@v[same])
    return np.concatenate([covariance(k,c),np.stack(measurements)])
class Timing:
    def __init__(self,history,m):
        self.m=m
        assert all(x<m and end<start(m) for x,end,_ in history)
        r,var=environment([(x,t,stats[:3]) for x,t,stats in history],m)
        self.r=r;self.var=var;self.partners=np.argsort(-abs(r),axis=1,kind='stable')[:,:3].copy()
        self.direction=np.zeros((12,51,51))
        if history:
            total=sum(t[2] for t in history)
            scale=np.sqrt((total[1]*total[1].T).clip(1.e-28))/5.
            weight=total[2]/(total[2]+5000)
            signed=total[3:]*np.sign(r)*weight/scale
            self.direction[:6]=np.tanh(30*signed)
            self.direction[6:]=np.tanh(15*(signed-signed.transpose(0,2,1)))
            assert np.isfinite(self.direction).all()
    def __getitem__(self,key):
        assert isinstance(key,slice)
        return self
@lru_cache(maxsize=24)
def month(m,h):
    z=load(m,h);k=z['k']
    assert start(m)<=k[0]//64<=k[-1]//64<start(str(np.datetime64(m)+1))<=start('2018-01')
    return m,int(k[-1]//64),observe(k,z['c'],z['p'],z['u'])
def context(z,m):
    a=get(ROOT/'barrevision_history.json')
    assert '2016-01'<=m<'2018-01'
    return Timing([month(t,h) for t,h in a['files'].items() if t[:4]==m[:4] and t<m],m)
@njit
def engine(k,c,x,u,rows,partners,rho,var,direct,mode):
    out=np.zeros((len(k),72),np.float32)
    for a in range(len(k)):
        if not (np.isfinite(c[a]) and c[a]>0.):continue
        s=k[a]%64;buf=np.zeros(72);den=.15
        for n in range(3):
            b=rows[a,n];t=partners[s,n];r=rho[s,t]
            if b<0 or s==t or abs(r)<=.03 or not np.isfinite(c[b]) or c[b]<=0 or u[b,15]<=0:continue
            assert k[b]//64==k[a]//64 and k[b]%64==t
            beta=min(3.,max(-3.,r*math.sqrt(var[s]/var[t])))
            wt=r*r;den+=wt
            for column in range(6):
                mark=beta*x[b,column]-mode*x[a,column]
                for j in range(12):
                    buf[6*j+column]+=wt*direct[j,s,t]*mark
        scale=3*max(.00008,min(.003,max(.6*min(.004,max(.000002,u[a,0])),1.35*u[a,24])))
        for j in range(72):out[a,j]=scale*math.tanh(buf[j]/den/scale)
    return out
def build(k,c,p,u,env,mode):
    assert start(env.m)<=k[0]//64<=k[-1]//64<start(str(np.datetime64(env.m)+1))
    mv,live=changes(k,c,p,u);q=p.astype(float);z=u.astype(float)
    x=np.column_stack([mv*live[:,None],q+z[:,1],q+z[:,2],q+z[:,4]])
    _,idx=np.unique(k//64,return_inverse=True)
    table=np.full((idx[-1]+1,51),-1,int);table[idx,k%64]=np.arange(len(k))
    rows=table[idx[:,None],env.partners[k%64]]
    return engine(k,c,x,z,rows,env.partners,env.r,env.var,env.direction,mode)
NAMES=[f'{kind}_{step}_{mark}' for kind in ['direct','balance'] for step in [1,5] for mark in ['close','implied','average']]
D=72
GROUPS={n:range(6*i,6*i+6) for i,n in enumerate(NAMES)}
GROUPS.update(direct=range(36),balance=range(36,72),all=range(D),
    fast=list(range(18))+list(range(36,54)),slow=list(range(18,36))+list(range(54,72)))
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],LABELS,DIFF))


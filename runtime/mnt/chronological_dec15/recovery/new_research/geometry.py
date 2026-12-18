"""Price path and quote location. The newest OHLC input is the last fully closed prior record."""
from tape import *
import pandas as pd
def bars(t,d):
    c,o,h,l=[d[f].to_numpy('f8') for f in ['Close','Open','High','Low']]
    x=pd.Series(np.log(np.where((c>0)&np.isfinite(c),c,np.nan))).ffill()
    z=x.diff().fillna(0.)
    risk=np.sqrt(z.pow(2).rolling(120,min_periods=20).mean().clip(lower=1e-9)).fillna(.0005)
    op=pd.Series(np.log(np.where(o>0,o,np.nan))).groupby((t-360)//720).transform(lambda g:g.iloc[0])
    values=[(x-x.shift(horizon))/(risk*np.sqrt(horizon)) for horizon in (1,5,15,30,90)]
    values.extend([(x-op)/(risk*5),np.log(np.maximum(h,l)/np.minimum(h,l))/risk,
                  (2*c-h-l)/np.maximum(h-l,1e-10),np.log1p(np.r_[0,np.diff(t)])/3])
    a=np.clip(np.nan_to_num(np.column_stack(values),nan=0.,posinf=0.,neginf=0.),-10,10).astype('f2').astype('f4')
    scale=(np.sqrt(30)*risk.to_numpy('f4')).clip(.0005,.03)
    return np.vstack((np.zeros((1,a.shape[1]),'f4'),a[:-1]*scale[:-1,None]))
def local_features(k,u,v):
    t=k//64;slot=(t-360)//720
    prev=k.searchsorted(k-64);ok=(k[prev]==k-64)&(slot[prev]==slot)
    volume=np.maximum(v,1.e-5)
    gap=u[:,8]/volume
    shape=u[:,7]/volume
    strength=u[:,6]/volume
    diff=(u[:,:6]-u[prev,:6])*ok[:,None]
    q=u[:,:6]
    components=np.column_stack((q,u[:,7],u[:,6]*np.tanh(shape),diff))
    clip=volume[:,None]*np.tanh(components/volume[:,None])
    return components,clip,np.column_stack((gap,shape,strength))
def extend_features(k,x,u,g):
    sd,(market,near,cond)=graphs(g)
    v=x[:,21];age=x[:,22];minute=(k//64)%1440
    values,soft,s=local_features(k,u,v)
    z=values[:,:8]
    m,n,c=[peers(k,z,sd,w) for w in (market,near,cond)]
    day=(minute>=480)&(minute<1080)
    state=np.column_stack((z,n,soft[:,:8],c))
    gates=[(age<30),(age<30)&day,(age<5),~day,(minute>=660)&(minute<690),
           (minute>=810)&(minute<840),np.sign(n[:,0]*z[:,0]),
           np.tanh(s[:,0]),np.tanh(s[:,2]),np.log(v/np.median(sd)).clip(-2,2)]
    shape=np.column_stack((values,soft,m,n,c,n-m))
    # Static centering is prohibited. Every regime uses a current or past observation.
    return np.column_stack((shape,*[state*gate[:,None] for gate in gates])).astype('f4')
def per_symbol(t,r,u):
    x=past(t,r)
    age=x[:,-1].astype(int)
    begin=np.arange(len(t))-age
    # Use only price changes observed through the preceding bar.
    one=u[:,0].astype(float)/np.sqrt(30)
    one[age<2]=0.
    run=np.r_[0.,np.cumsum(one)]
    i=np.arange(len(t))+1
    pieces=[]
    for width in [5,15,30,60,120]:
        j=np.maximum(i-width,begin)
        pos=np.r_[0.,np.cumsum(abs(one))]
        up=np.r_[0.,np.cumsum(np.sign(one))]
        bal=run[i]-run[j]
        path=pos[i]-pos[j]
        count=np.maximum(i-j,1)
        pieces.extend([bal,bal*abs(bal)/np.maximum(1e-8,path),x[:,21]*(up[i]-up[j])/count,
                       bal*(abs(bal)>path*.75),bal*(path<x[:,21])])
    return np.column_stack(pieces).astype('f4')
def shape(k,r,u):
    order=(k%64).argsort(kind='stable')
    out=np.zeros((len(k),25),'f4')
    for a in np.split(order,np.cumsum(np.bincount(k%64,minlength=51))[:-1]):
        if not len(a):continue
        out[a]=per_symbol(k[a]//64,r[a],u[a])
    return out


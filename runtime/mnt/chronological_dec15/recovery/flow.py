"""Causal transforms of raw returns. All inputs align to the current completed minute."""
import numpy as np
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent))
from forward import get,sha,pack,lock,verify,start
from rules import truth
def price_inputs(t,c):
    phase=(t-360)//720
    good=np.isfinite(c)&(c>0)
    log=np.log(np.where(good,c,1.))
    values=[]
    for j in (1,5,15,30):
        z=np.zeros(len(t))
        ok=good[j:]&good[:-j]&(phase[j:]==phase[:-j])
        z[j:]=np.where(ok,log[j:]-log[:-j],0.)
        values.append(z.clip(-.03,.03))
    return np.column_stack(values).astype('f4')
def history(t,y,end):
    # Calendar averages use only previous occurrences at this minute.
    good=np.isfinite(y)
    phase=(t-360)//720
    assert np.all((end[good]-360)//720==phase[good])
    assert np.all((end[good]>t[good])&(end[good]<t[good]+720))
    y=np.where(good,y,0).astype(float).clip(-.03,.03)
    z=np.rint(y*2**36).astype('i8')
    ix=(t%1440).argsort(kind='stable')
    q=t[ix]%1440
    pos=np.arange(len(q))
    left=np.maximum.accumulate(np.where(np.r_[True,np.diff(q)!=0],pos,0))
    cc=np.r_[0,np.cumsum(good[ix])];cs=np.r_[0,np.cumsum(z[ix])]
    calendar=[]
    for h in (1,5,20,60,120):
        lo=np.maximum(left,pos-h)
        out=np.empty(len(t),'f4')
        out[ix]=(cs[pos]-cs[lo])/np.maximum(cc[pos]-cc[lo],1)/2**36
        calendar.append(out)
    # Every lookup into a session summary points strictly before the current session.
    bounds=np.r_[0,np.flatnonzero(np.diff(phase))+1,len(t)]
    group=np.repeat(np.arange(len(bounds)-1),np.diff(bounds))
    v=np.r_[0,np.cumsum(z[good])]
    e=end[good];assert (np.diff(e)>0).all()
    def mean(a,b):return ((v[b]-v[a])/np.maximum(b-a,1)/2**36).astype('f4')
    c=np.r_[0,np.cumsum(good)][bounds]
    a,b=c[:-1],c[1:]
    j=a+(b-a)//4;l=a+3*(b-a)//4
    stats=np.column_stack([mean(a,b),mean(a,j),mean(j,l),mean(l,b),mean(a,np.minimum(a+30,b)),mean(np.maximum(b-30,a),b)])
    table=np.vstack((np.zeros((12,6),'f4'),stats))
    sessions=[table[12+group-i,0] for i in range(1,13)]
    segments=[table[12+group-i,1:] for i in (1,2)]
    # Current and trailing observations are keyed by the actual end of the 30-bar return.
    at=e.searchsorted(t,side='left')
    assert np.all(at>=a[group])
    recent=[mean(a[group],at)]+[mean(np.maximum(0,at-n),at) for n in (1,30,90,240)]
    minutes=t-t[bounds[group]]
    return np.column_stack([*calendar,*sessions,*segments,*recent,minutes]).astype('f4')
def raw_bank(k,c):
    order=(k%64).argsort(kind='stable')
    split=np.cumsum(np.bincount(k%64,minlength=51))[:-1]
    out=np.zeros((len(k),37),'f4')
    for sid,ix in enumerate(np.split(order,split)):
        if not len(ix):continue
        clock=k[ix]//64;close=c[ix]
        def build(t,p):
            phase=(t-360)//720
            ok=(p>0)&np.isfinite(p)
            a=np.flatnonzero((phase[:-30]==phase[30:])&ok[:-30]&ok[30:])
            y=np.full(len(t),np.nan,'f4');e=np.full(len(t),-1,'i8')
            y[a]=p[a+30]/p[a]-1;e[a]=t[a+30]
            return np.column_stack((price_inputs(t,p),history(t,y,e)))
        out[ix]=build(clock,close)
        cut=(len(ix)*2)//3
        if cut>40:np.testing.assert_array_equal(out[ix[:cut]],build(clock[:cut],close[:cut]))
    return out
def graph_stats(k,ret):
    times,slot=np.unique(k//64,return_inverse=True)
    panel=np.zeros((len(times),51))
    panel[slot,k%64]=np.clip(ret,-.01,.01)
    valid=panel!=0;v=valid.astype(float)
    return np.stack((panel.T@panel,(panel*panel).T@v,v.T@v))
def graphs(stats):
    cov,en,n=stats
    corr=cov/np.sqrt(np.maximum(en*en.T,1e-30))
    corr*=n/(n+1000)
    np.fill_diagonal(corr,0.)
    scale=np.sqrt(np.maximum(en.diagonal()/np.maximum(n.diagonal(),1),1e-10))
    floor=np.median(scale)*.25
    scale=np.maximum(scale,floor)
    near=np.maximum(corr,0.)**2
    inv=np.linalg.inv(corr+np.eye(51)*1.5)
    partial=-inv/np.maximum(inv.diagonal()[:,None],1e-4);np.fill_diagonal(partial,0.)
    return scale,[np.ones_like(corr)-np.eye(51),near,partial]
def peers(k,x,scale,graph):
    names=k%64
    ticks,slot=np.unique(k//64,return_inverse=True)
    mapped=np.zeros((len(ticks),51,x.shape[1]),'f4')
    mapped[slot,names]=x/scale[names,None]
    mask=np.zeros(mapped.shape[:2],'f4');mask[slot,names]=1
    g=graph.astype('f4')
    den=(mask@np.abs(g).T)[slot,names]
    values=(g@mapped)[slot,names]
    return (values*(scale[names]/np.maximum(den,.1*np.sum(abs(g),axis=1)[names]+1e-9))[:,None]).astype('f4')


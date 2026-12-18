"""Reconstruct the common price path between updates of a particular contract."""
from tape import *
from itertools import product
from frontier_dev import layout
from tickcells_dev import target
from pairfilter_source import covariance,environment
from weighted_core import moment_score
from synchronous_dev import save,read,restore
from dayrisk_forward import once,save_once
from carry24_build import hx
def matrix(prior,m):
    assert all(q['last']<start(m) and q['m']<m for q in prior)
    if not prior:return np.zeros((51,51))
    rho,var=environment([(x['m'],x['last'],x['cov']) for x in prior],m)
    l,V=np.linalg.eigh(rho)
    A=(V*(1./(1.+.8*l.clip(-.98))))@V.T
    B=-A/A.diagonal()[:,None];np.fill_diagonal(B,0.)
    return np.ascontiguousarray((B*np.sqrt(var[:,None]/var[None,:])).clip(-2.5,2.5))
def common(k,c,p,u,B):
    o,i,first,v=layout(k,c);j=np.maximum(i-1,first)
    z=u[o].astype(float);q=np.log1p(p[o].astype(float))
    tick=z[:,0].clip(2.e-6,.004);gap,mid,width,body=z[:,1:5].T
    vol=np.maximum(tick*.6,z[:,24]*1.35).clip(.00008,.003)
    live=z[:,15]>0.;ok=(i>first)&live
    dv=v-v[j];fair=v+q;ds=fair-fair[j];ca=v-gap;avg=ca-ca[j]
    inputs=np.column_stack([dv,ds,avg,q+gap,q+body,q,q+mid,np.sign(ds)*np.minimum(abs(ds),vol)])
    inputs=np.clip(inputs,-6*vol[:,None],6*vol[:,None])*ok[:,None]
    # Include only matching, completed timestamps. Own instrument has zero weight.
    tm,slot=np.unique(k//64,return_inverse=True);s=k[o]%64;idx=slot[o]
    a=np.zeros((len(tm),51,8));a[idx,s]=inputs
    b=np.einsum('ij,tjk->tik',B,a,optimize=False)[idx,s]
    return o,i,first,j,v,z,q,tick,gap,mid,width,body,vol,live,dv,fair,ds,ca,avg,b
def events(k,c,p,u,B):
    o,i,first,j,v,z,q,tick,gap,mid,width,body,vol,live,dv,fair,ds,ca,avg,b=common(k,c,p,u,B)
    moved=abs(dv)>.25*tick
    # Collapse the clock onto six different trading events of the target.
    edge=(width>.5*tick)&(abs(mid)>=width*.48)
    marks=[live,live&moved,live&(width>.5*tick),live&(abs(avg)>.25*tick),live&(z[:,18]>0),live&edge]
    acc=np.empty_like(b[:,:3])
    edges=np.r_[0,np.flatnonzero(np.diff(k[o]%64))+1,len(k)]
    for lo,hi in zip(edges,edges[1:]):acc[lo:hi]=np.cumsum(b[lo:hi,:3],axis=0)
    rows=[];scale=3.*vol
    for mark in marks:
        last=np.maximum.accumulate(np.where(mark|(i==first),i,0))
        h=np.maximum(last[j],np.maximum(first,i-30))
        delta=acc-acc[h];m=delta[:,1]
        selfmove=fair-fair[h]
        den=np.sqrt(np.maximum(1,i-h));quiet=i-h>1
        a=(m-selfmove)/den
        away=np.sign(m)*(np.maximum(0.,abs(m)-tick*.5))
        diff=np.column_stack([delta[:,0],m,delta[:,2],m*quiet,m/den,away,a*quiet,a*(m*selfmove<0)])
        rows.append(scale[:,None]*np.tanh(diff/scale[:,None]))
    cur=b[:,[1,2,3,4,5,6,7,0]]
    lagged=(i>first)[:,None]*cur[j]
    gates=[np.ones(len(i)),~live,~moved,np.tanh(z[:,18]),np.tanh(q*ds/vol**2),np.tanh(width/tick),np.tanh(abs(ds)/vol)]
    rows.extend([cur*g[:,None] for g in gates]);rows.append(lagged)
    out=np.empty((len(k),112),'f4');out[o]=np.column_stack(rows).clip(-.02,.02)
    return out
def price(k,c,p,u,B):
    o,i,first,j,v,z,q,tick,gap,mid,width,body,vol,live,dv,fair,ds,ca,avg,b=common(k,c,p,u,B)
    # The displacement of the last observation relative to independent prints.
    move=b[:,1];bar=b[:,4];tail=b[:,3];center=b[:,6]
    inside=np.clip(center,-width*.5,width*.5)
    raw=np.column_stack([move-ds,b[:,2]-avg,tail-(q+gap),bar-(q+body),center-(q+mid),b[:,5]-q,inside-mid-q,b[:,7]-np.sign(ds)*np.minimum(abs(ds),vol)])
    raw=(3*vol[:,None])*np.tanh(raw/(3*vol[:,None]))
    # Relative position of new prices in the covariance-implied range.
    base=np.column_stack([ds,q+gap,q+body,q+mid,q,dv,gap,mid])
    turn=move*ds<0
    gates=[np.ones(len(i)),~live,abs(dv)<.25*tick,width<.5*tick,turn,np.tanh(z[:,18]),
        np.tanh(z[:,26]*3),np.tanh(tick/vol),np.tanh(abs(move)/vol),np.tanh(abs(tail)/vol)]
    h=raw-raw[j]
    rows=[raw*g[:,None] for g in gates]+[h,base*np.tanh(abs(move)/vol)[:,None],
         base*(move[:,None]*base<0),raw*(abs(raw)>tick[:,None])]
    out=np.empty((len(k),112),'f4');out[o]=np.column_stack(rows).clip(-.02,.02)
    return out
def plans(kind):
    names={'events':'print change range average volume touch current silent flat size direction spread surprise lag','price':'deviation silent flat single conflict volume interest coarse shock tail change magnitude opposed outside'}
    groups={n:list(range(8*j,8*j+8)) for j,n in enumerate(names[kind].split())}
    groups.update(front=list(range(48)),back=list(range(48,112)),all=list(range(112)),fair=[i for i in range(112) if i%8 in (1,3,4,6)])
    grid=list(product(groups,[3,0],[.3,3.,30.],['one','mix','full'],['raw','scaled']))
    return groups,grid
def observe(k,c,p,u,X,m):
    end=start(str(np.datetime64(m)+1))
    idx,Y,y,last=target(k,c,p,end)
    A=X[idx].astype(float);Z=np.column_stack([A,Y])
    unit=np.maximum(.6*u[idx,0],1.35*u[idx,24]).astype(float).clip(.00008,.003)
    g=np.stack([A.T@Z,(A*(.0004/unit)[:,None]).T@Z])
    return dict(m=m,last=max(int(last),int(k[-1]//64)),cov=covariance(k,c),gram=g),y
def coeff(book,m,kind,grid=None):
    assert all(q['m']<m and q['last']<start(m) for q in book)
    groups,default=plans(kind);grid=default if grid is None else grid
    data={n:sum(q['gram'] for q in book[-n:]) for n in set(t[1] for t in grid)}
    W=np.zeros((112,len(grid)));cache={}
    for j,(name,n,r,y,loss) in enumerate(grid):
        a=groups[name];key=(name,n,r,loss)
        if key not in cache:
            g=data[n][int(loss=='scaled')];x=g[np.ix_(a,a)]
            cache[key]=np.linalg.solve(x+r*np.diag(x.diagonal().clip(1e-16)),g[a,112:])
        W[a,j]=cache[key][:,['one','mix','full'].index(y)]
    assert np.isfinite(W).all()
    return W


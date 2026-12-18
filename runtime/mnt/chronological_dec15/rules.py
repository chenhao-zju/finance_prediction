"""The search space, cold start and validation criterion are fixed before replay."""
import numpy as np
from itertools import product
# The feature blocks are defined by model family, never by reported IC.
groups={'distribution':list(range(8)), 'mixer':list(range(8,16)),
        'adapters':list(range(16,24)), 'nets':list(range(24)),
        'tree':[24], 'joint':list(range(25))}
plans=list(product(groups,[3,6,12,0],[.01,.1,1.]))
neutral=np.r_[np.ones(24)/24.,0.]
def start(m):
    return int(np.datetime64(m,'m').astype('i8'))
def truth(k,c):
    t=k//64
    session=(t-360)//720
    y=np.full(len(t),np.nan,'f4')
    end=np.full(len(t),-1,'i8')
    for i in range(51):
        ix=np.flatnonzero(k%64==i)
        a,b=ix[:-30],ix[30:]
        valid=(session[a]==session[b])&(c[a]>0)&(c[b]>0)&np.isfinite(c[a])&np.isfinite(c[b])
        a,b=a[valid],b[valid]
        y[a]=c[b]/c[a]-1
        end[a]=t[b]
    return y,end
def mature(data,cut):
    k,c,x=data
    assert k[-1]//64<cut
    y,end=truth(k,c)
    ok=np.isfinite(y)
    assert (end[ok]<cut).all() and (end[ok]>k[ok]//64).all()
    z=np.column_stack((x[ok],y[ok])).astype('f8')
    return dict(n=int(ok.sum()),last=int(end.max()),gram=(z.T@z).tolist())
def fit(grams):
    w=np.zeros((len(plans),25))
    if not grams:return np.tile(neutral,(len(plans),1))
    sums={h:np.sum(grams[-h:],axis=0) for h in (0,3,6,12)}
    for j,(g,h,r) in enumerate(plans):
        ix=groups[g]
        a=sums[h]
        b=a[np.ix_(ix,ix)]
        scale=np.sqrt(np.maximum(b.diagonal(),1e-24))
        w[j,ix]=np.linalg.solve(b/np.outer(scale,scale)+r*np.eye(len(ix)),a[ix,-1]/scale)/scale
    return w
def select(past,m):
    cut=start(m)
    assert all(entry['month']<m and entry['last']<cut for entry in past)
    grams=[np.array(v['gram']) for v in past]
    w=fit(grams)
    # Reconstruct each earlier validation prediction using its own locked parameter matrix.
    cross=np.zeros(len(w)); norm=cross.copy(); total=0.
    valid=[]
    for v,a in zip(past[1:],grams[1:]):
        if not v['n']:continue
        old=np.array(v['weights'])
        cross+=old@a[:-1,-1]
        norm+=np.sum((old@a[:-1,:-1])*old,axis=1)
        total+=a[-1,-1]
        valid.append(v['month'])
    choice=-1
    if len(valid)>=2 and total>0 and np.any(norm>0):
        merit=np.divide(cross,np.sqrt(np.maximum(norm*total,0)),out=np.full_like(norm,-np.inf),where=norm>0)
        choice=int(merit.argmax())
    return dict(month=m,weights=w.tolist(),choice=choice,plan=plans[choice] if choice>=0 else 'uniform_networks',
                eligible=valid,last_used=max([v['last'] for v in past]+[-1]),
                coeff=(w[choice] if choice>=0 else neutral).tolist())

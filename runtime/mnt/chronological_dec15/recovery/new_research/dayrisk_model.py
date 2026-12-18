"""Noise-aware projection in the space of the 24 frozen monthly revisions.
All coefficients, scales and uncertainty penalties come from closed months.
"""
from tape import *
from itertools import product
from frontier_dev import layout
from tickcells_dev import ci,summary,ic,delta
from weighted_core import moment_score
from synchronous_dev import read,save,restore
D=84
GROUPS={'level':range(24),'arrival':range(24,48),'correction':range(48,72),'conflict':range(72,84),
        'path':range(48),'response':range(24,72),'all':range(84)}
for n,left,right in [('broad',0,8),('execution',8,16),('network',16,24)]:
    GROUPS[n]=[i for i in range(72) if left<=i%24<right]
GRID=list(product(GROUPS,[3,6,0],[.3,3.,30.],[0.,1.,10.],['raw','cos']))
def design(k,c,u,x):
    assert x.shape==(len(k),25) and np.isfinite(x).all()
    o,i,first,v=layout(k,c)
    a=x[o].astype(float);q=a[:,-1];z=u[o].astype(float)
    units=z[:,0].clip(2.e-6,.004);r=np.maximum(.6*units,1.35*z[:,24]).clip(.00008,.003)
    j=np.maximum(i-1,first);d=np.diff(a,axis=1);b=d-d[j]
    # Evolving fair-value innovation before each correction.
    mark=v-v[j];prior=mark[:,None]+a[:,:-1]-a[j,:-1]
    conflict=(np.sign(prior)*np.sign(b)<0)*np.tanh(abs(prior)/r[:,None])
    mag=abs(d).sum(1);net=q-a[:,0];den=mag+1.e-9
    agree=abs(net)/den;traded=z[:,15]>0
    lo=a.min(1);hi=a.max(1);w=hi-lo;mid=(hi+lo)*.5
    loc=(q-mid)/np.maximum(w,r)
    stable=np.sign(np.sign(d).sum(1))*np.minimum(abs(net),r)
    gate=np.tanh(mag/r)
    extra=np.column_stack([q*agree,net*agree,stable,loc*r,q*gate,net*gate,net*traded,
         q*np.tanh(w/r),net*(net*q<0),net-net[j],(q-mid)*gate,stable*(stable*q<0)])
    out=np.empty((len(k),D),'f4');out[o]=np.column_stack((d,b,b*conflict,extra)).clip(-.02,.02)
    return out
def observe(m,k,c,p,X):
    end=start(str(np.datetime64(m)+1));assert start(m)<=k[0]//64<=k[-1]//64<end
    y,e=truth(k,c);ok=np.isfinite(y)
    assert e.max()<end and np.all(e[ok]>k[ok]//64)
    t=k[ok]//64
    z=np.column_stack([p[ok],X[ok],y[ok]]).astype(float)
    # The statistics attach the evening and the part after midnight to one 06:00-to-06:00 day.
    day=(t-360)//1440
    edges=np.r_[0,np.flatnonzero(day[1:]!=day[:-1])+1,len(day)]
    daily=np.array([z[l:h].T@z[l:h,0::D+1] for l,h in zip(edges,edges[1:])])
    g=z.T@z
    np.testing.assert_allclose(daily.sum(0),g[:,[0,-1]],rtol=1.e-9,atol=1.e-12)
    return dict(m=m,last=int(e.max()),gram=g,daily=daily,n=int(ok.sum())),y
def weights(history,m,grid=GRID):
    assert len(history)>=2 and all(q['m']<m and q['last']<start(m) for q in history)
    assert all(x['m']<y['m'] for x,y in zip(history,history[1:]))
    bases={};out=np.zeros((D+1,len(grid)))
    for w in {t[1] for t in grid}:
        hist=history[-w:];g=sum(s['gram'] for s in hist)
        ab=np.concatenate([s['daily'] for s in hist]);assert len(ab)>1
        xx=g[1:-1,1:-1];xp=g[1:-1,0];xy=g[1:-1,-1];pp=g[0,0]
        assert pp>0
        for kind in ['raw','cos']:
            # Project along the tangent of pooled cosine. Fix the global prediction norm separately.
            proj=xp/pp if kind=='cos' else np.zeros(D)
            slope=np.clip(g[0,-1]/pp,.25,4.) if kind=='cos' else 1.
            gram=xx-np.outer(proj,xp)
            diff=(ab[:,:,1]/slope-ab[:,:,0])
            daily=diff[:,1:-1]-diff[:,0:1]*proj[None,:]
            rhs=daily.sum(0)
            np.testing.assert_allclose(rhs,xy/slope-xp-proj*(g[0,-1]/slope-pp),rtol=1.e-8,atol=1.e-11)
            centered=daily-daily.mean(0);cov=centered.T@centered
            # Day-block score covariance expressed in units of feature energy.
            var=max(1.e-14,(g[-1,-1]/slope**2-2.*g[0,-1]/slope+pp)/sum(s['n'] for s in hist))
            noise=cov/var
            bases[w,kind]=gram,rhs,noise,proj
    for j,(group,w,r,t,kind) in enumerate(grid):
        a,b,c,v=bases[w,kind];sel=np.array(GROUPS[group]);ix=np.ix_(sel,sel)
        mat=a[ix]+t*c[ix]+r*np.diag(np.maximum(a.diagonal()[sel],1.e-14))
        coef=np.linalg.solve(mat,b[sel]);out[1+sel,j]=coef;out[0,j]=-(v[sel]@coef)
    assert np.isfinite(out).all()
    return out


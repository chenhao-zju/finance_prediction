"""Infer local phase differences between observed minute paths. The price-only state
is evaluated before updating it with the newly completed bar. No labels in design."""
from refreshclock_model import covariance,target,layout,read,once,save_once,hx,moment_score
from pairfilter_source import environment
from tape import *
from itertools import product
from numba import njit
D=32
KINDS=['between','within']
def plans():
    groups={n:list(range(i*8,i*8+8)) for i,n in enumerate(['short','medium','long','slow'])}
    groups.update(fast=list(range(16)),stable=list(range(16,32)),all=list(range(D)))
    for n,ix in [('price',[0,1,2]),('delay',[3,4]),('tail',[1,4,7]),('positive',[5,6,7]),('mark',[0,3,5])]:
        groups[n]=[j for j in range(D) if j%8 in ix]
    return groups,list(product(groups,[3,0],[.3,3.,30.],['one','mix','full'],['plain','root','inverse']))
def matrix(hist,m,kind):
    assert kind in KINDS and all(x['m']<m and x['last']<start(m) for x in hist)
    rho,_=environment([(x['m'],x['last'],x['cov']) for x in hist],m)
    return rho
@njit
def runpath(tm,idx,order,B,src,n):
    out=np.zeros((n,32),np.float64)
    decay=np.exp(-1./np.array([12.,48.,192.,768.]))
    for s in range(51):
        for j in order[s,:8]:
            link=B[s,j]
            if s==j or abs(link)<.025:continue
            g=np.zeros(4);ss=np.zeros(4)
            # Cross-products in signed price units. Infer the direction, never take a label.
            for t in range(len(tm)):
                a=idx[t,s];b=idx[t,j]
                if a<0 or b<0:continue
                left=src[a,0]*src[b,1];right=src[b,0]*src[a,1]
                val=left-right
                norm=left*left+right*right
                sign=1. if link>0 else -1.
                m=src[b,2];u=src[b,3];c=src[b,4]
                for l in range(4):
                    h=8*l
                    # Displacement known before the current minute. Shrink scant histories.
                    strength=g[l]/np.sqrt(ss[l]+2.)
                    w=abs(link)*strength
                    out[a,h]+=w*m
                    out[a,h+1]+=w*u
                    out[a,h+2]+=w*c
                    out[a,h+3]+=w*abs(link)*m
                    out[a,h+4]+=w*abs(link)*u
                    if strength*sign>0:
                        out[a,h+5]+=w*m
                        out[a,h+6]+=w*c
                        out[a,h+7]+=w*u
                    g[l]=decay[l]*g[l]+val
                    ss[l]=decay[l]*ss[l]+norm
    return out
def design(k,c,p,u,B,kind):
    assert B.shape==(51,51) and not B.diagonal().any() and kind in KINDS
    o,i,first,v=layout(k,c);j=np.maximum(first,i-1)
    q=np.log1p(p[o].astype(float));z=u[o];fair=v+q
    r=np.maximum(.6*z[:,0],1.35*z[:,24]).astype(float).clip(.00008,.003)
    gap=z[:,1].astype(float)
    valid=(i>first)&(z[:,15]>0)&((k[o]//64-k[o[j]]//64)==1)
    move=2*np.tanh((fair-fair[j])/(2*r))*valid
    late=2*np.tanh((q+gap)/r)*valid
    early=2*np.tanh((v-gap-fair[j])/(2*r))*valid
    if kind=='between':left=move;right=late[j]*valid
    else:left=late;right=early
    tm,slot=np.unique(k//64,return_inverse=True)
    idx=np.full((len(tm),51),-1,'i4');idx[slot[o],k[o]%64]=i
    a=runpath(tm,idx,np.argsort(-abs(B),axis=1,kind='stable'),B,np.column_stack((left,right,move,late,early)),len(k))
    out=np.empty((len(k),32),'f4');out[o]=(a*r[:,None]).clip(-.02,.02)
    assert np.isfinite(out).all()
    return out
def observe(k,c,p,u,X,m):
    end=start(str(np.datetime64(m)+1))
    ix,Y,y,last=target(k,c,p,end)
    assert start(m)<=k[0]//64<=k[-1]//64<end and last<end
    r=np.maximum(.6*u[ix,0],1.35*u[ix,24]).astype(float).clip(.00008,.003)
    a=X[ix].astype(float);ab=np.column_stack([a,Y]);w=.0004/r
    grams=np.stack([a.T@ab,(a*np.sqrt(w)[:,None]).T@ab,(a*w[:,None]).T@ab])
    return dict(m=m,last=max(int(last),int(k[-1]//64)),gram=grams,cov=covariance(k,c)),y
def coeff(hist,m,grid=None):
    assert len(hist)>=2 and all(a['m']<m and a['last']<start(m) for a in hist)
    groups,default=plans();grid=default if grid is None else grid
    acc={n:sum(a['gram'] for a in hist[-n:]) for n in set(t[1] for t in grid)}
    out=np.zeros((D,len(grid)));cache={}
    for j,(name,n,r,label,loss) in enumerate(grid):
        key=(name,n,r,loss);ix=groups[name]
        if key not in cache:
            g=acc[n][['plain','root','inverse'].index(loss)]
            G=g[np.ix_(ix,ix)]
            cache[key]=np.linalg.solve(G+r*np.diag(G.diagonal().clip(1.e-16)),g[ix,D:])
        out[ix,j]=cache[key][:,['one','mix','full'].index(label)]
    assert np.isfinite(out).all()
    return out





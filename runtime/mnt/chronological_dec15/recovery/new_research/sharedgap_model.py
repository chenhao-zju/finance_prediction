"""Bridge a gap between simultaneous observations using frozen, lagged correlations.
The preceding shared print is the price anchor. No exchange or holiday tables."""
from refreshclock_model import covariance,target,layout,read,once,save_once,hx,moment_score
from pairfilter_source import environment
from tape import *
from itertools import product
from numba import njit
D=32
KINDS=['calendar','traded']
def plans():
    groups={n:list(range(i*8,i*8+8)) for i,n in enumerate(['first','early','late','wide'])}
    groups.update(fast=list(range(16)),stable=list(range(16,32)),all=list(range(D)))
    for n,ix in [('basis',[0,1,2]),('difference',[2,3,4]),('pause',[5,6,7]),('gap',[0,3,5]),('news',[1,4,6])]:
        groups[n]=[j for j in range(D) if j%8 in ix]
    return groups,list(product(groups,[3,0],[.3,3.,30.],['one','mix','full'],['plain','root','inverse']))
def matrix(hist,m,kind):
    assert kind in KINDS and all(x['m']<m and x['last']<start(m) for x in hist)
    rho,_=environment([(x['m'],x['last'],x['cov']) for x in hist],m)
    return rho
@njit
def bridge(tm,idx,B,partners,z,traded):
    out=np.zeros((len(z),32),np.float64)
    decay=np.exp(-1./np.array([1.,4.,15.,60.]))
    for i in range(51):
        for j in partners[i,:8]:
            link=B[i,j]
            if i==j or abs(link)<.025:continue
            old=-1;last=-1;age=-1;prev=-1;anchor=-1
            for t in range(len(tm)):
                a=idx[t,i];b=idx[t,j]
                if a<0 or b<0 or z[a,4]<0 or z[b,4]<0:continue
                if traded and (z[a,4]==0 or z[b,4]==0):continue
                if old>=0 and tm[t]-tm[old]>1:
                    anchor=old;age=0;begin=t
                    short=(tm[t]-360)//720==(tm[old]-360)//720
                    strength=np.ones(4)
                if age>=0 and age<120:
                    ia=idx[anchor,i];jb=idx[anchor,j]
                    # Clip changes using the local scale at the last shared minute.
                    r=z[ia,2];s=z[jb,2]
                    dy=10*np.tanh((z[b,0]-z[jb,0])/(10*s))*link*r
                    dx=10*np.tanh((z[a,0]-z[ia,0])/(10*r))*abs(link)*r
                    jump=10*np.tanh((z[idx[begin,j],1]-z[jb,0])/(10*s))*link*r
                    selfjump=10*np.tanh((z[idx[begin,i],1]-z[ia,0])/(10*r))*abs(link)*r
                    diff=dy-dx;late=dy-jump
                    for l in range(4):
                        g=8*l;w=strength[l]*abs(link)
                        out[a,g]+=w*dy
                        out[a,g+1]+=w*dx
                        out[a,g+2]+=w*(jump-selfjump)
                        out[a,g+3]+=w*diff*(dy*dx<0)
                        out[a,g+4]+=w*diff*(abs(dy)>abs(dx))
                        out[a,g+5]+=w*diff*short
                        out[a,g+6]+=w*late
                        out[a,g+7]+=w*diff*z[a,3]
                        strength[l]*=decay[l]
                    age+=1
                old=t
    return out
def design(k,c,p,u,B,kind):
    assert B.shape==(51,51) and not B.diagonal().any() and kind in KINDS
    o,i,first,v=layout(k,c)
    q=np.log1p(p[o].astype(float));z=u[o]
    r=np.maximum(.6*z[:,0],1.35*z[:,24]).astype(float).clip(.00008,.003)
    mark=v+q;opening=v-z[:,4]
    active=np.where((c[o]>0)&np.isfinite(c[o]),z[:,15],-1.)
    tm,slot=np.unique(k//64,return_inverse=True)
    idx=np.full((len(tm),51),-1,'i4');idx[slot[o],k[o]%64]=i
    src=np.column_stack([mark,opening,r,np.tanh(z[:,18]),active])
    x=bridge(tm,idx,B,np.argsort(-abs(B),axis=1,kind='stable'),src,kind=='traded')
    out=np.empty((len(k),32),'f4');out[o]=x.clip(-.02,.02)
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






"""Cross-instrument projections. Only completed-minute predictions enter the inference function."""
from tape import *
from itertools import product
D=64
GROUPS={'broad':[0,1],'sector_free':[2,3,4,5],'partial':[6,7],'residual':[8,9,10,11],
        'shared':range(12),'direction':range(12,24),'liquid':range(24,36),
        'magnitude':range(36,48),'weighted':range(48,60),
        'basis':range(60,64),'combined':range(60),'all':range(64)}
GRID=list(product(GROUPS,[0,3],[.03,.3,3.,30.]))
def panel(k,p):
    assert (np.diff(k)>0).all() and (k%64<51).all() and np.isfinite(p).all()
    ts,slot=np.unique(k//64,return_inverse=True);sid=k%64
    values=np.zeros((len(ts),51),dtype='f8');values[slot,sid]=p
    return values,slot,sid
def moment(m,k,c,p,cut):
    assert k[-1]//64<cut and start(m)<=k[0]//64
    y,end=truth(k,c);ok=np.isfinite(y);last=int(end.max())
    assert last<cut and (end[ok]>k[ok]//64).all()
    # Pairwise training uses a historical target only after it has been realized.
    Y,slot,sid=panel(k,np.where(ok,y,0.));valid=np.zeros_like(Y);valid[slot,sid]=ok
    P=np.zeros_like(Y);P[slot,sid]=p
    A=np.zeros_like(Y);A[slot,sid]=1
    # All sums are uncentered. Pairwise counts shrink estimates where instruments rarely overlap.
    g=np.stack([Y.T@Y,(Y*Y).T@valid,valid.T@valid,(Y-valid*P).T@P,valid.T@(P*P),
                P.T@P,A.T@(P*P),A.T@A,Y.T@P])
    return dict(m=m,last=last,g=g),y,ok
def matrices(history,m,n):
    assert history and all(q['m']<m and q['last']<start(m) for q in history)
    cov,energy,count,ep,pp,pcov,pe,obs,yp=sum(q['g'] for q in history[-n:])
    def corr(v,w,c):
        r=v/np.sqrt(np.maximum(w*w.T,1.e-20))*c/(c+2000.)
        np.fill_diagonal(r,0.)
        return r
    C=corr(cov,energy,count);B=corr(pcov,pe,obs)
    sigma=np.sqrt(np.maximum(energy.diagonal()/count.diagonal().clip(1),1.e-10))
    scale=np.maximum(sigma,np.maximum(.20*np.median(sigma[sigma>1.e-5]),.0001))
    pscale=np.sqrt(np.maximum(pe.diagonal()/obs.diagonal().clip(1),1.e-14))
    pscale=np.maximum(pscale,.015*scale)
    partial=-np.linalg.inv(1.75*np.eye(51)+C)
    partial/=np.maximum(-partial.diagonal().copy(),1.e-9)[:,None]
    residual=ep/np.sqrt(np.maximum(energy.diagonal()[:,None]*pp,1.e-20))
    directed=yp/np.sqrt(np.maximum(energy.diagonal()[:,None]*pp,1.e-20))
    weights=np.stack([np.ones_like(C),C,np.maximum(C,0.)**2,partial,residual,directed])
    for w in weights:np.fill_diagonal(w,0.)
    assert np.isfinite(weights).all() and np.all(np.diagonal(weights,axis1=1,axis2=2)==0)
    return weights,scale,pscale
def design(k,p,history,m):
    assert (k[0]//64>=start(m)) and k[-1]//64<start(str(np.datetime64(m)+1))
    P,slot,sid=panel(k,p);mask=np.zeros_like(P);mask[slot,sid]=1
    views=[]
    for n in (0,3):
        g,scale,pscale=matrices(history,m,n)
        z=P/pscale;bounded=np.tanh(z)*pscale/scale
        raw=P/scale
        out=[]
        for w in g:
            den=(mask@np.abs(w).T)[slot,sid]
            scale_at=scale[sid]/np.maximum(den,.2*abs(w).sum(1)[sid]+1.e-9)
            out.extend([(src@w.T)[slot,sid]*scale_at for src in (raw,bounded)])
        views.append(np.column_stack(out))
    x,recent=views
    strength=np.tanh(abs(p)/pscale[sid]);direction=np.sign(p[:,None]*x)
    breadth=(np.sum(mask,axis=1)[slot]-1)/50
    nx=np.column_stack((x,x*direction,x*breadth[:,None],x*strength[:,None],recent,
        p,p*strength,p*breadth,np.tanh(p/pscale[sid])*pscale[sid])).astype('f4')
    assert nx.shape==(len(k),D) and np.isfinite(nx).all()
    return nx
def fit(hist,m,grid):
    assert hist and all(q['m']<m and q['last']<start(m) for q in hist)
    weights=np.zeros((D,len(grid)))
    data={n:sum(q['gram'] for q in hist[-n:]) for n in [0,3]}
    for j,(name,n,r) in enumerate(grid):
        ix=list(GROUPS[name]);g=data[n];a=g[np.ix_(ix,ix)];b=g[ix,D]-g[ix,D+1]
        weights[ix,j]=np.linalg.solve(a+r*np.diag(np.maximum(a.diagonal(),1.e-16)),b)
    assert np.isfinite(weights).all()
    return weights
def observe(m,k,c,p,x,cut):
    h,y,ok=moment(m,k,c,p,cut)
    a=np.column_stack([x[ok],y[ok],p[ok]]).astype(float)
    h['gram']=a.T@a
    return h
def emit(p,x,w):return (p.astype(float)+x.astype(float)@w).astype('f4')

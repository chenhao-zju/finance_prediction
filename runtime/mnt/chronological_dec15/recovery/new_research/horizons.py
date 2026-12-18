"""Near-horizon dislocation and continuation estimates. No future prices in the design."""
from liquidity import DEPOT
from signals import *
SHORTS=(1,3,10,30)
FIELDS=['execution','relative']
PENALTIES=[.003,.1,3.]
LENGTHS=[6,0]
def data(work,raw,m):
    d=get(raw/'manifest.json')
    assert d['script']==sha(ROOT/'liquidity.py') and d['cache']==sha(work/'catalog.json')
    src=raw/(m+'.npy');assert sha(src)==d['files'][m]
    z=load_month(work,m);z['lq']=np.load(src)
    assert len(z['lq'])==len(z['k'])
    return z
def features(z):
    k=z['k'];t=k//64;u=z['lq'];a=z['micro'];age=z['h'][:,22]
    unit=u[:,0];gap=u[:,1];mid=u[:,2];span=u[:,3];body=u[:,4]
    move=np.where(age==0,body,u[:,5]);v=np.maximum(a[:,11],.000025)
    v0=np.maximum(u[:,24],.000025);spread=u[:,23]
    tol=np.maximum(unit,.15*v)
    night=(t%1440>=1080)|(t%1440<360)
    impulse=np.column_stack((gap,mid,body,move,u[:,9]*unit,u[:,10]*unit,u[:,27]*unit,
          u[:,28]*unit,u[:,29]*unit,np.sign(body)*unit,u[:,7]*v,u[:,8]*v,
          u[:,10]*spread,u[:,27]*spread,gap-mid,move-body))
    gates=[u[:,12],u[:,13],u[:,15],u[:,30],u[:,11]<.25,u[:,11]<1.25,u[:,11]<2.25,
          abs(move)<.25*tol,abs(move)<1.25*tol,np.clip(u[:,18],-2.,2.),np.maximum(0.,u[:,19]),
          u[:,20],u[:,26],abs(u[:,26]),np.tanh(u[:,22]),np.clip(unit/v,0,5),np.minimum(spread/v,4),
          age==0,age<5,age<30,night,np.sign(gap*move),np.sign(body*mid),np.sign(gap*mid)]
    sd,(_,near,partial)=graphs(z['g2'])
    raw=np.column_stack((move,body,gap,mid,a[:,1:5],a[:,6:8],unit*u[:,10],unit*u[:,27]))
    n=peers(k,raw,sd,near);c=peers(k,raw,sd,partial)
    prior=k.searchsorted(k-64);valid=(k[prior]==k-64)&(age>=1)
    yesterday=impulse[prior]*valid[:,None]
    fast=np.column_stack((impulse,yesterday,raw,n,c,impulse-yesterday,
             *[impulse*j[:,None] for j in gates])).astype('f4')
    drift=np.column_stack((raw,n,c,raw-n,raw-c))
    innovations=np.column_stack((raw[:,[0,2,4,6,8,9]],n[:,[0,2,4,6,8,9]],c[:,[0,2,4,6,8,9]]))
    regime=[age==0,age<5,age<30,night,(t%1440>=810)&(t%1440<840),
            (t%1440>=660)&(t%1440<690),np.sign(raw[:,0]*n[:,0]),np.sign(raw[:,2]*n[:,0]),
            np.sign(raw[:,4]*c[:,4]),u[:,11]<1.25,u[:,15],u[:,20],np.clip(u[:,18],-2,2),
            np.minimum(unit/v,4),np.minimum(spread/v,4),np.minimum(v0/v,3),
            np.tanh(u[:,22]),u[:,26],np.sign(gap*move),np.minimum(abs(move)/v,4)]
    rel=np.column_stack((drift,innovations[prior]*valid[:,None],*[innovations*j[:,None] for j in regime])).astype('f4')
    assert np.isfinite(fast).all() and np.isfinite(rel).all()
    return dict(execution=fast,relative=rel)
def targets(z,cut):
    k=z['k'];c=z['c'];t=k//64
    y,ok,last=mature(k,c,cut)
    Y=np.zeros((len(y),4),'f4')
    parts=(k%64).argsort(kind='stable')
    for ix in np.split(parts,np.cumsum(np.bincount(k%64,minlength=51))[:-1]):
        if not len(ix):continue
        at=np.flatnonzero(ok[ix])
        for j,n in enumerate(SHORTS):
            i=ix[at];end=ix[at+n]
            assert (t[end]<cut).all() and np.all(t[i]<t[end]) and np.all((t[end]-360)//720==(t[i]-360)//720)
            Y[i,j]=c[end]/c[i]-1
    np.testing.assert_array_equal(Y[ok,3],y[ok]);assert np.isfinite(Y).all()
    return Y,ok,last
def moments(X,Y,ok,v):
    # An inverse-variance fit and an ordinary least squares fit use the same rows.
    d=X.shape[1]+4
    g=torch.zeros((2,d,d),device='cuda',dtype=torch.float64)
    for j in range(0,len(X),49152):
        sub=slice(j,j+49152)
        xx=torch.as_tensor(np.column_stack((X[sub],Y[sub]))[ok[sub]],device='cuda',dtype=torch.float64)
        vol=torch.as_tensor(v[sub][ok[sub]],device='cuda',dtype=torch.float64)
        g[0]+=xx.T@xx
        a=xx*(.0005/vol[:,None])
        g[1]+=a.T@a
    return g.cpu().numpy()
def observe(z,x,m,cut):
    Y,ok,last=targets(z,cut)
    v=z['micro'][:,11].clip(.00012,.003)
    return dict(m=m,last=last,n=int(ok.sum()),**{name:moments(x[name],Y,ok,v) for name in FIELDS})
def fit_many(g,r):
    scale=g.diagonal()[:-4].clip(1.e-18)**.5
    mat=g[:-4,:-4]/np.outer(scale,scale)
    coef=solve(mat+np.eye(len(mat))*r,g[:-4,-4:]/scale[:,None],assume_a='pos',check_finite=False)
    return coef/scale[:,None]
def coefficients(records,m):
    assert records and all(rec['m']<m and rec['last']<start(m) for rec in records)
    result={}
    for name in FIELDS:
        w=[]
        for h in LENGTHS:
            grams=sum(rec[name] for rec in records[-h:])
            for g in grams:
                for r in PENALTIES:w.append(fit_many(g,r))
        result[name]=np.column_stack(w)
    return result
def apply_weights(x,w):
    return np.column_stack([multiply(x[f],w[f]) for f in FIELDS]).astype('f4')
def pretrain(dest):
    dest.mkdir(exist_ok=False);files={};out={};history=[]
    for mo in np.arange(np.datetime64('2015-01'),np.datetime64('2018-01')):
        m=str(mo)
        if m>='2016-01':w=coefficients(history,m)
        z=data(CACHE,DEPOT,m);x=features(z)
        assert z['k'][-1]//64<start('2018-01')
        if m>='2016-01':
            p=apply_weights(x,w)
            assert p.shape==(len(z['k']),96) and np.isfinite(p).all()
            out[m]=save(dest/(m+'-signal.npz'),key=z['k'],p=p,**w)
        rec=observe(z,x,m,start(str(mo+1)))
        files[m]=save(dest/(m+'.npz'),**rec)
        history.append(rec);del x
        print('ready',m,rec['n'],flush=True)
    lock(dest/'ready.json',dict(script=sha(Path(__file__)),files=files,outputs=out,cache=sha(DEPOT/'manifest.json')))
DEV=Path('/tmp/horizon_history')
if __name__=='__main__':pretrain(DEV)


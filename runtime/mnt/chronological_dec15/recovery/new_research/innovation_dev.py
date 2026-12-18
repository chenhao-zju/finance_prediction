"""Evaluate one-step innovations and multi-step price forecasts in two past calendar years."""
from tape import *
from itertools import product
from synchronous_dev import save,read
import persistence_history as history
from independent_sum import independent
TRIAL=Path('/tmp/dec16_innovation_trials')
STEPS=(1,4,12,30)
NAMES=['transaction','predictor','lagged','rectangle','fresh','stale','volume','spread','scaled','transition','renewal','turn']
GROUPS={name:list(range(i*12,i*12+12)) for i,name in enumerate(NAMES)}
GROUPS.update({name:[i*12+j for i in ix for j in range(12)] for name,ix in
    [('cost',[0,3,7]),('path',[1,2,11]),('intensity',[4,5,6]),('support',[7,8,9,10]),('all',range(12))]})
D=144
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],STEPS))
def design(k,c,p,u):
    order=np.argsort(k%64,kind='stable');s=k[order]%64;t=k[order]//64;phase=(t-360)//720
    v=c[order].astype(float);valid=np.isfinite(v)&(v>0);v=np.log(np.where(valid,v,1.))
    row=np.arange(len(k));reset=np.r_[True,(np.diff(s)!=0)|(np.diff(phase)!=0)|~valid[1:]|~valid[:-1]]
    first=np.maximum.accumulate(np.where(reset,row,0));last=np.maximum(first,row-1)
    z=u[order].astype(float)
    tick,gap,mid,span,body,r,op=z[:,:7].T
    unit=tick.clip(.000002,.004);wide=span/unit
    q=p[order].astype(float);price=v+np.log1p(q)
    avg=v-gap
    motion=v-v[last];news=price-price[last]
    move=np.abs(motion)>.2*unit
    traded=z[:,15]>0
    tight=(wide<1.5)&traded
    quiet=z[:,20]<=.95
    turn=np.sign(motion*(v[last]-v[last[last]]))
    offset=unit*np.tanh(motion/unit)
    risk=np.maximum(z[:,24],unit)
    cost=np.column_stack([gap,mid,body,motion,offset,unit*2*z[:,8],unit*z[:,9],op*(row>first),
                 avg-avg[last],unit*z[:,29],unit*z[:,27],np.where(move,gap[last],0.)])
    base=np.column_stack([q,q-q[last],news,news-np.clip(motion,-unit,unit),q+gap,q+mid,
                 q+body,q[last]+motion,unit*np.tanh(q/unit),unit*np.sign(q),np.sign(q)*z[:,23],q*turn])
    a=np.column_stack([price,avg,v,z[:,15]])
    cen=independent(s,a)
    lag=[]
    for h in [2,5,15,30]:
        j=np.maximum(row-h,first)
        b=(cen[row]-cen[j])/np.maximum(row-j,1)[:,None]
        lag.extend([(price-b[:,i])*(row>first) for i in range(3)])
    lo=v-mid-.5*span;hi=v-mid+.5*span
    diff=unit*np.sign(mid)
    shared=(np.minimum(hi,hi[last])-np.maximum(lo,lo[last]))/unit
    position=(v-np.minimum(hi,hi[last])+v-np.maximum(lo,lo[last]))*.5
    pair=np.column_stack([position,np.sign(position)*unit,mid-mid[last],mid+mid[last],
            gap-gap[last],gap+gap[last],diff*(shared>.5),motion*(shared>.5),
            (lo-lo[last]),(hi-hi[last]),news*(shared>.5),news*(shared<-.5)])*(row>first)[:,None]
    core=np.column_stack([q,news,q-q[last],q+gap,gap,mid,motion,offset,body,unit*z[:,29],unit*z[:,9],op*(row>first)])
    gates=[traded&~quiet,~traded|quiet,np.tanh(z[:,18]),tight,np.tanh(np.log(unit/risk)),
           move,move&~(np.abs(v[last]-v[last[last]])>.2*unit),turn]
    out=np.empty((len(k),D),'f4');out[order]=np.column_stack([cost,base,*lag,pair,*[core*g[:,None] for g in gates]]).clip(-.02,.02)
    assert np.isfinite(out).all()
    return out
def outcomes(k,c,p,cut):
    y,e=truth(k,c);ok=np.isfinite(y)
    assert k[-1]//64<cut and e.max()<cut and (e[ok]>k[ok]//64).all()
    r=np.zeros((len(k),len(STEPS)))
    for s in np.unique(k%64):
        ix=np.flatnonzero(k%64==s);j=np.flatnonzero(ok[ix]);a=ix[j]
        assert np.array_equal(k[ix[j+30]]//64,e[a])
        for b,h in enumerate(STEPS):
            dest=ix[j+h]
            assert (k[dest]//64<=e[a]).all()
            diff=c[dest].astype(float)/c[a]*(1.+(p[dest].astype(float) if h<30 else 0.))-1.
            r[a,b]=np.where((c[dest]>0)&np.isfinite(diff),diff,y[a])-p[a]
    np.testing.assert_allclose(r[ok,-1],y[ok].astype(float)-p[ok],atol=2.e-7,rtol=2.e-6)
    r[ok,-1]=y[ok].astype(float)-p[ok]
    return r,ok,int(e.max())
def observe(m,k,c,p,x,cut):
    r,ok,end=outcomes(k,c,p,cut)
    b=np.column_stack([x[ok],r[ok]])
    return dict(m=m,last=end,gram=b.T@b)
def fit(book,m,grid,groups=GROUPS):
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    sums={n:sum(q['gram'] for q in book[-n:]) for n in set(t[1] for t in grid)}
    D0=len(book[0]['gram'])-len(STEPS)
    W=np.zeros((D0,len(grid)))
    for j,(name,n,r,h) in enumerate(grid):
        g=sums[n];ix=list(groups[name]);a=g[np.ix_(ix,ix)]
        W[ix,j]=np.linalg.solve(a+r*np.diag(a.diagonal().clip(1.e-16)),g[ix,D0+STEPS.index(h)])
    assert np.isfinite(W).all()
    return W
def cos(a):
    return a[...,0]/np.sqrt(a[...,1].clip(1.e-32)*a[...,2].clip(1.e-32))
def validation(X,w,p,y,u):
    # Use the exact issued float32 vectors, reducing sufficient statistics in batches.
    ok=np.isfinite(y);masks=[ok,ok&(u[:,15]>0),ok&(u[:,20]>.95)]
    chunk=24000;out=np.zeros((3,w.shape[1]+1,3))
    digest=hashlib.sha256()
    for i in range(0,len(p),chunk):
        a=slice(i,i+chunk)
        v=(p[a,None].astype(float)+X[a].astype(float)@w).astype('f4')
        digest.update(v.tobytes());q=np.column_stack([p[a],v]).astype(float)
        for b,mask in enumerate(masks):
            rows=mask[a];target=y[a][rows].astype(float);pred=q[rows]
            out[b,:,0]+=target@pred;out[b,:,1]+=np.einsum('ij,ij->j',pred,pred);out[b,:,2]+=target@target
    return out,digest.hexdigest()
def run(module):
    a=get(ROOT/'persistence_history.json')
    assert a['code']==sha(ROOT/'persistence_history.py') and a['rows']==6214577
    assert a['archive']==sha(ROOT/'layers_archive.json') and a['live']==sha(ROOT/'persistence_live.py')
    assert a['prior']==sha(ROOT/'independent_selection.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    module.TRIAL.mkdir(exist_ok=False);folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=history.load(m,h);k,c,u,p=[z[i] for i in ['k','c','u','p']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            X=module.design(k,c,p,u)
            assert X.shape==(len(k),module.D) and np.isfinite(X).all()
            if len(hist)>=2:
                W=fit(hist,m,module.GRID,module.GROUPS)
                y,e=truth(k,c);assert e.max()<end
                stat,digest=validation(X,W,p,y,u);sums.append(stat)
                folds[m]=save(module.TRIAL/(m+'-issued.npz'),w=W,digest=digest)
            q=observe(m,k,c,p,X,end);hist.append(q)
            records[m]=save(module.TRIAL/(m+'.npz'),**q)
            print('history',m,len(k),flush=True)
        assert len(sums)==10
        scores=cos(np.stack([sum(sums[:5]),sum(sums[5:]),sum(sums)]))
        omitted=cos(np.stack([sum(sums[:i]+sums[i+1:]) for i in range(10)]))
        np.testing.assert_allclose(scores[:,:,0],a['scores'][year],atol=1.e-11,rtol=1.e-9)
        diff=scores[:,:,1:]-scores[:,:,:1]
        tests[year]=dict(halves=diff[:2,0].min(0),segments=diff.min((0,1)),omit=(omitted[:,:,1:]-omitted[:,:,:1]).min((0,1)))
        summary[year]=dict(scores=scores.tolist(),**{k:v.tolist() for k,v in tests[year].items()})
    eligible=[j for j in range(len(module.GRID)) if tests['2016']['halves'][j]>0 and tests['2017']['segments'][j]>0 and tests['2017']['omit'][j]>0]
    winner=max(eligible,key=lambda j:tests['2017']['segments'][j]) if eligible else None
    lock(ROOT/(Path(module.__file__).stem[:-4]+'_validation.json'),dict(code=sha(Path(module.__file__)),common=sha(ROOT/'innovation_dev.py'),reduction=sha(ROOT/'independent_sum.py'),archive=sha(ROOT/'persistence_history.json'),rows=n,
       scores=summary,files=records,folds=folds,grid=module.GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (module.GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run(sys.modules[__name__])

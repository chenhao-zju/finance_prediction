"""Historical shrinkage toward a shared coefficient vector, by instrument only."""
from frontier_dev import *
TRIAL=Path('/tmp/dec16_hierarchy_trials')
D=20
GROUPS={'price':list(range(10)),'quote':list(range(10,20)),'joint':list(range(D)),'noise':[0,1,2,3,5,7,10,11,12,15,16,17]}
GRID=list(product(GROUPS,[0,3],[.3,3.],TARGETS,[.3,3.,30.]))
def design(k,c,p,u):
    order,row,first,v=layout(k,c);j=np.maximum(row-1,first)
    z=u[order].astype(float);q=p[order].astype(float)
    unit=z[:,0].clip(.000002,.004)
    gap,mid,span,body=z[:,1:5].T
    r=v-v[j];jump=r-body;dr=q-q[j];traded=z[:,15]>0
    signed=np.sign(mid)*unit;both=(span<unit*1.5)&traded
    flow=np.tanh(z[:,18])
    out=np.empty((len(k),D),'f4')
    out[order]=np.column_stack([q,gap,mid,body,r,jump*(row>first),r+dr,unit*z[:,9],unit*z[:,27],signed,
          q*both,gap*both,q*flow,gap*flow,r*flow,unit*z[:,29],unit*np.sign(q),q*traded,
          unit*np.tanh(q/unit),unit*np.sign(gap)*traded]).clip(-.02,.02)
    return out
def observe(m,k,c,p,x,cut,u):
    rhs,idx,last=historical_targets(k,c,p,cut,u)
    a=x[idx].astype(float);s=k[idx]%64
    gram=np.zeros((51,a.shape[1],a.shape[1]+len(TARGETS)))
    for j in np.unique(s):
        use=s==j;b=a[use]
        gram[j]=np.column_stack([b.T@b,b.T@rhs[use]])
    return dict(m=m,last=last,gram=gram)
def fit(hist,m,grid,groups=GROUPS):
    assert hist and all(q['last']<start(m) and q['m']<m for q in hist)
    grams={n:sum(q['gram'] for q in hist[-n:]) for n in set(v[1] for v in grid)}
    d=hist[0]['gram'].shape[1];w=np.zeros((51,d,len(grid)))
    cache={}
    for j,(name,n,r,target,tau) in enumerate(grid):
        ix=list(groups[name]);key=name,n,r,tau
        if key not in cache:
            g=grams[n];a=g[:,ix,:][:,:,ix];b=g[:,ix,d:]
            pooled=a.sum(0);sc=pooled.diagonal().clip(1.e-16)
            common=np.linalg.solve(pooled+r*np.diag(sc),b.sum(0))
            # For thin histories the common prediction is the prior mean.
            mean_scale=sc/max(1,int(np.any(a!=0,axis=(1,2)).sum()))
            correction=np.linalg.solve(a+tau*np.diag(mean_scale)[None,:,:],b-a@common)
            cache[key]=common[None,:,:]+correction
        w[:,ix,j]=cache[key][:,:,TARGETS.index(target)]
    assert np.isfinite(w).all()
    return w
def emit_by_symbol(k,p,X,w):
    order=np.argsort(k%64,kind='stable')
    pred=np.empty((len(k),w.shape[-1]),'f4')
    for i,at in enumerate(np.split(order,np.cumsum(np.bincount(k%64,minlength=51))[:-1])):
        if len(at):pred[at]=p[at,None].astype(float)+X[at].astype(float)@w[i]
    return pred
def score_by_symbol(k,X,w,p,y,u):
    pred=emit_by_symbol(k,p,X,w)
    digest=hashlib.sha256(pred.tobytes()).hexdigest()
    ok=np.isfinite(y);out=[]
    for mask in [ok,ok&(u[:,15]>0),ok&(u[:,20]>.95)]:
        q=np.column_stack([p[mask],pred[mask]]).astype(float);t=y[mask].astype(float)
        out.append(np.column_stack([t@q,np.einsum('ij,ij->j',q,q),np.full(q.shape[1],t@t)]))
    return np.array(out),digest
def run(module):
    a=get(ROOT/'projected_history.json')
    assert a['code']==sha(ROOT/'projected_history.py') and a['rows']==6214577
    assert a['archive']==sha(ROOT/'markout_history.json') and a['live']==sha(ROOT/'projected_live.py')
    assert a['prior']==sha(ROOT/'projected_selection.json')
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
                W=fit(hist,m,module.GRID)
                y,e=truth(k,c);assert e.max()<end
                stat,digest=score_by_symbol(k,X,W,p,y,u);sums.append(stat)
                folds[m]=save(module.TRIAL/(m+'-issued.npz'),w=W,digest=digest)
            q=module.observe(m,k,c,p,X,end,u);hist.append(q)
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
    lock(ROOT/(Path(module.__file__).stem[:-4]+'_validation.json'),dict(code=sha(Path(module.__file__)),common=sha(ROOT/'frontier_dev.py'),validation=sha(ROOT/'innovation_dev.py'),reduction=sha(ROOT/'independent_sum.py'),archive=sha(ROOT/'projected_history.json'),rows=n,
       scores=summary,files=records,folds=folds,grid=module.GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (module.GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run(sys.modules[__name__])




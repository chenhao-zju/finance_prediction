"""Pre-2018 only. Fit by trailing risk, score the original unweighted pooled cosine."""
from frontier_dev import *
import boundary_history as history
LOSS=['raw','root','inverse']
OUTCOMES=['next','blend','shift','full']
def observe(m,k,c,p,x,cut,u):
    rhs,idx,last=historical_targets(k,c,p,cut,u)
    a=x[idx].astype('f8')
    y=rhs[:,[2,4,2,5]].copy()
    order=(k%64).argsort(kind='stable');pos=np.argsort(order)[idx]
    y[:,2]=0.
    for step in (1,3,8):
        nxt=order[pos+step];assert np.all(k[nxt]%64==k[idx]%64) and np.all(k[nxt]//64<cut)
        ok=np.isfinite(c[nxt])&(c[nxt]>0)
        q=c[nxt].astype(float)/c[idx]*(1.+p[nxt].astype(float))-1.-p[idx].astype(float)
        y[:,2]+=np.where(ok,q,rhs[:,5])/3.
    risk=np.maximum(.6*u[idx,0].astype(float),1.35*u[idx,24].astype(float)).clip(.00008,.003)
    g=[]
    for wt in (np.ones(len(idx)),.0004/risk,(.0004/risk)**2):
        g.append((a*wt[:,None]).T@np.column_stack([a,y]))
    return dict(m=m,last=last,gram=np.stack(g))
def fit(hist,m,grid,groups):
    assert hist and all(q['last']<start(m) and q['m']<m for q in hist)
    grams={n:sum(q['gram'] for q in hist[-n:]) for n in set(v[1] for v in grid)}
    d=hist[0]['gram'].shape[1];w=np.zeros((d,len(grid)));cache={}
    for j,(name,n,r,loss,target) in enumerate(grid):
        ix=list(groups[name]);key=name,n,r,loss
        if key not in cache:
            g=grams[n][LOSS.index(loss)];a=g[np.ix_(ix,ix)]
            cache[key]=np.linalg.solve(a+r*np.diag(a.diagonal().clip(1.e-16)),g[ix,d:])
        w[ix,j]=cache[key][:,OUTCOMES.index(target)]
    assert np.isfinite(w).all()
    return w
def moment_score(X,W,p,y,u):
    # One sufficient-statistics calculation per slice. Compare directly to emitted rows.
    ok=np.isfinite(y);stats=[]
    t=np.zeros((X.shape[1]+2,W.shape[1]+1));t[0,:]=1.;t[2:,1:]=W
    j=np.unique([0,1,W.shape[1]//2,W.shape[1]])
    for sl in [ok,ok&(u[:,15]>0),ok&(u[:,20]>.95)]:
        a=np.column_stack([p[sl],y[sl],X[sl]]).astype(float)
        g=a.T@a;Z=g@t
        s=np.stack([Z[1],np.sum(t*Z,axis=0),np.full(t.shape[1],g[1,1])],axis=1)
        f=a@t[:,j]
        np.testing.assert_allclose(s[j,:2],np.column_stack([a[:,1]@f,np.sum(f*f,axis=0)]),rtol=1.e-10,atol=1.e-12)
        stats.append(s)
    z=np.stack(stats);return z,hashlib.sha256(z.tobytes()).hexdigest()
def run(module):
    a=get(ROOT/'boundary_history.json')
    assert a['code']==sha(ROOT/'boundary_history.py') and a['rows']==6214577
    assert a['archive']==sha(ROOT/'projected_history.json') and a['live']==sha(ROOT/'boundary_live.py')
    assert a['prior']==sha(ROOT/'boundary_selection.json')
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
                stat,digest=moment_score(X,W,p,y,u);sums.append(stat)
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
    lock(ROOT/(Path(module.__file__).stem[:-4]+'_validation.json'),dict(code=sha(Path(module.__file__)),common=sha(ROOT/'weighted_core.py'),source=sha(ROOT/'frontier_dev.py'),validation=sha(ROOT/'innovation_dev.py'),reduction=sha(ROOT/'independent_sum.py'),archive=sha(ROOT/'boundary_history.json'),rows=n,
       scores=summary,files=records,folds=folds,grid=module.GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (module.GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)

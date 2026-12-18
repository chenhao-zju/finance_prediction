"""Projected temporal differences. Regress using historical instruments and realized transitions only."""
from innovation_dev import *
import markout_history as history
TRIAL=Path('/tmp/dec16_projected_trials')
import innovation_dev as prior
GROUPS={n:prior.GROUPS[n] for n in ['transaction','predictor','lagged','rectangle','cost','path','intensity','all']}
GRID=list(product(GROUPS,[0,3],[.03,.3,3.],[1,4,12],[.5,1.]))
def observe(m,k,c,p,x,cut):
    # All rows are from a fully closed calendar month. Each endpoint must exist by the cutoff.
    r,ok,end=outcomes(k,c,p,cut);idx=np.flatnonzero(ok)
    order=np.argsort(k%64,kind='stable');back=np.argsort(order)
    a=x[idx].astype(float);n=x.shape[1];blocks=[a.T@a]
    for j,h in enumerate([1,4,12]):
        future=order[back[idx]+h]
        assert (k[future]%64==k[idx]%64).all() and (k[future]>k[idx]).all()
        assert (k[future]//64<cut).all() and ((k[future]//64-360)//720==(k[idx]//64-360)//720).all()
        good=np.isfinite(c[future])&(c[future]>0)
        change=np.where(good,c[future].astype(float)/c[idx],0.)
        f=x[future].astype(float)*change[:,None]
        blocks.append(a.T@f)
    blocks.append(a.T@r[idx,:3])
    return dict(m=m,last=end,gram=np.column_stack(blocks))
def fit(book,m,grid,groups=GROUPS):
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    sums={n:sum(q['gram'] for q in book[-n:]) for n in set(t[1] for t in grid)}
    d=len(book[0]['gram']);W=np.zeros((d,len(grid)))
    for j,(name,n,penalty,h,discount) in enumerate(grid):
        step=[1,4,12].index(h);g=sums[n];ix=np.array(groups[name])
        assert g.shape==(d,4*d+3)
        a=g[np.ix_(ix,ix)];b=g[np.ix_(ix,ix+d*(step+1))]
        theta=np.linalg.solve(a-discount*b+penalty*np.diag(a.diagonal().clip(1.e-16)),g[ix,4*d+step])
        W[ix,j]=theta
    assert np.isfinite(W).all()
    return W
def run(module):
    a=get(ROOT/'markout_history.json')
    assert a['code']==sha(ROOT/'markout_history.py') and a['rows']==6214577
    assert a['archive']==sha(ROOT/'persistence_history.json') and a['live']==sha(ROOT/'markout_live.py')
    assert a['prior']==sha(ROOT/'markout_selection.json')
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
    lock(ROOT/(Path(module.__file__).stem[:-4]+'_validation.json'),dict(code=sha(Path(module.__file__)),common=sha(ROOT/'innovation_dev.py'),reduction=sha(ROOT/'independent_sum.py'),archive=sha(ROOT/'markout_history.json'),rows=n,
       scores=summary,files=records,folds=folds,grid=module.GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (module.GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run(sys.modules[__name__])


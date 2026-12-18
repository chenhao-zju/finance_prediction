"""Pre-2018 only. Estimate residual calibration after differencing overlapping 30-bar returns."""
from weighted_core import *
import riskwise_history as history
def network(m,k):
    v=get(ROOT/'trajectory_archive.json')
    assert '2016-01'<=m<'2018-01' and v['code']==sha(ROOT/'trajectory_source.py')
    cert=v['years'][m[:4]]
    assert cert['last']<start(m[:4]+'-01') and len(cert['weights'])==12
    s=read(Path('/tmp/dec16_trajectory_history')/(m+'.npz'),v['files'][m])
    np.testing.assert_array_equal(s['k'],k)
    assert s['signal'].shape==(len(k),24) and np.isfinite(s['signal']).all()
    return s['signal']
def directions(net):
    a=net.astype(float)
    pos=(a[:,:12:2]+a[:,1:12:2])*.5
    neg=(a[:,12::2]+a[:,13::2])*.5
    return pos,(pos-neg)*.5,(pos+neg)*.5,(a[:,:12:2]-a[:,1:12:2])*.5
def layout2(k,c):
    o,row,first,v=layout(k,c)
    prev=np.maximum(row-1,first)
    return o,row,first,v,prev
def grid(groups):
    return list(product(groups,[0,3],[.1,1.,10.],[0,1,4,12],[0.,.1,1.]))
def observe(m,k,c,p,x,cut,u):
    assert k[-1]//64<cut
    y,e=truth(k,c);ok=np.isfinite(y)
    assert e.max()<cut and (e[ok]>k[ok]//64).all()
    order=np.argsort(k%64,kind='stable');t=k[order]//64;s=k[order]%64
    a=np.column_stack([x,y.astype(float)-p.astype(float)])[order]
    valid=ok[order];g=[]
    b=a[valid];g.append(b.T@b)
    for h in (1,4,12):
        paired=valid[h:]&valid[:-h]&(s[h:]==s[:-h])&((t[h:]-360)//720==(t[:-h]-360)//720)
        i=np.flatnonzero(paired)
        assert (e[order[i+h]]>e[order[i]]).all()
        z=a[i+h]-a[i]
        g.append(z.T@z)
    return dict(m=m,last=int(e.max()),gram=np.stack(g))
def fit(hist,m,grid,groups):
    assert hist and all(q['last']<start(m) and q['m']<m for q in hist)
    grams={n:sum(q['gram'] for q in hist[-n:]) for n in set(v[1] for v in grid)}
    d=hist[0]['gram'].shape[1]-1;w=np.zeros((d,len(grid)))
    for j,(name,n,r,h,amount) in enumerate(grid):
        ix=list(groups[name]);g=grams[n]
        q=g[[0,1,4,12].index(h)]+amount*g[0]
        a=q[np.ix_(ix,ix)]
        w[ix,j]=np.linalg.solve(a+r*np.diag(a.diagonal().clip(1.e-16)),q[ix,-1])
    assert np.isfinite(w).all()
    return w
def run(module):
    a=get(ROOT/'riskwise_history.json')
    assert a['code']==sha(ROOT/'riskwise_history.py') and a['rows']==6214577
    assert a['archive']==sha(ROOT/'boundary_history.json') and a['live']==sha(ROOT/'riskwise_live.py')
    assert a['prior']==sha(ROOT/'riskwise_selection.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    module.TRIAL.mkdir(exist_ok=False);folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=history.load(m,h);k,c,u,p=[z[i] for i in ['k','c','u','p']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            net=network(m,k);X=module.design(k,c,p,u,net)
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
    lock(ROOT/(Path(module.__file__).stem[:-4]+'_validation.json'),dict(code=sha(Path(module.__file__)),common=sha(ROOT/'overlap_core.py'),network=sha(ROOT/'trajectory_archive.json'),moments=sha(ROOT/'weighted_core.py'),source=sha(ROOT/'frontier_dev.py'),validation=sha(ROOT/'innovation_dev.py'),reduction=sha(ROOT/'independent_sum.py'),archive=sha(ROOT/'riskwise_history.json'),rows=n,
       scores=summary,files=records,folds=folds,grid=module.GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (module.GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)

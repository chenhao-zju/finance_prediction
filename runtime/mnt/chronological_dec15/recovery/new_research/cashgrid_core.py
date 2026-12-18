"""Historical comparison of cash, trade and price based estimates of trade pressure."""
from weighted_core import *
from cashgrid_source import HIST
import riskwise_history as history
def values(m,k):
    assert '2016-01'<=m<'2018-01'
    v=get(HIST/'conversion.json')
    assert v['code']==sha(ROOT/'cashgrid_source.py') and v['liquidity']==sha(ROOT/'liquidity.py')
    assert v['rows']==6214577 and v['hi']==start('2018-01')
    z=read(HIST/(m+'.npz'),v['files'][m]);np.testing.assert_array_equal(k,z['key'])
    a=z['value'];assert a.shape==(len(k),8) and np.isfinite(a).all()
    return a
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
            cash=values(m,k);X=module.design(k,c,p,u,cash)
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
    lock(ROOT/(Path(module.__file__).stem[:-4]+'_validation.json'),dict(code=sha(Path(module.__file__)),common=sha(ROOT/'weighted_core.py'),engine=sha(ROOT/'cashgrid_core.py'),feature=sha(ROOT/'cashgrid_source.py'),cash=sha(HIST/'conversion.json'),source=sha(ROOT/'frontier_dev.py'),validation=sha(ROOT/'innovation_dev.py'),reduction=sha(ROOT/'independent_sum.py'),archive=sha(ROOT/'riskwise_history.json'),rows=n,
       scores=summary,files=records,folds=folds,grid=module.GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (module.GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)

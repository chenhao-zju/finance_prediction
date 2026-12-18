"""Development uses two independent calendar passes. No file from the test replay is opened."""
from synchronous_core import *
from signals import save,restore
from horizons import data,CACHE,DEPOT
STORE=Path('/tmp/dec15_synchronous_history')
TRIAL=Path('/tmp/dec15_synchronous_dev')
def ic(g):return g[...,:-1,-1]/np.sqrt(g.diagonal(axis1=-1,axis2=-2)[...,:-1].clip(1.e-32)*g[...,-1,-1,None])
def read(f,h):
    assert sha(f)==h
    return restore(f)
def run():
    a=get(ROOT/'synchronous_history.json')
    assert a['code']==sha(ROOT/'synchronous_history.py') and a['parent']==sha(ROOT/'auction_validation.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    TRIAL.mkdir();folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            v=read(STORE/(m+'.npz'),h);k,c,p=[v[x] for x in ['k','c','p']]
            assert v['cut']<start(m) and k[-1]//64<start('2018-01')
            z=data(CACHE,DEPOT,m);np.testing.assert_array_equal(k,z['k']);u=z['lq']
            end=start(str(np.datetime64(m)+1));n+=len(k)
            X=design(k,p,hist,m) if hist else np.zeros((len(k),D),'f4')
            if len(hist)>=2:
                W=fit(hist,m,GRID)
                pred=(p[:,None].astype(float)+X.astype(float)@W).astype('f4')
                digest=hashlib.sha256(pred.tobytes()).hexdigest()
                folds[m]=save(TRIAL/(m+'-issued.npz'),w=W,digest=digest)
                y,e=truth(k,c);ok=np.isfinite(y);assert (e[ok]<end).all()
                val=np.column_stack([p,pred,y]).astype(float)
                sums.append(np.stack([val[q].T@val[q] for q in (ok,ok&(u[:,15]>0),ok&(u[:,20]>.95))]))
                del val,pred
            q=observe(m,k,c,p,X,end);hist.append(q)
            records[m]=save(TRIAL/(m+'.npz'),**q)
            print('past',m,len(k),flush=True)
        assert len(sums)==10
        scores=ic(np.stack([sum(sums[:5]),sum(sums[5:]),sum(sums)]))
        omitted=ic(np.stack([sum(sums[:i]+sums[i+1:]) for i in range(10)]))
        if year=='2017':np.testing.assert_allclose(scores[:,:,0],np.array(a['scores'])[:,:,2],atol=1.e-11)
        diff=scores[:,:,1:]-scores[:,:,:1]
        tests[year]=dict(halves=diff[:2,0].min(0),segments=diff.min((0,1)),omit=(omitted[:,:,1:]-omitted[:,:,:1]).min((0,1)))
        summary[year]=dict(scores=scores.tolist(),**{k:v.tolist() for k,v in tests[year].items()})
    eligible=[j for j in range(len(GRID)) if tests['2016']['halves'][j]>0 and tests['2017']['segments'][j]>0 and tests['2017']['omit'][j]>0]
    winner=max(eligible,key=lambda j:tests['2017']['segments'][j]) if eligible else None
    lock(ROOT/'synchronous_validation.json',dict(code=sha(Path(__file__)),core=sha(ROOT/'synchronous_core.py'),rows=n,
       scores=summary,source=sha(ROOT/'synchronous_history.json'),files=records,folds=folds,grid=GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run()

"""Use only the two calendar passes for model selection. No test input or score files."""
from tape import *
from synchronous_dev import ic,read,save,restore,data,CACHE,DEPOT
from condition_history import TRIAL as ARCHIVE
from itertools import product
TRIAL=Path('/tmp/dec15_settled_trials')
D=176
GROUPS={'price':range(12),'state':range(108),'adjust':list(range(12))+list(range(108,112)),
        'hidden':range(112,176),'joint':range(D)}
TARGETS=['endpoint','first','early','average','demean','capped']
GRID=list(product(GROUPS,[0,3],[.03,.3,3.],TARGETS))
def design(k,p,b,u,age,micro,x):
    unit,gap,mid,span,body,r=u[:,:6].T
    v=micro[:,11].clip(.00008,.003)
    tick=unit.clip(.000002,.003)
    # All inputs are from the current close or earlier.
    raw=np.column_stack((gap,mid,body,r,tick*u[:,9],tick*u[:,27],tick*u[:,28],
         v*np.tanh(gap/v),tick*np.tanh(r/tick),tick*np.tanh(body/tick),gap-mid,u[:,6]))
    gates=[u[:,15],u[:,20],np.tanh(u[:,18]),np.tanh(u[:,19]),
            np.tanh(u[:,23]/v),np.tanh(unit/v),np.tanh(span/v),age<30]
    return np.column_stack([raw,*[raw*q[:,None] for q in gates],p,p-b,
                    v*np.tanh(p/v),tick*np.tanh(p/tick),x]).astype('f4')
def observe(m,k,c,p,x,cut):
    # Called only after the month's predictions are locked. All variants use the same endpoint mask.
    y,end=truth(k,c);ok=np.isfinite(y)
    assert end.max()<cut and k[-1]//64<cut and (end[ok]>k[ok]//64).all()
    early=np.zeros((len(k),3),'f8')
    for i in range(51):
        ix=np.flatnonzero(k%64==i)
        j=np.flatnonzero(ok[ix])
        if not len(j):continue
        assert np.array_equal(k[ix[j+30]]//64,end[ix[j]])
        v=c[ix].astype(float);a=ix[j]
        total=np.zeros(len(j));n=np.zeros(len(j))
        for q in range(1,31):
            z=v[j+q]/v[j]-1;use=np.isfinite(z)&(v[j+q]>0)
            total+=np.where(use,z,0.);n+=use
            if q in (1,5,30):early[a,{1:0,5:1,30:2}[q]]=np.where(n>0,total/np.maximum(n,1),y[a])
    _,ii=np.unique(k[ok]//64,return_inverse=True)
    residual=y[ok].astype(float)-p[ok]
    common=(np.bincount(ii,residual)[ii]-residual)/np.maximum(np.bincount(ii)[ii]-1,4)
    labels=np.column_stack((residual,early[ok]-p[ok,None],residual-common,np.clip(residual,-.003,.003)))
    z=np.column_stack((x[ok],labels)).astype(float)
    assert np.isfinite(z).all()
    return dict(m=m,last=int(end.max()),gram=z.T@z)
def fit(hist,m,grid):
    assert hist and all(q['m']<m and q['last']<start(m) for q in hist)
    weights=np.zeros((D,len(grid)))
    data={n:sum(q['gram'] for q in hist[-n:]) for n in [0,3]}
    for j,(name,n,r,target) in enumerate(grid):
        ix=list(GROUPS[name]);g=data[n];a=g[np.ix_(ix,ix)];b=g[ix,D+TARGETS.index(target)]
        weights[ix,j]=np.linalg.solve(a+r*np.diag(np.maximum(a.diagonal(),1.e-16)),b)
    assert np.isfinite(weights).all()
    return weights
def run():
    a=get(ROOT/'condition_history.json')
    assert a['code']==sha(ROOT/'condition_history.py') and a['source']==sha(ROOT/'parity_validation.json')
    assert a['liquidity']==sha(ROOT/'liquidity.py') and a['rows']==6214577
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    prior=get(ROOT/'parity_validation.json')
    TRIAL.mkdir(exist_ok=False)
    folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=read(ARCHIVE/(m+'.npz'),h);k,c,p,u=[z[i] for i in ['k','c','p','u']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            X=design(k,p,z['b'],u,z['age'],z['micro'],z['x'])
            assert X.shape==(len(k),D) and np.isfinite(X).all()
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
        np.testing.assert_allclose(scores[:,:,0],np.array(prior['scores'][year]['scores'])[:,:,prior['winner']+1],atol=1.e-11)
        diff=scores[:,:,1:]-scores[:,:,:1]
        tests[year]=dict(halves=diff[:2,0].min(0),segments=diff.min((0,1)),omit=(omitted[:,:,1:]-omitted[:,:,:1]).min((0,1)))
        summary[year]=dict(scores=scores.tolist(),**{k:v.tolist() for k,v in tests[year].items()})
    eligible=[j for j in range(len(GRID)) if tests['2016']['halves'][j]>0 and tests['2017']['segments'][j]>0 and tests['2017']['omit'][j]>0]
    winner=max(eligible,key=lambda j:tests['2017']['segments'][j]) if eligible else None
    lock(ROOT/'settled_validation.json',dict(archive=sha(ROOT/'condition_history.json'),prior=sha(ROOT/'parity_validation.json'),code=sha(Path(__file__)),core=sha(ROOT/'synchronous_validation.json'),rows=n,
       scores=summary,source=sha(ROOT/'synchronous_history.json'),files=records,folds=folds,grid=GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run()








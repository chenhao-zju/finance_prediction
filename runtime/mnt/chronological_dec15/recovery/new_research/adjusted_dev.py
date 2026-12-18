"""Use only the two calendar passes for model selection. No test input or score files."""
from tape import *
from synchronous_dev import ic,read,save,restore,data,CACHE,DEPOT
from condition_history import TRIAL as ARCHIVE
from itertools import product
import settled_dev as first
from synchronous_core import emit
TRIAL=Path('/tmp/dec15_adjusted_trials')
STATES=('traded','steady','moving','late','fine','liquid_move','late_move','continuous','small_change','small_spread','late_fine','gradual')
D=len(STATES)
GROUPS={s:[i] for i,s in enumerate(STATES)}
GROUPS.update(movement=[2,6],elapsed=[1,3],trading=[0,1,2],tick=[2,4],dual=[1,6],late_tick=[3,4],micro=[2,3,4],joint=list(range(D)))
GRID=list(product(GROUPS,[0,3],[.03,.3,1.,3.,10.]))
def design(k,p,b,u,age,micro,x):
    v=micro[:,11].clip(.00008,.003);fine=u[:,0]<=v
    moving=u[:,5]!=0;traded=u[:,15]>0;steady=u[:,20]>.95;late=age>=30
    states=np.column_stack((traded,steady,moving,late,fine,steady&moving,late&moving,
        late&steady&moving, (abs(u[:,5])<3*v)&moving,(u[:,23]<v)&moving,
        late&fine, (1-np.exp(-age.clip(0,500)/30))*u[:,20]*moving))
    return (p[:,None]*states).astype('f4')
def observe(m,k,c,p,x,cut):
    y,end=truth(k,c);ok=np.isfinite(y)
    assert end.max()<cut and k[-1]//64<cut
    a=np.column_stack([x[ok],y[ok],p[ok]]).astype(float)
    return dict(m=m,last=int(end.max()),gram=a.T@a)
def fit(hist,m,grid):
    assert hist and all(q['m']<m and q['last']<start(m) for q in hist)
    weights=np.zeros((D,len(grid)))
    data={n:sum(q['gram'] for q in hist[-n:]) for n in [0,3]}
    for j,(name,n,r) in enumerate(grid):
        ix=list(GROUPS[name]);g=data[n];a=g[np.ix_(ix,ix)];b=g[ix,D]-g[ix,D+1]
        weights[ix,j]=np.linalg.solve(a+r*np.diag(np.maximum(a.diagonal(),1.e-16)),b)
    assert np.isfinite(weights).all()
    return weights
def run():
    a=get(ROOT/'condition_history.json')
    assert a['code']==sha(ROOT/'condition_history.py') and a['source']==sha(ROOT/'parity_validation.json')
    assert a['liquidity']==sha(ROOT/'liquidity.py') and a['rows']==6214577
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    prior=get(ROOT/'settled_validation.json')
    assert prior['code']==sha(ROOT/'settled_dev.py') and prior['archive']==sha(ROOT/'condition_history.json')
    assert prior['grid'][prior['winner']]==['state',0,.3,'endpoint']
    TRIAL.mkdir(exist_ok=False)
    folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=read(ARCHIVE/(m+'.npz'),h);k,c,p,u=[z[i] for i in ['k','c','p','u']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            if len(hist)>=2:
                theta=read(first.TRIAL/(m+'-issued.npz'),prior['folds'][m])['w'][:,prior['winner']]
                f=first.design(k,p,z['b'],u,z['age'],z['micro'],z['x'])
                assert not theta[108:].any()
                p=emit(p,f[:,:108],theta[:108])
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
    lock(ROOT/'adjusted_validation.json',dict(archive=sha(ROOT/'condition_history.json'),prior=sha(ROOT/'settled_validation.json'),code=sha(Path(__file__)),core=sha(ROOT/'synchronous_validation.json'),rows=n,
       scores=summary,source=sha(ROOT/'synchronous_history.json'),files=records,folds=folds,grid=GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run()









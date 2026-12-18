"""Only dated historical forecasts and observed pre-2018 quotes enter this comparison."""
import synchronous_core as sync
from synchronous_dev import ic,read,save,restore,STORE,data,CACHE,DEPOT,TRIAL as SOURCE
from memory_source import DEST
from tape import *
from itertools import product
import memory_dev as recurrent
import forest_source as paired
TRIAL=Path('/tmp/dec15_forest_trials')
D=80
GROUPS={'base':[3],'context':[7],'matched':[3,7],'diff':[11],'early':[0,1,4,5],
        'late':range(12,16),'joint':range(8),'context_curve':range(8,12),'raw':range(16),
        'activity':range(48),'opening':list(range(16))+list(range(48,64)),'bounded':range(64,80),'all':range(D)}
GRID=list(product(GROUPS,[0,3],[.03,.3,3.,30.]))
def design(p,u,v,age,a):
    changes=np.column_stack((a[:,2]-a[:,1],a[:,3]-a[:,2],a[:,6]-a[:,5],a[:,7]-a[:,6]))
    core=np.column_stack((a,a[:,4:]-a[:,:4],changes))
    risk=v.clip(.00012,.003)[:,None]
    gates=[u[:,15]>0,u[:,20]>.95,age<30]
    X=np.column_stack([core,*[core*x[:,None] for x in gates],risk*np.tanh(core/risk)]).astype('f4')
    assert X.shape==(len(p),D) and np.isfinite(X).all()
    return X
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
    a=get(ROOT/'synchronous_history.json')
    assert a['code']==sha(ROOT/'synchronous_history.py') and a['parent']==sha(ROOT/'auction_validation.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    prev=get(ROOT/"synchronous_validation.json");j=prev["winner"];assert prev["core"]==sha(ROOT/"synchronous_core.py") and prev["code"]==sha(ROOT/"synchronous_dev.py")
    evidence=get(ROOT/'memory_archive.json')
    assert evidence['code']==sha(ROOT/'memory_source.py')
    base=get(ROOT/'memory_validation.json');mid=base['winner']
    assert base['archive']==sha(ROOT/'memory_archive.json') and base['code']==sha(ROOT/'memory_dev.py')
    tree=get(ROOT/'forest_archive.json');assert tree['code']==sha(ROOT/'forest_source.py')
    assert tree['context']==sha(ROOT/'lagged_archive.py')
    TRIAL.mkdir(exist_ok=True);assert not any(TRIAL.iterdir())
    folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[];past=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            v=read(STORE/(m+'.npz'),h);k,c,p=[v[x] for x in ['k','c','p']]
            assert v['cut']<start(m) and k[-1]//64<start('2018-01')
            z=data(CACHE,DEPOT,m);np.testing.assert_array_equal(k,z['k']);u=z['lq']
            end=start(str(np.datetime64(m)+1));n+=len(k)
            if len(past)>=2:
                weights=read(SOURCE/(m+'-issued.npz'),prev['folds'][m])['w'][:,j]
                p=sync.emit(p,sync.design(k,p,past,m),weights)
            past.append(read(SOURCE/(m+'.npz'),prev['files'][m]))
            xx=read(DEST/(m+'.npz'),evidence['files'][m])
            np.testing.assert_array_equal(xx['k'],k)
            assert evidence['years'][year]['last']<start(m)
            seq=recurrent.design(p,u,z['micro'][:,11],z['h'][:,22],xx['x'])
            if len(hist)>=2:
                v=read(recurrent.TRIAL/(m+'-issued.npz'),base['folds'][m])['w'][:,mid]
                p=sync.emit(p,seq,v)
            tt=read(paired.DEST/(m+'.npz'),tree['files'][m]);np.testing.assert_array_equal(tt['k'],k)
            assert tree['years'][year]['last']<start(m)
            X=design(p,u,z['micro'][:,11],z['h'][:,22],tt['x'])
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
        if year=='2017':np.testing.assert_allclose(scores[:,:,0],np.array(base['scores']['2017']['scores'])[:,:,mid+1],atol=1.e-11)
        diff=scores[:,:,1:]-scores[:,:,:1]
        tests[year]=dict(halves=diff[:2,0].min(0),segments=diff.min((0,1)),omit=(omitted[:,:,1:]-omitted[:,:,:1]).min((0,1)))
        summary[year]=dict(scores=scores.tolist(),**{k:v.tolist() for k,v in tests[year].items()})
    eligible=[j for j in range(len(GRID)) if tests['2016']['halves'][j]>0 and tests['2017']['segments'][j]>0 and tests['2017']['omit'][j]>0]
    winner=max(eligible,key=lambda j:tests['2017']['segments'][j]) if eligible else None
    lock(ROOT/'forest_validation.json',dict(archive=sha(ROOT/'forest_archive.json'),prior=sha(ROOT/'memory_validation.json'),code=sha(Path(__file__)),core=sha(ROOT/'synchronous_validation.json'),rows=n,
       scores=summary,source=sha(ROOT/'synchronous_history.json'),files=records,folds=folds,grid=GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run()




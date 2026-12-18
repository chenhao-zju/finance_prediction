"""Only dated historical forecasts and observed pre-2018 quotes enter this comparison."""
import synchronous_core as sync
from synchronous_dev import ic,read,save,restore,STORE,data,CACHE,DEPOT,TRIAL as SOURCE
from memory_source import DEST
from tape import *
from itertools import product
import memory_dev as recurrent
import forest_source as paired
import forest_dev as control
import parity_source as direction
TRIAL=Path('/tmp/dec15_parity_trials')
D=256
GROUPS={'local':range(64),'full':range(64,128),'memory':range(128,192),'even':range(192,256),
       'odd':range(128),'whole':list(range(64,128))+list(range(192,256)),'joint':range(256)}
GRID=list(product(GROUPS,[0,3],[.03,.3,3.,30.]))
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
    valid=get(ROOT/'forest_validation.json');winner=valid['winner']
    assert valid['archive']==sha(ROOT/'forest_archive.json') and valid['code']==sha(ROOT/'forest_dev.py')
    raw=get(ROOT/'parity_archive.json');assert raw['code']==sha(ROOT/'parity_source.py')
    assert raw['original']==sha(ROOT/'memory_archive.json')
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
            overlay=control.design(p,u,z['micro'][:,11],z['h'][:,22],tt['x'])
            if len(hist)>=2:
                theta=read(control.TRIAL/(m+'-issued.npz'),valid['folds'][m])['w'][:,winner]
                p=sync.emit(p,overlay,theta)
            h0=read(direction.RECORD/(m+'.npz'),raw['files'][m])
            np.testing.assert_array_equal(h0['k'],k)
            X=h0['x']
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
        if year=='2017':np.testing.assert_allclose(scores[:,:,0],np.array(valid['scores']['2017']['scores'])[:,:,winner+1],atol=1.e-11)
        diff=scores[:,:,1:]-scores[:,:,:1]
        tests[year]=dict(halves=diff[:2,0].min(0),segments=diff.min((0,1)),omit=(omitted[:,:,1:]-omitted[:,:,:1]).min((0,1)))
        summary[year]=dict(scores=scores.tolist(),**{k:v.tolist() for k,v in tests[year].items()})
    eligible=[j for j in range(len(GRID)) if tests['2016']['halves'][j]>0 and tests['2017']['segments'][j]>0 and tests['2017']['omit'][j]>0]
    winner=max(eligible,key=lambda j:tests['2017']['segments'][j]) if eligible else None
    lock(ROOT/'parity_validation.json',dict(archive=sha(ROOT/'parity_archive.json'),prior=sha(ROOT/'forest_validation.json'),code=sha(Path(__file__)),core=sha(ROOT/'synchronous_validation.json'),rows=n,
       scores=summary,source=sha(ROOT/'synchronous_history.json'),files=records,folds=folds,grid=GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run()





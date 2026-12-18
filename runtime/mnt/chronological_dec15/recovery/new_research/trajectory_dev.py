"""Use only the two calendar passes for model selection. No test input or score files."""
from tape import *
from synchronous_dev import ic,read,save,restore,data,CACHE,DEPOT
from fills_history import load_month
from itertools import product
TRIAL=Path('/tmp/dec15_trajectory_trials')
from trajectory_source import STORE
D=120
GROUPS={'base':[0,1,2],'peer':[3,4,5],'first':[0,3],'early':[0,1,3,4],'late':[1,2,4,5],
    'contrasts':range(6,12),'epochs':[6,7,8,9],'network':[10,11],'averages':range(12),
    'odd':range(12,24),'asymmetry':range(24,36),'replicates':range(36,48),
    'matched':range(24),'separate':range(48),'active':range(60),'regular':range(72),'risk':range(84),
    'conflict':range(96),'unstable':range(108),'all':range(120)}
GRID=list(product(GROUPS,[0,3],[.03,.3,3.,30.]))
def contrasts(a):
    x,y,z,r,s,t=a.T
    return np.column_stack([a,y-x,z-y,s-r,t-s,r-x,(t-z)-(r-x)])
def design(k,p,u,micro,z):
    assert z.shape==(len(p),24)
    a,b=z[:,:12],z[:,12:]
    avg=(a[:,::2]+a[:,1::2])*.5
    mirror=(b[:,::2]+b[:,1::2])*.5
    mean=contrasts(avg)
    odd=contrasts((avg-mirror)*.5)
    even=contrasts((avg+mirror)*.5)
    spread=contrasts((a[:,::2]-a[:,1::2])*.5)
    price=micro[:,11].clip(.0001,.003)
    e=np.abs(spread[:,:6]).mean(1)
    gates=[u[:,15],u[:,20]>.95,np.tanh(u[:,0]/price),np.sign(mean[:,0]*mean[:,5]),
       np.tanh(e/price),np.tanh(abs(avg[:,5]-avg[:,0])/price)]
    return np.column_stack([mean,odd,even,spread,*[mean*v[:,None] for v in gates]]).astype('f4')
def observe(m,k,c,p,x,cut):
    y,end=truth(k,c);ok=np.isfinite(y)
    assert end.max()<cut and k[-1]//64<cut and (end[ok]>k[ok]//64).all()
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
    a=get(ROOT/'fills_history.json')
    assert a['code']==sha(ROOT/'fills_history.py') and a['prior']==sha(ROOT/'edge_validation.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    prev=get(ROOT/'edge_validation.json')
    assert prev['code']==sha(ROOT/'edge_dev.py') and prev['prior']==sha(ROOT/'lattice_validation.json')
    extra=get(ROOT/'trajectory_archive.json')
    assert extra['code']==sha(ROOT/'trajectory_source.py') and extra['prior']==sha(ROOT/'forest_archive.json')
    assert extra['transform']==sha(ROOT/'parity_source.py') and list(extra['files'])==list(a['files'])
    TRIAL.mkdir(exist_ok=False)
    folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=load_month(m,h);k,c,p,u=[z[i] for i in ['k','c','p','u']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            layer=read(STORE/(m+'.npz'),extra['files'][m])
            np.testing.assert_array_equal(k,layer['k'])
            assert extra['years'][year]['last']<start(m)
            X=design(k,p,u,z['micro'],layer['signal'])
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
        np.testing.assert_allclose(scores[:,:,0],np.array(prev['scores'][year]['scores'])[:,:,prev['winner']+1],atol=1.e-11)
        diff=scores[:,:,1:]-scores[:,:,:1]
        tests[year]=dict(halves=diff[:2,0].min(0),segments=diff.min((0,1)),omit=(omitted[:,:,1:]-omitted[:,:,:1]).min((0,1)))
        summary[year]=dict(scores=scores.tolist(),**{k:v.tolist() for k,v in tests[year].items()})
    eligible=[j for j in range(len(GRID)) if tests['2016']['halves'][j]>0 and tests['2017']['segments'][j]>0 and tests['2017']['omit'][j]>0]
    winner=max(eligible,key=lambda j:tests['2017']['segments'][j]) if eligible else None
    lock(ROOT/'trajectory_validation.json',dict(project=sha(ROOT/'trajectory_archive.json'),archive=sha(ROOT/'fills_history.json'),prior=sha(ROOT/'edge_validation.json'),code=sha(Path(__file__)),core=sha(ROOT/'synchronous_validation.json'),rows=n,
       scores=summary,source=sha(ROOT/'synchronous_history.json'),files=records,folds=folds,grid=GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run()











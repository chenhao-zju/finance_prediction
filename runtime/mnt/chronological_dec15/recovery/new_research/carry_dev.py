"""Use only the two calendar passes for model selection. No test input or score files."""
from tape import *
from synchronous_dev import ic,read,save,restore,data,CACHE,DEPOT
from lattice_history import TRIAL as ARCHIVE
from itertools import product
TRIAL=Path('/tmp/dec15_carry_trials')
D=120
GROUPS={'one':range(12),'three':range(12,24),'ten':range(24,36),'thirty':range(36,48),'persistent':range(48,60),
        'direct':range(60),'activity':range(60,120),'all':range(120),
        'flat':[i for i in range(120) if i%12<6],'move':[i for i in range(120) if i%12>=6]}
GRID=list(product(GROUPS,[0,3],[.03,.3,3.,30.]))
def design(k,c,p,u,age,micro):
    order=(k%64).argsort(kind='stable');t=k[order]//64;sid=k[order]%64
    valid=np.isfinite(c[order])&(c[order]>0)
    price=np.log(np.where(valid,c[order],1.)).astype('f8')
    row=np.arange(len(k));phase=(t-360)//720
    reset=np.r_[True,(np.diff(phase)!=0)|(np.diff(sid)!=0)|(~valid[:-1])|(~valid[1:])]
    a=u[order];unit,gap,mid,span,body,r=a[:,:6].T
    tick=unit.clip(.000002,.004)
    # Track only the last completed nonflat trade. Never backfill during sparse runs.
    event=(a[:,15]>0)&((abs(r)>.25*tick)|(span>.25*tick))&valid
    last=np.maximum.accumulate(np.where(reset|event,row,0))
    duration=row-last
    moved=np.where(reset,body,r)
    side=np.where(span>tick*.25,np.sign(mid),np.sign(moved))
    pressure=(np.sign(mid-gap)*tick)[last]
    proxy=price[last]-gap[last]
    lag=np.clip(price-proxy,-3*tick,3*tick)
    carry=np.column_stack((lag,gap[last],mid[last],tick*side[last],pressure,tick*np.sign(moved[last])))
    carry*=event[last,None]
    shifted=np.vstack((np.zeros((1,6)),carry[:-1]))
    shifted[reset]=0
    elapsed=np.where(reset,0,row-np.r_[0,last[:-1]])
    base=np.column_stack([carry*(duration>0)[:,None],shifted*event[:,None]])
    bins=np.searchsorted([1,3,10,30],np.where(event,elapsed,duration))
    x=np.column_stack([base*(bins==i)[:,None] for i in range(5)])
    z=np.column_stack((x,x*(a[:,15:16]>0))).astype('f4')
    ans=np.empty_like(z);ans[order]=z
    return ans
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
    a=get(ROOT/'lattice_history.json')
    assert a['code']==sha(ROOT/'lattice_history.py') and a['prior']==sha(ROOT/'lattice_validation.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    prev=get(ROOT/'lattice_validation.json')
    assert prev['code']==sha(ROOT/'lattice_dev.py') and prev['prior']==sha(ROOT/'settled_validation.json')
    TRIAL.mkdir(exist_ok=False)
    folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=read(ARCHIVE/(m+'.npz'),h);k,c,p,u=[z[i] for i in ['k','c','p','u']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            X=design(k,c,p,u,z['age'],z['micro'])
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
    lock(ROOT/'carry_validation.json',dict(archive=sha(ROOT/'lattice_history.json'),prior=sha(ROOT/'lattice_validation.json'),code=sha(Path(__file__)),core=sha(ROOT/'synchronous_validation.json'),rows=n,
       scores=summary,source=sha(ROOT/'synchronous_history.json'),files=records,folds=folds,grid=GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run()











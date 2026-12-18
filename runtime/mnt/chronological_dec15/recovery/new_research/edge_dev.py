"""Use only the two calendar passes for model selection. No test input or score files."""
from tape import *
from synchronous_dev import ic,read,save,restore,data,CACHE,DEPOT
from lattice_history import TRIAL as ARCHIVE
from itertools import product
TRIAL=Path('/tmp/dec15_edge_trials')
D=144
GROUPS={'single':range(12),'pair':range(12,24),'small':range(24,36),'many':range(36,48),
        'frequency':range(48),'occupancy':range(48,96),'route':range(96,144),'all':range(144),
        'one_tick':[i for i in range(144) if i%12<6],
        'two_tick':[i for i in range(144) if i%12>=6]}
GRID=list(product(GROUPS,[0,3],[.03,.3,3.,30.]))
def design(k,c,p,u,age,micro):
    unit,gap,mid,span,body,r=u[:,:6].T
    tick=unit.clip(.000002,.004)
    width=span/tick
    # In a one-tick bar, the normalized range position of VWAP estimates
    # how much traded at either endpoint. Use no current or future labels.
    side=np.sign(mid)
    opp=np.clip(abs(gap)/np.maximum(span,1.e-8),0.,1.)
    amount=np.expm1(u[:,17].astype(float).clip(0,20))
    signed=tick*side
    other=np.maximum(amount*opp,0.);own=amount-other
    centered=signed*(opp-.5)
    edge=np.abs(abs(mid)*2-span)<.1*tick
    share=(other+.5)/(amount+1)
    small=np.minimum(own,other)<1.5
    b=np.column_stack([signed,signed*share,centered*small,signed*(own<1.5),signed*(other<1.5),
                       signed*np.sign(body*mid)])
    one=(width>=.75)&(width<=1.25)&edge&(u[:,15]>0)
    two=(width>=1.75)&(width<=2.25)&edge&(u[:,15]>0)
    base=np.column_stack([b*one[:,None],b*two[:,None]])
    bins1=np.searchsorted([2.5,5.5,20.5],amount)
    bins2=np.searchsorted([.125,.5,.875],opp)
    bins3=(np.abs(body)>.25*tick).astype(int)+2*(np.abs(r)>.25*tick)
    return np.column_stack([base*(v==i)[:,None] for v in (bins1,bins2,bins3) for i in range(4)]).astype('f4')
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
    lock(ROOT/'edge_validation.json',dict(archive=sha(ROOT/'lattice_history.json'),prior=sha(ROOT/'lattice_validation.json'),code=sha(Path(__file__)),core=sha(ROOT/'synchronous_validation.json'),rows=n,
       scores=summary,source=sha(ROOT/'synchronous_history.json'),files=records,folds=folds,grid=GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run()











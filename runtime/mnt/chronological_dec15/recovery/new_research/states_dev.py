"""Use only the two calendar passes for model selection. No test input or score files."""
from tape import *
from synchronous_dev import ic,read,save,restore,data,CACHE,DEPOT
from layers_source import BASE
from itertools import product
TRIAL=Path('/tmp/dec16_states_trials')
CELLS=1024
GROUPS=['path','balance','volume','interest','density','price','network','activity']
GRID=list(product(range(len(GROUPS)),[0,3],[100.,1000.,10000.],[0,1,2]))
def design(k,c,u,x,age,vol):
    tick=u[:,0].clip(.000002,.004)
    gap,mid,span,body,r=u[:,1:6].T
    # Align symmetrically by the nearest edge, with a fallback for flat bars.
    side=np.sign(np.where(abs(mid)>.05*tick,mid,np.where(abs(gap)>.05*tick,gap,r)))
    unit=side*tick*(u[:,15]>0)*(u[:,0]>0)
    width=np.searchsorted([.5,1.5,2.5,4.5],span/tick)
    distance=np.searchsorted([.25,1.25],(.5*span-abs(mid))/tick)
    edge=3*width+distance
    opening=np.searchsorted([-.25,.25,1.25],side*body/tick)
    step=np.searchsorted([-.25,.25,1.25],side*r/tick)
    share=np.searchsorted([.05,.25,.5,.75,.95],gap*side/np.maximum(span,tick))
    size=np.searchsorted(np.log1p([2.5,10.5,50.5,250.5]),u[:,17])
    oi=np.searchsorted([-.25,-.001,.001,.25],u[:,26])
    risk=np.searchsorted([.3,.7,1.3,2.5],tick/vol.clip(.00008,.003))
    price=np.searchsorted([-.3,-.05,.05,.3],x[:,-1]*side/tick)
    trend=np.searchsorted([-.05,0.,.05],(x[:,-1]-x[:,2])*side/tick)
    active=np.searchsorted([.5,.95],u[:,20])
    hot=np.searchsorted([-.7,.7],u[:,18])
    indices=np.column_stack((edge*16+opening*4+step,edge*24+share*4+step,
        edge*30+share*5+size,edge*25+size*5+oi,edge*25+size*5+risk,
        edge*30+share*5+price,edge*20+price*4+trend,edge*45+active*15+size*3+hot))
    assert indices.min()>=0 and indices.max()<CELLS and np.isfinite(unit).all()
    return indices.astype('i2'),unit
def observe(m,k,c,p,X,cut):
    idx,unit=X
    y,end=truth(k,c);ok=np.isfinite(y)
    assert end.max()<cut and k[-1]//64<cut and (end[ok]>k[ok]//64).all()
    r=np.zeros((len(k),3),'f8');r[ok,0]=y[ok]
    sid=k%64
    for j in range(51):
        ix=np.flatnonzero(sid==j);pos=np.flatnonzero(ok[ix])
        if not len(pos):continue
        take=ix[pos];assert np.array_equal(k[ix[pos+30]]//64,end[take])
        vals=c[ix[pos[:,None]+np.arange(1,6)]]/c[take,None]-1
        vals=np.where(np.isfinite(vals)&(vals>-1),vals,y[take,None])
        r[take,1]=vals[:,0];r[take,2]=vals.mean(1)
    scale=unit[ok].astype(float)
    quantity=np.column_stack([scale**2,(r[ok]-p[ok,None])*scale[:,None]])
    stats=np.array([[np.bincount(a,weights=b,minlength=CELLS) for b in quantity.T] for a in idx[ok].T])
    return dict(m=m,last=int(end.max()),gram=stats,energy=(scale@scale)/max(1,np.count_nonzero(scale)))
def fit(hist,m,grid):
    assert hist and all(q['m']<m and q['last']<start(m) for q in hist)
    W=np.zeros((CELLS,len(grid)))
    for n in set(g[1] for g in grid):
        old=hist[-n:];a=sum(q['gram'] for q in old);prior=np.mean([q['energy'] for q in old])
        for j,(kind,w,r,h) in enumerate(grid):
            if w==n:W[:,j]=np.clip(a[kind,h+1]/(a[kind,0]+max(1.e-16,prior*r)),-1.,1.)
    assert np.isfinite(W).all()
    return W
def predict(p,X,W,grid):
    idx,unit=X
    return np.column_stack([(p.astype(float)+unit*W[idx[:,a[0]],j]).astype('f4') for j,a in enumerate(grid)])
def run():
    a=get(ROOT/'layers_archive.json')
    assert a['code']==sha(ROOT/'layers_source.py') and a['rows']==6214577
    assert all(sha(ROOT/(key+'_history.json'))==val for key,val in a['proof'].items())
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    prev=get(ROOT/'trajectory_validation.json')
    assert prev['code']==sha(ROOT/'trajectory_dev.py') and prev['prior']==sha(ROOT/'edge_validation.json')
    TRIAL.mkdir(exist_ok=False)
    folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=read(BASE/(m+'.npz'),h);k,c,u,x=[z[i] for i in ['k','c','u','x']];p=x[:,-1]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            X=design(k,c,u,x,z['age'],z['vol'])
            assert X[0].shape==(len(k),len(GROUPS))
            if len(hist)>=2:
                W=fit(hist,m,GRID)
                pred=predict(p,X,W,GRID)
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
    lock(ROOT/'states_validation.json',dict(project=sha(ROOT/'layers_archive.json'),archive=sha(ROOT/'trajectory_history.json'),prior=sha(ROOT/'trajectory_validation.json'),code=sha(Path(__file__)),core=sha(ROOT/'synchronous_validation.json'),rows=n,
       scores=summary,source=sha(ROOT/'synchronous_history.json'),files=records,folds=folds,grid=GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run()













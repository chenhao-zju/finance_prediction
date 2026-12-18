"""Use only the two calendar passes for model selection. No test input or score files."""
from tape import *
from synchronous_dev import ic,read,save,restore,data,CACHE,DEPOT
from layers_source import BASE
from independent_sum import independent
from itertools import product
TRIAL=Path('/tmp/dec16_local_constant_trials')
D=120
GROUPS={family:[i*6+j+24*b for b in blocks for i in ticks for j in cols]
 for family,blocks,ticks,cols in [
 ('final',[0],range(4),[0]),('complete',[0],range(4),range(6)),('early',[0],range(4),[1]),
 ('sequence',[0],range(4),[2]),('direction',[0],range(4),[3]),('price',[0],range(4),[4]),('last',[0],range(4),[5]),
 ('filtered',[0],range(4),[0,4]),('fast',[0],[0,1],range(6)),('slow',[0],[2,3],range(6)),
 ('current',[1],range(4),[0]),('consistent',[2],range(4),[0]),('scale',[3],range(4),[0]),('directional',[4],range(4),[0]),
 ('local',[0,1,2],range(4),[0,4]),('regime',[0,1,2,3,4],range(4),[0]),('joint',range(5),range(4),range(6))]}
GRID=list(product(GROUPS,[0,3],[.03,.3,3.,30.]))
def design(k,c,u,x,age,vol):
    order=(k%64).argsort(kind='stable');t=k[order]//64;sid=k[order]%64
    a=x[order];p=a[:,-1]
    # Final forecast, original signal, sequence/tree, direction, two price stages together and network stage.
    du=np.column_stack([p,a[:,0],a[:,1]-a[:,0],a[:,2]-a[:,1],a[:,4]-a[:,2],p-a[:,4]]).astype(float)
    price=c[order];ok=np.isfinite(price)&(price>0)
    phase=(t-360)//720;row=np.arange(len(p))
    reset=np.r_[True,(np.diff(sid)!=0)|(np.diff(phase)!=0)|~ok[1:]|~ok[:-1]|(np.diff(price)!=0)]
    left=np.maximum.accumulate(np.where(reset,row,0))
    base=independent(sid,du)
    liq=u[order];v=liq[:,0].clip(.00002,.003)
    y=np.empty((len(k),D),'f4')
    for i,q in enumerate([1,3,10,30]):
        j=np.maximum(left,row-q)
        old=(base[row]-base[j])/np.maximum(row-j,1)[:,None]
        move=(du-old)*(row>left)[:,None]
        for b,g in enumerate([np.ones(len(k)),liq[:,15],liq[:,20]>.95,np.tanh(abs(p)/v),np.sign(p*old[:,0])]):
            l=24*b+6*i;y[order,l:l+6]=move*g[:,None]
    return y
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
    lock(ROOT/'local_constant_validation.json',dict(reduction=sha(ROOT/'independent_sum.py'),project=sha(ROOT/'layers_archive.json'),archive=sha(ROOT/'trajectory_history.json'),prior=sha(ROOT/'trajectory_validation.json'),code=sha(Path(__file__)),core=sha(ROOT/'synchronous_validation.json'),rows=n,
       scores=summary,source=sha(ROOT/'synchronous_history.json'),files=records,folds=folds,grid=GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run()














"""Only 2016/2017. Separate last-trade displacement from the following minute's drift."""
from innovation_dev import save,read,validation,cos
from itertools import product
from tape import *
import projected_history as history
TRIAL=Path('/tmp/dec16_frontier_trials')
TARGETS=('open','close','adjusted','average','smooth','endpoint')
BLOCKS=('level','overlap','depth','departure','flat','one','wide','thin','flow','edge')
GROUPS={n:list(range(i*12,(i+1)*12)) for i,n in enumerate(BLOCKS)}
GROUPS.update(dict(basic=list(range(48)),width=list(range(48,84)),joint=list(range(120)),shift=list(range(12,48))))
D=120
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],TARGETS))
def layout(k,c):
    assert (np.diff(k)>0).all()
    order=np.argsort(k%64,kind='stable');s=k[order]%64;t=k[order]//64
    valid=np.isfinite(c[order])&(c[order]>0)
    row=np.arange(len(k))
    new=np.r_[True,(np.diff(s)!=0)|(np.diff((t-360)//720)!=0)|~valid[1:]|~valid[:-1]]
    first=np.maximum.accumulate(np.where(new,row,0))
    v=np.log(np.where(valid,c[order],1.).astype(float))
    return order,row,first,v
def design(k,c,p,u):
    order,row,first,v=layout(k,c);j=np.maximum(row-1,first)
    z=u[order].astype(float);q=p[order].astype(float)
    unit=z[:,0].clip(.000002,.004)
    gap,mid,span,body=z[:,1:5].T;opening=v-body
    hi=v-mid+.5*span;lo=v-mid-.5*span;avg=v-gap
    r=v-v[j];jump=(opening-v[j])*(row>first);dr=q-q[j];edge=np.sign(mid)
    width=span/unit;traded=z[:,15]>0
    sign=np.sign(r);a=np.clip((mid-gap)/unit,-1.,1.)
    finish=unit*edge;last=unit*sign
    base=np.column_stack([q,gap,mid,body,r,jump,finish,last,unit*a,unit*np.tanh(gap/unit),dr,dr+r])
    upper=np.minimum(hi[j],hi);lower=np.maximum(lo[j],lo)
    over=upper-lower;joined=over>.5*unit
    old_high=v-hi[j];old_low=v-lo[j]
    dist=v-(upper+lower)*.5
    overlap=np.column_stack([dist,np.clip(dist,-unit,unit),v-avg[j],opening-avg[j],v-opening[j],
        hi-hi[j],lo-lo[j],gap-gap[j],mid-mid[j],r+jump,q+dist,q+r+q[j]])*(row>first)[:,None]
    frac=np.clip(gap/np.maximum(span,unit),-.999,.999)
    qty=np.expm1(z[:,17].clip(0,18));other=abs(frac)*qty
    same=qty-other
    depth=np.column_stack([finish*(other<1.5),finish*(same<1.5),finish/np.sqrt(1+same),
          finish/np.sqrt(1+other),finish/(1+qty),finish*(1-2*abs(frac)),unit*a**3,
          unit*a*abs(frac),gap*abs(a),last*np.sign(r*body),last*np.sign(r*mid),q*abs(a)])*(traded&(width<2.5))[:,None]
    breach=(old_high>.2*unit)|(old_low<-.2*unit)
    departure=np.column_stack([np.maximum(0,old_high)+np.minimum(0,old_low),unit*breach*sign,body*breach,
        gap*breach,q*breach,finish*joined,q*joined,jump*joined,gap*joined,dist*joined,
        unit*np.sign(opening-avg[j]),unit*np.sign(v-avg[j])])*(row>first)[:,None]
    gates=[width<.5,(width>=.5)&(width<1.5),width>=1.5,z[:,20]<=.95,np.tanh(z[:,18]),
        (np.abs(mid)>.49*span)&traded]
    out=np.empty((len(k),D),'f4')
    out[order]=np.column_stack([base,overlap,depth,departure,*[base*g[:,None] for g in gates]]).clip(-.02,.02)
    return out
def historical_targets(k,c,p,cut,u):
    y,e=truth(k,c);idx=np.flatnonzero(np.isfinite(y))
    assert k[-1]//64<cut and e.max()<cut and (e[idx]>k[idx]//64).all()
    order=(k%64).argsort(kind='stable');nxt=order[np.argsort(order)[idx]+1]
    assert np.all((k[nxt]%64==k[idx]%64)&(k[nxt]>k[idx])&(k[nxt]//64<=e[idx]))
    valid=np.isfinite(c[nxt])&(c[nxt]>0)
    R=np.where(valid,c[nxt].astype(float)/c[idx],1.)
    op=R*np.exp(-u[nxt,4].astype(float))-1.
    close=R-1.;adj=R*(1.+p[nxt].astype(float))-1.;avg=R*np.exp(-u[nxt,1].astype(float))-1.
    target=np.column_stack([op,close,adj,avg,.5*(op+adj),y[idx]])
    target[~valid]=y[idx[~valid],None]
    assert np.isfinite(target).all()
    return target-p[idx,None].astype(float),idx,int(e.max())
def observe(m,k,c,p,x,cut,u):
    resid,idx,end=historical_targets(k,c,p,cut,u)
    a=x[idx].astype(float)
    return dict(m=m,last=end,gram=np.column_stack([a.T@a,a.T@resid]))
def fit(hist,m,grid,groups=GROUPS):
    assert hist and all(q['last']<start(m) and q['m']<m for q in hist)
    grams={n:sum(q['gram'] for q in hist[-n:]) for n in set(v[1] for v in grid)}
    d=hist[0]['gram'].shape[0];w=np.zeros((d,len(grid)))
    for j,(name,n,r,target) in enumerate(grid):
        ix=list(groups[name]);g=grams[n];a=g[np.ix_(ix,ix)]
        w[ix,j]=np.linalg.solve(a+r*np.diag(a.diagonal().clip(1.e-16)),g[ix,d+TARGETS.index(target)])
    assert np.isfinite(w).all()
    return w
def run(module):
    a=get(ROOT/'projected_history.json')
    assert a['code']==sha(ROOT/'projected_history.py') and a['rows']==6214577
    assert a['archive']==sha(ROOT/'markout_history.json') and a['live']==sha(ROOT/'projected_live.py')
    assert a['prior']==sha(ROOT/'projected_selection.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    module.TRIAL.mkdir(exist_ok=False);folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=history.load(m,h);k,c,u,p=[z[i] for i in ['k','c','u','p']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            X=module.design(k,c,p,u)
            assert X.shape==(len(k),module.D) and np.isfinite(X).all()
            if len(hist)>=2:
                W=fit(hist,m,module.GRID)
                y,e=truth(k,c);assert e.max()<end
                stat,digest=validation(X,W,p,y,u);sums.append(stat)
                folds[m]=save(module.TRIAL/(m+'-issued.npz'),w=W,digest=digest)
            q=module.observe(m,k,c,p,X,end,u);hist.append(q)
            records[m]=save(module.TRIAL/(m+'.npz'),**q)
            print('history',m,len(k),flush=True)
        assert len(sums)==10
        scores=cos(np.stack([sum(sums[:5]),sum(sums[5:]),sum(sums)]))
        omitted=cos(np.stack([sum(sums[:i]+sums[i+1:]) for i in range(10)]))
        np.testing.assert_allclose(scores[:,:,0],a['scores'][year],atol=1.e-11,rtol=1.e-9)
        diff=scores[:,:,1:]-scores[:,:,:1]
        tests[year]=dict(halves=diff[:2,0].min(0),segments=diff.min((0,1)),omit=(omitted[:,:,1:]-omitted[:,:,:1]).min((0,1)))
        summary[year]=dict(scores=scores.tolist(),**{k:v.tolist() for k,v in tests[year].items()})
    eligible=[j for j in range(len(module.GRID)) if tests['2016']['halves'][j]>0 and tests['2017']['segments'][j]>0 and tests['2017']['omit'][j]>0]
    winner=max(eligible,key=lambda j:tests['2017']['segments'][j]) if eligible else None
    lock(ROOT/(Path(module.__file__).stem[:-4]+'_validation.json'),dict(code=sha(Path(module.__file__)),common=sha(ROOT/'frontier_dev.py'),validation=sha(ROOT/'innovation_dev.py'),reduction=sha(ROOT/'independent_sum.py'),archive=sha(ROOT/'projected_history.json'),rows=n,
       scores=summary,files=records,folds=folds,grid=module.GRID,eligible=eligible,winner=winner))
    print('qualified',len(eligible),None if winner is None else (module.GRID[winner],summary['2017']['scores'][2][0][winner+1]),flush=True)
if __name__=='__main__':run(sys.modules[__name__])



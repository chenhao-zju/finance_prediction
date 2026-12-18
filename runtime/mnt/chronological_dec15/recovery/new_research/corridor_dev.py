"""Pool signed pressure only while a particular traded price boundary persists."""
from frontier_dev import *
from independent_sum import independent
TRIAL=Path('/tmp/dec16_corridor_past_trials')
D=96
GROUPS={n:list(range(i*16,(i+1)*16)) for i,n in enumerate(['lowhigh','both','last','opening','fresh','sticky'])}
GROUPS.update({'runs':list(range(64)),'active':list(range(64,96)),'all':list(range(D)),
   'balance':[i for i in range(D) if i%16<8],'pressure':[i for i in range(D) if i%16>=8]})
GRID=list(product(GROUPS,[0,3],[.3,3.,30.],TARGETS))
def design(k,c,p,u):
    order,row,first,v=layout(k,c);j=np.maximum(row-1,first);sid=k[order]%64
    z=u[order].astype(float);q=p[order].astype(float)
    unit=z[:,0].clip(.000002,.004)
    gap,mid,span,body=z[:,1:5].T
    hi=v-mid+.5*span;lo=v-mid-.5*span
    ah=abs(hi-hi[j])<.15*unit;al=abs(lo-lo[j])<.15*unit
    sig=np.sign(mid)
    skew=np.clip((mid-gap)/np.maximum(.5*span,unit*.5),-1,1)
    size=np.sqrt(np.expm1(z[:,17].clip(0,18)))
    active=z[:,15]>0;edge=(abs(mid)>.49*span)*sig
    basis=np.column_stack([skew,sig,edge,z[:,9],z[:,29],q,gap,mid,body,skew*size,edge*size,size,active])
    sums=independent(sid,basis)
    def run_stats(repeat):
        left=np.maximum.accumulate(np.where((row==first)|~repeat,row,0))
        hist=sums[row]-sums[left];n=row-left
        mean=hist/np.maximum(1,n)[:,None]
        mag=(1.-1./(1+n))
        share=hist[:,9]/hist[:,11].clip(1.)
        atedge=hist[:,10]/hist[:,11].clip(1.)
        a=np.column_stack([unit[:,None]*mean[:,:5],unit*share,unit*atedge,unit*(skew-mean[:,0])*(n>0),
                        mean[:,5:9],mag*q,mag*gap,mag*unit*edge,
                        unit*mean[:,0]*np.sign(skew*sig)])
        assert a.shape==(len(k),16)
        return a
    pair=run_stats(ah&al);side=run_stats(ah|al)
    close=run_stats(v==v[j]);op=run_stats(abs(body-(v-v[j]))<.15*unit)
    current=(z[:,20]>.95)&active
    a=np.column_stack([side,pair,close,op,(side-close)*current[:,None],
           (pair-op)*(span<1.5*unit)[:,None]])
    out=np.empty((len(k),D),'f4');out[order]=a.clip(-.02,.02)
    return out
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
                W=fit(hist,m,module.GRID,module.GROUPS)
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




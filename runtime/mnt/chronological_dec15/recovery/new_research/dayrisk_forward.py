"""Append-only historical simulation for rolling noise-aware adjustments."""
from dayrisk_model import *
from carry24_build import RAM,RUNS,ORDER,hx,pins,month
import time,sys
DST=Path('/dev/shm/dayrisk16')
def save_once(f,**items):
    if not f.exists():return save(f,**items)
    old=restore(f);assert set(old)==set(items)
    for key,val in items.items():np.testing.assert_array_equal(old[key],val)
    return sha(f)
def once(f,record):
    if not f.exists():return lock(f,record)
    assert get(f)==json.loads(json.dumps(record))
    return sha(f)
def run(mode):
    assert __debug__ and mode in RUNS
    source=RAM/mode;folder=DST/mode
    folder.mkdir(parents=True,exist_ok=True)
    config=get(source/'policy.json')
    assert config['code']==pins() and config['mode']==mode and config['months'][-1]=='2017-12'
    prev=sha(source/'policy.json');hist=[];proof={};nrows=0
    plan=dict(code={n:sha(ROOT/n) for n in ['dayrisk_model.py','dayrisk_forward.py','weighted_core.py','frontier_dev.py','tickcells_dev.py']},
        prior=prev,grid=GRID,group={k:list(v) for k,v in GROUPS.items()},months=config['months'],
        threshold=.0001,gate='Nominate best worst half per group on Mar-Dec 2016 with positive halves and omissions in all 3 masks. Mar-Dec 2017 must pass all three starts separately, including at least six wins and positive lower three-month block bound.')
    previous=once(folder/'policy.json',plan)
    for i,m in enumerate(config['months']):
        assert '2016-01'<=m<'2018-01'
        rf=source/(m+'.json')
        for _ in range(150):
            if rf.exists():break
            time.sleep(1)
        if not rf.exists():raise TimeoutError(str(rf))
        q=get(rf);assert q['month']==m and q['prev']==prev and q['history']==config['months'][:i]
        assert max(q['last'].values())<start(m)
        prev=sha(rf);z=month(m);k,c,u=[z[a] for a in ('k','c','u')]
        a=read(source/(m+'.npz'),q['output']);np.testing.assert_array_equal(a['k'],k)
        x=a['x'];assert x.shape==(len(k),25) and hx(k)==q['key']
        for j,g in enumerate(ORDER):assert hx(x[:,j+1])==q['proof'][g][0]
        assert np.array_equal(x[:,0],z['x'][:,0])
        p=x[:,-1];X=design(k,c,u,x);nrows+=len(k)
        cuts=[]
        for b in (.27,.71):
            j=int((k//64).searchsorted(k[int(len(k)*b)]//64,side='right'))
            np.testing.assert_array_equal(X[:j],design(k[:j],c[:j],u[:j],x[:j]));cuts.append(j)
        w=weights(hist,m) if i>=2 else np.zeros((D+1,len(GRID)))
        assert np.isfinite(w).all()
        receipt=dict(month=m,key=hx(k),source=prev,previous=previous,asof=max([q['last'] for q in hist],default=-1),
          inputs=hx(X),coefficients=hx(w),cuts=cuts,rows=len(k),past=[q['m'] for q in hist])
        previous=once(folder/(m+'.json'),receipt)
        rec,y=observe(m,k,c,p,X);hist.append(rec)
        s,_=moment_score(np.column_stack((p,X)),w,p,y,u)
        # Include all 25 stage-wise outcomes for the initialization comparison. No score is printed.
        st=[]
        for mask in [np.isfinite(y),np.isfinite(y)&(u[:,15]>0),np.isfinite(y)&(u[:,20]>.95)]:
            v=x[mask].astype(float);t=y[mask].astype(float)
            st.append(np.column_stack((t@v,(v*v).sum(0),np.full(v.shape[1],t@t))))
        st=np.stack(st);np.testing.assert_allclose(st[:,-1],s[:,0],rtol=1.e-10,atol=1.e-12)
        stats=save_once(folder/(m+'-stats.npz'),s=s,st=st)
        proof[m]=dict(receipt=previous,stats=stats)
        print(mode,m,len(k),'sealed',flush=True)
    end=get(source/'seal.json');assert end['last']==prev and end['rows']==nrows
    once(folder/'seal.json',dict(last=previous,rows=nrows,checks=proof,source=sha(source/'seal.json'),policy=sha(folder/'policy.json')))
    print('complete',mode,nrows)
if __name__=='__main__':run(sys.argv[1])

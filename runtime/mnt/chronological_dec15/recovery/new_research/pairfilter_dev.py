"""Two historic passes with one pre-committed configuration per family carried forward."""
from tickcells_dev import ci,summary,ic,delta,target,LEVEL
from pairfilter_source import *
from itertools import product
from cashread_history import load
from synchronous_dev import save,read
from weighted_core import moment_score
WORK=Path('/tmp/dec16_pairfilter_dev')
GROUPS={'close':range(12),'fair':range(12,24),'avg':range(24,36),'raw':range(36),
    'single':[i for i in range(36) if i%4<2],'triple':[i for i in range(36) if i%4>=2],
    'flow':[i for i in range(36) if i%2==1],'level':[i for i in range(36) if i%2==0],
    'no_trade':range(36,54),'busy':range(54,72),'volume':range(72,90),'still':range(90,108),
    'context':range(36,108),'combined':range(108)}
NAMES=list(GROUPS)
GRID=list(product(NAMES,[0,3],[.03,.3,3.,30.],['one','mix','full']))
def table(hist,m):
    assert len(hist)>=2 and all(q[0]<m and q[1]<start(m) for q in hist)
    grams={w:sum(h[3] for h in hist[-w:]) for w in [0,3]}
    W=np.zeros((108,len(GRID)));seen={}
    for j,(name,w,r,tar) in enumerate(GRID):
        ix=list(GROUPS[name]);key=(name,w,r)
        if key not in seen:
            g=grams[w];a=g[np.ix_(ix,ix)]
            seen[key]=np.linalg.solve(a+r*np.diag(a.diagonal().clip(1.e-16)),g[ix,108:])
        W[ix,j]=seen[key][:,['one','mix','full'].index(tar)]
    assert np.isfinite(W).all()
    return W
def run():
    a=get(ROOT/'cashread_history.json')
    assert a['code']==sha(ROOT/'cashread_history.py') and a['prior']==sha(ROOT/'cashread_selection.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    WORK.mkdir(exist_ok=False)
    spec=dict(code=sha(Path(__file__)),modules={n:sha(ROOT/n) for n in ['pairfilter_source.py','weighted_core.py','tickcells_dev.py','frontier_dev.py']},source=sha(ROOT/'cashread_history.json'),grid=GRID,minimum=LEVEL,
       selection='2016 positive both halves and omissions on three masks, maximize worst half; 2017 repeat, 6 wins, lower 95% block bound above zero and pooled gain >= minimum')
    lock(WORK/'policy.json',spec);n=0;tested=[];report={};receipts={};audit=0
    for year in ['2016','2017']:
        hist=[];monthly=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=load(m,h);k,c,u,p=[z[i] for i in ['k','c','u','p']]
            cutoff=start(str(np.datetime64(m)+1));n+=len(k)
            assert start(m)<=k[0]//64<=k[-1]//64<cutoff<=start('2018-01')
            env=environment(hist,m)
            x=design(k,c,p,u,env)
            for i in [len(k)//3,len(k)*2//3]:
                i=(k//64).searchsorted(k[i]//64,side='right')
                sub=design(k[:i],c[:i],p[:i],u[:i],env)
                np.testing.assert_array_equal(sub,x[:i]);audit+=1
            if len(hist)>=2:
                w=table(hist,m)
                rec=dict(month=m,asof=max(q[1] for q in hist),weights=hashlib.sha256(w.tobytes()).hexdigest(),
                  states=hashlib.sha256(x.tobytes()+env[0].tobytes()+env[1].tobytes()+p.tobytes()+k.tobytes()).hexdigest())
                receipts[m]=lock(WORK/(m+'.json'),rec)
            ix,ys,y,last=target(k,c,p,cutoff)
            if len(hist)>=2:monthly.append(moment_score(x,w,p,y,u)[0])
            X=x[ix].astype(float)
            hist.append((m,last,covariance(k,c),X.T@np.column_stack([X,ys])))
            print('verified',m,n,flush=True)
        s=np.stack(monthly);assert len(s)==10
        np.testing.assert_allclose(ic(s.sum(0))[:,0],a['scores'][year][2],rtol=1.e-10,atol=1.e-11)
        f=summary(s);r=(f['min_period']>0)&(f['min_omit']>0)
        if year=='2016':
            for j,name in enumerate(NAMES):
                idx=[i for i,q in enumerate(GRID) if q[0]==name and r[i]]
                if idx:tested.append(max(idx,key=lambda i:f['min_period'][i]))
            lock(WORK/'shortlist.json',dict(tested=tested,rules=[GRID[j] for j in tested]))
        else:
            assert tested==get(WORK/'shortlist.json')['tested']
            bounds=ci(s[:,0,[0]+[j+1 for j in tested]])
            approved=[j for t,j in enumerate(tested) if r[j] and f['total'][j]>=LEVEL and f['wins'][j]>=6 and bounds[t,0]>0.]
        info={str(j):dict(rule=GRID[j],**{k:v[j].item() for k,v in f.items()}) for j in tested}
        if year=='2017':
            for i,j in enumerate(tested):info[str(j)]['interval']=bounds[i].tolist()
        report[year]=dict(all=int(r.sum()),baseline=float(ic(s.sum(0))[0,0]),tested=info,
          moments=save(WORK/(year+'-moments.npz'),s=s))
        print(year,len(tested),int(r.sum()),flush=True)
    assert n==6214577 and audit==48
    lock(ROOT/'pairfilter_validation.json',dict(policy=sha(WORK/'policy.json'),modules=spec['modules'],code=spec['code'],archive=spec['source'],rows=n,prefix_checks=audit,
         receipts=receipts,grid_count=len(GRID),report=report,approved=approved))
    print('approved',approved)
if __name__=='__main__':run()



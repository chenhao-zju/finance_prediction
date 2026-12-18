"""Cross-horizon history-only estimation from fully realised monthly observations. Never read data past the 2017 development cutoff."""
from tickcells_dev import ci,summary,ic,delta,target as old_target,LEVEL
from tape import *
from itertools import product
from pack_history import load
from synchronous_dev import save,read
from weighted_core import moment_score
def target(k,c,p,cut):
    ix,short,y,last=old_target(k,c,p,cut)
    order=np.argsort(k%64,kind='stable');pos=np.empty(len(k),int);pos[order]=np.arange(len(k))
    terms=[]
    assert last<cut and k[-1]//64<cut
    for h in (8,15,22,30):
        j=order[pos[ix]+h]
        assert np.all(k[j]%64==k[ix]%64) and np.all(k[j]>k[ix]) and np.all(k[j]//64<=last)
        assert np.all((k[ix]//64-360)//720==(k[j]//64-360)//720)
        ok=np.isfinite(c[j])&(c[j]>0)
        base=c[j].astype(float)/c[ix]
        mark=base*(1.+(1.-h/30.)*p[j].astype(float))-1.-p[ix]
        terms.append(np.where(ok,mark,short[:,2]))
    np.testing.assert_allclose(terms[3],short[:,2],atol=1.e-7,rtol=1.e-5)
    terms[3]=short[:,2]
    return ix,np.column_stack([short[:,1],np.mean(terms[:2],axis=0),np.mean(terms[2:],axis=0),
                np.mean(terms,axis=0),short[:,2],short[:,0]]),y,last
LABELS=['full','mix','late','one']
DIFF=[0,1,5,15]
def measure(k,x,ix,ys):
    # Align historical errors by symbol and row, including breaks inside one session.
    a=x[ix].astype(float);z=np.column_stack((a,ys[:,[4,0,2,5]]));d=x.shape[1]
    order=np.argsort(k%64,kind='stable')
    pos=np.empty(len(k),int);pos[order]=np.arange(len(k))
    back=np.full(len(k),-1,dtype=np.int64);back[ix]=np.arange(len(ix))
    base=a.T@z
    grams=[base];counts=[]
    for lag in DIFF[1:]:
        row=order[np.maximum(pos[ix]-lag,0)]
        safe=(pos[ix]>=lag)&(k[ix]%64==k[row]%64)&((k[ix]//64-360)//720==(k[row]//64-360)//720)&(back[row]>=0)
        r=np.flatnonzero(safe);b=back[row[r]]
        assert np.all(pos[ix[r]]-pos[ix[b]]==lag) and np.all(k[ix[r]]>k[ix[b]])
        t=z[r]-z[b]
        g=t[:,:d].T@t
        assert np.isfinite(g).all() and len(r)>0
        # Include one level loss per thirty rows so near-constant signals remain identifiable.
        grams.append(g+base*(lag/30.))
        counts.append(len(r))
    return np.stack(grams),counts
def solve(hist,m,groups,grid,D):
    assert len(hist)>=2 and all(q[0]<m and q[1]<start(m) for q in hist)
    W=np.zeros((D,len(grid)));seen={};grams={}
    for j,(name,w,r,tar,lag) in enumerate(grid):
        ix=list(groups[name]);key=(name,w,r,lag)
        if key not in seen:
            if w not in grams:grams[w]=sum(q[3] for q in hist[-w:])
            g=grams[w][DIFF.index(lag)];a=g[np.ix_(ix,ix)]
            seen[key]=np.linalg.solve(a+r*np.diag(a.diagonal().clip(1.e-16)),g[ix,D:])
        W[ix,j]=seen[key][:,LABELS.index(tar)]
    assert np.isfinite(W).all()
    return W
def run(mod):
    WORK=mod.WORK;GRID=mod.GRID;NAMES=list(mod.GROUPS)
    main=Path(mod.__file__);stem=main.stem[:-4]
    a=get(ROOT/'pack_history.json')
    assert a['code']==sha(ROOT/'pack_history.py') and a['prior']==sha(ROOT/'packrank_validation.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    assert a['rows']==6214577 and a['live']==sha(ROOT/'pack_live.py') and a['selection']==sha(ROOT/'pack_decision.json')
    WORK.mkdir(exist_ok=False)
    spec=dict(outcomes=LABELS,code=sha(main),modules={n:sha(ROOT/n) for n in ['amend_core.py','pack_live.py','pack_decision.json','packrank_validation.json','weighted_core.py','tickcells_dev.py','frontier_dev.py','pack_history.py','warmcheck.json']+mod.INPUTS},source=sha(ROOT/'pack_history.json'),grid=GRID,minimum=LEVEL,
       selection='2016 positive both halves and omissions on three masks, maximize worst half; 2017 repeat, 6 wins, lower 95% block bound above zero and pooled gain >= minimum')
    spec['continuity']='For 2017 also retain all 2016 statistics and refit under the same grid. A nominated configuration must independently pass both initialization protocols; rank by the weaker half, omission, then lower bound.'
    lock(WORK/'policy.json',spec);n=0;tested=[];report={};receipts={};audit=0
    support={};complete=[];carry=[];carryproof={}
    for year in ['2016','2017']:
        hist=[];monthly=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=load(m,h);k,c,u,p=[z[i] for i in ['k','c','u','p']]
            cutoff=start(str(np.datetime64(m)+1));n+=len(k)
            assert start(m)<=k[0]//64<=k[-1]//64<cutoff<=start('2018-01')
            env=mod.context(z,m)
            cold=bool(np.all(z['x'][:,0]==p));assert cold==(len(hist)<2)
            x=mod.design(k,c,p,u,env)
            assert x.shape==(len(k),mod.D) and np.isfinite(x).all()
            for i in [len(k)//3,len(k)*2//3]:
                i=(k//64).searchsorted(k[i]//64,side='right')
                sub=mod.design(k[:i],c[:i],p[:i],u[:i],None if env is None else env[:i])
                np.testing.assert_array_equal(sub,x[:i]);audit+=1
            if len(hist)>=2:
                w=solve(hist,m,mod.GROUPS,GRID,mod.D)
                rec=dict(month=m,asof=max(q[1] for q in hist),weights=hashlib.sha256(w.tobytes()).hexdigest(),
                  states=hashlib.sha256(x.tobytes()+p.tobytes()+k.tobytes()).hexdigest())
                receipts[m]=lock(WORK/(m+'.json'),rec)
            if year=='2017':
                w2=solve(complete,m,mod.GROUPS,GRID,mod.D)
                record=dict(month=m,asof=max(q[1] for q in complete),weights=hashlib.sha256(w2.tobytes()).hexdigest(),previous=[q[0] for q in complete])
                carryproof[m]=lock(WORK/(m+'-carry.json'),record)
            ix,ys,y,last=target(k,c,p,cutoff)
            if year=='2017':carry.append(moment_score(x,w2,p,y,u)[0])
            if len(hist)>=2:monthly.append(moment_score(x,w,p,y,u)[0])
            gram,support[m]=measure(k,x,ix,ys);hist.append((m,last,cold,gram))
            complete.append(hist[-1]);assert last<cutoff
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
            bounds=ci(s[:,0,[0]+[j+1 for j in tested]]) if tested else []
            approved=[j for t,j in enumerate(tested) if r[j] and f['total'][j]>=LEVEL and f['wins'][j]>=6 and bounds[t,0]>0.]
        info={str(j):dict(rule=GRID[j],**{k:v[j].item() for k,v in f.items()}) for j in tested}
        if year=='2017':
            for i,j in enumerate(tested):info[str(j)]['interval']=bounds[i].tolist()
        report[year]=dict(all=int(r.sum()),baseline=float(ic(s.sum(0))[0,0]),tested=info,
          moments=save(WORK/(year+'-moments.npz'),s=s))
        print(year,len(tested),int(r.sum()),flush=True)
    assert n==6214577 and audit==48 and len(complete)==24 and len(carry)==12
    cc=np.stack(carry);cs=summary(cc[2:]);rr=(cs['min_period']>0)&(cs['min_omit']>0)
    bound=ci(cc[2:,0,[0]+[j+1 for j in tested]]) if tested else []
    stable=[j for t,j in enumerate(tested) if rr[j] and cs['total'][j]>=LEVEL and cs['wins'][j]>=6 and bound[t,0]>0.]
    check=save(WORK/'carry-moments.npz',s=cc)
    print('carry',stable,'both',sorted(set(approved)&set(stable)))
    lock(ROOT/(stem+'_validation.json'),dict(support=support,policy=sha(WORK/'policy.json'),modules=spec['modules'],code=spec['code'],archive=spec['source'],rows=n,prefix_checks=audit,
         continuous=dict(moments=check,proof=carryproof,approved=stable),receipts=receipts,grid_count=len(GRID),report=report,approved=approved))
    print('approved',approved)

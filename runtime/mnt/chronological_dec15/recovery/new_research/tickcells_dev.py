"""Pre-2018 only. Estimate price innovations in reflected OHLC states without a new tree or net."""
from tape import *
from itertools import product
from cashread_history import load
from frontier_dev import layout
from synchronous_dev import save,read
WORK=Path('/tmp/dec16_tickcells_dev')
NAMES=['shape','sequence','skew','quiet','flow','book','confidence','revision','steady','snap','activity','intensity']
GRID=list(product(NAMES,[0,3],[30,300,3000],['one','mix','full'],[.25,.6,1.0]))
LEVEL=1.e-4
def digit(a,b):return np.searchsorted(b,a,side='right')
def state(k,c,p,u):
    order,row,first,v=layout(k,c)
    z=u[order].astype(float);q=p[order].astype(float)
    tick=z[:,0].clip(.000002,.004);gap,mid,span,body=z[:,1:5].T
    j=np.maximum(row-1,first);h=np.maximum(row-2,first)
    move=v-v[j];old=v[j]-v[h]
    side=np.sign(np.where(abs(mid)>.1*tick,mid,np.where(abs(move)>.1*tick,move,np.where(abs(body)>.1*tick,body,np.where(abs(gap)>.01*tick,gap,-q)))))
    risk=np.maximum(.6*tick,1.35*z[:,24]).clip(.00008,.003)
    scale=tick*side*(z[:,0]>0)
    wid=digit(span/tick,[.5,1.5,2.5,4.5])
    flag=digit((.5*span-mid*side)/tick,[.5,1.5])
    direction=lambda a:digit(a*side/tick,[-1.5,-.5,.5,1.5])
    ret=direction(move);oc=direction(body);prec=direction(old);prev=direction(mid[j]*2)
    loc=digit(gap*side/np.maximum(span,tick),[-.2,.01,.2,.4,.6,.8])
    act=digit(z[:,20],[.5,.95]);qty=digit(z[:,17],[.1,1.8,4,6.5])
    depth=digit(z[:,18],[-1.,0.,1.])
    certainty=digit(q*side/tick,[-.6,-.35,-.15,.0,.15,.4])
    speed=digit(z[:,24]/tick,[.25,.6,1.2,2.5])
    flow=digit(z[:,26],[-.05,.05])
    step=digit((q-q[j]+move)*side/risk,[-1.,-.3,.3,1.])
    tilt=digit(z[:,29]*side,[-.5,.5])
    edge=wid*3+flag
    def code(a,*args):
        for b,n in args:a=a*n+b
        return a
    # Each reflected state predicts a signed price correction in ticks.
    cells=[code(edge,(ret,5),(oc,5)),code(edge,(ret,5),(prec,5),(prev,5)),
           code(edge,(loc,7),(ret,5),(tilt,3)),code(edge,(qty,5),(speed,5),(ret,5)),
           code(edge,(loc,7),(flow,3),(depth,4)),code(edge,(loc,7),(qty,5),(oc,5)),
           code(edge,(certainty,7),(speed,5)), code(edge,(certainty,7),(step,5),(ret,5)),
           code(edge,(prev,5),(oc,5),(loc,7)),code(edge,(step,5),(speed,5),(qty,5)),
           code(edge,(act,3),(qty,5),(certainty,7)),code(edge,(loc,7),(speed,5),(depth,4))]
    ids=np.empty((len(k),len(NAMES)),np.int32);ids[order]=np.column_stack(cells)
    b=np.empty(len(k));b[order]=scale
    assert ids.min()>=0 and ids.max()<3000 and np.isfinite(b).all()
    return ids,b
def target(k,c,p,cut):
    y,e=truth(k,c);ids=np.flatnonzero(np.isfinite(y))
    assert len(ids)>0 and e.max()<cut and k[-1]//64<cut and np.all(e[ids]>k[ids]//64)
    s=k%64;order=s.argsort(kind='stable');pos=np.empty(len(k),int);pos[order]=np.arange(len(k))
    base=y[ids].astype(float)-p[ids];columns=[]
    for d in [1,3,8]:
        b=order[pos[ids]+d];assert np.all(s[b]==s[ids]) and np.all(k[b]//64<=e[ids])
        ok=np.isfinite(c[b])&(c[b]>0)
        f=c[b].astype(float)/c[ids]*(1.+p[b].astype(float))-1.-p[ids]
        columns.append(np.where(ok,f,base))
    return ids,np.column_stack((columns[0],np.mean(columns,axis=0),base)),y,int(e.max())
def aggregate(i,values):
    return np.array([np.bincount(i,v,minlength=3000) for v in values]).T
def observe(cells,b,ix,ys):
    out=[];s=b[ix];valid=s!=0.
    # Unit-weighted evidence plus one physical count per nonzero signed observation.
    for a in cells.T:
        out.append(aggregate(a[ix],[valid,s*s,*[s*r for r in ys.T]]))
    return np.stack(out)
def table(history,m):
    assert len(history)>=2 and all(q[0]<m and q[1]<start(m) for q in history)
    g={w:sum(x[2] for x in history[-w:]) for w in [0,3]}
    out=[]
    for name,w,pseudo,t,amp in GRID:
        n,norm,b1,b2,b3=g[w][NAMES.index(name)].T
        v=[b1,b2,b3][['one','mix','full'].index(t)]
        z=(v/np.maximum(norm,1.e-24)).clip(-1.,1.)*n/(n+pseudo)
        out.append(amp*z)
    return np.array(out)
def stats(cells,b,p,y,u,coef):
    results=[];ok=np.isfinite(y);per=len(GRID)//len(NAMES)
    for mask in [ok,ok&(u[:,15]>0),ok&(u[:,20]>.95)]:
        f=p[mask].astype(float);r=y[mask].astype(float);z=b[mask]
        base=np.array([f@r,f@f,r@r]);scores=[base[None]]
        for i,a in enumerate(cells.T):
            w=coef[i*per:(i+1)*per]
            sy,sp,ss=aggregate(a[mask],[z*r,z*f,z*z]).T
            vals=base+np.column_stack([w@sy,2*(w@sp)+(w*w)@ss,np.zeros(per)])
            for j in (0,per//2,per-1):
                q=f+z*w[j,a[mask]]
                np.testing.assert_allclose(vals[j],[q@r,q@q,r@r],rtol=1.e-10,atol=1.e-13)
            scores.append(vals)
        results.append(np.vstack(scores))
    return np.stack(results)
def ic(s):return s[...,0]/np.sqrt(s[...,1]*s[...,2])
def delta(s):
    val=ic(s);return val[...,1:]-val[...,:1]
def summary(s):
    halves=delta(np.stack((s[:5].sum(0),s[5:].sum(0))))
    omission=delta(s.sum(0)-s)
    return dict(total=delta(s.sum(0))[0],min_period=halves.min((0,1)),min_omit=omission.min((0,1)),wins=(delta(s)[:,0]>0).sum(0))
def ci(s):
    rng=np.random.default_rng(34851)
    a=(rng.integers(10,size=(10000,4,1))+np.arange(3))%10
    d=delta(s[a.reshape(10000,-1)[:,:10]].sum(1))
    return np.quantile(d,[.025,.975],axis=0).T
def run():
    a=get(ROOT/'cashread_history.json')
    assert a['code']==sha(ROOT/'cashread_history.py') and a['prior']==sha(ROOT/'cashread_selection.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    WORK.mkdir(exist_ok=False)
    spec=dict(code=sha(Path(__file__)),source=sha(ROOT/'cashread_history.json'),grid=GRID,minimum=LEVEL,
       selection='2016 positive both halves and omissions on three masks, maximize worst half; 2017 repeat, 6 wins, lower 95% block bound above zero and pooled gain >= minimum')
    lock(WORK/'policy.json',spec);n=0;tested=[];report={};receipts={};audit=0
    for year in ['2016','2017']:
        hist=[];monthly=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=load(m,h);k,c,u,p=[z[i] for i in ['k','c','u','p']]
            cutoff=start(str(np.datetime64(m)+1));n+=len(k)
            assert start(m)<=k[0]//64<=k[-1]//64<cutoff<=start('2018-01')
            cells,b=state(k,c,p,u)
            for i in [len(k)//3,len(k)*2//3]:
                sub=state(k[:i],c[:i],p[:i],u[:i])
                np.testing.assert_array_equal(sub[0],cells[:i]);np.testing.assert_array_equal(sub[1],b[:i]);audit+=1
            if len(hist)>=2:
                w=table(hist,m)
                rec=dict(month=m,asof=max(q[1] for q in hist),weights=hashlib.sha256(w.tobytes()).hexdigest(),
                  states=hashlib.sha256(cells.tobytes()+b.tobytes()+p.tobytes()+k.tobytes()).hexdigest())
                receipts[m]=lock(WORK/(m+'.json'),rec)
            ix,ys,y,last=target(k,c,p,cutoff)
            if len(hist)>=2:monthly.append(stats(cells,b,p,y,u,w))
            hist.append((m,last,observe(cells,b,ix,ys)))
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
    lock(ROOT/'tickcells_validation.json',dict(policy=sha(WORK/'policy.json'),code=spec['code'],archive=spec['source'],rows=n,prefix_checks=audit,
         receipts=receipts,grid_count=len(GRID),report=report,approved=approved))
    print('approved',approved)
if __name__=='__main__':run()


"""History-only decision and locked monthly calibration. No information from a later month."""
import trajectory_live as upstream
from tape import *
from synchronous_dev import read,save,restore,CACHE,DEPOT
from signals import verify_cache
from synchronous_core import emit
from value_issue import dump,readbook
from span_live import compressed
from independent_sum import independent
from independent_choose import choose,CANDIDATES
import local_constant_dev,local_activity_dev
OUT=Path('/tmp/dec16_persistence_replay')
PIN='535dfc076ba88db33d9cdb39fb5c2995d80603480ec9295aaeed243ce398cd28'
INPUT=upstream.INPUT
EXTRA=upstream.EXTRA
selection=get(ROOT/'independent_selection.json')
assert selection==choose()
name=selection['chosen']['name']
dev={'local_constant':local_constant_dev,'local_activity':local_activity_dev}[name]
choice=get(ROOT/(name+'_validation.json'))
selected=choice['grid'][choice['winner']]
INDEX=list(dev.GROUPS[selected[0]])
N=len(INDEX)
def code():
    files=['persistence_'+i for i in ['live.py','extend.py','preflight.py','preflight.json']]
    files+=['independent_sum.py','independent_choose.py','independent_selection.json','layers_source.py','layers_archive.json','trajectory_history.py','trajectory_history.json']
    files+=[k+v for k in CANDIDATES for v in ['_dev.py','_validation.json']]
    return {**upstream.code(),**{f:sha(ROOT/f) for f in files}}
def policy():
    assert choice['grid']==[list(q) for q in dev.GRID] and selected==selection['chosen']['rule']
    return selected
def params(book,m):
    _,window,penalty=policy()
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    g=sum(q['gram'] for q in book[-window:]);assert g.shape==(N+2,N+2)
    w=np.linalg.solve(g[:N,:N]+penalty*np.diag(g.diagonal()[:N].clip(1.e-16)),g[:N,N]-g[:N,N+1])
    assert np.isfinite(w).all()
    return w
def initial():
    a=choice;j=a['winner'];book=[]
    for m,h in a['files'].items():
        if m<'2017-01':continue
        assert m<'2018-01'
        if len(book)>=2:
            w=params(book,m);orig=read(dev.TRIAL/(m+'-issued.npz'),a['folds'][m])['w'][:,j]
            np.testing.assert_allclose(w,orig[INDEX],rtol=1.e-12,atol=1.e-13)
            assert not np.delete(orig,INDEX).any()
        r=read(dev.TRIAL/(m+'.npz'),h);assert r['m']==m
        ix=INDEX+[dev.D,dev.D+1];r['gram']=r['gram'][np.ix_(ix,ix)]
        book.append(r)
    assert len(book)==12
    return book
assert name=='local_activity' and selected==['full_fixed',0,3.] and N==48
def transform(k,c,u,x):
    assert x.shape==(len(k),6) and np.isfinite(x).all() and (np.diff(k)>0).all()
    order=(k%64).argsort(kind='stable');t=k[order]//64;sid=k[order]%64
    a=x[order];du=np.column_stack((a[:,-1],np.diff(a,axis=1))).astype(float)
    price=c[order];ok=np.isfinite(price)&(price>0)
    row=np.arange(len(k));phase=(t-360)//720
    new=np.r_[True,(np.diff(sid)!=0)|(np.diff(phase)!=0)|~ok[1:]|~ok[:-1]]
    left=np.maximum.accumulate(np.where(new,row,0))
    tick=np.maximum.accumulate(np.where(new|np.r_[False,np.diff(price)!=0],row,0))
    base=independent(sid,du)
    held=(base[row]-base[tick])/np.maximum(row-tick,1)[:,None]
    last=du[np.maximum(left,tick-1)]*(tick>left)[:,None]
    pair=np.column_stack(((du-held)*(row>tick)[:,None],(du-last)*(row>left)[:,None]))
    y=np.zeros((len(k),4,12),'f4')
    cells=2*(u[order,15]>0)+(u[order,20]>.95)
    y[order,cells]=pair
    return y.reshape(len(k),N)
def sources(chain,paths=None):
    paths=paths or [chain]+[Path('/tmp/dec15_'+label+'_replay/ledger') for label in ['fills','lattice','execution','parity','forest','memory','sync','auction']]
    assert len(paths)==9 and paths[0]==chain
    for a,b in zip(paths,paths[1:]):
        assert get(a/'seal.json')['graph']==sha(b/'seal.json')
    return paths
def current(chain,cache,m,book,source=INPUT,liq=DEPOT,extra=EXTRA,paths=None,tail=None):
    paths=sources(chain,paths)
    pack=[];k=None
    for level in [8,5,4,2,1,0]:
        d=paths[level];g=get(d/(m+'.json'))
        assert g['m']==m and max(g['model'],g['maturity'])<start(m)
        z=read(d/(m+'.npz'),g['lock'])
        if k is None:k=z['key']
        else:np.testing.assert_array_equal(z['key'],k)
        pack.append(z['prediction'])
    b=np.column_stack(pack).astype('f4');p=b[:,-1]
    spec=get(chain/'policy.json');assert spec['source']==sha(source/'ready.json') and spec['liquidity']==sha(liq/'manifest.json')
    assert spec['extra']==sha(extra/'ready.json')
    cat,_=verify_cache(cache);man=get(liq/'manifest.json')
    assert man['script']==sha(ROOT/'liquidity.py') and man['cache']==sha(cache/'catalog.json')
    f=cache/(m+'.npz');l=liq/(m+'.npy')
    assert sha(f)==cat['files'][m]['sha'] and sha(l)==man['files'][m]
    u=np.load(l);n=len(k)
    with np.load(f) as z:
        assert len(u)==len(z['k']);np.testing.assert_array_equal(z['k'][-n:],k)
        c=z['c'][-n:]
    u=u[-n:];state=np.ascontiguousarray(u[:,[15,20]])
    if tail is None:x=transform(k,c,u,b)
    else:
        assert tail['m']==m and tail['key'][-1]//64<k[0]//64
        old=np.zeros((len(tail['key']),u.shape[1]),'f4');old[:,[15,20]]=tail['flags']
        joined=transform(np.r_[tail['key'],k],np.r_[tail['close'],c],np.vstack([old,u]),np.vstack([tail['stages'],b]))
        np.testing.assert_array_equal(joined[:-n],tail['x']);x=joined[-n:]
    return dict(key=k,close=c,x=x,p=p,stages=b,flags=state)
def settle(t,m):
    assert t['m']<m
    return dev.observe(t['m'],t['key'],t['close'],t['p'],t['x'],start(m))
def audit(d):
    s=get(d/'seal.json');conf=get(d/'policy.json');prev=sha(d/'policy.json')
    assert conf['code']==code() and conf['rule']==list(policy()) and s['graph']==conf['graph']
    for m in conf['months']:
        f=d/(m+'.json');q=get(f)
        assert q['m']==m and q['prev']==prev and max(q['maturity'],q['model'])<start(m)
        assert q['lock']==sha(d/(m+'.npz'))
        prev=sha(f)
    assert prev==s['last'] and q['end']==s['end']
    for v in ['state','tail']:assert sha(d/(v+'.npz'))==s[v]
    return s
def issue(d,chain=upstream.OUT/'ledger',cache=CACHE,history=None,source=INPUT,liq=DEPOT,extra=EXTRA,paths=None):
    assert get(ROOT/'persistence_preflight.json')['source']==sha(Path(__file__))
    s=upstream.audit(chain);conf=get(chain/'policy.json');pin=sha(chain/'seal.json')
    ready=get(source/'ready.json')
    assert list(ready['files'])==conf['months'] and ready['tail']==sha(source/'parity.npz')
    assert get(chain/'policy.json')['source']==sha(source/'ready.json')
    assert ready['previous']==(None if history is None else get(history/'policy.json')['source'])
    v=get(extra/'ready.json')
    assert list(v['files'])==conf['months'] and v['tail']==sha(extra/'context.npz')
    assert v['previous']==(None if history is None else get(history/'policy.json')['extra'])
    parent=None;tail=None;last=-1
    if history is None:
        assert pin==PIN and len(conf['months'])==38
        book=initial()
    else:
        old=audit(history);assert old['graph']==conf['parent']
        parent=sha(history/'seal.json');last=old['end'];book=readbook(history/'state.npz');tail=restore(history/'tail.npz')
    d.mkdir(parents=True,exist_ok=False)
    order=conf['months']
    prev=lock(d/'policy.json',dict(code=code(),rule=policy(),months=order,extra=sha(extra/'ready.json'),source=sha(source/'ready.json'),liquidity=sha(liq/'manifest.json'),primary='issued',parent=parent,graph=pin,base=s['base']))
    for m in order:
        if tail is not None:
            assert tail['m']<=m
            if tail['m']<m:book.append(settle(tail,m));tail=None
        w=params(book,m);g=get(chain/(m+'.json'))
        a=current(chain,cache,m,book,source,liq,extra,paths,tail);k=a['key']
        lim=max(g['model'],g['maturity'],ready['cut'],v['cutoffs'][m]);assert lim<start(m) and k[0]//64>last and len(k)==g['rows']
        issued=emit(a['p'],a['x'],w);assert np.isfinite(issued).all()
        digest=compressed(d/(m+'.npz'),key=k,prediction=issued,w=w)
        last=int(k[-1]//64)
        prev=lock(d/(m+'.json'),dict(m=m,prev=prev,lock=digest,model=int(lim),maturity=int(max(q['last'] for q in book)),rows=len(k),
            previous=[q['m'] for q in book],end=last,input=sha(chain/(m+'.json')),coeff=w.tolist(),features=hashlib.sha256(a['x'].tobytes()).hexdigest()))
        if tail is not None:
            np.testing.assert_array_equal(tail['w'],w)
            a={n:np.concatenate((tail[n],u)) for n,u in a.items()}
        tail=dict(a,w=w,m=m)
        print('locked',m,len(k),prev[:10],flush=True)
    lock(d/'seal.json',dict(last=prev,end=last,base=s['base'],graph=pin,
         state=dump(d/'state.npz',book),tail=save(d/'tail.npz',**tail)))
    audit(d);print('sealed',sha(d/'seal.json'),flush=True)
def export(out,cache,synthetic=False):
    d=out/'ledger';s=audit(d);conf=get(d/'policy.json')
    arrays=[restore(d/(m+'.npz')) for m in conf['months']]
    k,p=[np.concatenate([x[name] for x in arrays]) for name in ['key','prediction']]
    assert (np.diff(k)>0).all() and np.isfinite(p).all() and k[-1]//64==s['end']
    path=out/'predictions.npz'
    compressed(path,timestamp_minute=k//64,symbol_id=(k%64).astype('u1'),symbols=get(cache/'catalog.json')['names'],prediction=p)
    with np.load(path) as f:np.testing.assert_array_equal(p,f['prediction'])
    lock(out/'receipt.json',dict(rows=len(k),first=int(k[0]//64),end=s['end'],seal=sha(d/'seal.json'),graph=s['graph'],
      parent=conf['parent'],synthetic=synthetic,digest=sha(path),prediction_sha=hashlib.sha256(p.tobytes()).hexdigest()))
if __name__=='__main__':
    assert __debug__
    issue(OUT/'ledger')
    export(OUT,CACHE)











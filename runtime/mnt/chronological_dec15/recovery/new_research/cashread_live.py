"""History-only decision and locked monthly calibration. No information from a later month."""
import riskwise_live as upstream
from tape import *
from synchronous_dev import read,save,restore,CACHE,DEPOT
from signals import verify_cache
from synchronous_core import emit
from value_issue import dump,readbook
from span_live import compressed
from independent_sum import independent
from cashread_choose import choose,CANDIDATES
import netmarket_dev as dev
OUT=Path('/tmp/dec16_cashread_replay')
PIN='e944ef4f483ba5091cbf4dc70bddf4ee42bfca086b5e535379b3925a095445a8'
INPUT=upstream.INPUT
EXTRA=upstream.EXTRA
selection=get(ROOT/'cashread_selection.json')
assert selection==choose()
name=selection['chosen']['name']
choice=get(ROOT/(name+'_validation.json'))
selected=choice['grid'][choice['winner']]
INDEX=list(dev.GROUPS[selected[0]])
N=len(INDEX)
def code():
    files=['cashread_'+i for i in ['live.py','extend.py','preflight.py','preflight.json']]
    files+=['cashgrid_source.py','cashgrid_core.py','cashgrid_archive.json','cashgrid_audit.py','cashgrid_audit.json','overlap_core.py','weighted_core.py','frontier_dev.py','innovation_dev.py','independent_sum.py','cashread_choose.py','cashread_selection.json','layers_source.py','layers_archive.json','riskwise_history.py','riskwise_history.json']
    files+=[k+v for k in CANDIDATES for v in ['_dev.py','_validation.json']]
    return {**upstream.code(),**{f:sha(ROOT/f) for f in files}}
def policy():
    assert choice['grid']==[list(q) for q in dev.GRID] and selected==selection['chosen']['rule']
    return selected
def params(book,m):
    _,window,penalty,loss,target=policy()
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    g=sum(q['gram'] for q in book[-window:])
    assert g.shape==(N,N+1)
    a=g[:,:N];w=np.linalg.solve(a+penalty*np.diag(a.diagonal().clip(1.e-16)),g[:,N])
    assert np.isfinite(w).all()
    return w
def initial():
    a=choice;j=a['winner'];book=[]
    for m,h in a['files'].items():
        if m<'2017-01':continue
        assert m<'2018-01'
        if len(book)>=2:
            w=params(book,m);orig=read(dev.TRIAL/(m+'-issued.npz'),a['folds'][m])['w'][:,j]
            np.testing.assert_allclose(w,orig[INDEX],rtol=1.e-10,atol=1.e-12)
            assert not np.delete(orig,INDEX).any()
        r=read(dev.TRIAL/(m+'.npz'),h);assert r['m']==m
        r['gram']=reduce_stats(r['gram'])
        book.append(r)
    assert len(book)==12
    return book
assert name=='netmarket' and selected==['active',0,10.,0,0.] and INDEX==list(range(48,54))
def reduce_stats(g):
    return np.ascontiguousarray(g[0][np.ix_(INDEX,INDEX+[dev.D])])
def transform(k,c,p,u):
    # Closing one minute is required before pooling contemporaneous neural revisions.
    assert (np.diff(k)>0).all() and len(c)==len(k) and u.shape==(len(k),55)
    z=u[:,:31].astype(float);net=u[:,31:43].astype(float)
    assert np.isfinite(net).all()
    t=k//64;s=k%64;o=np.argsort(s,kind='stable')
    b=np.empty(len(k),int);b[o]=np.r_[o[0],o[:-1]]
    valid=np.isfinite(c)&(c>0)
    allowed=(s[b]==s)&(t[b]+1==t)&((t[b]-360)//720==(t-360)//720)&valid[b]&valid
    b=np.where(allowed,b,np.arange(len(k)))
    price=np.log(np.where(valid,c,1.).astype(float))
    f=.5*(net[:,::2]+net[:,1::2])
    q=np.maximum(.6*z[:,0],1.35*z[:,24]).clip(.00008,.003)
    high=(z[:,15]>0)&(z[:,20]>.95)
    v=np.tanh((f-f[b]+(price-price[b])[:,None])/q[:,None])*high[:,None]
    ii=np.cumsum(np.r_[True,t[1:]!=t[:-1]])-1
    count=np.bincount(ii,high.astype(float))[ii]-high
    sums=np.column_stack([np.bincount(ii,weights=col) for col in v.T])
    move=(sums[ii]-v)/np.maximum(1.,count)[:,None]*q[:,None]
    move[~high|(count<3)]=0.
    return move.clip(-.02,.02).astype('f4')
def predict(k,p,x,w):
    return emit(p,x,w)
def current(chain,cache,m,book,source=INPUT,liq=DEPOT,extra=EXTRA,paths=None,tail=None):
    g=get(chain/(m+'.json'));assert g['m']==m and max(g['model'],g['maturity'])<start(m)
    a=read(chain/(m+'.npz'),g['lock']);k=a['key'];p=a['prediction']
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
    manifest=get(extra/'ready.json')
    assert manifest['script']==sha(ROOT/'trajectory_run.py') and manifest['evidence']==sha(ROOT/'trajectory_binding.json')
    assert manifest['cutoffs'][m]<start(m) and manifest['cache']==sha(cache/'catalog.json')
    signal=read(extra/(m+'.npz'),manifest['files'][m])
    np.testing.assert_array_equal(k,signal['key'])
    u=np.column_stack([u[-n:],signal['a']])
    if tail is None:x=transform(k,c,p,u)
    else:
        assert tail['m']==m and tail['key'][-1]//64<k[0]//64
        joined=transform(np.r_[tail['key'],k],np.r_[tail['close'],c],np.r_[tail['p'],p],np.vstack([tail['u'],u]))
        np.testing.assert_array_equal(joined[:-n],tail['x']);x=joined[-n:]
    return dict(key=k,close=c,x=x,p=p,u=u)
def settle(t,m):
    assert t['m']<m and t['key'][-1]//64<start(m)
    k=t['key'];c=t['close'];p=t['p'];x=t['x']
    y,e=truth(k,c);ok=np.isfinite(y)
    assert (e[ok]>k[ok]//64).all() and e.max()<start(m)
    idx=np.flatnonzero(ok)
    a=x[idx].astype(float)
    rhs=y[idx].astype(float)-p[idx].astype(float)
    gram=a.T@np.column_stack([a,rhs])
    assert np.isfinite(gram).all()
    return dict(m=t['m'],last=int(e.max()),gram=gram)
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
    assert get(ROOT/'cashread_preflight.json')['source']==sha(Path(__file__))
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
        issued=predict(k,a['p'],a['x'],w);assert np.isfinite(issued).all()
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

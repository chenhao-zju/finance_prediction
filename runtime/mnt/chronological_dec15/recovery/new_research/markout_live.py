"""History-only decision and locked monthly calibration. No information from a later month."""
import persistence_live as upstream
from tape import *
from synchronous_dev import read,save,restore,CACHE,DEPOT
from signals import verify_cache
from synchronous_core import emit
from value_issue import dump,readbook
from span_live import compressed
from independent_sum import independent
from markout_choose import choose,CANDIDATES
import surprise_dev as dev
OUT=Path('/tmp/dec16_markout_replay')
PIN='f2e0bfedd34a30af4f22ae9c45b8420760bafb05e841ce02ba9af0500686796d'
INPUT=upstream.INPUT
EXTRA=upstream.EXTRA
selection=get(ROOT/'markout_selection.json')
assert selection==choose()
name=selection['chosen']['name']
choice=get(ROOT/(name+'_validation.json'))
selected=choice['grid'][choice['winner']]
INDEX=list(dev.GROUPS[selected[0]])
N=len(INDEX)
def code():
    files=['markout_'+i for i in ['live.py','extend.py','preflight.py','preflight.json']]
    files+=['independent_sum.py','markout_choose.py','markout_selection.json','layers_source.py','layers_archive.json','persistence_history.py','persistence_history.json']
    files+=[k+v for k in CANDIDATES for v in ['_dev.py','_validation.json']]
    return {**upstream.code(),**{f:sha(ROOT/f) for f in files}}
def policy():
    assert choice['grid']==[list(q) for q in dev.GRID] and selected==selection['chosen']['rule']
    return selected
def params(book,m):
    _,window,penalty,horizon=policy();assert horizon==30
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    g=sum(q['gram'] for q in book[-window:]);assert g.shape==(N+1,N+1)
    w=np.linalg.solve(g[:N,:N]+penalty*np.diag(g.diagonal()[:N].clip(1.e-16)),g[:N,N])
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
        ix=INDEX+[dev.D+3];r['gram']=r['gram'][np.ix_(ix,ix)]
        book.append(r)
    assert len(book)==12
    return book
assert name=='surprise' and selected==['size',0,.3,30] and N==12
def transform(k,c,p,u):
    # Only a completed minute can enter a cross section. The prior minute cannot straddle a break.
    assert (np.diff(k)>0).all() and np.isfinite(p).all()
    t=k//64;s=k%64;order=np.argsort(s,kind='stable');row=np.arange(len(k))
    prev=np.empty_like(order);prev[order]=np.r_[order[0],order[:-1]]
    good=np.isfinite(c)&(c>0);phase=(t-360)//720
    ok=(s[prev]==s)&(phase[prev]==phase)&(t[prev]+1==t)&good&good[prev]
    prev=np.where(ok,prev,row)
    v=np.log(np.where(good,c,1.).astype(float))
    gap=u[:,1].astype(float);q=p.astype(float);r=v-v[prev];dp=q-q[prev]
    scale=np.maximum(1.35*u[:,24].astype(float),.6*u[:,0].astype(float)).clip(.00008,.003)
    z=np.tanh(np.column_stack([r+dp,r-gap+gap[prev],r,dp,q,q+gap])/scale[:,None])
    j=np.cumsum(np.r_[True,np.diff(t)!=0])-1
    def others(a):
        x=z*a[:,None];n=np.bincount(j,weights=a.astype(float))[j]-a
        total=np.column_stack([np.bincount(j,weights=b)[j] for b in x.T])
        return (total-x)/np.maximum(4,n)[:,None]
    traded=ok&(u[:,15]>0)
    current=others(traded&(u[:,20]>.95))
    recent=others(traded)[prev]*ok[:,None]
    x=np.column_stack([current,recent])*scale[:,None]*np.tanh(u[:,18])[:,None]
    assert np.isfinite(x).all()
    return x.astype('f4')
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
    u=u[-n:]
    if tail is None:x=transform(k,c,p,u)
    else:
        assert tail['m']==m and tail['key'][-1]//64<k[0]//64
        joined=transform(np.r_[tail['key'],k],np.r_[tail['close'],c],np.r_[tail['p'],p],np.vstack([tail['u'],u]))
        np.testing.assert_array_equal(joined[:-n],tail['x']);x=joined[-n:]
    return dict(key=k,close=c,x=x,p=p,u=u)
def settle(t,m):
    assert t['m']<m and t['key'][-1]//64<start(m)
    y,e=truth(t['key'],t['close']);ok=np.isfinite(y)
    assert (e[ok]>t['key'][ok]//64).all() and e.max()<start(m)
    val=np.column_stack([t['x'][ok],y[ok].astype(float)-t['p'][ok]])
    return dict(m=t['m'],last=int(e.max()),gram=val.T@val)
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
    assert get(ROOT/'markout_preflight.json')['source']==sha(Path(__file__))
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

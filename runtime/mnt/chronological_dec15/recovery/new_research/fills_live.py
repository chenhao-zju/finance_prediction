"""One historical volume-conditioned endpoint adjustment. No access to the test performance reports."""
import lattice_live as upstream
import edge_dev as dev
import carry_dev as other
from tape import *
from synchronous_dev import read,save,restore,CACHE,DEPOT
from signals import verify_cache
from synchronous_core import emit
from value_issue import dump,readbook
from span_live import compressed
OUT=Path('/tmp/dec15_fills_replay')
PIN='f3f9f5bb6c2357e90715d66feabeeeca555dd4183a3164cd12ca7dc2fbd5ac78'
INPUT=upstream.INPUT
def code():
    return {**upstream.code(),**{f:sha(ROOT/f) for f in ['edge_dev.py','edge_validation.json','carry_dev.py','carry_validation.json',
        'lattice_guard.py','lattice_quarantine.json','lattice_cli_audit.json','fills_live.py','fills_extend.py','fills_preflight.py','fills_preflight.json']}}
def policy():
    options=[]
    for name,mod in [('edge',dev),('carry',other)]:
        a=get(ROOT/(name+'_validation.json'))
        assert a['code']==sha(ROOT/(name+'_dev.py')) and a['prior']==sha(ROOT/'lattice_validation.json') and a['archive']==sha(ROOT/'lattice_history.json')
        assert a['grid']==[list(v) for v in mod.GRID] and a['rows']==6214577
        x,y=a['scores']['2016'],a['scores']['2017']
        allowed=[j for j in range(len(mod.GRID)) if min(x['halves'][j],y['segments'][j],y['omit'][j])>0]
        assert allowed==a['eligible']
        j=max(allowed,key=lambda j:y['segments'][j]) if allowed else None
        assert j==a['winner']
        if j is not None:options.append((y['segments'][j],name,list(mod.GRID[j])))
    gain,name,selected=max(options)
    assert name=='edge' and selected==['frequency',0,3.] and list(dev.GROUPS['frequency'])==list(range(48))
    return selected
def params(book,m):
    plan=policy()
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    g=sum(q['gram'] for q in book)
    assert g.shape==(50,50)
    w=np.linalg.solve(g[:48,:48]+plan[2]*np.diag(g.diagonal()[:48].clip(1.e-16)),g[:48,48]-g[:48,49])
    assert np.isfinite(w).all()
    return w
def initial():
    a=get(ROOT/'edge_validation.json');j=a['winner'];book=[]
    assert list(dev.GRID[j])==policy()
    for m,h in a['files'].items():
        if m<'2017-01':continue
        assert m<'2018-01'
        if len(book)>=2:
            w=params(book,m);orig=read(dev.TRIAL/(m+'-issued.npz'),a['folds'][m])['w'][:,j]
            np.testing.assert_allclose(w,orig[:48],rtol=1.e-12,atol=1.e-13)
            assert not orig[48:].any()
        r=read(dev.TRIAL/(m+'.npz'),h);assert r['m']==m
        ix=list(range(48))+[dev.D,dev.D+1];r['gram']=r['gram'][np.ix_(ix,ix)]
        book.append(r)
    assert len(book)==12
    return book
def design(k,u):
    return np.ascontiguousarray(dev.design(k,None,None,u,None,None)[:,:48])
def current(chain,cache,m,book,source=INPUT,liq=DEPOT):
    g=get(chain/(m+'.json'));a=read(chain/(m+'.npz'),g['lock']);k=a['key'];p=a['prediction']
    spec=get(chain/'policy.json');assert spec['source']==sha(source/'ready.json') and spec['liquidity']==sha(liq/'manifest.json')
    cat,_=verify_cache(cache);man=get(liq/'manifest.json')
    assert man['script']==sha(ROOT/'liquidity.py') and man['cache']==sha(cache/'catalog.json')
    f=cache/(m+'.npz');l=liq/(m+'.npy')
    assert sha(f)==cat['files'][m]['sha'] and sha(l)==man['files'][m]
    u=np.load(l);n=len(k)
    with np.load(f) as z:
        assert len(u)==len(z['k']);np.testing.assert_array_equal(z['k'][-n:],k)
        c=z['c'][-n:]
    return dict(key=k,close=c,x=design(k,u[-n:]),p=p)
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
def issue(d,chain=upstream.OUT/'ledger',cache=CACHE,history=None,source=INPUT,liq=DEPOT):
    s=upstream.audit(chain);conf=get(chain/'policy.json');pin=sha(chain/'seal.json')
    ready=get(source/'ready.json')
    assert list(ready['files'])==conf['months'] and ready['tail']==sha(source/'parity.npz')
    assert get(chain/'policy.json')['source']==sha(source/'ready.json')
    assert ready['previous']==(None if history is None else get(history/'policy.json')['source'])
    parent=None;tail=None;last=-1
    if history is None:
        assert pin==PIN and len(conf['months'])==38
        book=initial()
    else:
        old=audit(history);assert old['graph']==conf['parent']
        parent=sha(history/'seal.json');last=old['end'];book=readbook(history/'state.npz');tail=restore(history/'tail.npz')
    d.mkdir(parents=True,exist_ok=False)
    order=conf['months']
    prev=lock(d/'policy.json',dict(code=code(),rule=policy(),months=order,source=sha(source/'ready.json'),liquidity=sha(liq/'manifest.json'),primary='issued',parent=parent,graph=pin,base=s['base']))
    for m in order:
        if tail is not None:
            assert tail['m']<=m
            if tail['m']<m:book.append(settle(tail,m));tail=None
        w=params(book,m);g=get(chain/(m+'.json'))
        a=current(chain,cache,m,book,source,liq);k=a['key']
        lim=max(g['model'],g['maturity'],ready['cut']);assert lim<start(m) and k[0]//64>last and len(k)==g['rows']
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









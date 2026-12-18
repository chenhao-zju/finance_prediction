"""Freeze historical projection selection. Issue before grading."""
import auction_live as upstream
from synchronous_core import *
from synchronous_dev import TRIAL,read,CACHE
from signals import save,restore,load_month
from value_issue import dump,readbook
from span_live import compressed
OUT=Path('/tmp/dec15_sync_replay')
PIN='7e0416425365d34f1c759f898a041469cc9b1a8a007fdac927a4e8713398c9f4'
def code():
    return {**upstream.code(),**{f:sha(ROOT/f) for f in ['synchronous_history.py','synchronous_history.json','synchronous_core.py','synchronous_dev.py','synchronous_validation.json','synchronous_live.py']}}
def policy():
    a=get(ROOT/'synchronous_validation.json')
    assert a['code']==sha(ROOT/'synchronous_dev.py') and a['source']==sha(ROOT/'synchronous_history.json') and a['core']==sha(ROOT/'synchronous_core.py')
    assert a['grid']==[list(v) for v in GRID]
    x,y=a['scores']['2016'],a['scores']['2017']
    allowed=[j for j in range(len(GRID)) if min(x['halves'][j],y['segments'][j],y['omit'][j])>0]
    assert allowed==a['eligible'] and allowed
    j=max(allowed,key=lambda j:y['segments'][j])
    assert j==a['winner']
    return GRID[j]
def params(book,m):return fit(book,m,[policy()])[:,0]
def initial():
    dev=get(ROOT/'synchronous_validation.json');book=[];j=GRID.index(policy())
    for m,h in dev['files'].items():
        if m<'2017-01':continue
        assert m<'2018-01'
        if len(book)>=2:
            w=params(book,m);orig=read(TRIAL/(m+'-issued.npz'),dev['folds'][m])['w']
            np.testing.assert_allclose(w,orig[:,j],rtol=1.e-12,atol=1.e-13)
        r=read(TRIAL/(m+'.npz'),h);assert r['m']==m;book.append(r)
    assert len(book)==12
    return book
def current(chain,cache,m,book):
    g=get(chain/(m+'.json'));a=read(chain/(m+'.npz'),g['lock']);k=a['key'];p=a['prediction']
    z=load_month(cache,m);np.testing.assert_array_equal(z['k'][-len(k):],k)
    return dict(key=k,close=z['c'][-len(k):],x=design(k,p,book,m),p=p)
def settle(t,m):
    assert t['m']<m
    return observe(t['m'],t['key'],t['close'],t['p'],t['x'],start(m))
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
def issue(d,chain=upstream.OUT/'ledger',cache=CACHE,history=None):
    s=upstream.audit(chain);conf=get(chain/'policy.json');pin=sha(chain/'seal.json')
    parent=None;tail=None;last=-1
    if history is None:
        assert pin==PIN and len(conf['months'])==38
        book=initial()
    else:
        old=audit(history);assert old['graph']==conf['parent']
        parent=sha(history/'seal.json');last=old['end'];book=readbook(history/'state.npz');tail=restore(history/'tail.npz')
    d.mkdir(parents=True,exist_ok=False)
    order=conf['months']
    prev=lock(d/'policy.json',dict(code=code(),rule=policy(),months=order,primary='issued',parent=parent,graph=pin,base=s['base']))
    for m in order:
        if tail is not None:
            assert tail['m']<=m
            if tail['m']<m:book.append(settle(tail,m));tail=None
        w=params(book,m);g=get(chain/(m+'.json'))
        a=current(chain,cache,m,book);k=a['key']
        lim=max(g['model'],g['maturity']);assert lim<start(m) and k[0]//64>last and len(k)==g['rows']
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
    issue(OUT/'ledger')
    export(OUT,CACHE)


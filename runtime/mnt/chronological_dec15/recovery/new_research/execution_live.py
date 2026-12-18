"""Sealed price response and optional historical magnitude calibration. No scoring here."""
import parity_live as upstream
import settled_dev as first,adjusted_dev as second
from tape import *
from synchronous_dev import read,save,restore,data,CACHE,DEPOT
from synchronous_core import emit as linear
from value_issue import dump,readbook
from span_live import compressed
OUT=Path('/tmp/dec15_execution_replay')
PIN='42151ece1e03f1b5bb32d22c614fe0eda49aa1a5e880c71474aa3d0ed80aaaf1'
INPUT=upstream.INPUT
def code():
    return {**upstream.code(),**{f:sha(ROOT/f) for f in ['condition_history.py','condition_history.json','settled_dev.py','settled_validation.json','adjusted_dev.py','adjusted_validation.json','execution_live.py','execution_extend.py','liquidity.py']}}
def choose(mod,name,parent):
    a=get(ROOT/(name+'_validation.json'))
    assert a['code']==sha(ROOT/(name+'_dev.py')) and a['source']==sha(ROOT/'synchronous_history.json') and a['core']==sha(ROOT/'synchronous_validation.json') and a['prior']==sha(ROOT/parent) and a['archive']==sha(ROOT/'condition_history.json')
    assert a['grid']==[list(v) for v in mod.GRID] and a['rows']==6214577
    x,y=a['scores']['2016'],a['scores']['2017']
    allowed=[j for j in range(len(mod.GRID)) if min(x['halves'][j],y['segments'][j],y['omit'][j])>0]
    assert allowed==a['eligible']
    j=max(allowed,key=lambda j:y['segments'][j]) if allowed else None
    assert j==a['winner']
    return list(mod.GRID[j]) if j is not None else None
def policy():
    one=choose(first,'settled','parity_validation.json')
    assert one==['state',0,.3,'endpoint']
    return [one,choose(second,'adjusted','settled_validation.json')]
def params(book,m):
    rules=policy()
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    g=sum(q['gram'] for q in book)
    assert g.shape==(109,109)
    w=np.linalg.solve(g[:108,:108]+.3*np.diag(np.maximum(g.diagonal()[:108],1.e-16)),g[:108,108])
    extra=np.zeros(12)
    if rules[1] is not None:
        extra=second.fit([dict(m=q['m'],last=q['last'],gram=q['scale']) for q in book],m,[rules[1]])[:,0]
    assert np.isfinite(w).all() and np.isfinite(extra).all()
    return np.r_[w,extra]
def initial():
    dev=get(ROOT/'settled_validation.json');cal=get(ROOT/'adjusted_validation.json');book=[]
    assert list(dev['files'])==list(cal['files'])
    for m,h in dev['files'].items():
        if m<'2017-01':continue
        assert m<'2018-01'
        if len(book)>=2:
            w=params(book,m)
            for v,model,actual in [(dev,first,w[:108]),(cal,second,w[108:])]:
                if v['winner'] is None:assert not actual.any();continue
                orig=read(model.TRIAL/(m+'-issued.npz'),v['folds'][m])['w'][:,v['winner']]
                np.testing.assert_allclose(actual,orig[:len(actual)],rtol=1.e-12,atol=1.e-13)
                assert not orig[len(actual):].any()
        r=read(first.TRIAL/(m+'.npz'),h);s=read(second.TRIAL/(m+'.npz'),cal['files'][m])
        assert r['m']==s['m']==m and r['last']==s['last']
        ix=list(range(108))+[first.D]
        book.append(dict(m=m,last=r['last'],gram=r['gram'][np.ix_(ix,ix)],scale=s['gram']))
    assert len(book)==12
    return book
def design(k,p,u,age,micro,w):
    # The selected price block contains exactly the first 108 columns. No GRU or prior correction is refit.
    blank=np.empty((len(k),0),'f4')
    x=first.design(k,p,p,u,age,micro,blank)[:,:108].copy()
    corrected=linear(p,x,w[:108])
    z=second.design(k,corrected,p,u,age,micro,blank)
    a=np.column_stack((x,z))
    assert a.shape==(len(k),120) and np.isfinite(a).all()
    return a
def emit(p,x,w):
    return linear(linear(p,x[:,:108],w[:108]),x[:,108:],w[108:])
def current(chain,cache,m,book,source=INPUT,liq=DEPOT):
    g=get(chain/(m+'.json'));a=read(chain/(m+'.npz'),g['lock']);k=a['key'];p=a['prediction']
    ready=get(source/'ready.json')
    assert ready['cut']<start(m) and ready['cache']==sha(cache/'catalog.json')
    assert get(chain/'policy.json')['source']==sha(source/'ready.json')
    z=data(cache,liq,m);n=len(k);np.testing.assert_array_equal(z['k'][-n:],k)
    x=design(k,p,z['lq'][-n:],z['h'][-n:,22],z['micro'][-n:],params(book,m))
    return dict(key=k,close=z['c'][-n:],x=x,p=p)
def settle(t,m):
    assert t['m']<m and t['key'][-1]//64<start(m)
    x=t['x'];p=t['p'];y,end=truth(t['key'],t['close']);ok=np.isfinite(y)
    assert end.max()<start(m) and (end[ok]>t['key'][ok]//64).all()
    a=np.column_stack((x[ok,:108],y[ok].astype(float)-p[ok])).astype(float)
    mid=linear(p,x[:,:108],t['w'][:108])
    q=second.observe(t['m'],t['key'],t['close'],mid,x[:,108:],start(m))
    return dict(m=t['m'],last=int(end.max()),gram=a.T@a,scale=q['gram'])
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







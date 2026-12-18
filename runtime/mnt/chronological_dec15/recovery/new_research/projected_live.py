"""History-only decision and locked monthly calibration. No information from a later month."""
import markout_live as upstream
from tape import *
from synchronous_dev import read,save,restore,CACHE,DEPOT
from signals import verify_cache
from synchronous_core import emit
from value_issue import dump,readbook
from span_live import compressed
from independent_sum import independent
from projected_choose import choose,CANDIDATES
import projected_dev as dev
OUT=Path('/tmp/dec16_projected_replay')
PIN='698154457ef0f77d00b05920ba353d9a0c55704f223de15ad5a028cb4eb075b1'
INPUT=upstream.INPUT
EXTRA=upstream.EXTRA
selection=get(ROOT/'projected_selection.json')
assert selection==choose()
name=selection['chosen']['name']
choice=get(ROOT/(name+'_validation.json'))
selected=choice['grid'][choice['winner']]
INDEX=list(dev.GROUPS[selected[0]])
N=len(INDEX)
def code():
    files=['projected_'+i for i in ['live.py','extend.py','preflight.py','preflight.json']]
    files+=['innovation_dev.py','independent_sum.py','projected_choose.py','projected_selection.json','layers_source.py','layers_archive.json','markout_history.py','markout_history.json']
    files+=[k+v for k in CANDIDATES for v in ['_dev.py','_validation.json']]
    return {**upstream.code(),**{f:sha(ROOT/f) for f in files}}
def policy():
    assert choice['grid']==[list(q) for q in dev.GRID] and selected==selection['chosen']['rule']
    return selected
def params(book,m):
    _,window,penalty,horizon,discount=policy();assert horizon==1
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    g=sum(q['gram'] for q in book[-window:]);assert g.shape==(N,N+2)
    w=np.linalg.solve(g[:N,:N]+penalty*np.diag(g[:,N+1].clip(1.e-16)),g[:N,N])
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
        r['gram']=reduce_stats(r['gram'])
        book.append(r)
    assert len(book)==12
    return book
assert name=='projected' and selected==['all',0,.3,1,.5] and N==144
def reduce_stats(g):
    assert g.shape==(N,4*N+3)
    return np.column_stack([g[:,:N]-.5*g[:,N:2*N],g[:,4*N],g[:,:N].diagonal()])
def transform(k,c,p,u):
    assert (np.diff(k)>0).all() and np.isfinite(p).all()
    return dev.design(k,c,p,u)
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
    # The next record is used for training after the entire month has closed.
    k=t['key'];c=t['close'];p=t['p'];x=t['x']
    y,e=truth(k,c);ok=np.isfinite(y)
    assert (e[ok]>k[ok]//64).all() and e.max()<start(m)
    order=np.argsort(k%64,kind='stable');row=np.flatnonzero(ok);dest=order[np.argsort(order)[row]+1]
    assert (k[dest]%64==k[row]%64).all() and (k[dest]>k[row]).all() and (k[dest]//64<=e[row]).all()
    valid=np.isfinite(c[dest])&(c[dest]>0)
    ratio=np.where(valid,c[dest].astype(float)/c[row],0.)
    observed=np.where(valid,ratio*(1.+p[dest].astype(float))-1.,y[row])-p[row]
    a=x[row].astype(float);b=x[dest].astype(float)*ratio[:,None]
    g=a.T@a;gram=np.column_stack([g-.5*(a.T@b),a.T@observed,g.diagonal()])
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
    assert get(ROOT/'projected_preflight.json')['source']==sha(Path(__file__))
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

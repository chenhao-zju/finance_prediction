"""History-only decision and locked monthly calibration. No information from a later month."""
import barrevision_live as upstream
from tape import *
PATHS=upstream.PATHS
from synchronous_dev import read,save,restore,CACHE,DEPOT
from signals import verify_cache
from synchronous_core import emit
from value_issue import dump,readbook
from span_live import compressed
from independent_sum import independent
import leadgap_dev as dev
OUT=Path('/tmp/dec16_timinglead_replay')
PIN='6aa9d94d66069b0c46c4f8bcf064feaa690b690e6e77e10ffd2bc2a1efd55aa7'
INPUT=upstream.INPUT
EXTRA=upstream.EXTRA
choice=get(ROOT/'leadgap_validation.json')
INDEX=list(dev.GROUPS['direct_1_average']);N=len(INDEX)
def code():
    files=['timinglead_'+i for i in ['live.py','extend.py','preflight.py','preflight.json','audit.py','audit.json','initial.npz']]
    files+=['leadgap_dev.py','leadgap_validation.json','timinglead_decide.py','timinglead_decision.json','afterbar_review.py','leadmark_dev.py','leadmark_validation.json']+list(choice['modules'])+['tickcells_dev.py','barrevision_history.py','barrevision_history.json']
    return {**upstream.code(),**{f:sha(ROOT/f) for f in files}}
def policy():
    assert choice['code']==sha(ROOT/'leadgap_dev.py') and choice['archive']==sha(ROOT/'barrevision_history.json')
    assert all(sha(ROOT/n)==v for n,v in choice['modules'].items())
    assert choice['approved']==[160] and N==6 and INDEX==list(range(12,18))
    approved=get(ROOT/'timinglead_decision.json')
    assert approved['script']==sha(ROOT/'timinglead_decide.py') and approved['validator']==sha(ROOT/'afterbar_review.py')
    assert approved['family']=='leadgap' and approved['choice']==160 and approved['rule']==list(dev.GRID[160])
    for name,b in approved['evidence'].items():assert b['hash']==sha(ROOT/(name+'_validation.json'))
    entry=choice['report']['2017']['tested']['160']
    assert entry['rule']==list(dev.GRID[160])==['direct_1_average',0,3.,'mix',0]
    assert entry['min_omit']>0 and entry['min_period']>0 and entry['interval'][0]>0 and entry['wins']>=6 and entry['total']>=dev.LEVEL
    proof=get(ROOT/'timinglead_audit.json')
    assert proof['code']==sha(ROOT/'timinglead_audit.py') and proof['source']==sha(ROOT/'timinglead_source.py')==approved['transform']
    assert len(proof['proof'])==8 and proof['archive']==sha(ROOT/'barrevision_history.json')
    assert all(h['last']<h['first'] and max(h['largest'])<1.e-8 for h in proof['proof'].values())
    return entry['rule']
def params(book,m):
    _,window,r,_,_=policy()
    assert len(book)>=2 and all(q['m']<m and q['last']<start(m) for q in book)
    g=sum(q['gram'] for q in book[-window:]);assert g.shape==(N,N+1)
    a=g[:,:N];w=np.linalg.solve(a+r*np.diag(a.diagonal().clip(1.e-16)),g[:,N])
    assert np.isfinite(w).all()
    return w
def initial():
    f=ROOT/'timinglead_initial.npz';assert sha(f)==get(ROOT/'timinglead_preflight.json')['init']
    book=readbook(f)
    assert [q['m'] for q in book]==['2017-%02d'%i for i in range(1,13)]
    return book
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
    paths=PATHS if paths is None else paths
    assert spec['lagnet']==sha(paths/'ready.json')
    new=dict(key=k,close=c,p=p,u=u[-n:,:31])
    if tail is not None:assert tail['m']==m and tail['key'][-1]//64<k[0]//64
    args=[new[f] if tail is None else np.concatenate((tail[f],new[f])) for f in ['key','close','p','u']]
    x=transform(*args,book,m)
    if tail is not None:np.testing.assert_array_equal(x[:-n],tail['x'])
    assert x[-n:].shape==(len(k),N) and np.isfinite(x).all()
    return dict(new,x=x[-n:].copy())
def transform(k,c,p,u,book,m):
    assert all(q['m']<m and max(q['last'],q['asof'])<start(m) for q in book)
    graph=dev.Timing([(q['m'],q['asof'],q['cov']) for q in book],m)
    return np.ascontiguousarray(dev.design(k,c,p,u,graph)[:,INDEX])
def settle(t,m):
    assert t['m']<m and t['key'][-1]//64<start(m)
    k=t['key'];c=t['close'];p=t['p'];x=t['x']
    ix,ys,_,last=dev.target(k,c,p,start(m))
    gram=dev.measure(k,x,ix,ys)[0][dev.DIFF.index(0)]
    gram=gram[:,list(range(N))+[N+dev.LABELS.index('mix')]]
    assert np.isfinite(gram).all()
    return dict(m=t['m'],last=last,gram=gram,asof=int(k[-1]//64),cov=dev.observe(k,c,p,t['u']))
def audit(d):
    s=get(d/'seal.json');conf=get(d/'policy.json');prev=sha(d/'policy.json')
    assert conf['code']==code() and conf['rule']==list(policy()) and s['graph']==conf['graph']
    for m in conf['months']:
        f=d/(m+'.json');q=get(f)
        assert q['m']==m and q['prev']==prev and max(q['maturity'],q['model'],q['covariance_cut'])<start(m)
        assert q['lock']==sha(d/(m+'.npz'))
        prev=sha(f)
    assert prev==s['last'] and q['end']==s['end']
    for v in ['state','tail']:assert sha(d/(v+'.npz'))==s[v]
    return s
def issue(d,chain=upstream.OUT/'ledger',cache=CACHE,history=None,source=INPUT,liq=DEPOT,extra=EXTRA,paths=None):
    assert get(ROOT/'timinglead_preflight.json')['source']==sha(Path(__file__))
    s=upstream.audit(chain);conf=get(chain/'policy.json');pin=sha(chain/'seal.json')
    ready=get(source/'ready.json')
    assert list(ready['files'])==conf['months'] and ready['tail']==sha(source/'parity.npz')
    assert get(chain/'policy.json')['source']==sha(source/'ready.json')
    assert ready['previous']==(None if history is None else get(history/'policy.json')['source'])
    v=get(extra/'ready.json')
    assert list(v['files'])==conf['months'] and v['tail']==sha(extra/'context.npz')
    assert v['previous']==(None if history is None else get(history/'policy.json')['extra'])
    paths=PATHS if paths is None else paths
    assert conf['lagnet']==sha(paths/'ready.json')
    net=get(paths/'ready.json')
    assert list(net['files'])==conf['months'] and net['tail']==sha(paths/'path_context.npz')
    assert net['previous']==(None if history is None else get(history/'policy.json')['lagnet'])
    assert all(net['cutoffs'][m]==24192900<start(m) for m in conf['months']) and net['source']==v['source']
    parent=None;tail=None;last=-1
    if history is None:
        assert pin==PIN and len(conf['months'])==38
        book=initial()
    else:
        old=audit(history);assert old['graph']==conf['parent']
        parent=sha(history/'seal.json');last=old['end'];book=readbook(history/'state.npz');tail=restore(history/'tail.npz')
    d.mkdir(parents=True,exist_ok=False)
    order=conf['months']
    prev=lock(d/'policy.json',dict(code=code(),rule=policy(),months=order,lagnet=sha(paths/'ready.json'),extra=sha(extra/'ready.json'),source=sha(source/'ready.json'),liquidity=sha(liq/'manifest.json'),primary='issued',parent=parent,graph=pin,base=s['base']))
    for m in order:
        if tail is not None:
            assert tail['m']<=m
            if tail['m']<m:book.append(settle(tail,m));tail=None
        w=params(book,m);g=get(chain/(m+'.json'))
        a=current(chain,cache,m,book,source,liq,extra,paths,tail);k=a['key']
        lim=max(g['model'],g['maturity'],ready['cut'],v['cutoffs'][m],net['cutoffs'][m]);assert lim<start(m) and k[0]//64>last and len(k)==g['rows']
        issued=predict(k,a['p'],a['x'],w);assert np.isfinite(issued).all()
        digest=compressed(d/(m+'.npz'),key=k,prediction=issued,w=w)
        last=int(k[-1]//64)
        prev=lock(d/(m+'.json'),dict(m=m,prev=prev,lock=digest,model=int(lim),maturity=int(max(q['last'] for q in book)),rows=len(k),
            previous=[q['m'] for q in book],covariance_cut=int(max(q['asof'] for q in book)),end=last,input=sha(chain/(m+'.json')),coeff=w.tolist(),features=hashlib.sha256(a['x'].tobytes()).hexdigest()))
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








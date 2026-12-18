"""History-only decision and locked monthly calibration. No information from a later month."""
import timinglead_live as upstream
from tape import *
from identity_run import INPUT as PATHS
from synchronous_dev import read,save,restore,CACHE,DEPOT
from signals import verify_cache
from synchronous_core import emit
from value_issue import dump,readbook
from span_live import compressed
from independent_sum import independent
import idunknown_dev as dev
OUT=Path('/tmp/dec16_identity_replay')
PIN='918eba16c61f8155e7e2e2b3c24599172270e2255c440ab0859d2202ee3fce11'
INPUT=upstream.INPUT
EXTRA=upstream.EXTRA
choice=get(ROOT/'idunknown_validation.json')
INDEX=list(dev.GROUPS['tight']);N=len(INDEX)
def code():
    files=['identity_'+i for i in ['live.py','extend.py','preflight.py','preflight.json','run.py','initial.npz']]
    files+=['idunknown_dev.py','idunknown_validation.json','identity_decide.py','identity_decision.json','afterlead_review.py','idshared_dev.py','idshared_validation.json','identity_audit.py','identity_audit.json','identity_controls.py']+list(choice['modules'])+['tickcells_dev.py','timinglead_history.py','timinglead_history.json']
    return {**upstream.code(),**{f:sha(ROOT/f) for f in files}}
def policy():
    assert choice['code']==sha(ROOT/'idunknown_dev.py') and choice['archive']==sha(ROOT/'timinglead_history.json')
    assert all(sha(ROOT/n)==v for n,v in choice['modules'].items())
    assert choice['approved']==[792,1173] and N==6 and INDEX==list(range(48,54))
    approved=get(ROOT/'identity_decision.json')
    assert approved['script']==sha(ROOT/'identity_decide.py') and approved['validator']==sha(ROOT/'afterlead_review.py')
    assert approved['family']=='idunknown' and approved['choice']==792 and approved['rule']==list(dev.GRID[792])
    for name,b in approved['evidence'].items():assert b['hash']==sha(ROOT/(name+'_validation.json'))
    entry=choice['report']['2017']['tested']['792']
    assert entry['rule']==list(dev.GRID[792])==['tight',0,3.,'late',0]
    assert entry['min_omit']>0 and entry['min_period']>0 and entry['interval'][0]>0 and entry['wins']>=6 and entry['total']>=dev.LEVEL
    proof=get(ROOT/'identity_audit.json')
    assert proof['code']==sha(ROOT/'identity_audit.py') and proof['source']==sha(ROOT/'identity_effect.py')==approved['transform']
    assert proof['archive']==sha(ROOT/'identity_archive.json') and choice['modules']['identity_core.py']==sha(ROOT/'identity_core.py')
    assert len(proof['proof'])==8 and all(v['cutoff']<v['first'] and max(v['error'])<1.e-8 for v in proof['proof'].values())
    assert proof['unknown']==19046 and proof['rows']==6214577
    return entry['rule']
def params(book,m):
    _,window,r,_,_=policy()
    assert len(book)>=2 and all(q['m']<m and q['last']<start(m) for q in book)
    g=sum(q['gram'] for q in book[-window:]);assert g.shape==(N,N+1)
    a=g[:,:N];w=np.linalg.solve(a+r*np.diag(a.diagonal().clip(1.e-16)),g[:,N])
    assert np.isfinite(w).all()
    return w
def initial():
    f=ROOT/'identity_initial.npz';assert sha(f)==get(ROOT/'identity_preflight.json')['init']
    book=readbook(f)
    assert [q['m'] for q in book]==['2017-%02d'%i for i in range(1,13)]
    return book
def predict(k,p,x,w):
    return emit(p,x,w)
def current(chain,cache,m,book,source=INPUT,liq=DEPOT,extra=EXTRA,paths=None,tail=None):
    g=get(chain/(m+'.json'));assert g['m']==m and max(g['model'],g['maturity'])<start(m)
    a=read(chain/(m+'.npz'),g['lock']);k=a['key'];p=a['prediction']
    spec=get(chain/'policy.json');assert spec['source']==sha(source/'ready.json') and spec['liquidity']==sha(liq/'manifest.json')
    assert spec['extra']==sha(extra/'ready.json') and 'lagnet' in spec
    cat,_=verify_cache(cache);man=get(liq/'manifest.json')
    assert man['script']==sha(ROOT/'liquidity.py') and man['cache']==sha(cache/'catalog.json')
    f=cache/(m+'.npz');l=liq/(m+'.npy')
    assert sha(f)==cat['files'][m]['sha'] and sha(l)==man['files'][m]
    u=np.load(l);n=len(k)
    with np.load(f) as z:
        assert len(u)==len(z['k']);np.testing.assert_array_equal(z['k'][-n:],k)
        c=z['c'][-n:]
    paths=PATHS if paths is None else paths
    b=get(paths/'ready.json')
    assert b['cache']==sha(cache/'catalog.json') and b['cutoffs'][m]<start(m)
    assert b['script']==sha(ROOT/'identity_run.py') and b['selection']==sha(ROOT/'identity_decision.json')
    a=read(paths/(m+'.npz'),b['files'][m])
    np.testing.assert_array_equal(a['key'],k)
    assert a['a'].shape==(n,12) and b['evidence']==sha(ROOT/'identity_archive.json')
    new=dict(key=k,close=c,p=p,u=u[-n:,:31],env=a['a'])
    if tail is not None:assert tail['m']==m and tail['key'][-1]//64<k[0]//64
    args=[new[f] if tail is None else np.concatenate((tail[f],new[f])) for f in ['key','close','p','u','env']]
    x=dev.design(*args)[:,INDEX].copy()
    if tail is not None:np.testing.assert_array_equal(x[:-n],tail['x'])
    assert x[-n:].shape==(len(k),N) and np.isfinite(x).all()
    return dict(new,x=x[-n:].copy())
def settle(t,m):
    assert t['m']<m and t['key'][-1]//64<start(m)
    k=t['key'];c=t['close'];p=t['p'];x=t['x']
    ix,ys,_,last=dev.target(k,c,p,start(m))
    gram=dev.measure(k,x,ix,ys)[0][dev.DIFF.index(0)]
    gram=gram[:,list(range(N))+[N+dev.LABELS.index('late')]]
    assert np.isfinite(gram).all()
    return dict(m=t['m'],last=last,gram=gram)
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
    assert get(ROOT/'identity_preflight.json')['source']==sha(Path(__file__))
    s=upstream.audit(chain);conf=get(chain/'policy.json');pin=sha(chain/'seal.json')
    ready=get(source/'ready.json')
    assert list(ready['files'])==conf['months'] and ready['tail']==sha(source/'parity.npz')
    assert get(chain/'policy.json')['source']==sha(source/'ready.json')
    assert ready['previous']==(None if history is None else get(history/'policy.json')['source'])
    v=get(extra/'ready.json')
    assert list(v['files'])==conf['months'] and v['tail']==sha(extra/'context.npz')
    assert v['previous']==(None if history is None else get(history/'policy.json')['extra'])
    paths=PATHS if paths is None else paths
    net=get(paths/'ready.json')
    assert list(net['files'])==conf['months'] and net['tail']==sha(paths/'path_context.npz')
    assert net['previous']==(None if history is None else get(history/'policy.json')['idnet'])
    assert all(net['cutoffs'][m]==24718500<start(m) for m in conf['months']) and net['source']==v['source']
    assert conf['lagnet'] is not None
    parent=None;tail=None;last=-1
    if history is None:
        assert pin==PIN and len(conf['months'])==38
        book=initial()
    else:
        old=audit(history);assert old['graph']==conf['parent']
        parent=sha(history/'seal.json');last=old['end'];book=readbook(history/'state.npz');tail=restore(history/'tail.npz')
    d.mkdir(parents=True,exist_ok=False)
    order=conf['months']
    prev=lock(d/'policy.json',dict(code=code(),rule=policy(),months=order,lagnet=conf['lagnet'],idnet=sha(paths/'ready.json'),extra=sha(extra/'ready.json'),source=sha(source/'ready.json'),liquidity=sha(liq/'manifest.json'),primary='issued',parent=parent,graph=pin,base=s['base']))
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








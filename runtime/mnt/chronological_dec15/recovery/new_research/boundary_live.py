"""History-only decision and locked monthly calibration. No information from a later month."""
import projected_live as upstream
from tape import *
from synchronous_dev import read,save,restore,CACHE,DEPOT
from signals import verify_cache
from synchronous_core import emit
from value_issue import dump,readbook
from span_live import compressed
from independent_sum import independent
from boundary_choose import choose,CANDIDATES
import hierarchy_dev as dev
OUT=Path('/tmp/dec16_boundary_replay')
PIN='ba1da33763f0084a356cb1d2db4534060e0d9fb5111c752899ba209cef8eeea2'
INPUT=upstream.INPUT
EXTRA=upstream.EXTRA
selection=get(ROOT/'boundary_selection.json')
assert selection==choose()
name=selection['chosen']['name']
choice=get(ROOT/(name+'_validation.json'))
selected=choice['grid'][choice['winner']]
INDEX=list(dev.GROUPS[selected[0]])
N=len(INDEX)
def code():
    files=['boundary_'+i for i in ['live.py','extend.py','preflight.py','preflight.json']]
    files+=['innovation_dev.py','independent_sum.py','boundary_choose.py','boundary_selection.json','layers_source.py','layers_archive.json','projected_history.py','projected_history.json']
    files+=[k+v for k in CANDIDATES for v in ['_dev.py','_validation.json']]
    return {**upstream.code(),**{f:sha(ROOT/f) for f in files}}
def policy():
    assert choice['grid']==[list(q) for q in dev.GRID] and selected==selection['chosen']['rule']
    return selected
def params(book,m):
    _,window,penalty,target,local=policy();assert target=='adjusted'
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    g=sum(q['gram'] for q in book[-window:]);assert g.shape==(51,N,N+1)
    a=g[:,:,:N];b=g[:,:,N];pooled=a.sum(0);scale=pooled.diagonal().clip(1.e-16)
    common=np.linalg.solve(pooled+penalty*np.diag(scale),b.sum(0))
    used=int(np.any(a!=0,axis=(1,2)).sum());assert used>0
    update=np.linalg.solve(a+local*np.diag(scale/used)[None,:,:],(b-a@common)[:,:,None])[:,:,0]
    w=common[None,:]+update
    assert np.isfinite(w).all()
    return w
def initial():
    a=choice;j=a['winner'];book=[]
    for m,h in a['files'].items():
        if m<'2017-01':continue
        assert m<'2018-01'
        if len(book)>=2:
            w=params(book,m);orig=read(dev.TRIAL/(m+'-issued.npz'),a['folds'][m])['w'][:,:,j]
            np.testing.assert_allclose(w,orig[:,INDEX],rtol=1.e-10,atol=1.e-12)
            assert not np.delete(orig,INDEX,axis=1).any()
        r=read(dev.TRIAL/(m+'.npz'),h);assert r['m']==m
        r['gram']=reduce_stats(r['gram'])
        book.append(r)
    assert len(book)==12
    return book
assert name=='hierarchy' and selected==['quote',0,.3,'adjusted',.3] and N==10
def reduce_stats(g):
    return g[:,INDEX,:][:,:,INDEX+[dev.D+dev.TARGETS.index(selected[3])]]
def transform(k,c,p,u):
    assert (np.diff(k)>0).all() and np.isfinite(p).all() and len(c)==len(k)
    order=(k%64).argsort(kind='stable')
    prev=np.empty_like(order);prev[order]=np.r_[order[0],order[:-1]]
    good=np.isfinite(c)&(c>0)
    phase=(k//64-360)//720
    valid=good&good[prev]&(k%64==k[prev]%64)&(phase==phase[prev])
    v=np.log(np.where(good,c,1.).astype(float));r=np.where(valid,v-v[prev],0.)
    tick=u[:,0].astype(float).clip(.000002,.004)
    gap=u[:,1].astype(float);z=p.astype(float)
    traded=u[:,15]>0;narrow=(u[:,3].astype(float)<tick*1.5)&traded
    flow=np.tanh(u[:,18].astype(float))
    return np.column_stack([z*narrow,gap*narrow,z*flow,gap*flow,r*flow,
        tick*u[:,29],tick*np.sign(z),z*traded,tick*np.tanh(z/tick),tick*np.sign(gap)*traded]).clip(-.02,.02).astype('f4')
def predict(k,p,x,w):
    return (p.astype(float)+np.einsum('ij,ij->i',x.astype(float),w[k%64])).astype('f4')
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
    k=t['key'];c=t['close'];p=t['p'];x=t['x']
    y,e=truth(k,c);ok=np.isfinite(y)
    assert (e[ok]>k[ok]//64).all() and e.max()<start(m)
    gram=np.zeros((51,N,N+1))
    for sid in range(51):
        rows=np.flatnonzero(k%64==sid);j=np.flatnonzero(ok[rows])
        if not len(j):continue
        a=rows[j];b=rows[j+1];assert np.array_equal(k[rows[j+30]]//64,e[a])
        assert (k[b]//64<=e[a]).all()
        r=c[b].astype(float)/c[a]*(1.+p[b].astype(float))-1.
        residual=np.where(np.isfinite(c[b])&(c[b]>0),r,y[a])-p[a]
        z=x[a].astype(float);gram[sid]=np.column_stack([z.T@z,z.T@residual])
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
    assert get(ROOT/'boundary_preflight.json')['source']==sha(Path(__file__))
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

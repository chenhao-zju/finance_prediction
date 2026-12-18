"""Frozen group of auction networks calibrated on the 2017 preselected session readout."""
from session_live import *
import session_live as base,session_fixed as fixed,auction_dev as ld,auction_source as ls
OUT=Path('/tmp/dec15_auction_replay')
def code():
    return {**base.code(),**{f:sha(ROOT/f) for f in ['session_fixed.py','auction_archive.py','auction_source.py','auction_evidence.json','auction_dev.py','auction_validation.json','auction_live.py','auction_checked.py','auction_alignment.py','auction_alignment.json']}}
def policy():
    a=get(ROOT/'auction_validation.json')
    assert a['code']==sha(ROOT/'auction_dev.py') and a['source']==sha(ROOT/'auction_evidence.json')
    assert a['grid']==[list(v) for v in ld.MODES]
    s=np.array(a['scores']);delta=s[:,:,3:]-s[:,:,:3].max(2,keepdims=True)
    allowed=np.flatnonzero((delta>0).all((0,1))).tolist()
    assert allowed==a['eligible'] and len(allowed)>0
    robust=[j for j in allowed if a['deletion'][j]>0]
    assert robust==a['robust'] and robust
    winner=max(robust,key=lambda j:float(delta[:2,:,j].min()))
    assert winner==a['winner']
    return ld.MODES[winner]
def params(book,m):
    return ld.fitweights(book,m,[policy()])[:,0]
def initial():
    dev=get(ROOT/'auction_validation.json')
    book=[];j=ld.MODES.index(policy())
    for m,h in dev['files'].items():
        assert m<'2018-01'
        if len(book)>=2:
            w=params(book,m);orig=retrieve(ld.STORE/(m+'-issue.npz'),dev['folds'][m])['w']
            np.testing.assert_array_equal(w,orig[:,j])
        r=retrieve(ld.STORE/(m+'.npz'),h);assert r['m']==m;book.append(r)
    assert len(book)==12
    return book
def inputs(fold,chain):
    r=get(fold/'receipt.json')
    assert r['code']==sha(ROOT/'session_fixed.py') and r['seal']==sha(chain/'seal.json')
    assert sha(fold/'predictions.npz')==r['archive_sha']
    assert r['rule']==list(base.options()[0][base.options()[1]])
    with np.load(fold/'predictions.npz') as f:
        k=f['timestamp_minute'].astype('i8')*64+f['symbol_id'];p=f['prediction']
    assert np.all(np.diff(k)>0) and np.isfinite(p).all()
    return k,p,r
def current(source,cache,liq,nets,m,K,P,r):
    a=get(source/'ready.json')
    assert a['script']==sha(ROOT/'auction_source.py') and a['market']==sha(cache/'catalog.json')
    assert a['archive']==sha(ROOT/'auction_evidence.json')
    row=retrieve(source/(m+'.npz'),a['files'][m])
    key,net,cut=network(nets,cache,m)
    z=data(cache,liq,m);n=len(key);i,j=K.searchsorted([start(m)*64,start(str(np.datetime64(m)+1))*64])
    np.testing.assert_array_equal(K[i:j],key);np.testing.assert_array_equal(row['key'],key)
    np.testing.assert_array_equal(z['k'][-n:],key)
    p=P[i:j];assert hashlib.sha256(p.tobytes()).hexdigest()==r['months'][m]['forecast']
    u=ld.design({f:z[f][-n:] for f in ['lq','micro','h']},row['p'],net)
    return dict(key=key,close=z['c'][-n:],x=u,p=p),max(cut,a['cut'])
def observe(t,m):
    assert t['m']<m
    return ld.settle(t['m'],t['key'],t['close'],t['x'],t['p'],start(m))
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
def issue(d,chain=base.OUT/'ledger',fold=fixed.ARCHIVE,source=ls.DEST,cache=CACHE,liq=DEPOT,nets=FROZEN,history=None):
    s=base.audit(chain);conf=get(chain/'policy.json');pin=sha(chain/'seal.json')
    K,P,r=inputs(fold,chain);ready=get(source/'ready.json')
    assert ready['rows']==len(K) and conf['frozen']==sha(nets/'manifest.json')
    parent=None;tail=None;last=-1
    if history is None:
        assert pin==fixed.PINNED and len(conf['months'])==38 and r['mode']=='historical'
        book=initial()
    else:
        old=audit(history);assert old['graph']==conf['parent']
        parent=sha(history/'seal.json');last=old['end'];book=readbook(history/'state.npz');tail=restore(history/'tail.npz')
    if history is None:assert ready['stage']==get(ROOT/'auction_alignment.json')['stage']
    d.mkdir(parents=True,exist_ok=False)
    order=conf['months'];assert list(ready['files'])==order==list(r['months'])
    prev=lock(d/'policy.json',dict(code=code(),rule=policy(),months=order,primary='issued',parent=parent,graph=pin,base=s['base'],
                  fixed=sha(fold/'receipt.json'),source=sha(source/'ready.json')))
    for m in order:
        if tail is not None:
            assert tail['m']<=m
            if tail['m']<m:book.append(observe(tail,m));tail=None
        w=params(book,m);g=get(chain/(m+'.json'))
        a,cut=current(source,cache,liq,nets,m,K,P,r);k=a['key']
        lim=max(cut,g['model'],g['maturity']);assert lim<start(m) and k[0]//64>last
        assert len(k)==g['rows'] and r['months'][m]['source']==sha(chain/(m+'.json'))
        issued=predict(a['p'],a['x'],w);assert np.isfinite(issued).all()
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
if __name__=='__main__':issue(OUT/'ledger')


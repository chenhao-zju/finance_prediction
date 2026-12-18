"""Frozen network readout. Monthly records are exclusive writes, scoring lives separately."""
from span_dev import *
from functools import lru_cache
import transmit as tx
from value_issue import dump,readbook
OUT=ROOT/'span';BODY=Path('/tmp/dec15_raw_only')
GSEAL='2f58e6c9d10a4b7e522b4af439a37d96a82da5e66f06ce3214354d82df5eeb4c'
def code():
    return {**tx.code(),**{n:sha(ROOT/n) for n in ['sensitivities_dev.py','span_dev.py','span_validation.json','span_live.py']}}
def rule():
    r=get(ROOT/'span_validation.json')
    assert r['code']==sha(ROOT/'span_dev.py') and r['grid']==[list(v) for v in CHOICES]
    a=np.array(r['scores']);diff=a[:,:,1:]-a[:,:,:1]
    eligible=np.flatnonzero((diff>0).all((0,1))).tolist()
    assert eligible==r['eligible'] and {CHOICES[j][0] for j in eligible}=={'short'}
    best=max(eligible,key=lambda j:float(diff[:2,:,j].min()))
    assert r['selected']==[best]
    return CHOICES[best][1:]
def initial():
    r=get(ROOT/'span_validation.json')
    book=[]
    for m,h in r['files'].items():
        rec=retrieve(SPANDIR/(m+'.npz'),h);assert rec['m']==m and m<'2018-01'
        ix=[0,1,47,48]
        book.append(dict(m=m,last=rec['last'],gram=rec['gram'][np.ix_(ix,ix)]))
    assert len(book)==12
    for i,q in enumerate(book[2:],2):
        m=q['m'];w=params(book[:i],m)
        v=retrieve(SPANDIR/(m+'-issue.npz'),r['folds'][m])['w'][:,r['selected'][0]]
        np.testing.assert_array_equal(v[:2],w);assert (v[2:]==0).all()
    return book
def params(book,m):
    n,pen=rule()
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    return fit(sum(q['gram'] for q in book[-n:]),pen,1)
def inputs(body,cache):
    cat,_=verify_cache(cache);bars=get(body/'bars.json');parts=[]
    for j,name in enumerate(cat['names']):
        file=body/(name+'.npz')
        if not file.exists():continue
        assert bars['files'][name]['sha']==cat['raw'][name]['sha']
        with np.load(file) as f:
            key=f['k'];assert np.all(key%64==j)
            parts.append((key,f['x']))
    k,x=map(np.concatenate,zip(*parts));ix=k.argsort()
    assert x.shape==(len(k),37) and (np.diff(k[ix])>0).all()
    return k[ix],x[ix]
@lru_cache(maxsize=1)
def frozen():
    models,info=load_models(2017)
    assert info==get(ROOT/'span_validation.json')['models']
    return models,max(row['last'] for row in info.values())
def signal(K,X,m,nets,cache):
    i,j=K.searchsorted([start(m)*64,start(str(np.datetime64(m,'M')+1))*64])
    key,_,limit=network(nets,cache,m)
    np.testing.assert_array_equal(K[i:j],key)
    models,cut=frozen();assert cut<start(m)
    a,b,c,d=read(models,X[i:j]).T
    s=np.column_stack(((a+b)/2,(c+d)/2))
    assert s.shape==(len(key),2) and np.isfinite(s).all()
    return key,s,max(limit,cut)
def compressed(path,**items):
    with path.open('xb') as f:np.savez_compressed(f,**items)
    path.chmod(0o444);return sha(path)
def settle(t,m):
    assert t['m']<m
    y,ok,last=mature(t['key'],t['close'],start(m))
    return dict(m=t['m'],last=last,gram=products(t['s'],y,t['p'],ok))
def predict(p,s,w):
    return (p.astype(float)+s.astype(float)@w).astype('f4')
def audit(d):
    seal=get(d/'seal.json');spec=get(d/'policy.json');prev=sha(d/'policy.json')
    assert spec['code']==code() and seal['graph']==spec['graph']
    assert spec['rule']==list(rule()) and spec['primary']=='issued'
    for m in spec['months']:
        f=d/(m+'.json');q=get(f)
        assert q['prev']==prev and q['m']==m and max(q['maturity'],q['model'])<start(m)
        assert q['lock']==sha(d/(m+'.npz'))
        prev=sha(f)
    assert seal['last']==prev and seal['end']==q['end']
    for n in ('state','tail'):assert seal[n]==sha(d/(n+'.npz'))
    return seal
def issue(d,graph=tx.DEST/'ledger',controls=tx.COMPARE,cache=CACHE,body=BODY,nets=FROZEN,history=None):
    gs=tx.audit(graph);gpin=sha(graph/'seal.json');src=get(graph/'policy.json')
    assert src['catalog']==sha(cache/'catalog.json') and src['frozen']==sha(nets/'manifest.json')
    order=src['months'];parent=None;last=-1;tail=None
    assert src['columns'][5]=='dev_plus'
    if history is None:
        assert gpin==GSEAL and len(order)==38
        book=initial()
    else:
        old=audit(history);assert old['graph']==src['parent']
        parent=sha(history/'seal.json');last=old['end']
        book=readbook(history/'state.npz');tail=restore(history/'tail.npz')
    K,X=inputs(body,cache)
    d.mkdir(parents=True,exist_ok=False)
    prev=lock(d/'policy.json',dict(months=order,code=code(),graph=gpin,base=gs['base'],parent=parent,
        rule=rule(),primary='issued',bars=sha(body/'bars.json'),frozen=sha(nets/'manifest.json')))
    for m in order:
        if tail is not None:
            assert tail['m']<=m
            if tail['m']<m:book.append(settle(tail,m));tail=None
        w=params(book,m);g=get(graph/(m+'.json'))
        a=controls/(m+'.npz');assert sha(a)==g['diagnostics']
        with np.load(a) as b:p=b['diag'][:,5].copy()
        key,s,cut=signal(K,X,m,nets,cache);z=load_month(cache,m);n=len(key)
        lim=max([cut]+[g[j] for j in ('model','graph','maturity')]);assert lim<start(m)
        with np.load(graph/(m+'.npz')) as b:np.testing.assert_array_equal(key,b['key'])
        np.testing.assert_array_equal(key,z['k'][-n:])
        assert key[0]//64>last and n==g['rows']==len(p)
        pred=predict(p,s,w)
        assert np.isfinite(pred).all()
        digest=compressed(d/(m+'.npz'),key=key,prediction=pred,w=w)
        last=int(key[-1]//64)
        prev=lock(d/(m+'.json'),dict(m=m,prev=prev,lock=digest,end=last,rows=n,
            previous=[q['m'] for q in book],maturity=int(max(q['last'] for q in book)),model=int(lim),
            input=sha(graph/(m+'.json')),features=hashlib.sha256(s.tobytes()).hexdigest()))
        now=dict(key=key,close=z['c'][-n:],p=p,s=s)
        if tail is not None:
            np.testing.assert_array_equal(w,tail['w'])
            now={f:np.concatenate((tail[f],v)) for f,v in now.items()}
        tail=dict(now,m=m,w=w);print('locked',m,n,prev[:12],flush=True)
    boot=dump(d/'state.npz',book);end=save(d/'tail.npz',**tail)
    lock(d/'seal.json',dict(last=prev,graph=gpin,base=gs['base'],state=boot,tail=end,end=last))
    audit(d);print('sealed',sha(d/'seal.json'),flush=True)
if __name__=='__main__':issue(OUT/'ledger')

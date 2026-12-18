"""Frozen historical windows on the full, monthly issued graph. No test scoring here."""
import span_live as sl
from span_live import *
OUT=ROOT/'bridge'
def code():
    return {**sl.code(),**{f:sha(ROOT/f) for f in ('span/weight_audit.json','span_audit.py','bridge_live.py')}}
def options():
    aud=get(ROOT/'span/weight_audit.json')
    assert aud['script']==sha(ROOT/'span_audit.py') and aud['validation']==sha(ROOT/'span_validation.json')
    assert len(aud['training'])==4 and all(t['latest']<t['cut'] for t in aud['training'])
    assert len(aud['reproduced'])==4 and max(t['error'] for t in aud['reproduced'])<4.e-9
    chosen=sl.rule();r=get(ROOT/'span_validation.json')
    grid=[(-1,0.)]+[CHOICES[j][1:] for j in r['eligible']]
    return grid,grid.index(chosen)
def params(book,m):
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    grid,warm=options();w=np.zeros((2,len(grid)))
    for i,(n,r) in enumerate(grid[1:],1):
        w[:,i]=fit(sum(q['gram'] for q in book[-n:]),r,1)
    prior=[q for q in book if q['m']>='2018-01']
    vote=np.zeros(len(grid))
    if len(prior)<3:vote[warm]=1
    else:
        quarter=np.array([int(np.datetime64(q['m'],'M').astype(int))//3 for q in prior])
        x=np.stack([q['validation'] for q in prior])
        groups=[x.sum(0)]+[x[quarter!=u].sum(0) for u in np.unique(quarter) if (quarter!=u).sum()>=3]
        for g in groups:
            ic=g[:,0]/np.sqrt((g[:,1]*g[:,2]).clip(1.e-35))
            vote[ic.argmax()]+=1/len(groups)
    assert np.isclose(vote.sum(),1) and np.isfinite(w).all()
    return w,vote
def initial():
    rows=sl.initial();grid,warm=options()
    return [dict(q,validation=np.zeros((len(grid),3))) for q in rows]
def settle(t,m):
    assert t['m']<m
    y,ok,last=mature(t['key'],t['close'],start(m))
    g=products(t['s'],y,t['p'],ok)
    w=np.vstack([t['w'],np.zeros(t['w'].shape[1]),np.ones(t['w'].shape[1])])
    check=np.column_stack([w.T@g[:,2],(w*(g@w)).sum(0),np.full(w.shape[1],g[2,2])])
    return dict(m=t['m'],last=last,gram=g,validation=check)
def outputs(p,s,w,vote):
    _,warm=options()
    return np.column_stack([predict(p,s,w[:,warm]),predict(p,s,w@vote)])
def audit(d):
    seal=get(d/'seal.json');spec=get(d/'policy.json');prev=sha(d/'policy.json')
    assert spec['code']==code() and seal['graph']==spec['graph']
    assert spec['rule']==[list(x) for x in options()[0]] and spec['warm']==options()[1] and spec['primary']=='issued'
    for m in spec['months']:
        f=d/(m+'.json');q=get(f)
        assert q['prev']==prev and q['m']==m and max(q['maturity'],q['model'])<start(m)
        assert q['lock']==sha(d/(m+'.npz')) and abs(sum(q['votes'])-1)<1.e-10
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
        rule=options()[0],warm=options()[1],primary='issued',bars=sha(body/'bars.json'),frozen=sha(nets/'manifest.json')))
    for m in order:
        if tail is not None:
            assert tail['m']<=m
            if tail['m']<m:book.append(settle(tail,m));tail=None
        w,vote=params(book,m);g=get(graph/(m+'.json'))
        with np.load(graph/(m+'.npz')) as b:p=b['prediction']
        key,s,cut=signal(K,X,m,nets,cache);z=load_month(cache,m);n=len(key)
        lim=max([cut]+[g[j] for j in ('model','graph','maturity')]);assert lim<start(m)
        with np.load(graph/(m+'.npz')) as b:np.testing.assert_array_equal(key,b['key'])
        np.testing.assert_array_equal(key,z['k'][-n:])
        assert key[0]//64>last and n==g['rows']==len(p)
        fixed,pred=outputs(p,s,w,vote).T
        assert np.isfinite(pred).all()
        digest=compressed(d/(m+'.npz'),key=key,prediction=pred,w=w,vote=vote)
        last=int(key[-1]//64)
        prev=lock(d/(m+'.json'),dict(m=m,prev=prev,lock=digest,end=last,rows=n,
            previous=[q['m'] for q in book],maturity=int(max(q['last'] for q in book)),model=int(lim),
            votes=vote.tolist(),coeff=(w@vote).tolist(),input=sha(graph/(m+'.json')),features=hashlib.sha256(s.tobytes()).hexdigest()))
        now=dict(key=key,close=z['c'][-n:],p=p,s=s)
        if tail is not None:
            np.testing.assert_array_equal(w,tail['w']);np.testing.assert_array_equal(vote,tail['vote'])
            now={f:np.concatenate((tail[f],v)) for f,v in now.items()}
        tail=dict(now,m=m,w=w,vote=vote);print('locked',m,n,prev[:12],flush=True)
    boot=dump(d/'state.npz',book);end=save(d/'tail.npz',**tail)
    lock(d/'seal.json',dict(last=prev,graph=gpin,base=gs['base'],state=boot,tail=end,end=last))
    audit(d);print('sealed',sha(d/'seal.json'),flush=True)
if __name__=='__main__':issue(OUT/'ledger')

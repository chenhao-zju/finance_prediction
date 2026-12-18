"""Full causal upstream plus frozen opening and last-completed-session opinions."""
from bridge_live import *
import bridge_live as bl,session_dev as dev,session_source as ss
OUT=ROOT/'session'
PIN='506bb61a292ac8138304823ce28b9c7cd0277e58ed56cdf7c878731aa56a90d6'
def code():
    return {**bl.code(),**{f:sha(ROOT/f) for f in ('previous_session.py','previous_audit.json','session_source.py','session_dev.py','session_validation.json','session_live.py')}}
def options():
    a=get(ROOT/'previous_audit.json');r=get(ROOT/'session_validation.json')
    assert a['script']==sha(ROOT/'previous_session.py') and a['rows']==3133153
    assert r['source']==sha(ROOT/'previous_audit.json') and r['code']==sha(ROOT/'session_dev.py')
    assert r['grid']==[list(t) for t in dev.GRID]
    v=np.array(r['scores']);diff=v[:,:,2:]-v[:,:,:2].max(2,keepdims=True)
    good=np.flatnonzero((diff>0).all((0,1))).tolist()
    assert good==r['eligible'] and len(good)>0
    best=max(good,key=lambda j:float(diff[:2,:,j].min()))
    assert best in r['selected']
    return [('unchanged',0,0.)]+[dev.GRID[j] for j in good],1+good.index(best)
def initial():
    r=get(ROOT/'session_validation.json');grid,_=options()
    rows=[]
    for m,h in r['files'].items():
        assert m<'2018-01'
        rec=retrieve(dev.SESSION/(m+'.npz'),h);assert rec['m']==m
        if len(rows)>=2:
            w=dev.coeff(rows,m,grid[1:]);orig=retrieve(dev.SESSION/(m+'-issue.npz'),r['folds'][m])['w']
            np.testing.assert_array_equal(w,orig[:,r['eligible']])
        rows.append(dict(rec,validation=np.zeros((len(grid),3))))
    assert len(rows)==12
    return rows
def signal(source,m,nets,cache,liq):
    r=get(source/'ready.json')
    assert r['source']==sha(ROOT/'session_source.py') and r['evidence']==sha(ROOT/'previous_audit.json')
    assert r['market']==sha(cache/'catalog.json')
    k,net,cut=network(nets,cache,m);z=data(cache,liq,m)
    f=retrieve(source/(m+'.npz'),r['files'][m])
    np.testing.assert_array_equal(k,f['key']);np.testing.assert_array_equal(k,z['k'][-len(k):])
    sub={i:z[i][-len(k):] for i in ('micro','lq','h')}
    x=dev.basis(sub,f['p'],net[:,0])
    return k,x,max(cut,r['cutoff'])
def params(book,m):
    grid,warm=options()
    w=np.column_stack([np.zeros(45),dev.coeff(book,m,grid[1:])])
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
def settle(t,m):
    assert t['m']<m
    y,ok,last=mature(t['key'],t['close'],start(m))
    g=products(t['s'],y,t['p'],ok)
    w=np.vstack([t['w'],np.zeros(t['w'].shape[1]),np.ones(t['w'].shape[1])])
    check=np.column_stack([w.T@g[:,-2],(w*(g@w)).sum(0),np.full(w.shape[1],g[-2,-2])])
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
def issue(d,graph=bl.OUT/'ledger',source=ss.DATA,cache=CACHE,liq=DEPOT,nets=FROZEN,history=None):
    gs=bl.audit(graph);gpin=sha(graph/'seal.json');src=get(graph/'policy.json')
    assert src['bars']==get(source/'ready.json')['body'] and src['frozen']==sha(nets/'manifest.json')
    order=src['months'];parent=None;last=-1;tail=None
    assert get(source/'ready.json')['rows']>0
    if history is None:
        assert gpin==PIN and len(order)==38
        book=initial()
    else:
        old=audit(history);assert old['graph']==src['parent']
        parent=sha(history/'seal.json');last=old['end']
        book=readbook(history/'state.npz');tail=restore(history/'tail.npz')
    assert get(source/'ready.json')['market']==sha(cache/'catalog.json')
    d.mkdir(parents=True,exist_ok=False)
    prev=lock(d/'policy.json',dict(months=order,code=code(),graph=gpin,base=gs['base'],parent=parent,
        rule=options()[0],warm=options()[1],primary='issued',source=sha(source/'ready.json'),frozen=sha(nets/'manifest.json')))
    for m in order:
        if tail is not None:
            assert tail['m']<=m
            if tail['m']<m:book.append(settle(tail,m));tail=None
        w,vote=params(book,m);g=get(graph/(m+'.json'))
        with np.load(graph/(m+'.npz')) as b:p=b['prediction']
        key,s,cut=signal(source,m,nets,cache,liq);z=load_month(cache,m);n=len(key)
        lim=max([cut]+[g[j] for j in ('model','maturity')]);assert lim<start(m)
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

"""Precommit parameters, then issue a complete monthly chain. No retrospective evaluation."""
from shock_decision import *
import recovery
ANCHOR='041046ea30f48ad5ba4369da6c74eb2b92768cd1e054a5014289e8b0e1fa4d3d'
def code():
    return {n:sha(ROOT/n) for n in 'market.py contextual.py geometry.py tape.py signals.py impact.py impact_dev.json shock_signals.py shock_decision.py shock_issue.py'.split()}
def audit(out):
    spec=get(out/'policy.json');seal=get(out/'seal.json')
    assert spec['code']==code() and seal['base']==spec['base']
    prev=sha(out/'policy.json')
    for m in spec['months']:
        path=out/(m+'.json');q=get(path)
        assert q['m']==m and q['prev']==prev and max(q['maturity'],q['graph'],q['model'])<start(m)
        assert q['lock']==sha(out/(m+'.npz'))
        prev=sha(path)
    assert prev==seal['last'] and q['end']==seal['end']
    for f in ('dev','state','tail'): assert seal[f]==sha(out/(f+'.npz'))
    return seal
def readbook(out):
    d=restore(out)
    return [dict((n,a[i] if a[i].ndim else a[i].item()) for n,a in d.items()) for i in range(len(d['m']))]
def dump(out,book):
    if not book:return save(out,m=np.array([],dtype='U7'))
    return save(out,**{n:np.stack([q[n] for q in book]) for n in book[0]})
def devbook(work):
    w=work/'warm_shock';d=get(w/'warm.json')
    assert d['script']==sha(ROOT/'shock_signals.py') and d['impact']==sha(ROOT/'impact.py') and d['catalog']==sha(work/'catalog.json')
    book=[]
    for m,h in d['files'].items():
        f=w/(m+'.npz');assert sha(f)==h
        q=restore(f);assert q['m']==m and q['last']<start(str(np.datetime64(m,'M')+1))
        book.append(q)
    assert len(book)==24 and book[-1]['m']=='2017-12'
    return book
def prefix(z,x):
    k=z['k'];n=int((k//64).searchsorted(k[min(len(k)//2,20000)]//64,side='right'))
    partial=make({key:(a if key in ['g1','g2'] else a[:n]) for key,a in z.items()})
    for name in NAMES:np.testing.assert_allclose(x[name][:n],partial[name],rtol=1e-5,atol=1e-9)
    return n
def issue(work,base,out,history=None):
    catalog,ctx=verify_cache(work);recovery.audit(base)
    order=get(base/'policy.json')['months']
    parent=None;latest=-1;prior=[];tail=None
    if history is None:
        assert sha(base/'seal.json')==ANCHOR and len(order)==38 and order[0]=='2018-01'
        dev=devbook(work)
    else:
        old=audit(history);parent=sha(history/'seal.json');latest=old['end']
        assert get(base/'policy.json')['parent']==old['base']
        dev=readbook(history/'dev.npz');prior=readbook(history/'state.npz')
        tail=restore(history/'tail.npz')
    out.mkdir(parents=True,exist_ok=False)
    prev=lock(out/'policy.json',dict(code=code(),months=order,base=sha(base/'seal.json'),parent=parent,
        catalog=sha(work/'catalog.json'),context=sha(work/'context.json'),grid=GRID,signals=OPTIONS,
        columns=DIAG,primary='issued',validation='past and omit-one-quarter votes; first three months anchor'))
    cache=dump(out/'dev.npz',dev)
    held=None
    for m in order:
        if tail is not None:
            old=tail['m'];assert old<=m
            if old<m:
                if held is None:
                    z=load_month(work,old);np.testing.assert_array_equal(z['k'],tail['key'])
                    x=make(z)
                else:z,x=held
                prior.append(settle(old,z,x,tail['p'],tail['A'],tail['W'],start(m)))
                held=None;tail=None;del z,x
        book=dev+prior
        w=weights(book,m);W,vote=decide(prior,m)
        if tail is not None:
            np.testing.assert_array_equal(W,tail['W']);np.testing.assert_array_equal(vote,tail['vote'])
            for n in NAMES:np.testing.assert_array_equal(w[n],tail[n])
        card=get(base/(m+'.json'))
        bounds=dict(maturity=int(max(q['last'] for q in book)),graph=ctx['files'][m]['cut'],
                    model=max(card['training'],card['last'],card['graph_last']))
        assert max(bounds.values())<start(m)
        z=load_month(work,m);k=z['k']
        with np.load(base/(m+'.npz')) as b:key=b['key'];p=b['prediction']
        assert key[0]//64>latest and np.all(np.diff(k)>0)
        rows=len(key)
        if tail is not None:
            np.testing.assert_array_equal(k[:-rows],tail['key'])
            p=np.r_[tail['p'],p]
        np.testing.assert_array_equal(k[-rows:],key);assert len(p)==len(k)
        x=make(z);size=prefix(z,x)
        A=design(z,p,transform(x,w));assert A.shape==(len(k),DIM)
        if tail is not None:
            np.testing.assert_allclose(A[:-rows],tail['A'],rtol=1e-5,atol=1e-9)
            A[:-rows]=tail['A']
        pred=(A[-rows:].astype(float)@(W@vote)).astype('f4')
        np.testing.assert_array_equal(pred[:,0],p[-rows:]);assert np.isfinite(pred).all()
        digest=save(out/(m+'.npz'),key=key,prediction=pred[:,-1],diag=pred[:,:-1],W=W,vote=vote,**w)
        latest=int(key[-1]//64)
        prev=lock(out/(m+'.json'),dict(prev=prev,lock=digest,m=m,end=latest,rows=rows,prefix=size,
           previous=[q['m'] for q in prior],votes=vote[:,-1].tolist(),**bounds))
        print('locked',m,rows,prev[:12],flush=True)
        tail=dict(key=k,p=p,A=A,W=W,vote=vote,m=m,**w);held=(z,x)
    state=dump(out/'state.npz',prior);ts=save(out/'tail.npz',**tail)
    lock(out/'seal.json',dict(last=prev,state=state,dev=cache,tail=ts,end=latest,base=sha(base/'seal.json')))
    audit(out);print('sealed',sha(out/'seal.json'),flush=True)
if __name__=='__main__':issue(CACHE,BASE/'ledger',ROOT/'shock/ledger')


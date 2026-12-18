"""Precommit parameters, then issue a complete monthly chain. No retrospective evaluation."""
from value_plan import *
import issue_next,shock_issue
DIR=ROOT/"value"
import recovery
ANCHOR='041046ea30f48ad5ba4369da6c74eb2b92768cd1e054a5014289e8b0e1fa4d3d'
def code():
    return {n:sha(ROOT/n) for n in 'market.py contextual.py geometry.py tape.py signals.py liquidity.py horizons.py responses.py horizon_dev.py horizon_dev.json selection_links.json value_plan.py value_issue.py'.split()}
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
    w=DEV;d=get(w/'ready.json')
    assert d['script']==sha(ROOT/'horizons.py') and d['cache']==sha(DEPOT/'manifest.json') and sha(w/'ready.json')==get(ROOT/'horizon_dev.json')['history']
    book=[]
    for m,h in d['files'].items():
        f=w/(m+'.npz');assert sha(f)==h
        q=restore(f);assert q['m']==m and q['last']<start(str(np.datetime64(m,'M')+1))
        book.append(q)
    assert len(book)==36 and book[-1]['m']=='2017-12'
    return book
def prefix(z,x):
    k=z['k'];n=int((k//64).searchsorted(k[min(len(k)//2,20000)]//64,side='right'))
    partial=features({key:(a if key in ['g1','g2'] else a[:n]) for key,a in z.items()})
    for name in FIELDS:np.testing.assert_allclose(x[name][:n],partial[name],rtol=1e-5,atol=1e-9)
    return n
def issue(work,base,out,history=None,raw=DEPOT,frozen=FROZEN,flow=ROOT/'ledger',shock=ROOT/'shock/ledger'):
    upstream=[flow,shock]
    for mod,folder in zip([issue_next,shock_issue],upstream):
        assert mod.audit(folder)['base']==sha(base/'seal.json')
        assert get(folder/'policy.json')['months']==get(base/'policy.json')['months']
    parents=[sha(folder/'seal.json') for folder in upstream]
    catalog,ctx=verify_cache(work);recovery.audit(base)
    order=get(base/'policy.json')['months']
    parent=None;latest=-1;prior=[];tail=None
    if history is None:
        assert sha(base/'seal.json')==ANCHOR and len(order)==38 and order[0]=='2018-01'
        assert parents==['dbd7fd9f71e71680fd4f2cb257e97f8b39b1e06115770aeabd044c64d9732b57','25d4887113ae7b935feebac27c4f6bd89a01ac6f717a45fc25c8ceeb37aa4092']
        dev=devbook(work)
    else:
        old=audit(history);parent=sha(history/'seal.json');latest=old['end']
        assert get(base/'policy.json')['parent']==old['base']
        assert [get(f/'policy.json')['parent'] for f in upstream]==get(history/'policy.json')['upstream']
        dev=readbook(history/'dev.npz');prior=readbook(history/'state.npz')
        tail=restore(history/'tail.npz')
    out.mkdir(parents=True,exist_ok=False)
    prev=lock(out/'policy.json',dict(code=code(),months=order,base=sha(base/'seal.json'),parent=parent,
        catalog=sha(work/'catalog.json'),context=sha(work/'context.json'),grid=GRID,windows=LENGTHS,penalties=PENALTIES,targets=SHORTS,
        upstream=parents,raw=sha(raw/'manifest.json'),frozen=sha(frozen/'manifest.json'),
        columns=DIAG,primary='issued',validation='past and omit-one-quarter votes; first three months anchor'))
    cache=dump(out/'dev.npz',dev)
    held=None
    for m in order:
        if tail is not None:
            old=tail['m'];assert old<=m
            if old<m:
                if held is None:
                    z=data(work,raw,old);np.testing.assert_array_equal(z['k'],tail['key'])
                    x=features(z)
                else:z,x=held
                prior.append(settle(old,z,x,tail['A'],tail['W'],start(m)))
                held=None;tail=None;del z,x
        book=dev+prior
        w=coefficients(book,m);W,vote=plan(prior,m)
        if tail is not None:
            np.testing.assert_array_equal(W,tail['W']);np.testing.assert_array_equal(vote,tail['vote'])
            for n in FIELDS:np.testing.assert_array_equal(w[n],tail[n])
        card=get(base/(m+'.json'))
        nk,net,modelcut=network(frozen,work,m)
        cards=[get(f/(m+'.json')) for f in upstream]
        bounds=dict(maturity=int(max(q['last'] for q in book)),graph=ctx['files'][m]['cut'],
                    model=max([modelcut,card['training'],card['last'],card['graph_last']]+[v[k] for v in cards for k in ('maturity','model','graph')]))
        assert max(bounds.values())<start(m)
        z=data(work,raw,m);k=z['k']
        with np.load(base/(m+'.npz')) as b:key=b['key'];p=b['prediction']
        assert key[0]//64>latest and np.all(np.diff(k)>0)
        rows=len(key)
        np.testing.assert_array_equal(key,nk)
        parts=[p]
        for folder in upstream:
            with np.load(folder/(m+'.npz')) as f:
                np.testing.assert_array_equal(f['key'],key);parts.append(f['prediction'])
        p=np.column_stack(parts)
        if tail is not None:
            np.testing.assert_array_equal(k[:-rows],tail['key'])
            p=np.r_[tail['p'],p];net=np.r_[tail['net'],net]
        np.testing.assert_array_equal(k[-rows:],key);assert len(p)==len(k)
        x=features(z);size=prefix(z,x)
        A=stack(z,p,net,apply_weights(x,w));assert A.shape==(len(k),DIM)
        if tail is not None:
            np.testing.assert_allclose(A[:-rows],tail['A'],rtol=1e-5,atol=1e-9)
            A[:-rows]=tail['A']
        pred=(A[-rows:].astype(float)@(W@vote)).astype('f4')
        np.testing.assert_array_equal(pred[:,:3],p[-rows:]);assert np.isfinite(pred).all()
        digest=save(out/(m+'.npz'),key=key,prediction=pred[:,-1],diag=pred[:,:-1],W=W,vote=vote,**w)
        latest=int(key[-1]//64)
        prev=lock(out/(m+'.json'),dict(prev=prev,lock=digest,m=m,end=latest,rows=rows,prefix=size,
           previous=[q['m'] for q in prior],votes=vote[:,-1].tolist(),**bounds))
        print('locked',m,rows,prev[:12],flush=True)
        tail=dict(key=k,p=p,net=net,A=A,W=W,vote=vote,m=m,**w);held=(z,x)
    state=dump(out/'state.npz',prior);ts=save(out/'tail.npz',**tail)
    lock(out/'seal.json',dict(last=prev,state=state,dev=cache,tail=ts,end=latest,base=sha(base/'seal.json')))
    audit(out);print('sealed',sha(out/'seal.json'),flush=True)
if __name__=='__main__':issue(CACHE,BASE/'ledger',DIR/'ledger')


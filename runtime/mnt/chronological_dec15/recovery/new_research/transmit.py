"""Forward-only issuance of the paired development winners. Scores in a separate process."""
from speed_pair import *
from value_issue import readbook,dump
import recovery,issue_next,shock_issue,value_issue
DEST=ROOT/'transmission'
SOURCES=[BASE/'ledger',ROOT/'ledger',ROOT/'shock/ledger',ROOT/'value/ledger']
PINS=['041046ea30f48ad5ba4369da6c74eb2b92768cd1e054a5014289e8b0e1fa4d3d',
      'dbd7fd9f71e71680fd4f2cb257e97f8b39b1e06115770aeabd044c64d9732b57',
      '25d4887113ae7b935feebac27c4f6bd89a01ac6f717a45fc25c8ceeb37aa4092',
      '98e04942785b816e60147559fc8ccc988da3a325893cd818eba9729a790dbb93']
STAGES={'previous':list(range(4)),'reference':list(range(7)),'plus':list(range(4))+[7,8,9],
        'interactions':list(range(4))+[10,11,12],'joint':list(range(13)),'convex':list(range(13))}
MODELS=DIRECT+['dev_reference','dev_plus','dev_interactions']
PLANS=[(n,0,0.) for n in MODELS]+list(product(STAGES,[0,6,12],[.01,.1,1.,10.]))
OUTPUTS=MODELS+list(STAGES)+['issued']
PRIOR=np.r_[np.full(4,.25),np.zeros(9)]
def second(hist,m):
    assert all(q['m']<m and q['latest']<start(m) for q in hist)
    w=np.zeros((13,len(PLANS)));w[:,0:7]=np.eye(13)[:,[0,1,2,3,5,8,11]]
    w[:,7:]=PRIOR[:,None]
    if hist:
        terms={n:sum(q['outer'] for q in hist[-n:]) for n in (0,6,12)}
        for j,(label,n,r) in enumerate(PLANS[7:],7):
            g=terms[n];ids=STAGES[label];idx=ids+[13,14]
            if label=='convex':w[:,j]=simplex(g,PRIOR,r)
            else:w[ids,j]+=fit(g[np.ix_(idx,idx)],r,1)
    votes=np.zeros((len(PLANS),len(OUTPUTS)))
    votes[:7,:7]=np.eye(7)
    if len(hist)<3:
        votes[0,7:-1]=1;votes[5,-1]=1
    else:
        quarters=np.array([int(np.datetime64(q['m'],'M').astype(int))//3 for q in hist])
        scores=np.stack([q['validation'] for q in hist])
        views=[scores.sum(0)]+[scores[quarters!=l].sum(0) for l in np.unique(quarters) if (quarters!=l).sum()>=3]
        for v in views:
            ic=v[:,0]/np.sqrt(np.maximum(v[:,1]*v[:,2],1.e-35))
            for i,group in enumerate(OUTPUTS[7:],7):
                ok=np.array([group=='issued' or group==l for l,n,r in PLANS])
                votes[int(np.where(ok,ic,-np.inf).argmax()),i]+=1/len(views)
    np.testing.assert_allclose(votes.sum(0),1.)
    return w,votes
def code():
    return {n:sha(ROOT/n) for n in ('speed_graph.py speed_fit.py speed_policy.py speed_pair.py speed_guard.py speed_guard.json '
          'speed_validation.json speed_increment.json transmit.py market.py tape.py geometry.py contextual.py '
          'liquidity.py signals.py horizons.py horizon_dev.py responses.py value_issue.py issue_next.py shock_issue.py').split()}
def verify_prior(src):
    for folder,mod in zip(src,[recovery,issue_next,shock_issue,value_issue]):mod.audit(folder)
    refs=[sha(p/'seal.json') for p in src]
    assert all(get(p/'seal.json')['base']==refs[0] for p in src[1:])
    assert get(src[3]/'policy.json')['upstream']==refs[1:3]
    return refs
def audit(out):
    s=get(out/'seal.json');spec=get(out/'policy.json');prev=sha(out/'policy.json')
    assert spec['code']==code() and s['upstream']==spec['upstream']
    for m in spec['months']:
        f=out/(m+'.json');q=get(f)
        assert q['prev']==prev and q['m']==m and max(q['graph'],q['maturity'],q['model'])<start(m)
        assert sha(out/(m+'.npz'))==q['lock']
        prev=sha(f)
    assert s['last']==prev and s['end']==q['end']
    for n in ['graph','inner','paired','state','tail']:assert s[n]==sha(out/(n+'.npz'))
    return s
def rebuild(z,net,p,g,w,r,hw):
    raw=design_speed(z,g)
    X=np.column_stack([net[:,0],raw])
    b=multiply(X,w).astype('f4')
    h=apply_weights(features(z),hw)
    U=assemble(z,net,h,b)
    A=np.column_stack((p,(U.astype(float)@r).astype('f4')))
    return X,U,A
def settle_speed(m,z,X,U,A,W,cut):
    obs=graph_observe(z,m,cut)
    y,ok,last=mature(z['k'],z['c'],cut)
    inner=products(X,y,X[:,0],ok);pair=products(U,y,U[:,0],ok);outer=products(A,y,A[:,:4].mean(1),ok)
    valid=np.column_stack((W.T@outer[:-2,-2],(W*(outer[:-2,:-2]@W)).sum(0),np.full(W.shape[1],outer[-2,-2])))
    return dict(obs,latest=last,gram=inner,paired=pair,outer=outer,validation=valid,n=int(ok.sum()))
def init():
    evidence=get(ROOT/'speed_increment.json')
    assert evidence['program']==sha(ROOT/'speed_pair.py') and evidence['eligible']==['plus','interactions']
    assert min(evidence['gains']['plus'])>0 and min(evidence['gains']['interactions'])>0
    assert evidence['gains']['plus'][-1]>evidence['gains']['interactions'][-1]
    assert sha(GROOT/'ready.json')==get(ROOT/'speed_validation.json')['dev']
    graphs,inner=open_history()
    pairs=[retrieve(BATCH/(m+'-moments.npz'),h) for m,h in evidence['inputs'].items()]
    assert len(pairs)==21 and all(q['latest']<start('2018-01') for q in pairs)
    return graphs,inner,pairs
def plans(graphs,inner,pairs,hist,m):
    assert all(q['m']<m and q['latest']<start(m) for q in pairs+hist)
    return (prepare_graph(graphs+hist,m),issue_weights(inner+hist,m),
          ridge([q['gram'] for q in pairs]+[q['paired'] for q in hist]),*second(hist,m))
def issue(out,cache=CACHE,raw=DEPOT,frozen=FROZEN,src=SOURCES,history=None,diagnostic=None):
    cat,ctx=verify_cache(cache);pins=verify_prior(src);order=get(src[0]/'policy.json')['months']
    assert all(get(v/'policy.json')['months']==order for v in src)
    parent=None;last=-1;hist=[];tail=None;held=None
    if history is None:
        assert pins==PINS and len(order)==38 and order[0]=='2018-01'
        graphs,inner,pairs=init()
    else:
        old=audit(history);parent=sha(history/'seal.json');last=old['end']
        assert old['upstream']==[get(v/'policy.json')['parent'] for v in src]
        graphs,inner,pairs,hist=[readbook(history/(f+'.npz')) for f in ('graph','inner','paired','state')]
        tail=restore(history/'tail.npz')
    out.mkdir(parents=True,exist_ok=False)
    if diagnostic is not None:diagnostic.mkdir(exist_ok=False)
    prev=lock(out/'policy.json',dict(months=order,code=code(),upstream=pins,parent=parent,base=pins[0],grid=PLANS,
          columns=OUTPUTS,primary='issued',first_three='dev_plus',catalog=sha(cache/'catalog.json'),context=sha(cache/'context.json'),
          raw=sha(raw/'manifest.json'),frozen=sha(frozen/'manifest.json')))
    stores={n:dump(out/(n+'.npz'),b) for n,b in [('graph',graphs),('inner',inner),('paired',pairs)]}
    for m in order:
        if tail is not None:
            old=tail['m'];assert old<=m
            if old<m:
                if held is None:
                    z=data(cache,raw,old);np.testing.assert_array_equal(z['k'],tail['key'])
                    X,U,A=rebuild(z,tail['net'],tail['p'],tail['g'],tail['w'],tail['r'],{n:tail[n] for n in FIELDS})
                    np.testing.assert_array_equal(A,tail['A'])
                else:z,X,U,A=held
                hist.append(settle_speed(old,z,X,U,A,tail['W'],start(m)))
                del z,X,U,A
                tail=None;held=None
        g,w,r,W,vote=plans(graphs,inner,pairs,hist,m)
        if tail is not None:
            for n,a in zip(['g','w','r','W','vote'],[g,w,r,W,vote]):np.testing.assert_array_equal(tail[n],a)
        nk,net,cut=network(frozen,cache,m)
        controls=[get(f/(m+'.json')) for f in src[1:]]
        lim=max([cut]+[q[n] for q in controls for n in ('maturity','model','graph')])
        bounds=dict(maturity=int(max(q['latest'] for q in inner+hist)),graph=int(max(q['last'] for q in graphs+hist)),model=int(lim))
        assert max(bounds.values())<start(m)
        z=data(cache,raw,m);key=z['k'];parts=[]
        for folder in src:
            with np.load(folder/(m+'.npz')) as f:
                np.testing.assert_array_equal(f['key'],nk);parts.append(f['prediction'])
                if folder==src[-1]:hw={n:f[n] for n in FIELDS}
        p=np.column_stack(parts);rows=len(nk)
        assert nk[0]//64>last
        np.testing.assert_array_equal(key[-rows:],nk)
        if tail is not None:
            np.testing.assert_array_equal(tail['key'],key[:-rows]);net=np.r_[tail['net'],net];p=np.r_[tail['p'],p]
            for n in FIELDS:np.testing.assert_array_equal(tail[n],hw[n])
        assert len(key)==len(p)
        X,U,A=rebuild(z,net,p,g,w,r,hw)
        if tail is not None:np.testing.assert_allclose(A[:-rows],tail['A'],rtol=1.e-5,atol=1.e-9)
        size=int((key//64).searchsorted(key[min(16000,len(key)//2)]//64,side='right'))
        sub={n:(a if n in ('g1','g2') else a[:size]) for n,a in z.items()}
        subX,subU,subA=rebuild(sub,net[:size],p[:size],g,w,r,hw)
        for a,b in [(X,subX),(U,subU),(A,subA)]:np.testing.assert_allclose(a[:size],b,rtol=1.e-5,atol=1.e-9)
        allpred=(A[-rows:].astype(float)@(W@vote)).astype('f4')
        np.testing.assert_array_equal(allpred[:,:4],p[-rows:]);assert np.isfinite(allpred).all()
        extras=None
        if diagnostic is not None:extras=save(diagnostic/(m+'.npz'),diag=allpred[:,:-1])
        digest=save(out/(m+'.npz'),key=nk,prediction=allpred[:,-1],w=w,r=r,W=W,vote=vote)
        last=int(nk[-1]//64)
        prev=lock(out/(m+'.json'),dict(m=m,prev=prev,lock=digest,end=last,prefix=size,rows=rows,diagnostics=extras,
             previous=[q['m'] for q in hist],votes=vote[:,-1].tolist(),**bounds))
        tail=dict(m=m,key=key,p=p,net=net,g=g,w=w,r=r,W=W,vote=vote,A=A,**hw);held=(z,X,U,A)
        print('locked',m,rows,prev[:12],flush=True)
    stores['state']=dump(out/'state.npz',hist);stores['tail']=save(out/'tail.npz',**tail)
    lock(out/'seal.json',dict(last=prev,upstream=pins,base=pins[0],end=last,**stores))
    audit(out);print('sealed',sha(out/'seal.json'))
COMPARE=Path('/tmp/transmission_controls')
if __name__=='__main__':issue(DEST/'ledger',diagnostic=COMPARE)


"""Run a clean foundation through the historical transformations; lock each month before settlement."""
from singlebase_plan import *
import continuity_engine as e
from nnpatch_roster import ROOT,get,sha,record,Path
from carry24_nominate import origin
from time import monotonic
import sys,os,hashlib,json
D=Path('/tmp/dec17_singlebase')
CACHE=Path('/dev/shm/dec17_volcache')
LEG=Path('/tmp/dec17_tradefit')
hx=e.hx
def save(p,**data):
    with p.open('xb') as f:np.savez_compressed(f,**data)
    p.chmod(0o444);return sha(p)
def code():
    files=['singlebase_plan.py','singlebase_run.py','continuity_engine.py','layers_source.py','layers_archive.json','ancestry_maturities.json','carry24_nominate.py','carry24_review.py','singlebase_review.py']
    files+=[n+'_live.py' for n in e.ORDER]
    a=get(Path('/dev/shm/dec16_carry24/full/policy.json'))
    for f,v in a['code'].items():assert sha(ROOT/f)==v
    assert json.loads(json.dumps([list(e.MOD[n].policy()) for n in e.ORDER]))==[a['plans'][n] for n in e.ORDER]
    return {f:sha(ROOT/f) for f in files}
def annual(y):
    q=get(ROOT/'ancestry_maturities.json')
    f=Path('/mnt/logs/futures_tabm_official_v1')/y/'plain.npz'
    assert sha(f)==q['validation'][y]['files'][str(f)]
    last=q['months'][y+'-01']['last'];assert last<origin(y)
    with np.load(f) as z:
        k=z['timestamp_minute']*64+z['symbol_id'];o=k.argsort()
        assert z['symbols'].tolist()==sorted(get(ROOT.parents[1]/'raw_manifest.json'))
        P=z['prediction'][o].astype('f4')
        assert hx(k)==q['validation'][y]['keys'] and np.isfinite(P).all()
        return k[o],P,last,sha(f)
def prepare(m,k,p):
    data=e.month(m)
    # Only the six observed or historically computed inputs are exposed to stage functions.
    z={x:data[x] for x in ['k','c','u','age','vol']}
    np.testing.assert_array_equal(z['k'],k);z['x']=p[:,None].copy()
    return z
def path(z,m,books):
    k,c,u=z['k'],z['c'],z['u'];stack=[z['x'][:,0]];todo={};stages={}
    for name in e.ORDER:
        mod=e.MOD[name];book=books[name];p=stack[-1]
        assert all(q['m']<m and q['last']<origin(m) for q in book)
        w=mod.params(book,m) if len(book)>=2 else None
        x=e.features(name,mod,m,z,stack,book,w)
        assert len(x)==len(k) and np.isfinite(x).all()
        if w is None:r=p
        elif name=='execution':r=mod.emit(p,x,w)
        elif name in e.ORDER[11:]:r=mod.predict(k,p,x,w)
        else:r=e.emit(p,x,w)
        assert len(r)==len(k) and np.isfinite(r).all()
        todo[name]=dict(m=m,key=k,close=c,p=p,x=x,u=u,w=np.zeros(120) if w is None else w)
        stages[name]=dict(pred=hx(r),params=hx(w) if w is not None else None,last=int(max([q['last'] for q in book],default=-1)))
        stack.append(r)
    return stack,todo,stages
def challenge(k,c):
    ix=np.argsort(k%64,kind='stable');i,j=ix[:-30],ix[30:]
    t=k//64;block=2*(t//1440)+(t%1440>=1080).astype(int)-(t%1440<480).astype(int)
    ok=(k[i]%64==k[j]%64)&(block[i]==block[j])&np.isfinite(c[i])&np.isfinite(c[j])&(c[i]>0)&(c[j]>0)
    y=np.full(len(k),np.nan,'f4');y[i[ok]]=c[j[ok]]/c[i[ok]]-1
    return y
def run(mode):
    assert __debug__ and mode in MODES
    t0=monotonic();d=D/mode
    assert sha(ROOT/'ancestry_maturities.json')=='72cec980016c569a694ae781adb98b101022bb21d31e061ca1f0854c52b5770a'
    assert sha(ROOT/'layers_archive.json')=='bc09b081207c4a5831317c7c1beeb7375103a264fd6dda920bc69c03dc0dbd27'
    assert sha(CACHE/'seal.json')=='bb42709e428e8c2cd2dd080303dfe22819bea2cd7c6b15d52051db703468c0e4'
    assert sha(LEG/'seal.json')=='e2a9f4e9b4d1020af4334ae500b3142f3233f0ae99d8a1d899f62804a101a899'
    pin=sha(D/'plan.json');assert get(D/'plan.json')['code']==code()
    d.mkdir();books=e.fresh();closed=[];ledger={};hist=[];raw={};bank={};prev=pin
    cache=get(CACHE/'seal.json')['months'];legacy=get(LEG/'seal.json')['forecasts']
    for y in ['2016','2017']:
        if y<MODES[mode][:4]:continue
        K,P,limit,source=annual(y)
        for date in np.arange(np.datetime64(y+'-01'),np.datetime64(str(int(y)+1)+'-01')):
            m=str(date)
            if m<MODES[mode]:continue
            nxt=str(date+1);cut=origin(nxt);i,j=K.searchsorted([origin(m)*64,cut*64])
            k=K[i:j];p=P[i:j];a=cache[m];f=CACHE/(m+'.npz')
            assert sha(f)==a['digest'] and limit<origin(m)
            z=prepare(m,k,p);c=z['c']
            with np.load(f) as u:
                np.testing.assert_array_equal(u['k'],k);np.testing.assert_array_equal(u['c'],c)
                tr,ac,F=u['tr'],u['ac'],u['F']
            assert hx(tr)==a['tr'] and hx(ac)==a['ac'] and hx(c)==a['raw']
            np.testing.assert_array_equal(tr,z['u'][:,15]>0)
            assert all(q['m']<m and q['last']<origin(m) for q in closed)
            W=weights(hist);stack,todo,stages=path(z,m,books)
            X=np.column_stack(stack+[F]).astype(float);assert X.shape==(len(k),N)
            A=predict(X,tr,W)
            assert np.array_equal(A[:,0],p)
            w=save(d/(m+'-fit.npz'),W=W)
            prev=ledger[m]=record(d/(m+'.json'),dict(m=m,mode=mode,previous=prev,history=closed,base=source,anchor=hx(p),F=hx(F),
                last=limit,rows=len(k),keys=hx(k),design=hx(X),tr=hx(tr),weights=w,pred=hx(A),stages=stages))
            bank[m]=(X,W);raw[m]=(k,c,tr,ac)
            # This is the first point at which labels can be used for settlement.
            del A
            pending={name:e.MOD[name].settle(todo.pop(name),nxt) for name in e.ORDER}
            assert all(r['last']<cut and r['m']==m for r in pending.values())
            e.commit(books,pending)
            target,due=e.truth(k,c);np.testing.assert_array_equal(target,challenge(k,c))
            ok=tr&np.isfinite(target);valid=np.flatnonzero(ok)
            Q=np.column_stack([X[ok],target[ok]])
            G=Q.T@Q;hist.append(G);last=int(due[ok].max());assert last<cut
            proof=save(d/(m+'-closed.npz'),G=G)
            prev=record(d/(m+'-closed.json'),dict(m=m,issue=prev,last=last,summary=proof,n=int(ok.sum()),keys=hx(k[valid]),ends={n:int(u['last']) for n,u in pending.items()}))
            closed.append(dict(m=m,last=last,proof=prev))
            print('locked',m,len(closed),round(monotonic()-t0,2))
            del Q,stack,z
    assert code()==get(D/'plan.json')['code']
    seal=record(d/'seal.json',dict(plan=pin,ledger=ledger,last=prev,mode=mode))
    print('sealed',seal)
    import time
    while not (D/'all.json').is_file():time.sleep(3)
    bound=get(D/'all.json');assert bound['sealed'][mode]==seal
    for u,h in bound['sealed'].items():assert sha(D/u/'seal.json')==h
    K,C=[np.concatenate([z[i] for z in raw.values()]) for i in (0,1)]
    Y,_=e.truth(K,C);np.testing.assert_array_equal(Y,challenge(K,C))
    offset=0;stats={}
    for m,(k,c,tr,ac) in raw.items():
        y=Y[offset:offset+len(k)];offset+=len(k);X,W=bank.pop(m)
        card=get(d/(m+'.json'));assert sha(d/(m+'.json'))==ledger[m] and hx(X)==card['design']
        A=predict(X,tr,W);assert hx(A)==card['pred']
        if m[-2:]<'03' or (m<'2017-01' and mode!='full'):continue
        with np.load(CACHE/(m+'.npz')) as v:base=v[mode]
        upstream=LEG/mode/(m+'.json')
        assert sha(upstream)==legacy[mode+m] and hx(k)==get(upstream)['keys']
        ref=get(LEG/'grade.json')['stats'][mode+m]
        good=np.isfinite(y);assert hx(y)==ref['truth'] and int(good.sum())==ref['valid']
        M=np.column_stack([base[good],A[good]]);V=y[good].astype(float);ids=k[good]
        def panel(mask):
            x=M[mask];r=V[mask]
            return np.column_stack([r@x,np.einsum('ij,ij->j',x,x),np.full(x.shape[1],r@r)])
        def split(keys):
            o=keys.argsort(kind='stable');names,i=np.unique(keys[o],return_index=True)
            x=M[o];r=V[o]
            return names,np.stack([np.add.reduceat(x*r[:,None],i,axis=0),np.add.reduceat(x*x,i,axis=0),np.broadcast_to(np.add.reduceat(r*r,i)[:,None],(len(i),M.shape[1]))],axis=-1)
        P=np.stack([panel(slice(None)),panel(tr[good]),panel(ac[good])])
        symbols,VV=split(ids%64);S=np.zeros((51,M.shape[1],3));S[symbols]=VV
        days,J=split(ids//(64*1440))
        for h in [S,J]:np.testing.assert_allclose(h.sum(0),P[0],rtol=1.e-9,atol=1.e-10)
        with np.load(LEG/mode/(m+'-stats.npz')) as q:np.testing.assert_allclose(P[:,0],q['panel'][1,:,50],rtol=1.e-9,atol=1.e-10)
        summary=save(d/(m+'-stats.npz'),P=P,S=S,J=J,days=days)
        stats[m]=dict(origin=ledger[m],truth=hx(y),valid=int(good.sum()),stats=summary)
        print('graded',m,round(monotonic()-t0,2))
    print('complete',record(d/'grade.json',dict(mode=mode,seal=seal,all=sha(D/'all.json'),stats=stats)))
if __name__=='__main__':
    if sys.argv[1]=='pin':
        spec=dict(code=code(),plan=plan(),layers=e.ORDER,stage_rules={n:e.MOD[n].policy() for n in e.ORDER},cache=sha(CACHE/'seal.json'),historical=sha(LEG/'seal.json'))
        D.mkdir();print(record(D/'plan.json',spec))
    elif sys.argv[1]=='bind':
        reports={n:sha(D/n/'seal.json') for n in MODES}
        assert all(get(D/n/'seal.json')['plan']==sha(D/'plan.json') for n in MODES)
        print(record(D/'all.json',dict(sealed=reports,plan=sha(D/'plan.json'))))
    else:run(sys.argv[1])


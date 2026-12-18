"""Isolate each archived specialist's change relative to a matched common network."""
from session_dev import *
import session_live as ssn
import auction_archive as lag
STORE=Path('/tmp/dec15_auction_trials')
SETS={'value':[4],'price_grid':[5],'clock':[6],'adjustments':range(4,7),'levels':range(4),
      'all':range(7),'gated':range(4,34),'full':range(34),'bounded':range(34,40),'contrast':range(40,44)}
MODES=list(product(SETS,[0,3],[.03,.3,3.,30.]))
def design(z,p,net):
    delta=p[:,1:]-p[:,:1];u=z['lq'];v=z['micro'][:,11].clip(.00012,.003)
    # Each input is known by the close of this bar, even when the current trade price has not moved.
    gates=[u[:,15]>0,u[:,20]>.95,z['h'][:,22]<30,np.tanh(u[:,18]),(u[:,12]+u[:,13]>0),
           np.tanh(u[:,0]/v),np.tanh(u[:,7]),u[:,11]<1.25,np.sign(p[:,0]*net[:,0])]
    X=np.column_stack([p,delta,*[delta*q[:,None] for q in gates],
        v[:,None]*np.tanh(delta/v[:,None]),.001*np.tanh(delta/.001),p-net[:,0:1]]).astype('f4')
    assert X.shape==(len(p),44) and np.isfinite(X).all()
    return X
def fitweights(history,m,grid):
    assert len(history)>=2 and all(q['m']<m and q['last']<start(m) for q in history)
    w=np.zeros((44,len(grid)));grams={n:sum(q['gram'] for q in history[-n:]) for n in [0,3]}
    for j,(mode,n,r) in enumerate(grid):
        idx=list(SETS[mode]);cols=idx+[44,45]
        w[idx,j]=fit(grams[n][np.ix_(cols,cols)],r,1)
    return w
def run():
    info=get(ROOT/'auction_evidence.json')
    assert info['script']==sha(ROOT/'auction_archive.py') and max(info['errors'])<1.e-8
    assert info['history']==sha(ROOT/'previous_audit.json')
    assert len(info['weights'])==6 and max(v['last'] for v in info['weights'].values())<start('2017-01')
    K,X=rawdev();models,limit=sl.frozen();known=get(ROOT/'speed_increment.json')
    basebook=sl.initial();second=ssn.initial();plans,warm=ssn.options()
    sess=get(ROOT/'previous_audit.json');own=get(ROOT/'session_validation.json')
    sel=GRID.index(plans[warm])
    STORE.mkdir(exist_ok=True);sums=[];book=[];folds={};files={}
    def keep(path,**items):
        if not path.exists():return save(path,**items)
        with np.load(path) as previous:
            assert set(previous.files)==set(items)
            for field,val in items.items():np.testing.assert_array_equal(previous[field],val)
        return sha(path)
    for idx,mo in enumerate(np.arange(np.datetime64('2017-01'),np.datetime64('2018-01'))):
        m=str(mo);z=data(CACHE,DEPOT,m);k=z['k'];i,j=K.searchsorted([start(m)*64,start(str(mo+1))*64])
        np.testing.assert_array_equal(k,K[i:j])
        a,b,c,d=sl.read(models,X[i:j]).T
        short=np.column_stack(((a+b)/2,(c+d)/2))
        old=retrieve(BATCH/(m+'.npz'),known['folds'][m]);p=old['p'][:,4].astype('f4')
        record=retrieve(SFILES/(m+'.npz'),sess['pairs'][m])
        auction=retrieve(lag.DATES/(m+'.npz'),info['files'][m])
        key,net,cut=network(FROZEN,CACHE,m)
        assert max(cut,limit)<start(m) and k[-1]//64<start('2018-01')
        for r in (key,old['key'],record['key'],auction['key']):np.testing.assert_array_equal(r,k)
        x=design(z,auction['p'],net);ref=p
        if idx>=2:
            prev=sl.predict(p,short,sl.params(basebook[:idx],m))
            sc=basis(z,record['p'],net[:,0]);wt=coeff(second[:idx],m,[plans[warm]])[:,0]
            ref=sl.predict(prev,sc,wt)
            w=fitweights(book,m,MODES)
            pred=np.column_stack((p,prev,ref,ref[:,None]+x.astype(float)@w)).astype('f4')
            folds[m]=keep(STORE/(m+'-issue.npz'),w=w,digest=hashlib.sha256(pred.tobytes()).hexdigest())
            y,ok,last=mature(k,z['c'],start(str(mo+1)))
            val=np.column_stack((pred,y)).astype(float);u=z['lq']
            sums.append(np.stack([val[mask].T@val[mask] for mask in [ok,ok&(u[:,15]>0),ok&(u[:,20]>.95)]]))
        rec=settle(m,k,z['c'],x,ref,start(str(mo+1)));files[m]=keep(STORE/(m+'.npz'),**rec);book.append(rec)
        print('validation',m,flush=True)
    s=np.array([[cosine(g) for g in sum(seg)] for seg in (sums[:5],sums[5:],sums)])
    np.testing.assert_allclose(s[:,:,:3],np.array(own['scores'])[:,:,[0,1,2+sel]],atol=1.e-9,rtol=1.e-7)
    diff=s[:,:,3:]-s[:,:,:3].max(2,keepdims=True)
    passed=np.flatnonzero((diff>0).all((0,1))).tolist()
    deleted=np.array([[cosine(g) for g in sum(sums[:i]+sums[i+1:])] for i in range(len(sums))])
    checks=deleted[:,:,3:]-deleted[:,:,:3].max(2,keepdims=True)
    robust=[j for j in passed if (checks[:,:,j]>0).all()]
    winner=max(robust,key=lambda j:float(diff[:2,:,j].min())) if robust else None
    chosen=[]
    for mode in SETS:
        members=[i for i in passed if MODES[i][0]==mode]
        if members:chosen.append(max(members,key=lambda j:float(diff[:2,:,j].min())))
    lock(ROOT/'auction_validation.json',dict(code=sha(Path(__file__)),source=sha(ROOT/'auction_evidence.json'),
        scores=s.tolist(),eligible=passed,robust=robust,winner=winner,deletion=checks.min(axis=(0,1)).tolist(),selected=chosen,files=files,folds=folds,grid=MODES))
    print('passed',len(passed),'robust',len(robust),'winner',None if winner is None else (MODES[winner],s[2,0,[2,winner+3]],diff[:2,:,winner].min(),checks[:,:,winner].min()),flush=True)
if __name__=='__main__':run()


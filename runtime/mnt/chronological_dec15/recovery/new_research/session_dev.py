"""Paired 2017 validation, preserving original graph and prequalified dual-window correction."""
from previous_session import *
import span_live as sl
from sensitivities_dev import rawdev,BATCH
SESSION=Path('/tmp/session_trial_dec15')
FAMILIES=['open','previous','pair','contrast','context','safe']
GRID=list(product(FAMILIES,[0,3],[.03,.3,3.,30.]))
def basis(z,flow,base):
    a,b,c,d=flow.T;short=(a+b)/2;long=(c+d)/2
    raw=np.column_stack([short,long,long-short,short-base,long-base,(a-b)/2,(c-d)/2])
    v=z['micro'][:,11].clip(.00012,.003);u=z['lq'];age=z['h'][:,22]
    states=[age<5,age<30,u[:,15]>0,u[:,20]>.95,np.tanh(u[:,18]),np.tanh(u[:,16]/2),np.sign(short*long),
            np.tanh(abs(long-short)/v)]
    x=np.column_stack([raw,*[raw[:,:3]*t[:,None] for t in states],
       np.tanh(raw/v[:,None])*v[:,None],.001*np.tanh(raw/.001)]).astype('f4')
    assert x.shape==(len(base),45) and np.isfinite(x).all()
    return x
def coeff(book,m,grid):
    assert len(book)>=2 and all(x['m']<m and x['last']<start(m) for x in book)
    w=np.zeros((45,len(grid)))
    g={h:sum(q['gram'] for q in book[-h:]) for h in [0,3]}
    for j,(mode,h,r) in enumerate(grid):
        cols=[[0],[1],[0,1],range(2,7),range(31),range(31,45)][FAMILIES.index(mode)]
        i=list(cols)+[45,46]
        w[cols,j]=fit(g[h][np.ix_(i,i)],r,1)
    return w
def settle(m,k,c,x,reference,cut):
    y,ok,last=mature(k,c,cut)
    return dict(m=m,last=last,gram=products(x,y,reference,ok))
def run():
    info=get(ROOT/'previous_audit.json')
    assert info['script']==sha(ROOT/'previous_session.py') and info['source']==sources()
    assert max(info['errors'])<1.e-8 and info['rows']==3133153 and info['train']==7210741
    SESSION.mkdir();files={};folds={};book=[];scores=[]
    K,X=rawdev();assert K.max()//64<start('2018-01')
    models,limit=sl.frozen();known=get(ROOT/'speed_increment.json')
    initial=sl.initial()
    for idx,mo in enumerate(np.arange(np.datetime64('2017-01'),np.datetime64('2018-01'))):
        m=str(mo);z=data(CACHE,DEPOT,m);k=z['k'];i,j=K.searchsorted([start(m)*64,start(str(mo+1))*64])
        np.testing.assert_array_equal(k,K[i:j])
        a,b,c,d=sl.read(models,X[i:j]).T
        short=np.column_stack(((a+b)/2,(c+d)/2))
        old=retrieve(BATCH/(m+'.npz'),known['folds'][m]);np.testing.assert_array_equal(k,old['key'])
        base=old['p'][:,4].astype('f4')
        record=retrieve(SFILES/(m+'.npz'),info['pairs'][m]);np.testing.assert_array_equal(record['key'],k)
        key,net,cut=network(FROZEN,CACHE,m);np.testing.assert_array_equal(k,key)
        assert max(cut,limit,max(row['cut'] for row in info['models'].values()))<start(m)
        x=basis(z,record['p'],net[:,0])
        ref=sl.predict(base,short,sl.params(initial[:idx],m)) if idx>=2 else base
        if idx>=2:
            w=coeff(book,m,GRID)
            pred=np.column_stack([base,ref,ref[:,None]+x.astype(float)@w]).astype('f4')
            folds[m]=save(SESSION/(m+'-issue.npz'),w=w,digest=hashlib.sha256(pred.tobytes()).hexdigest())
            y,ok,last=mature(k,z['c'],start(str(mo+1)))
            val=np.column_stack((pred,y)).astype(float);u=z['lq']
            scores.append(np.stack([val[mask].T@val[mask] for mask in [ok,ok&(u[:,15]>0),ok&(u[:,20]>.95)]]))
        rec=settle(m,k,z['c'],x,ref,start(str(mo+1)));files[m]=save(SESSION/(m+'.npz'),**rec);book.append(rec)
        print('develop',m,flush=True)
    s=np.array([[cosine(g) for g in sum(seg)] for seg in (scores[:5],scores[5:],scores)])
    ref=np.array(get(ROOT/'span_validation.json')['scores'])
    np.testing.assert_allclose(s[:,:,:2],ref[:,:,[0,2]],atol=1.e-9,rtol=1.e-7)
    diff=s[:,:,2:]-s[:,:,:2].max(2,keepdims=True)
    passed=np.flatnonzero((diff>0).all((0,1))).tolist()
    chosen=[]
    for mode in FAMILIES:
        members=[i for i in passed if GRID[i][0]==mode]
        if members:chosen.append(max(members,key=lambda i:float(diff[:2,:,i].min())))
    lock(ROOT/'session_validation.json',dict(code=sha(Path(__file__)),source=sha(ROOT/'previous_audit.json'),
      scores=s.tolist(),eligible=passed,selected=chosen,files=files,folds=folds,grid=GRID))
    print('passed',len(passed),[GRID[i] for i in chosen],flush=True)
if __name__=='__main__':run()


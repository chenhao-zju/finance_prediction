"""Pairwise price transmission, with graph estimation strictly behind the monthly cutoff."""
from horizons import *
from horizon_dev import network
from responses import FROZEN
GROOT=Path('/tmp/transmission_development')
def panel(k,x):
    ts,slot=np.unique(k//64,return_inverse=True)
    p=np.zeros((len(ts),51,x.shape[1]),'f4')
    p[slot,k%64]=x
    return p,slot,k%64
def rawvars(z):
    u=z['lq'];a=z['micro'];age=z['h'][:,22]
    t=z['k']//64
    # Intraday risk, price tick and volume are all known at this bar's close.
    v=a[:,11].clip(.00012,.003)
    moves=np.column_stack((a[:,0],a[:,2],a[:,4],a[:,6],a[:,7],u[:,4],u[:,1],u[:,2]))
    norm=np.sqrt([1,5,30,30,60,1,1,1]).astype('f4')
    return (moves/v[:,None]/norm).clip(-8,8),v
def graph_observe(z,m,cut):
    # Both ends of every forward return must lie inside a completed month.
    y,ok,last=targets(z,cut)
    moves,v=rawvars(z)
    val=(y/v[:,None]/np.sqrt(SHORTS)).clip(-8.,8.)
    a,idx,sid=panel(z['k'],np.column_stack((moves[:,:3],val,ok)))
    ts=np.unique(z['k']//64);night=((ts%1440<360)|(ts%1440>=1080))
    def compute(rows):
        data=a[rows].astype(float)
        mask=data[:,:,-1];xt=data[:,:,:3]
        out=[]
        for j in range(3):
            x=xt[:,:,j];g=x.T@x
            out.append(np.stack([g,(x*x).T@mask,*[data[:,:,3+i].T@x for i in range(4)]]))
        return np.stack(out)
    return dict(m=m,last=last,stat=np.stack([compute(~night),compute(night)]))
def matrices(stats):
    # A normalized precision matrix is a conditional contemporaneous estimate.
    # Subtract the part of delayed movement explained by a contract's own return.
    out=[]
    for j in range(3):
        g,energy,*lags=stats[j]
        scale=np.sqrt(np.maximum(g.diagonal(),1))
        C=g/np.outer(scale,scale)
        res=[C.copy()]
        for reg in [.15,1.5]:
            precision=np.linalg.inv(C+reg*np.eye(51))
            w=-precision/precision.diagonal()[:,None]
            res.append(w)
        for i in [0,1,3]:
            y=lags[i]
            self_beta=y.diagonal()/np.maximum(energy.diagonal(),1.)
            residual=y-self_beta[:,None]*g
            corr=residual/np.outer(scale,scale)
            res.append(corr@np.linalg.inv(C+.5*np.eye(51)))
        for w in res:
            np.fill_diagonal(w,0.)
            out.append(w)
    V=np.stack(out)
    V=V/np.maximum(np.abs(V).sum(axis=2,keepdims=True),.025)
    return V.astype('f4')
def prepare_graph(book,m):
    assert book and all(q['m']<m and q['last']<start(m) for q in book)
    allstat=sum(q['stat'] for q in book)
    recent=sum(q['stat'] for q in book[-6:])
    return np.stack((matrices(allstat.sum(0)),matrices(recent.sum(0)),
                    matrices(allstat[0]),matrices(allstat[1])))
def design_speed(z,G):
    moves,v=rawvars(z);k=z['k'];a=z['micro'];u=z['lq'];t=k//64
    age=z['h'][:,22];night=(t%1440<360)|(t%1440>=1080)
    cube,slot,sid=panel(k,moves)
    source=cube.reshape(len(cube),51,8)
    def apply(g,cols):
        q=source[:,:,cols].transpose(1,0,2).reshape(51,-1)
        y=(g.reshape(-1,51)@q).reshape(len(g),51,len(cube),len(cols))
        return y[:,sid,slot,:].transpose(1,0,2).reshape(len(k),-1)*v[:,None]
    broad=apply(G[0],[0,1,2,5,6])
    recent=apply(G[1],[0,1,2,5,6])
    day=apply(G[2],[0,1,2,5,6]);n=apply(G[3],[0,1,2,5,6])
    specific=np.where(night[:,None],n,day)
    own=moves*v[:,None]
    # Correlated and lead-lag transforms are independently removable.
    syn=[j*5+h for j in [0,1,2,6,7,8,12,13,14] for h in range(5)]
    slow=[j for j in range(90) if j not in syn]
    same=np.column_stack((own,broad[:,syn],recent[:,syn],specific[:,syn]))
    lead=np.column_stack((broad[:,slow],recent[:,slow],specific[:,slow]))
    ex=np.column_stack((own[:,[0,1,2,4,5,6]],broad[:,[0,5,11,15,20,25,30,35,40,60,65,70]],
             specific[:,[0,5,15,25,35,65]]))
    gates=[age==0,age<5,age<30,night,(t%1440>=810)&(t%1440<840),(t%1440>=660)&(t%1440<690),
        np.sign(own[:,0]*broad[:,5]),np.sign(own[:,1]*broad[:,11]),np.sign(own[:,6]*broad[:,5]),
        np.clip(u[:,0]/v,0,4),u[:,11]<1.25,u[:,15],np.tanh(u[:,18]),np.tanh(u[:,22]),
        np.clip(abs(broad[:,5])/v,0,4)]
    regimes=np.column_stack([ex*b[:,None] for b in gates])
    X=np.column_stack((same,lead,regimes)).astype('f4')
    assert X.shape==(len(k),638) and np.isfinite(X).all()
    return X
def dev():
    GROOT.mkdir(exist_ok=False)
    book=[];files={};warm={};code=sha(Path(__file__))
    for mo in np.arange(np.datetime64('2015-01'),np.datetime64('2018-01')):
        m=str(mo)
        if m>='2016-01':g=prepare_graph(book,m)
        z=data(CACHE,DEPOT,m)
        assert z['k'][-1]//64<start('2018-01')
        if m>='2016-01':
            x=design_speed(z,g)
            k,n,cut=network(FROZEN,CACHE,m)
            np.testing.assert_array_equal(k,z['k'])
            a=np.column_stack((n[:,0],x))
            y,ok,last=mature(k,z['c'],start(str(mo+1)))
            gram=products(a,y,n[:,0],ok)
            files[m]=save(GROOT/(m+'-inputs.npz'),gram=gram,latest=last,n=int(ok.sum()),m=m)
            del a,x
        obs=graph_observe(z,m,start(str(mo+1)))
        warm[m]=save(GROOT/(m+'.npz'),**obs)
        book.append(obs);print('closed',m,flush=True)
    assert code==sha(Path(__file__))
    lock(GROOT/'ready.json',dict(code=code,files=files,graphs=warm,raw=sha(DEPOT/'manifest.json'),
                   market=sha(CACHE/'catalog.json'),nets=sha(FROZEN/'manifest.json')))
if __name__=='__main__':dev()


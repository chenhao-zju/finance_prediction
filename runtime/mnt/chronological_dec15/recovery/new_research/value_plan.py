"""Constrained by time, all alternatives compared on historical issued folds."""
from horizon_dev import *
BASIC=111
GATE=9
DIM=BASIC+GATE*8
# 3 prior forecasts, 12 frozen net responses, 96 horizon predictions.
GROUPS={'previous':list(range(3)), 'network':list(range(15)), 'execution':[0,1,2]+list(range(15,63)),
        'relative':[0,1,2]+list(range(63,111)), 'long':list(range(15))+list(range(18,111,4)),
        'near':list(range(15))+[i for i in range(15,111) if (i-15)%4<3],
        'all':list(range(BASIC)),'conditional':list(range(DIM))}
GRID=[('anchor',0,0.),('flow',0,0.),('shock',0,0.)]+list(product(GROUPS,[0,12,6],[.03,.3,3.,30.]))
DIAG=['anchor','flow','shock','previous','network','execution','relative','long','near','all','conditional','issued']
def stack(z,early,net,p):
    l=z['lq'];clock=z['k']//64%1440;age=z['h'][:,22]
    v=z['micro'][:,11].clip(.000025)
    core=p.reshape(len(p),2,12,4).mean(2)
    main=np.column_stack((early,net[:,0],core[:,0,0],core[:,0,3],core[:,1,0],core[:,1,3]))
    gates=[age==0,age<5,age<30,(clock<360)|(clock>=1080),
           np.minimum(l[:,0]/v,4),l[:,11]<1.25,l[:,12],np.sign(l[:,1]*early[:,0]),
           np.sign(core[:,0,0]*core[:,1,3])]
    A=np.column_stack((early,net,p,*[main*s[:,None] for s in gates])).astype('f4')
    assert A.shape==(len(p),DIM) and np.isfinite(A).all()
    return A
def plan(hist,m):
    assert all(q['m']<m and q['last']<start(m) for q in hist)
    W=np.zeros((DIM,len(GRID)));W[:3,:3]=np.eye(3);W[0,3:]=1.
    if hist:
        by={h:sum(q['meta'] for q in hist[-h:]) for h in (0,6,12)}
        for i,(name,h,r) in enumerate(GRID[3:],3):
            ix=GROUPS[name];ids=ix+[DIM,DIM+1]
            W[ix,i]+=fit(by[h][np.ix_(ids,ids)],r,1)
    votes=np.zeros((len(GRID),len(DIAG)))
    votes[:3,:3]=np.eye(3)
    if len(hist)<3:
        votes[0,3:]=1
    else:
        quarters=np.array([int(np.datetime64(q['m'],'M').astype(int))//3 for q in hist])
        stats=np.stack([q['validation'] for q in hist])
        views=[stats.sum(0)]+[stats[quarters!=j].sum(0) for j in np.unique(quarters) if (quarters!=j).sum()>=3]
        for a in views:
            score=a[:,0]/np.sqrt(np.maximum(1.e-40,a[:,1]*a[:,2]))
            for j,key in enumerate(DIAG[3:],3):
                allow=np.array([key=='issued' or label==key for label,h,r in GRID])
                peak=np.where(allow,score,-np.inf).argmax()
                votes[peak,j]+=1/len(views)
    np.testing.assert_allclose(votes.sum(0),1)
    return W,votes
def settle(m,z,x,A,W,cut):
    rec=observe(z,x,m,cut)
    y,ok,last=mature(z['k'],z['c'],cut)
    g=products(A,y,A[:,0],ok)
    v=np.column_stack((W.T@g[:-2,-2],(W*(g[:-2,:-2]@W)).sum(0),np.full(W.shape[1],g[-2,-2])))
    return dict(rec,meta=g,validation=v)


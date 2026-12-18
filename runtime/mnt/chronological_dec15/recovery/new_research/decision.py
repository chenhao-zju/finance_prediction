"""All selectable predictors are evaluated on earlier, already issued folds only."""
from signals import *
BLOCKS={'earned':[0],'geometry':[1],'shape':[2],'trade':[3],'season':[4],
        'joint':[0,1,2,3,4],'state':[0,1,2,3,4]}
GRID=[('anchor',0,0.)]+list(product(BLOCKS,[0,12,6],RIDGE))
DIAG=['anchor',*BLOCKS,'issued']
def design(z,p,F):
    t=z['k']//64;clock=t%1440;age=z['h'][:,22]
    a=F.reshape(len(t),5,2,12).mean(-1).reshape(len(t),10)
    level=np.column_stack((p,a))
    recent=z['micro'][:,11].clip(1.e-5)
    gates=[age<30,age<5,(clock<360)|(clock>=1080),
           (clock>=810)&(clock<840),np.sign(p*a[:,6]),
           np.sign(p*z['micro'][:,0]), np.clip(abs(p)/recent,0,4)]
    return np.column_stack((p,F,*[level*g[:,None] for g in gates])).astype('f4')
DIM=198
def candidates(history,m):
    assert all(q['m']<m and q['last']<start(m) for q in history)
    W=np.zeros((DIM,len(GRID)))
    W[0]=1
    if not history:return W
    by_window={h:sum(q['meta'] for q in history[-h:]) for h in [0,12,6]}
    for i,(name,h,r) in enumerate(GRID[1:],1):
        inds=[0]+[1+j*24+a for j in BLOCKS[name] for a in range(24)]
        if name=='state':inds+=list(range(121,DIM))
        ids=inds+[DIM,DIM+1]
        g=by_window[h][np.ix_(ids,ids)]
        W[inds,i]+=fit(g,r,1)
    return W
def decide(hist,m):
    W=candidates(hist,m)
    vote=np.zeros((len(GRID),len(DIAG)))
    vote[0,0]=1
    # Before three completed months, keep the anchor as the only released forecast.
    if len(hist)<3:
        vote[0,:]=1
    else:
        # Historical validation on the full past and leave-one-quarter-out subsets.
        # Each fold score uses coefficients actually frozen before that fold.
        months=np.array([int(np.datetime64(q['m'],'M').astype(int))//3 for q in hist])
        stats=np.stack([q['validation'] for q in hist])
        views=[stats.sum(0)]+[stats[months!=j].sum(0) for j in np.unique(months) if (months!=j).sum()>=3]
        for a in views:
            score=a[:,0]/np.sqrt(np.maximum(1.e-40,a[:,1]*a[:,2]))
            for i,name in enumerate(DIAG[1:],1):
                eligible=np.array([name=='issued' or key==name for key,h,r in GRID])
                best=np.where(eligible,score,-np.inf).argmax()
                vote[best,i]+=1./len(views)
    np.testing.assert_allclose(vote.sum(0),1)
    return W,vote
def settle(m,z,x,p,A,W,cut):
    q=summary(m,z,x,p,cut)
    y,ok,last=mature(z['k'],z['c'],cut)
    G=products(A,y,p,ok)
    assert G.shape==(DIM+2,DIM+2)
    valid=np.column_stack((W.T@G[:-2,-2],(W*(G[:-2,:-2]@W)).sum(0),np.full(W.shape[1],G[-2,-2])))
    return dict(q,meta=G,validation=valid)


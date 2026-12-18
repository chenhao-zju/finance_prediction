"""Two-stage historical ensemble. All forecasts folded into the second stage were out of time."""
from speed_fit import *
DIRECT=['anchor','flow','shock','value']
D=len(DIRECT)+len(TESTS)
FRONT=np.r_[np.full(4,.25),np.zeros(D-4)]
KINDS=['direct','concurrent','lagged','regime','linear','full','together','convex']
GRID=[(n,0,0.) for n in DIRECT]+list(product(KINDS,[0,6,12],[.01,.1,1.,10.]))
DIAG=DIRECT+KINDS+['issued']
def allocation(hist,m):
    assert all(q['m']<m and q['latest']<start(m) for q in hist)
    W=np.zeros((D,len(GRID)))
    W[:4,:4]=np.eye(4)
    W[:,4:]=FRONT[:,None]
    if hist:
        grams={n:sum(t['outer'] for t in hist[-n:]) for n in (0,6,12)}
        for j,(kind,n,r) in enumerate(GRID[4:],4):
            g=grams[n]
            if kind=='convex':
                W[:,j]=simplex(g,FRONT,r)
                continue
            allowed=list(range(4))+[4+i for i,(k,h,pen) in enumerate(TESTS) if kind=='together' or k==kind]
            ix=allowed+[D,D+1]
            W[allowed,j]+=fit(g[np.ix_(ix,ix)],r,1)
    votes=np.zeros((len(GRID),len(DIAG)))
    votes[:4,:4]=np.eye(4)
    if len(hist)<3:
        votes[0,4:]=1
    else:
        # Vote on full prequential history plus calendar-quarter omission checks.
        quarter=np.array([int(np.datetime64(t['m'],'M').astype(int))//3 for t in hist])
        val=np.stack([q['val'] for q in hist])
        views=[val.sum(0)]+[val[quarter!=u].sum(0) for u in np.unique(quarter) if (quarter!=u).sum()>=3]
        for v in views:
            scores=v[:,0]/np.sqrt(np.maximum(v[:,1]*v[:,2],1.e-35))
            for j,key in enumerate(DIAG[4:],4):
                allowed=np.array([key=='issued' or k==key for k,h,r in GRID])
                best=int(np.where(allowed,scores,-np.inf).argmax())
                votes[best,j]+=1./len(views)
    np.testing.assert_allclose(votes.sum(0),1.)
    return W,votes
def observe_month(z,m,X,A,W,cut):
    g=graph_observe(z,m,cut)
    y,ok,last=mature(z['k'],z['c'],cut)
    assert g['last']==last
    inner=products(X,y,X[:,0],ok)
    outer=products(A,y,A[:,:4].mean(1),ok)
    V=np.column_stack((W.T@outer[:-2,-2],(W*(outer[:-2,:-2]@W)).sum(0),np.full(W.shape[1],outer[-2,-2])))
    return dict(g,latest=last,gram=inner,outer=outer,val=V,n=int(ok.sum()))


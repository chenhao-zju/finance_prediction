"""Historical candidate family. No original quarterly or downstream forecasts are candidate inputs."""
from itertools import product
import numpy as np
MODES={'full':'2016-01','half':'2016-07','reset':'2017-01'}
DEPTHS=(0,4,8,12,16,20,24)
GRID=list(product(DEPTHS,('frozen','gru','increments','joint'),(0,6),(.15,1.5)))
GRID=[g for g in GRID if (g[1]!='frozen' or g[2:]==(0,.15)) and (g[0]>0 or g[1] in ('frozen','gru'))]
N=34
def plan():
    return dict(modes=MODES,depths=DEPTHS,grid=GRID,columns=N,
        base='Yearly plain 8-member network as sole starting forecast. Delete original foundation from all stage inputs. Replay 24 previously defined historical transformations, resetting all stage state at each calendar start. Use only the 2016 and 2017 yearly out-of-time data. No quarterly predictors. Old historical simulations of the more complex system are comparison only.',
        training='Current level, plus the changes between successive four-stage blocks and/or the nine fixed mirrored GRU outputs. Project on current level then ridge on projected energies, .15 or 1.5. Limit correction to 30 percent of current RMS. Use all prior or last 6 closed months with at least two, only traded within-month settlements, leave nontrading output at the chosen stage. Hash every forecast before releasing that month for future fits. Score after all origins are sealed, restore cross-month labels.',
        selection='Select only on Mar-Dec 2016 full. For each candidate require improvement over unadjusted annual network in both halves and every leave-month-out across all, positive-volume and trailing-active rows, rank by minimum half absolute IC across panels, worst omitted gain, overall IC, earliest. Only one nominee, no substitutions. Mar-Dec 2017 three starts: confirm against annual network requiring all preceding gain checks, >=6 winning months, >=0.0001 gain, positive pooled remaining after every product and day omission, positive lower bound on paired 10000 circular length-3 month draws. Stronger gate for full deployment: same checks against the locked historical simulation of the main model on all three starts. No evaluation-period selection.')
def basis(row):
    depth,arm,_,_=row;I=np.eye(N)
    A=I[:,4:depth+1:4]-I[:,:depth:4];B=I[:,25:]
    return dict(increments=A,gru=B,joint=np.column_stack([A,B]),frozen=I[:,:0])[arm]
def weights(history):
    W=np.zeros((N,len(GRID)))
    H={n:sum(history[-n:]) for n in (0,6)}
    for j,g in enumerate(GRID):
        d,arm,n,r=g;W[d,j]=1.
        if len(history)<2 or arm=='frozen':continue
        S=H[n];V=basis(g);V[d]-=S[d,:N]@V/S[d,d]
        T=V.T@S[:N,:N]@V
        b=V@np.linalg.solve(T+r*np.diag(T.diagonal().clip(1.e-16)),V.T@S[:N,N])
        W[:,j]+=b*min(1.,.3*np.sqrt(S[d,d]/max(1.e-20,b@S[:N,:N]@b)))
    return W
def predict(X,tr,W):
    A=X@W;A[~tr]=X[~tr][:,[g[0] for g in GRID]]
    assert np.isfinite(A).all()
    return A


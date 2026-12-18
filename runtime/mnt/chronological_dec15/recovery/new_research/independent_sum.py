"""Exclusive sums. Never carry rounding state from another instrument."""
import numpy as np
def independent(sid,du):
    assert (np.diff(sid)>=0).all()
    edges=np.r_[0,np.flatnonzero(np.diff(sid))+1,len(sid)]
    base=np.zeros_like(du)
    for lo,hi in zip(edges[:-1],edges[1:]):
        np.cumsum(du[lo:hi-1],axis=0,out=base[lo+1:hi])
    return base


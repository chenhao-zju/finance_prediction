"""Bound the volume share at an edge close using a causal discrete trade grid."""
import numpy as np
import pandas as pd

from quote_shape import features


def turnover_scale(t,l,h,c,v,a):
    good=np.isfinite(l+h+c+v+a)&(l>0)&(l<=c)&(c<=h)&(v>0)&(a>0)
    flat=good&(h==l)
    known=np.flatnonzero(flat)
    available=np.searchsorted(known,np.arange(len(t)),side='left')
    scale=np.full(len(t),np.nan)
    ready=np.flatnonzero(available>=2)
    pair=available[ready]
    older,newer=known[pair-2],known[pair-1]
    previous=a[older]/(v[older]*c[older])
    anchor=a[newer]/(v[newer]*c[newer])
    ages=t[ready]-t[older]
    fit=np.isclose(previous,anchor,rtol=2e-7,atol=0.)
    lower=np.divide(a,v*h,out=np.full(len(t),np.nan),where=good)
    upper=np.divide(a,v*l,out=np.full(len(t),np.nan),where=good)
    floor=pd.Series(lower).shift().rolling(8,min_periods=6).max().to_numpy()[ready]
    ceil=pd.Series(upper).shift().rolling(8,min_periods=6).min().to_numpy()[ready]
    coherent=(anchor>=floor*(1-2e-7))&(anchor<=ceil*(1+2e-7))
    use=fit&((ages<=180)|((ages<=14400)&coherent))
    scale[ready[use]]=anchor[use]
    return scale


def integer_extreme(width,volume,moment):
    """Return tight count bounds for an occupied upper edge with both extremes traded."""
    known=width
    remain=volume-2
    remaining_moment=moment-known
    low=1+np.maximum(0,remaining_moment-(width-1)*remain)
    high=1+np.minimum(remain,remaining_moment//width)
    good=(volume>=2)&(remaining_moment>=0)&(remaining_moment<=remain*width)&(low<=high)
    return low,high,good


def bound_features(t,data,strict=True):
    l,h,c,v,a=(data[k].to_numpy(np.float64) for k in ('low','high','close','volume','amount'))
    shape,cap,unit=features(t,data)
    scale=turnover_scale(t,l,h,c,v,a)
    step=unit*np.where(unit>0,c,1.)
    span=np.divide(h-l,step,out=np.zeros(len(t)),where=step>0)
    width=np.rint(span)
    right=(h-c)<=.02*step
    left=(c-l)<=.02*step
    mean=np.divide(a,v*scale,out=np.full(len(t),np.nan),where=np.isfinite(v*scale)&(v*scale>0))
    eligible=((unit>0)&(width>=2)&(width<=8)&(np.abs(width-span)<=.025)&(left|right)
              &np.isfinite(mean+v)&(v>=2)&(np.abs(v-np.rint(v))<=1e-7)&(v<1e7))
    rows=np.flatnonzero(eligible)
    quantity=np.rint(v[rows]).astype(np.int64)
    grid=width[rows].astype(np.int64)
    wanted=np.where(right[rows],mean[rows]-l[rows],h[rows]-mean[rows])
    nominal=wanted*quantity/step[rows]
    if strict:
        signed_moment=np.rint(nominal).astype(np.int64)
        check=np.abs(nominal-signed_moment)<=np.maximum(.025,quantity*2e-6)
        lower,upper,fit=integer_extreme(grid,quantity,signed_moment)
        use=fit&check
    else:
        upper_limit = grid*quantity
        use=(nominal>=-quantity*2e-5)&(nominal<=upper_limit+quantity*2e-5)
        moment=np.clip(nominal,0.,upper_limit)
        lower=np.maximum(0.,moment-(grid-1)*quantity)
        upper=np.minimum(quantity,moment/grid)
    index=rows[use]
    lo,hi=lower[use]/quantity[use],upper[use]/quantity[use]
    assert ((lo>=0)&(lo<=hi)&(hi<=1)).all()
    half=cap*unit
    correction=half[index]
    indicative=np.clip((mean[index]-c[index])/step[index],-1.5,1.5)*unit[index]
    support=np.zeros(len(t),bool)
    support[index]=True
    lo_share,hi_share=np.full(len(t),np.nan),np.full(len(t),np.nan)
    lo_share[index],hi_share[index]=lo,hi
    design=np.zeros((len(t),14))
    design[:,0]=half
    # Matched range geometry and the mere presence of turnover evidence.
    design[:,1]=half*eligible
    design[:,2]=half*support
    design[:,3]=half*support*(width<=3)
    design[:,4]=half*support*shape[:,9]
    design[:,5]=half*support*np.clip(shape[:,10]/3.,-1,1)
    # Identified last-price share intervals and current trade-average displacement.
    design[index,6:]=np.column_stack((correction*(hi<=.25),correction*(lo>=.50),
                  correction*(1-hi),correction*lo,correction*(hi-lo),
                  indicative,indicative*(hi<=.25),correction*(1-hi)**2))
    return design,dict(indices=index,width=width[index],lower=lo_share,upper=hi_share,
                       scale=scale,tick=step,support=support,eligible=eligible)

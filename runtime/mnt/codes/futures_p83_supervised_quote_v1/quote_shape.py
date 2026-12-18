"""Represent observable OHLCV geometry in local trade-grid units."""
import numpy as np
import pandas as pd

FIELDS = ('open','high','low','close','volume')
COLUMNS = ('constant','location','body','width','last_change','open_gap','lag_location',
           'overlap_location','interval_overlap','repeated','relative_volume','flat',
           'location_width','location_activity','location_agreement','flat_last_change',
           'overlap_agreement','location_lag','location_reversal')


def features(clock, frame):
    o,h,l,c,v = (frame[k].to_numpy(np.float64) for k in FIELDS)
    observed = (np.isfinite(o+h+l+c+v)&(l>0)&(l<=np.minimum(o,c))
                &(h>=np.maximum(o,c))&(v>0))
    gaps = np.c_[h-o,o-l,h-c,c-l,abs(o-c),h-l]
    enough = (gaps>np.maximum(c,1)[:,None]*1e-12)&observed[:,None]
    candidates = np.min(np.where(enough,gaps,np.inf),axis=1)
    grid = pd.Series(np.where(np.isfinite(candidates),candidates,np.nan)).shift()
    grid = grid.rolling(256,min_periods=48).quantile(.1).to_numpy()
    active = observed & (grid>0) & np.isfinite(grid)
    scale = np.where(active,grid,1.)
    adjacent = np.r_[False,np.diff(clock)==1]
    lag_close,lag_low,lag_high = (np.r_[x[0],x[:-1]] for x in (c,l,h))
    prev_ok = adjacent & np.r_[False,observed[:-1]]
    width = np.clip((h-l)/scale,0,12.)
    centered = ((h+l)*.5-c)/scale
    # Start from the existing half-tick correction in precisely the same units.
    fixed = np.clip(centered,-.5,.5)
    position = np.divide(2.*centered,width,out=np.zeros_like(c),where=width>0).clip(-1,1)
    lag_position = np.where(prev_ok,np.r_[0.,position[:-1]],0.)
    last = np.where(prev_ok,(c-lag_close)/scale,0.).clip(-8,8)
    snap = np.where(prev_ok,(o-lag_close)/scale,0.).clip(-8,8)
    body = ((c-o)/scale).clip(-8,8)
    ovlow,ovhigh = np.maximum(l,lag_low),np.minimum(h,lag_high)
    overlap = prev_ok & (ovhigh-ovlow>=.85*scale) & (ovhigh-ovlow<=1.15*scale)
    overlap_location = np.where(overlap,((ovlow+ovhigh)*.5-c)/scale,0.).clip(-2,2)
    repeated = prev_ok&(np.abs(h-lag_high)<=.02*scale)&(np.abs(l-lag_low)<=.02*scale)
    previous_volume = pd.Series(np.where(observed,v,np.nan)).shift().rolling(40,min_periods=10).median().to_numpy()
    ratio = np.divide(v,previous_volume,out=np.ones_like(v),
                      where=np.isfinite(previous_volume)&(previous_volume>0))
    activity = np.log(np.clip(ratio,.05,20.))
    support = np.clip(width,0,4.)/4
    flat = width<.02
    shape = np.column_stack((
        np.ones(len(c)),position,body,support,last,snap,lag_position,overlap_location,
        overlap,repeated,activity,flat,position*support,position*activity,
        position*np.sign(body*last),flat*last,overlap_location*np.sign(position),
        position*lag_position,position*np.sign(last),
    ))
    np.testing.assert_equal(shape.shape[1],len(COLUMNS))
    tick_unit = np.where(active,scale/np.where(active,c,1.),0.)
    return np.where(active[:,None],shape,0.),np.where(active,fixed,0.),tick_unit


def train(shape, fixed, unit, truth, groups):
    available = (unit>0)&np.isfinite(truth)
    x = shape[available]
    target = np.clip(truth[available]/unit[available],-2.5,2.5)-fixed[available]
    _,inverse,n = np.unique(groups[available],return_inverse=True,return_counts=True)
    w = 1/n[inverse].astype(np.float64)
    w /= w.sum()
    sigma = np.sqrt(np.maximum((w*x.T**2).sum(axis=1),.02))
    design = x/sigma
    g = design.T@(w[:,None]*design)
    c = design.T@(w*target)
    adjustment = np.linalg.solve(g+.75*np.eye(len(c)),c)/sigma
    return adjustment,int(available.sum())


def estimate(shape,fixed,unit,beta):
    return np.clip(fixed+shape@beta,-2.,2.)*unit

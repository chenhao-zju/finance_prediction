"""Causal dynamic readout. The only supervised recurrent update ends strictly before 2016."""
import numpy as np
from itertools import product
MODES={'full':'2016-01','half':'2016-07','reset':'2017-01'}
HEADS=['opening','terminal','relative_opening','relative_terminal']
GRID=list(product(HEADS,[2,8],['anchor','anchor_and_parent'],['end','innovation'],[.025,.075,.2]))
assert len(GRID)==96
def plan():
    return dict(modes=MODES,grid=GRID,
      parent='2016 cutoff. Reproduce all 2000000 archived sample hashes and verify all labels, raw rows and sessions. Preserve the parent, copy the 37-to-64 GRU and first 64-to-64 head to a separate model, replace last linear projection with 4 outputs. AdamW lr .0005, weight decay .006, batch 2048, eight passes, seed 17. Capture epochs 2 and 8. Weight by half life one year, Huber threshold 2.5, clip gradient norm 2. Randomly mirror each sequence direction jointly with targets.',
      supervision='Use mean of prices 1/3/8 rows ahead and terminal return, both normalized with trailing 30-bar RMS scaled by sqrt(30) clipped to [.0006,.015] with .003 default. Two additional targets subtract mean standardized returns of OTHER sampled products at identical start and four future timestamps, clipped to +/-6 before averaging. Attenuate peer estimate by n/(n+3), use zero when alone. Missing early prices fall back to terminal. No peer labels or forward prices in inference.',
      inference='Return one-half difference of original and sign-reflected outputs times causal scale. For each expert residualize on baseline, optionally also partial out the original GRU response. Fit one scalar by accumulated matured 30-minute or short-term innovation statistics with absolute RMS cap relative to baseline. Hold the network fixed in 2016/17. Minimum 2 complete months before corrections.',
      gate='After locking all 54 batches, nominate in March to December 2016 by response and conditioning, highest weakest half then earliest with strictly positive both halves and every month exclusion on pooled, traded and active. In same ten months of 2017 require same checks for each start plus pooled gain >= .0001, >=6 improved months, strictly positive day and product exclusions and lower 95% bound from 10000 circular 3-month resamples. Choose best minimum weak, omission, lower then earliest. No 2018+ metrics or labels for selection.')
def scale(x):
    v=x[:,10].astype(float)*np.sqrt(30.)
    return np.where(np.isfinite(v),v,.003).clip(.0006,.015).astype('f4')
def fit(history):
    # reference, original directional GRU, four new responses per checkpoint, y and early innovation
    W=np.zeros((10,96));W[0]=1.
    if len(history)<2:return W
    G=sum(history)
    for j,(head,ep,c,t,cap) in enumerate(GRID):
        i=2+HEADS.index(head)+(ep==8)*4
        n=1 if c=='anchor' else 2
        b=np.linalg.solve(G[:n,:n],G[:n,i]);z=np.eye(10)[i];z[:n]-=b
        v=z@G[:10,:10]@z
        if v<1.e-16:continue
        q=z@G[:10,10+(t=='innovation')]/v
        lim=cap*np.sqrt(G[0,0]/v)
        W[:,j]+=z*np.clip(q,-lim,lim)
    assert np.isfinite(W).all()
    return W


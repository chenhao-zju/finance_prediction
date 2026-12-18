"""Test range-adaptive causal filtering of minute closes as a forecast direction."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

from span import coefficients, group_gram, score


NAMES = ('p241','level_control','trend_control','level_adaptive','trend_adaptive',
         'level_difference','trend_difference')
BOUNDARY = int(np.datetime64('2020-01-01','m').astype(np.int64))
PHI = .86


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else streaming_sha(f)


def streaming_sha(f):
    obj = hashlib.sha256()
    for data in iter(lambda: f.read(2**20), b''):
        obj.update(data)
    return obj.hexdigest()


@njit
def filter_price(logp, ranges, reset):
    n = len(logp)
    sample = np.zeros((n, 4))
    var = 1e-8
    for i in range(n):
        if reset[i]:
            continue
        last = logp[i-1]
        # Variance estimates use only earlier completed increments.
        if i > 1 and not reset[i-1]:
            var = .98*var + .02*min((last-logp[i-2])**2, 25*var + 1e-10)
        q = max(var, 1e-11)
        if reset[i-1]:
            level0 = level1 = last
            slope0 = slope1 = 0.
            c00 = np.ones(2)*q
            c01 = np.zeros(2)
            c11 = np.ones(2)*(.08*q)
        for j in range(2):
            if j == 0:
                level, slope = level0, slope0
                r = .6*q
            else:
                level, slope = level1, slope1
                # The observed range controls the precision of the closing print.
                r = max(.15*q, min(3.*q, .15*q+.25*ranges[i]**2)) if np.isfinite(ranges[i]) else .6*q
            v0 = c00[j]+2*c01[j]+c11[j]+.28*q
            cross = PHI*(c01[j]+c11[j])
            v1 = PHI**2*c11[j]+.015*q
            pred = level+slope
            err = logp[i]-pred
            divisor = v0+r
            level = pred+v0/divisor*err
            slope = PHI*slope+cross/divisor*err
            c00[j] = v0*r/divisor
            c01[j] = cross*r/divisor
            c11[j] = v1-cross**2/divisor
            sample[i, 2*j] = max(-.03,min(.03, level-logp[i]))
            sample[i, 2*j+1] = max(-.03,min(.03, slope*(1.-PHI**30)/(1.-PHI)))
            if j == 0:
                level0, slope0 = level, slope
            else:
                level1, slope1 = level, slope
    return sample


def raw_signals(t, close, high, low):
    minute = t % 1440
    night = (minute >= 1080) | (minute < 480)
    blocks = np.where(night, ((t-720)//1440)*2+1, (t//1440)*2)
    valid = np.isfinite(close) & (close > 0.)
    reset = np.r_[True, (np.diff(t)!=1) | (np.diff(blocks)!=0) | ~valid[1:] | ~valid[:-1]
                  | ((t[1:]>=BOUNDARY) != (t[:-1]>=BOUNDARY))]
    bounded = valid & np.isfinite(high) & np.isfinite(low) & (low>0.) & (high>=close) & (low<=close)
    ranges = np.log(np.where(bounded, high, 1.)/np.where(bounded, low, 1.))
    # On missing high/low, the adaptive branch uses the same measurement noise as the control.
    ranges[~bounded] = np.nan
    logclose = np.log(np.where(valid, close, 1.))
    return filter_price(logclose, ranges, reset)


def adjustment(m, base, state, cols, slope):
    g = m[:, cols][:, :, cols]
    q = np.diagonal(g, axis1=1, axis2=2)
    c = m[:, cols, -1]/slope - np.einsum('gij,gj->gi', m[:, cols, :7], base)
    parents = state[:, cols][:, :, cols]
    prior = parents[np.arange(256)%4]
    prior_energy = state[np.arange(256)%4,0,0]
    amount = np.divide(m[:,0,0], prior_energy, out=np.zeros(256), where=prior_energy>0.)
    # Regularize each added direction toward zero, borrowing only feature scale.
    diag = np.maximum(q, .5*amount[:,None]*np.diagonal(prior,axis1=1,axis2=2))
    correction = np.linalg.solve(g + 20.*np.maximum(diag,.002*m[:,0,0,None]+1e-14)[:,None,:]
                                 * np.eye(len(cols)), c[:,:,None])[:,:,0]
    risk = np.sqrt(np.maximum(np.einsum('gi,gij,gj->g', correction,g,correction),0.))
    cap = .12*np.sqrt(m[:,0,0])
    correction *= np.divide(cap, risk, out=np.ones_like(risk), where=risk>0.).clip(0.,1.)[:,None]
    return correction


def predict(grams, months, date):
    ids = [0,1,2,3,4,5,6,11]
    std = grams[...,ids,:][...,:,ids]
    base = coefficients(std, months, date)[6]
    out = np.repeat(np.pad(base,((0,0),(0,4)))[None,:,:], len(NAMES), axis=0)
    train = (months>=date-13)&(months<date-1)
    if train.sum() < 6:
        return out
    h = grams[train]
    e = h[:,:,0,0].sum(axis=1)
    history = np.einsum('m,mgij->gij', np.median(e)/e, h)
    total = history.sum(axis=0)
    slope = total[0,-1]/total[0,0]
    if slope <= .05:
        return out
    family = history.reshape(64,4,12,12).sum(axis=0)
    for j, cols in enumerate(([7],[7,8],[9],[9,10]),1):
        out[j][:,cols] = adjustment(history, base, family, cols, slope)
    # Retain a quarter of the difference between matched filter variants.
    out[5] += .25*(out[3]-out[1])
    out[6] += .25*(out[4]-out[2])
    return out


def main():
    raw, logs, out = map(Path, sys.argv[1:])
    p231 = logs/'futures_p231_native_extrema_fusion_v1'
    p238 = logs/'futures_p238_native_horizon_response_v1'
    p241 = logs/'futures_p241_native_response_orthogonality_v1'/'results.json'
    source, response, witness = p231/'row_forecasts.npz',p238/'response_forecasts.npz',p238/'archive_verification.json'
    proof = json.loads(witness.read_text())
    digests = [sha(source),sha(response)]
    assert digests == [proof['source_archive_sha256'],proof['archive_sha256']]
    with np.load(source,allow_pickle=False) as l, np.load(response,allow_pickle=False) as r:
        keys,y,state,symbols=(l[k] for k in ('keys','y','state','symbols'))
        np.testing.assert_array_equal(keys,r['keys'])
        np.testing.assert_array_equal(y,r['labels'])
        valid=np.isfinite(y)
        a,b=l['forecasts'][valid],r['predictions'][valid]
    assert len(symbols)==51 and not set(symbols)&{'IF','IH','IC','T','TF','TS'}
    equal=.5*(a[:,1]+a[:,2])
    np.testing.assert_array_equal(equal,b[:,3])
    clock=keys[valid]//64
    ids=keys[valid]%64
    features=np.empty((len(clock),4))
    paths=[]
    for k,symbol in enumerate(symbols):
        path=raw/(symbol+'.csv')
        bars=pd.read_csv(path,usecols=['Time','Close','High','Low'])
        paths.append(str(path))
        opts={'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        time=pd.to_datetime(bars.Time,**opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        arrays=tuple(bars[c].to_numpy(np.float64) for c in ('Close','High','Low'))
        values=raw_signals(time,*arrays)
        if k<2:
            stop=time.searchsorted(int(np.datetime64('2019-01-01','m').astype(np.int64)))
            np.testing.assert_array_equal(values[:stop],raw_signals(time[:stop],*(x[:stop] for x in arrays)))
        take=np.flatnonzero(ids==k)
        at=time.searchsorted(clock[take])
        np.testing.assert_array_equal(time[at],clock[take])
        features[take]=values[at]
        print('FILTER RAW',symbol,len(take),flush=True)
    all_month=(keys//64).astype('datetime64[m]').astype('datetime64[M]')
    t=all_month[valid]
    x=np.column_stack((equal,a[:,2]-a[:,1],a[:,0]-equal,a[:,4]-a[:,1],a[:,5]-a[:,2],
                       b[:,4]-equal,b[:,5]-b[:,4],features,y[valid]))
    groups=state[valid]
    months,rows=np.unique(all_month,return_counts=True)
    cuts=np.r_[t.searchsorted(months),len(t)]
    grams=np.array([group_gram(groups[l:r],x[l:r]) for l,r in zip(cuts[:-1],cuts[1:])])
    monthly={}
    for i,m in enumerate(months):
        c=predict(grams,months,m)
        check=predict(grams[:i+1],months[:i+1],m)
        np.testing.assert_array_equal(c,check)
        monthly[str(m)]=dict(rows=int(rows[i]),labels=int(cuts[i+1]-cuts[i]),scores=score(grams[i],c).tolist())
    report=dict(monthly=monthly,names=NAMES,archive_sha256=digests,witness_sha256=sha(witness),
                source_sha256=sha(Path(__file__)),p241_sha256=sha(p241),inputs=sorted(paths))
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(out)
    print('COMPLETE',len(months),int(valid.sum()),flush=True)


if __name__=='__main__':
    main()

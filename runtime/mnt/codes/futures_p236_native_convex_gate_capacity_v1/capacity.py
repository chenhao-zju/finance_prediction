"""Exact hindsight capacity of pointwise bounded mixtures of P228 and P230."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(8*1024*1024),b''):
            h.update(buf)
    return h.hexdigest()


def projection(first,second,y,minimum,maximum):
    d=second-first
    a=first+minimum*d
    b=first+maximum*d
    lo=np.minimum(a,b)
    hi=np.maximum(a,b)
    def derivative(scale):
        lower=np.maximum(lo*scale-y,0.)
        upper=np.minimum(hi*scale-y,0.)
        return float(lower@lo+upper@hi)
    if derivative(0.)>=0.:
        return 0.,0.,0.
    maximum_scale=1.
    while derivative(maximum_scale)<0.:
        maximum_scale*=2.
        if maximum_scale>1e6:
            raise ValueError('no finite bracket for the cone scale')
    scale=brentq(derivative,0.,maximum_scale,xtol=1e-13)
    chosen=np.clip(y,scale*lo,scale*hi)
    signal=chosen@chosen
    np.testing.assert_allclose(chosen@y,signal,rtol=2e-10,atol=2e-12)
    fraction=float(np.count_nonzero((y>scale*lo)&(y<scale*hi))/len(y))
    return float(np.sqrt(signal/(y@y))),float(scale),fraction


def fixed(p,q,y):
    d=q-p
    xx,xd,dd=float(p@p),float(p@d),float(d@d)
    xy,dy=float(p@y),float(d@y)
    # The derivative numerator is linear in the single shared weight.
    intercept=dy*xx-xy*xd
    factor=dy*xd-xy*dd
    if factor==0.:
        candidate=[0.,1.]
    else:
        candidate=[0.,1.,np.clip(-intercept/factor,0.,1.)]
    result=[(float((xy+w*dy)/np.sqrt((xx+2*w*xd+w*w*dd)*(y@y))),float(w))
            for w in candidate]
    return max(result)


def main():
    source,witness,target=map(Path,sys.argv[1:])
    verified=json.loads(witness.read_text())
    archive_hash=sha(source)
    assert archive_hash==verified['archive_sha256']
    with np.load(source,allow_pickle=False) as z:
        assert z['names'].tolist()[1:3]==['p228','p230_full']
        keys,forecast,y=z['keys'],z['forecasts'],z['y']
    year=(keys//64).astype('datetime64[m]').astype('datetime64[Y]').astype(str)
    scored=np.isfinite(y)
    result={}
    for date in np.unique(year):
        mask=(year==date)&scored
        first,second=forecast[mask,1:3].T
        truth=y[mask].astype(float)
        combo=.5*(first+second)
        equal=float((combo@truth)/np.linalg.norm(combo)/np.linalg.norm(truth))
        np.testing.assert_allclose(equal,verified['annual_equal_ic'][date],atol=2e-12)
        bounds={}
        for h in (.05,.15,.25,.35,.5):
            best,s,inside=projection(first,second,truth,.5-h,.5+h)
            bounds[f'{h:.2f}']=dict(ic=best,cone_scale=s,interior_fraction=inside)
        values=[o['ic'] for o in bounds.values()]
        assert min(values)>=equal and (np.diff(values)>=-2e-12).all()
        fix,w=fixed(first,second,truth)
        result[date]=dict(labels=int(mask.sum()),fixed_equal=equal,hindsight_common_ic=fix,
                          hindsight_common_p230_weight=w,hindsight_row_gate=bounds)
        print('CAPACITY',date,round(fix,8),[round(o['ic'],8) for o in bounds.values()],flush=True)
    assert sum(o['labels'] for o in result.values())==9803226
    record=dict(annual=result,archive_sha256=archive_hash,witness_sha256=sha(witness),
                source_sha256=sha(Path(__file__)),rows=len(keys),labels=int(scored.sum()))
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    tmp.replace(target)


if __name__=='__main__':
    main()

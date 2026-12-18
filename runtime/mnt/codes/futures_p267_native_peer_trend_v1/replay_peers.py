"""Compare own, market, and same-sector multi-scale trend responses."""
import json
from pathlib import Path
import sys

import numpy as np

from replay_attribution import grouped_gram, raw_features
from replay_covariance import recent_weights
from replay_curvature import weight_direction
from replay_latent_price import sha
from run import GROUPS


NAMES=('p266','own','market','sector','market_half','sector_half','sector_increment')


def sector_ids(symbols):
    mapping={s:i for i,group in enumerate(GROUPS) for s in group}
    # The legacy P4 universe predates the project's LPG series PG.
    mapping['PG']=mapping['SC']
    missing=set(symbols)-mapping.keys()
    if missing:
        raise ValueError(f'Unmapped sector symbols: {sorted(missing)}')
    return np.array([mapping[s] for s in symbols])


def panel(clock, own, symbol, regions):
    """Construct returns from exactly the preceding clock minute, excluding self."""
    times, where=np.unique(clock,return_inverse=True)
    previous=times.searchsorted(times-1)
    available=times[previous]==times-1
    shape=(len(times),int(regions.max())+1,4)
    total=np.zeros(shape,dtype=np.float64)
    up=np.zeros_like(total)
    counts=np.zeros(shape[:-1],dtype=np.int32)
    sector=regions[symbol]
    np.add.at(total,(where,sector),own)
    np.add.at(up,(where,sector),np.sign(own))
    np.add.at(counts,(where,sector),1)
    offset=previous[where]
    # Recover this instrument's preceding row when it exists, then remove it.
    key=clock*64+symbol
    shifted=key-64
    ix=key.searchsorted(shifted)
    prior=(ix<len(key))&(key[np.minimum(ix,len(key)-1)]==shifted)
    value=np.zeros_like(own)
    value[prior]=own[ix[prior]]
    all_sum=total.sum(axis=1)
    all_counts=counts.sum(axis=1)
    g=total[offset,sector]-value
    gsign=up[offset,sector]-np.sign(value)
    n0=counts[offset,sector]-prior
    n1=all_counts[offset]-prior
    valid=available[where]&(n0>=2)&(n1>=5)
    market=np.divide(all_sum[offset]-value,n1[:,None],out=np.zeros_like(own),where=valid[:,None])
    local=np.divide(g,n0[:,None],out=np.zeros_like(own),where=valid[:,None])
    breadth=np.divide(gsign,n0[:,None],out=np.zeros_like(own),where=valid[:,None])
    diff=own-market
    within=own-local
    # Both peer branches use the same mask. The additional terms isolate
    # cross-sectional disagreement and directional breadth.
    ordinary=np.column_stack((market,diff*np.abs(diff)))
    close=np.column_stack((local-market,within*np.abs(within),own*breadth*np.abs(own)))
    return np.where(valid[:,None],np.column_stack((ordinary,close)),0.),valid


def scores(keys,y,state,anchor,data,visible):
    months=(keys//64).astype('datetime64[m]').astype('datetime64[M]')
    dates,begin,count=np.unique(months,return_index=True,return_counts=True)
    stores=[]
    train=[]
    for start,n in zip(begin,count):
        rows=slice(start,start+n)
        good=np.isfinite(y[rows])
        base=anchor[rows][good]
        target=y[rows][good]
        g=state[rows][good]%4
        x=np.column_stack((base,data[rows][good],target))
        support=visible[rows][good]
        stores.append((x,g,n,support))
        train.append(grouped_gram(x,g,4))
    train=np.array(train)
    result={}
    for m,(x,g,n,support) in zip(dates,stores):
        past=np.flatnonzero((dates>=m-13)&(dates<m-1))
        direction=np.zeros((len(x),3))
        p=x[:,0]
        if len(past)>=6:
            h=train[past]
            e=h[:,:,0,0].sum(axis=1)
            local=np.einsum('m,mgij->gij',recent_weights(past)*np.median(e)/e,h)
            total=local.sum(axis=0)
            slope=total[0,-1]/total[0,0]
            pooled=local+.25*(local[:,0,0]/total[0,0])[:,None,None]*total
            if slope>.05:
                for j,w in enumerate((12,20,32)):
                    selected=[*range(w+1),x.shape[1]-1]
                    gram=pooled[:,selected][:,:,selected]
                    b=weight_direction(gram,w,slope)
                    direction[:,j]=np.einsum('ij,ij->i',b[g],x[:,1:w+1])
        a,b,c=direction.T
        rows=np.column_stack((p,p+a,p+b,p+c,p+.5*b,p+.5*c,p+.5*(c-b),x[:,-1]))
        result[str(m)]=dict(rows=int(n),labels=len(x),gram=(rows.T@rows).tolist(),
                            covered_energy=float(np.square(x[support,-1]).sum()))
    return result


def main():
    raw,logs,out=map(Path,sys.argv[1:])
    base=logs/'futures_p231_native_extrema_fusion_v1'/'row_forecasts.npz'
    latest=logs/'futures_p266_native_trend_horizon_v1'/'row_forecasts.npz'
    witness=json.loads(base.with_name('archive_verification.json').read_text())
    export=json.loads(latest.with_suffix('.json').read_text())
    hashes=[sha(base),sha(latest)]
    assert hashes==[witness['archive_sha256'],export['output_sha256']]
    with np.load(base,allow_pickle=False) as a,np.load(latest,allow_pickle=False) as b:
        keys,y,end,state,symbols=(a[k] for k in ('keys','y','end','state','symbols'))
        np.testing.assert_array_equal(keys,b['keys'])
        p=b['prediction']
    regions=sector_ids(symbols)
    # The archived trend panel uses the same exact raw price paths in all controls.
    data,parts,paths=raw_features(raw,keys,y,end,symbols)
    del parts
    peers,visible=panel(keys//64,data[:,:4],keys%64,regions)
    design=np.column_stack((data,peers))
    monthly=scores(keys,y,state,p,design,visible)
    report=dict(names=NAMES,monthly=monthly,inputs=sorted(paths),archive_sha256=hashes,
                source_sha256=sha(Path(__file__)),segment_sha256=sha(Path(sys.modules[raw_features.__module__].__file__)))
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(out)
    print('COMPLETE',len(monthly),int(np.isfinite(y).sum()),flush=True)


if __name__=='__main__':
    main()

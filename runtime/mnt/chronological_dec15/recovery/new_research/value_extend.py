"""Cumulative raw inputs to forecasts. No grading, no network retraining."""
from value_issue import *
import argparse,extend_next,responses,liquidity
def deploy(cache,place,frozen,base,flow,shock,out,history,synthetic):
    dest=out/'ledger'
    issue(cache,base,dest,history,place,frozen,flow,shock)
    seal=audit(dest);spec=get(dest/'policy.json')
    keys=[];predictions=[]
    for m in spec['months']:
        with np.load(dest/(m+'.npz')) as f:keys.append(f['key']);predictions.append(f['prediction'])
    k=np.concatenate(keys);p=np.concatenate(predictions)
    assert np.all(np.diff(k)>0) and np.isfinite(p).all() and k[0]//64>get(history/'seal.json')['end']
    file=out/'predictions.npz'
    with file.open('xb') as f:np.savez_compressed(f,timestamp_minute=k//64,symbol_id=(k%64).astype('u1'),
                symbols=get(cache/'catalog.json')['names'],prediction=p)
    file.chmod(0o444)
    with np.load(file) as f:np.testing.assert_array_equal(f['prediction'],p)
    receipt=dict(rows=len(k),first=int(k[0]//64),last=seal['end'],seal=sha(dest/'seal.json'),
        parent=spec['parent'],upstream=spec['upstream'],base=seal['base'],synthetic=synthetic,
        digest=sha(file),entry=sha(Path(__file__)))
    lock(out/'receipt.json',receipt);print(receipt)
def extend(raw,work,out,start_at,end,previous=None):
    history,flow,shock,base,original=DIR/'ledger',ROOT/'ledger',ROOT/'shock/ledger',BASE/'ledger',BASE.parent/'ledger'
    if previous is not None:
        history=previous/'ledger';flow=previous/'flow/ledger';shock=previous/'shock/ledger'
        base=previous/'flow/upstream/ledger';original=previous/'flow/upstream/base'
    assert audit(history)['base']==sha(base/'seal.json')
    assert get(history/'policy.json')['upstream']==[sha(v/'seal.json') for v in [flow,shock]]
    assert start(start_at)>get(history/'seal.json')['end']
    assert not out.exists() and not work.exists()
    out.mkdir(parents=True);work.mkdir(parents=True)
    extend_next.extend(raw,work/'flow',out/'flow',flow,base,original,start_at,end)
    cache=work/'flow/market';new_base=out/'flow/upstream/ledger'
    shock_issue.issue(cache,new_base,out/'shock/ledger',shock)
    liquidity.build_raw(raw,cache,work/'liquidity',end)
    responses.create(cache,work/'networks',work/'flow/upstream/base')
    deploy(cache,work/'liquidity',work/'networks',new_base,out/'flow/ledger',out/'shock/ledger',out,history,False)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for n in ('raw','work','out','previous'):a.add_argument('--'+n,type=lambda x:Path(x).resolve(),required=n!='previous')
    a.add_argument('--start',dest='start_at',required=True);a.add_argument('--end',required=True)
    extend(**vars(a.parse_args()))


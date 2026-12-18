"""Raw cumulative CSV -> time-eligible frozen forecasts -> locked response graph output."""
from transmit import *
import argparse,value_extend
def continuation(root):
    return [root/'flow/upstream/ledger',root/'flow/ledger',root/'shock/ledger',root/'ledger']
def append(cache,raw,frozen,src,history,out,synthetic):
    audit(history)
    d=out/'ledger'
    issue(d,cache,raw,frozen,src,history)
    seal=audit(d);order=get(d/'policy.json')['months']
    keys=[];vals=[]
    for m in order:
        with np.load(d/(m+'.npz')) as z:keys.append(z['key']);vals.append(z['prediction'])
    key=np.concatenate(keys);v=np.concatenate(vals)
    assert np.all(np.diff(key)>0) and np.isfinite(v).all()
    assert key[0]//64>get(history/'seal.json')['end']
    path=out/'predictions.npz'
    with path.open('xb') as f:np.savez_compressed(f,timestamp_minute=key//64,symbol_id=(key%64).astype('u1'),
            symbols=get(cache/'catalog.json')['names'],prediction=v)
    path.chmod(0o444)
    with np.load(path) as f:np.testing.assert_array_equal(f['prediction'],v)
    record=dict(rows=len(key),first=int(key[0]//64),last=seal['end'],parent=sha(history/'seal.json'),
        upstream=seal['upstream'],seal=sha(d/'seal.json'),digest=sha(path),entry=sha(Path(__file__)),synthetic=synthetic)
    lock(out/'receipt.json',record);print(record,flush=True)
def extend(raw,work,out,start_at,end,previous=None):
    history=DEST/'ledger' if previous is None else previous/'ledger'
    parent=None if previous is None else previous/'inputs'
    spec=audit(history)
    assert spec['upstream']==verify_prior(SOURCES if parent is None else continuation(parent))
    assert start_at and start(start_at)>spec['end'] and start(start_at)<start(end)+1440
    assert not work.exists() and not out.exists()
    work.mkdir(parents=True);out.mkdir(parents=True)
    value_extend.extend(raw,work/'inputs',out/'inputs',start_at,end,parent)
    branch=work/'inputs'
    append(branch/'flow/market',branch/'liquidity',branch/'networks',continuation(out/'inputs'),history,out,False)
if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    for n in ('raw','work','out','previous'):args.add_argument('--'+n,type=lambda x:Path(x).resolve(),required=n!='previous')
    args.add_argument('--start',dest='start_at',required=True);args.add_argument('--end',required=True)
    extend(**vars(args.parse_args()))


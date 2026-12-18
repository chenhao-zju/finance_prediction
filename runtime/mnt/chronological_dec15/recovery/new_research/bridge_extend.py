"""Append predictions from cumulative raw bars. Never call an evaluator here."""
from bridge_live import *
import transmit_extend as te
import argparse
def append(work,inputs,out,previous=None,synthetic=False):
    history=OUT/'ledger' if previous is None else previous/'ledger'
    graph=tx.DEST/'ledger' if previous is None else previous/'graph/ledger'
    assert audit(history)['graph']==sha(graph/'seal.json')
    market=work/'flow/market';liq=work/'liquidity';net=work/'networks'
    controls=out/'controls';new=out/'graph/ledger'
    tx.issue(new,market,liq,net,te.continuation(inputs),graph,controls)
    d=out/'ledger'
    issue(d,new,controls,market,work/'flow/upstream/base',net,history)
    seal=audit(d);seq=get(d/'policy.json')['months']
    arrays=[restore(d/(m+'.npz')) for m in seq]
    k,p=[np.concatenate([x[name] for x in arrays]) for name in ['key','prediction']]
    assert (np.diff(k)>0).all() and np.isfinite(p).all() and k[0]//64>get(history/'seal.json')['end']
    file=out/'predictions.npz'
    with file.open('xb') as f:np.savez_compressed(f,timestamp_minute=k//64,symbol_id=(k%64).astype('u1'),
                symbols=get(market/'catalog.json')['names'],prediction=p)
    file.chmod(0o444)
    with np.load(file) as f:np.testing.assert_array_equal(f['prediction'],p)
    record=dict(rows=len(k),first=int(k[0]//64),end=seal['end'],seal=sha(d/'seal.json'),graph=seal['graph'],
      parent=sha(history/'seal.json'),synthetic=synthetic,digest=sha(file),entry=sha(Path(__file__)))
    lock(out/'receipt.json',record);print(record,flush=True)
def extend(raw,work,out,start_at,end,previous=None):
    history=OUT/'ledger' if previous is None else previous/'ledger'
    parent=None if previous is None else previous/'inputs'
    assert start(start_at)>audit(history)['end'] and start(start_at)<start(end)+1440
    assert not work.exists() and not out.exists()
    work.mkdir(parents=True);out.mkdir(parents=True)
    te.value_extend.extend(raw,work/'inputs',out/'inputs',start_at,end,parent)
    append(work/'inputs',out/'inputs',out,previous)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for n in ('raw','work','out','previous'):a.add_argument('--'+n,type=lambda s:Path(s).resolve(),required=n!='previous')
    a.add_argument('--start',dest='start_at',required=True);a.add_argument('--end',required=True)
    extend(**vars(a.parse_args()))


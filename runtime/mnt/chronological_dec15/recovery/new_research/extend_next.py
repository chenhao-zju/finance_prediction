"""Append cumulative raw data, preserving historical forecasts. No performance calculations."""
from issue_next import *
import argparse,subprocess
def export(out,base,history,work,synthetic):
    dest=out/'ledger'
    issue(work,base,dest,history)
    seal=audit(dest)
    symbols=get(work/'catalog.json')['names']
    order=get(dest/'policy.json')['months']
    parts=[]
    for m in order:
        with np.load(dest/(m+'.npz')) as u:parts.append((u['key'],u['prediction']))
    k,p=[np.concatenate(a) for a in zip(*parts)]
    assert (np.diff(k)>0).all() and np.isfinite(p).all()
    file=out/'predictions.npz'
    with file.open('xb') as f:np.savez_compressed(f,timestamp_minute=k//64,symbol_id=(k%64).astype('u1'),symbols=symbols,prediction=p)
    file.chmod(0o444)
    with np.load(file) as u:np.testing.assert_array_equal(p,u['prediction'])
    receipt=dict(rows=len(k),digest=sha(file),first=int(k[0]//64),last=seal['end'],parent=sha(history/'seal.json'),
             seal=sha(dest/'seal.json'),base=seal['base'],synthetic=synthetic,entry=sha(Path(__file__)))
    lock(out/'receipt.json',receipt);print(receipt)
def extend(raw,work,out,history,upstream,original,start_at,end):
    hist=audit(history);parent=recovery.audit(upstream)
    assert hist['base']==sha(upstream/'seal.json') and parent['base']==sha(original/'seal.json')
    assert start(start_at)>hist['end'] and start(start_at)<start(end)+1440
    # Refuse to skip any newly observed bars before the requested start.
    if start(start_at)>hist['end']+1:
        for name in get(BASE.parent/'raw_manifest.json'):
            t=pd.read_csv(raw/(name+'.csv'),usecols=['Time']).Time.str[:16].to_numpy('datetime64[m]').astype('i8')
            assert not np.any((t>hist['end'])&(t<start(start_at))), 'gap in requested continuation'
    assert not work.exists() and not out.exists()
    work.mkdir(parents=True);out.mkdir(parents=True)
    subprocess.run([sys.executable,'-B',str(BASE/'deploy.py'),'--raw',str(raw),'--history',str(upstream),
        '--base-history',str(original),'--work',str(work/'upstream'),'--out',str(out/'upstream'),
        '--start',start_at,'--end',end],cwd=str(BASE),check=True)
    cache=work/'market'
    generate(raw,cache,end,False);support(cache)
    receipt=get(out/'upstream/base/bars.json')
    for name,row in receipt['files'].items():assert row['sha']==get(cache/'catalog.json')['raw'][name]['sha']
    export(out,out/'upstream/ledger',history,cache,False)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ['raw','work','out']:parser.add_argument('--'+n,type=lambda s:Path(s).resolve(),required=True)
    for n,d in [('history',ROOT),('upstream',BASE),('original',BASE.parent)]:
        parser.add_argument('--'+n,type=lambda s:Path(s).resolve(),default=d/'ledger')
    parser.add_argument('--start',dest='start_at',required=True);parser.add_argument('--end',required=True)
    extend(**vars(parser.parse_args()))


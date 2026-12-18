"""Extract the historical preselected readout, without any outcome or evaluation table."""
from session_live import *
import session_extend as upstream
import argparse
PINNED='5f9dcb3c17c5052c1a5301452013ab3cb4c35c591770299622c10da2326a196d'
ARCHIVE=Path('/tmp/dec15_fixed_readout')
def emit(chain,graph,source,cache,nets,liq,dest,mode):
    seal=audit(chain);bl.audit(graph);spec=get(chain/'policy.json')
    assert spec['graph']==sha(graph/'seal.json') and spec['source']==sha(source/'ready.json')
    assert spec['frozen']==sha(nets/'manifest.json')
    if mode=='historical':assert sha(chain/'seal.json')==PINNED
    grid,j=options();assert spec['warm']==j and tuple(spec['rule'][j])==grid[j]
    assert grid[j]==('pair',3,3.)
    dest.mkdir(parents=True,exist_ok=False);parts=[];archive={}
    for m in spec['months']:
        card=get(chain/(m+'.json'))
        rec=retrieve(chain/(m+'.npz'),card['lock'])
        assert card['input']==sha(graph/(m+'.json'))
        parent=restore(graph/(m+'.npz'))
        key,s,limit=signal(source,m,nets,cache,liq)
        np.testing.assert_array_equal(key,rec['key']);np.testing.assert_array_equal(key,parent['key'])
        assert limit<start(m) and hashlib.sha256(s.tobytes()).hexdigest()==card['features']
        fixed,issued=outputs(parent['prediction'],s,rec['w'],rec['vote']).T
        np.testing.assert_array_equal(issued,rec['prediction'])
        w=rec['w'][:,j]
        assert (w[2:]==0).all() and np.isfinite(fixed).all()
        np.testing.assert_allclose(parent['prediction'].astype(float)+s[:,:2].astype(float)@w[:2],fixed,rtol=2.e-7,atol=1.e-10)
        archive[m]=dict(source=sha(chain/(m+'.json')),coef=w[:2].tolist(),rows=len(key),
          forecast=hashlib.sha256(fixed.tobytes()).hexdigest())
        parts.append((key,fixed))
        print('readout',m,len(key),flush=True)
    k,p=[np.concatenate(a) for a in zip(*parts)];assert (np.diff(k)>0).all()
    path=dest/'predictions.npz'
    compressed(path,timestamp_minute=k//64,symbol_id=(k%64).astype('u1'),
        symbols=get(cache/'catalog.json')['names'],prediction=p)
    result=dict(code=sha(Path(__file__)),seal=sha(chain/'seal.json'),mode=mode,rule=grid[j],index=j,
                archive_sha=sha(path),months=archive,count=len(p),end=int(k[-1]//64))
    lock(dest/'receipt.json',result);print('sealed',mode,len(p),result['archive_sha'],flush=True)
def appended(work,inputs,dest,mode):
    core=work/'inputs/inputs'
    emit(inputs/'ledger',inputs/'inputs/ledger',work/'extra',core/'flow/market',core/'networks',core/'liquidity',dest,mode)
def deploy(raw,work,out,start_at,end,previous=None):
    assert not work.exists() and not out.exists()
    parent=None if previous is None else previous/'inputs'
    if previous is not None:
        receipt=get(previous/'fixed/receipt.json')
        assert receipt['seal']==sha(parent/'ledger/seal.json') and receipt['archive_sha']==sha(previous/'fixed/predictions.npz')
    upstream.extend(raw,work,out/'inputs',start_at,end,parent)
    appended(work,out/'inputs',out/'fixed','append')
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for n in ('raw','work','out','previous'):a.add_argument('--'+n,type=lambda s:Path(s).resolve(),required=n!='previous')
    a.add_argument('--start',dest='start_at',required=True);a.add_argument('--end',required=True)
    deploy(**vars(a.parse_args()))

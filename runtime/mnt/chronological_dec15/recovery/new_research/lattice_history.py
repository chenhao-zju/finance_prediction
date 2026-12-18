"""Use only the two calendar passes for model selection. No test input or score files."""
from tape import *
from synchronous_dev import ic,read,save,restore,data,CACHE,DEPOT
from condition_history import TRIAL as ARCHIVE
from itertools import product
import settled_dev as first
from synchronous_core import emit
import lattice_dev as previous
TRIAL=Path('/tmp/dec15_lattice_history')
def run():
    a=get(ROOT/'condition_history.json')
    assert a['code']==sha(ROOT/'condition_history.py') and a['source']==sha(ROOT/'parity_validation.json')
    assert a['liquidity']==sha(ROOT/'liquidity.py') and a['rows']==6214577
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    prior=get(ROOT/'settled_validation.json')
    assert prior['code']==sha(ROOT/'settled_dev.py') and prior['archive']==sha(ROOT/'condition_history.json')
    assert prior['grid'][prior['winner']]==['state',0,.3,'endpoint']
    prev=get(ROOT/'lattice_validation.json')
    assert prev['code']==sha(ROOT/'lattice_dev.py') and prev['prior']==sha(ROOT/'settled_validation.json')
    assert prev['grid'][prev['winner']]==['narrow',0,30.]
    TRIAL.mkdir(exist_ok=False)
    folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=read(ARCHIVE/(m+'.npz'),h);k,c,p,u=[z[i] for i in ['k','c','p','u']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            if len(hist)>=2:
                theta=read(first.TRIAL/(m+'-issued.npz'),prior['folds'][m])['w'][:,prior['winner']]
                f=first.design(k,p,z['b'],u,z['age'],z['micro'],z['x'])
                assert not theta[108:].any()
                p=emit(p,f[:,:108],theta[:108])
                w=read(previous.TRIAL/(m+'-issued.npz'),prev['folds'][m])['w'][:,prev['winner']]
                assert not w[36:].any()
                raw=previous.inputs(p,u,z['age'],z['micro'])
                features=previous.design(k,raw,[],m)
                p=emit(p,features[:,:36],w[:36])
            hist.append(m)
            records[m]=save(TRIAL/(m+'.npz'),k=k,c=c,p=p,u=u,age=z['age'],micro=z['micro'])
            if len(hist)>2:
                y,e=truth(k,c);ok=np.isfinite(y);assert e.max()<end
                val=np.column_stack([p,y]).astype(float)
                sums.append(np.stack([val[q].T@val[q] for q in (ok,ok&(u[:,15]>0),ok&(u[:,20]>.95))]))
            print('ready',m,len(p),flush=True)
        assert len(sums)==10
        scores=ic(np.stack([sum(sums[:5]),sum(sums[5:]),sum(sums)]))
        np.testing.assert_allclose(scores[:,:,0],np.array(prev['scores'][year]['scores'])[:,:,prev['winner']+1],rtol=1.e-10,atol=1.e-12)
        summary[year]=scores.tolist()
    assert n==6214577
    lock(ROOT/'lattice_history.json',dict(code=sha(Path(__file__)),archive=sha(ROOT/'condition_history.json'),prior=sha(ROOT/'lattice_validation.json'),rows=n,
       scores=summary,files=records))
if __name__=='__main__':run()


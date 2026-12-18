"""Use only the two calendar passes for model selection. No test input or score files."""
from tape import *
from synchronous_dev import ic,read,save,restore,data,CACHE,DEPOT
from lattice_history import TRIAL as ARCHIVE
from itertools import product

from synchronous_core import emit
import edge_dev as previous
TRIAL=Path('/tmp/dec15_fills_history')
def load_month(m,record):
    assert m<'2018-01'
    hist=get(ROOT/'lattice_history.json')
    z=read(ARCHIVE/(m+'.npz'),hist['files'][m])
    add=read(TRIAL/(m+'.npz'),record)
    assert digest(z['k'])==add['keys'] and len(add['p'])==len(z['p'])
    return dict(z,p=add['p'])
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def run():
    a=get(ROOT/'lattice_history.json')
    assert a['code']==sha(ROOT/'lattice_history.py') and a['prior']==sha(ROOT/'lattice_validation.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    prev=get(ROOT/'edge_validation.json')
    assert prev['code']==sha(ROOT/'edge_dev.py') and prev['archive']==sha(ROOT/'lattice_history.json')
    assert prev['grid'][prev['winner']]==['frequency',0,3.]
    TRIAL.mkdir(exist_ok=False)
    folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=read(ARCHIVE/(m+'.npz'),h);k,c,p,u=[z[i] for i in ['k','c','p','u']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            features=previous.design(k,c,p,u,z['age'],z['micro'])
            if len(hist)>=2:
                w=read(previous.TRIAL/(m+'-issued.npz'),prev['folds'][m])['w'][:,prev['winner']]
                assert not w[48:].any()
                expected=previous.fit(hist,m,[prev['grid'][prev['winner']]])[:,0]
                np.testing.assert_array_equal(expected,w)
                p=emit(p,features[:,:48],w[:48])
            hist.append(previous.observe(m,k,c,z['p'],features,end))
            records[m]=save(TRIAL/(m+'.npz'),keys=digest(k),p=p)
            rebuilt=load_month(m,records[m])
            np.testing.assert_array_equal(rebuilt['p'],p)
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
    lock(ROOT/'fills_history.json',dict(code=sha(Path(__file__)),archive=sha(ROOT/'lattice_history.json'),prior=sha(ROOT/'edge_validation.json'),rows=n,
       scores=summary,files=records))
if __name__=='__main__':run()



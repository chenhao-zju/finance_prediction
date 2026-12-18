"""Only dated historical forecasts and observed pre-2018 quotes enter this comparison."""
import synchronous_core as sync
from synchronous_dev import ic,read,save,restore,STORE,data,CACHE,DEPOT,TRIAL as SOURCE
from memory_source import DEST
from tape import *
from itertools import product
import memory_dev as recurrent
import forest_source as paired
import forest_dev as control
import parity_source as direction
import parity_dev as prior_dev
TRIAL=Path('/tmp/dec15_condition_history')
def run():
    a=get(ROOT/'synchronous_history.json')
    assert a['code']==sha(ROOT/'synchronous_history.py') and a['parent']==sha(ROOT/'auction_validation.json')
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    prev=get(ROOT/"synchronous_validation.json");j=prev["winner"];assert prev["core"]==sha(ROOT/"synchronous_core.py") and prev["code"]==sha(ROOT/"synchronous_dev.py")
    evidence=get(ROOT/'memory_archive.json')
    assert evidence['code']==sha(ROOT/'memory_source.py')
    base=get(ROOT/'memory_validation.json');mid=base['winner']
    assert base['archive']==sha(ROOT/'memory_archive.json') and base['code']==sha(ROOT/'memory_dev.py')
    tree=get(ROOT/'forest_archive.json');assert tree['code']==sha(ROOT/'forest_source.py')
    assert tree['context']==sha(ROOT/'lagged_archive.py')
    valid=get(ROOT/'forest_validation.json');winner=valid['winner']
    assert valid['archive']==sha(ROOT/'forest_archive.json') and valid['code']==sha(ROOT/'forest_dev.py')
    raw=get(ROOT/'parity_archive.json');assert raw['code']==sha(ROOT/'parity_source.py')
    assert raw['original']==sha(ROOT/'memory_archive.json')
    prior=get(ROOT/'parity_validation.json')
    assert prior['archive']==sha(ROOT/'parity_archive.json') and prior['code']==sha(ROOT/'parity_dev.py')
    assert prior['prior']==sha(ROOT/'forest_validation.json')
    TRIAL.mkdir(exist_ok=True);assert not any(TRIAL.iterdir())
    folds={};records={};summary={};tests={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[];past=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            v=read(STORE/(m+'.npz'),h);k,c,p=[v[x] for x in ['k','c','p']]
            assert v['cut']<start(m) and k[-1]//64<start('2018-01')
            z=data(CACHE,DEPOT,m);np.testing.assert_array_equal(k,z['k']);u=z['lq']
            end=start(str(np.datetime64(m)+1));n+=len(k)
            if len(past)>=2:
                weights=read(SOURCE/(m+'-issued.npz'),prev['folds'][m])['w'][:,j]
                p=sync.emit(p,sync.design(k,p,past,m),weights)
            past.append(read(SOURCE/(m+'.npz'),prev['files'][m]))
            xx=read(DEST/(m+'.npz'),evidence['files'][m])
            np.testing.assert_array_equal(xx['k'],k)
            assert evidence['years'][year]['last']<start(m)
            seq=recurrent.design(p,u,z['micro'][:,11],z['h'][:,22],xx['x'])
            if len(hist)>=2:
                v=read(recurrent.TRIAL/(m+'-issued.npz'),base['folds'][m])['w'][:,mid]
                p=sync.emit(p,seq,v)
            tt=read(paired.DEST/(m+'.npz'),tree['files'][m]);np.testing.assert_array_equal(tt['k'],k)
            assert tree['years'][year]['last']<start(m)
            overlay=control.design(p,u,z['micro'][:,11],z['h'][:,22],tt['x'])
            if len(hist)>=2:
                theta=read(control.TRIAL/(m+'-issued.npz'),valid['folds'][m])['w'][:,winner]
                p=sync.emit(p,overlay,theta)
            h0=read(direction.RECORD/(m+'.npz'),raw['files'][m])
            np.testing.assert_array_equal(h0['k'],k)
            basep=p.copy()
            if len(hist)>=2:
                wp=read(prior_dev.TRIAL/(m+'-issued.npz'),prior['folds'][m])['w'][:,prior['winner']]
                p=sync.emit(p,h0['x'],wp)
                np.testing.assert_array_equal(wp[:128],0.);np.testing.assert_array_equal(wp[192:],0.)
                np.testing.assert_array_equal(p,sync.emit(basep,h0['x'][:,128:192],wp[128:192]))
            assert p.shape==k.shape and np.isfinite(p).all()
            hist.append(m)
            records[m]=save(TRIAL/(m+'.npz'),k=k,c=c,p=p,b=basep,u=u,age=z['h'][:,22],micro=z['micro'],x=h0['x'][:,128:192])
            print('cached',m,len(k),flush=True)
    assert n==6214577 and len(records)==24
    lock(ROOT/'condition_history.json',dict(files=records,rows=n,source=sha(ROOT/'parity_validation.json'),code=sha(Path(__file__)),liquidity=sha(ROOT/'liquidity.py'),cache=sha(CACHE/'catalog.json')))
if __name__=='__main__':run()


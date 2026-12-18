"""Key-matched 2016/2017 snapshots before any model comparison."""
from tape import *
from synchronous_dev import read,save,STORE
import trajectory_history as top
from lattice_history import TRIAL as prices
from condition_history import TRIAL as seq
from fills_history import TRIAL as active
BASE=Path('/tmp/dec16_layers_history')
def run():
    assert __debug__
    groups={'synchronous':STORE,'condition':seq,'lattice':prices,'fills':active,'trajectory':top.TRIAL}
    files={};evidence={};checks={};rows=0
    months=[str(v) for v in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    for name in groups:
        f=ROOT/(name+'_history.json');s=get(f)
        assert s['code']==sha(ROOT/(name+'_history.py')) and list(s['files'])==months
        evidence[name]=sha(f);files[name]=s['files']
    BASE.mkdir(exist_ok=True)
    for m in months:
        z={n:read(path/(m+'.npz'),files[n][m]) for n,path in groups.items()}
        h=z['synchronous'];k=h['k'];c=h['c'];rows+=len(k)
        assert k[0]//64>=start(m) and k[-1]//64<start(str(np.datetime64(m)+1))
        assert h['cut']<start(m) and (np.diff(k)>0).all()
        for n in ['condition','lattice']:
            np.testing.assert_array_equal(k,z[n]['k']);np.testing.assert_array_equal(c,z[n]['c'])
        for n in ['fills','trajectory']:assert top.digest(k)==z[n]['keys']
        u=z['lattice']['u'];np.testing.assert_array_equal(u,z['condition']['u'])
        x=np.column_stack([h['p'],z['condition']['b'],z['condition']['p'],z['lattice']['p'],z['fills']['p'],z['trajectory']['p']]).astype('f4')
        assert np.isfinite(x).all() and np.isfinite(u).all()
        if m[5:] in ['01','02']:assert not np.diff(x,axis=1).any()
        f=BASE/(m+'.npz')
        data=dict(k=k,c=c,x=x,u=u,age=z['lattice']['age'],vol=z['lattice']['micro'][:,11])
        if not f.exists():save(f,**data)
        sig=sha(f);v=read(f,sig)
        for key,val in data.items():np.testing.assert_array_equal(val,v[key])
        checks[m]=sig
        print('matched',m,len(k),flush=True)
    assert rows==6214577
    lock(ROOT/'layers_archive.json',dict(code=sha(Path(__file__)),proof=evidence,rows=rows,files=checks))
if __name__=='__main__':run()


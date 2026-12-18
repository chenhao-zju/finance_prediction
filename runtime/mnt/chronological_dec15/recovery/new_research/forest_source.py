"""Paired frozen trees and their boosting paths. No training or selection on the project test."""
from tape import *
from catboost import CatBoostRegressor
from signals import save,restore
from horizons import CACHE
from lagged_archive import context,lag
PROJECT=Path('/mnt/codes/futures_project')
sys.path.insert(0,str(PROJECT))
import train as archived
DEST=Path('/tmp/dec15_forest_pretest')
DEPTH=(50,150,300,600)
LOG=Path('/mnt/logs/futures_context_tree_v1')
def models(year):
    assert year in (2016,2017)
    path=Path('/mnt/models/futures_context_tree_v1')/('y'+str(year));log=LOG/path.name
    source=Path('/mnt/codes/futures_expanded2017_v1/historical_context_tree.py')
    assert sha(source)==get(LOG/'environment.json')['source_sha256']
    plan=get(LOG/'plan.json');ev={};objects=[]
    for name,n in [('base',37),('peer_delay1',46)]:
        r=get(log/(name+'_fit.json'));pr=r['provenance'];file=path/(name+'.cbm')
        assert r['plan']==plan and pr['year']==year and pr['kind']==name and pr['columns']==n
        assert pr['max_label_end']<start(str(year)+'-01') and r['sha256']==sha(file)
        result=get(log/(name+'_result.json'));assert result['model_sha256']==r['sha256']
        net=CatBoostRegressor().load_model(str(file))
        assert net.tree_count_==600 and len(net.feature_names_)==n
        objects.append((net,n))
        ev[str(file)]=dict(sha=sha(file),original=result['prediction_sha256'],audit=sha(log/(name+'_fit.json')))
        if n==37:base=pr
        else:assert all(pr[v]==base[v] for v in ['train_key_sha256','rows','max_label_end','validation_rows'])
    return objects,path,dict(models=ev,rows=base['rows'],last=base['max_label_end'],keys=base['train_key_sha256'],count=base['validation_rows'])
def apply(objects,x,valid):
    vals=[]
    for net,n in objects:
        v=x[:,:n].copy();v[~np.isfinite(v)]=np.nan
        for depth in DEPTH:
            p=(net.predict(v,ntree_end=depth,thread_count=4)/1000).astype('f4')
            p[~valid]=0;vals.append(p)
    a=np.column_stack(vals)
    assert a.shape==(len(x),8) and np.isfinite(a).all()
    return a
def run():
    cat=get(CACHE/'catalog.json');files={};proof={}
    DEST.mkdir(exist_ok=True)
    for year in (2016,2017):
        objects,path,meta=models(year);lo=str(year)+'-01-01';hi=str(year+1)+'-01-01'
        tr=archived.load_partition('2013-01-01',lo,True,stride=1,max_rows=10**12)
        assert tr['symbols']==cat['names']
        assert meta['rows']==len(tr['t']) and meta['last']==tr['end'].max() and (tr['end']>tr['t']).all()
        assert hashlib.sha256(tr['t'].tobytes()+tr['sid'].tobytes()).hexdigest()==meta['keys']
        del tr
        print('verified training',year,meta['rows'],meta['last'],flush=True)
        va=archived.load_partition(lo,hi)
        k=va['t']*64+va['sid'];order=k.argsort();k=k[order]
        assert len(k)==meta['count'] and k[-1]//64<start(hi) and k[0]//64>=start(lo)
        for name in cat['names']:
            path0=archived.CACHE/name
            assert get(path0/'meta.json')['source_sha256']==cat['raw'][name]['sha']
            t=np.load(path0/'t.npy',mmap_mode='r');i=t.searchsorted(start(lo))
            assert not (0<i<len(t) and t[i-1]==t[i]-1)
        x=va['x'][order];z=context(k,x[:,[0,2,5]]);previous=lag(k,z)
        end=int(k.searchsorted((k[len(k)//2]//64+1)*64))
        np.testing.assert_array_equal(previous[:end],lag(k[:end],context(k[:end],x[:end,[0,2,5]])))
        p=apply(objects,np.column_stack((x,previous)),va['close_valid'][order])
        for col,family in [(3,'base'),(7,'peer_delay1')]:
            f=path/(family+'_validation.npy')
            assert sha(f)==meta['models'][str(path/(family+'.cbm'))]['original']
            ref=np.load(f)[order]
            print('match',year,family,len(ref),np.max(abs(ref-p[:,col])),flush=True)
            np.testing.assert_array_equal(ref,p[:,col])
        for mo in np.arange(np.datetime64(lo,'M'),np.datetime64(hi,'M')):
            m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64]);dest=DEST/(m+'.npz')
            if dest.exists():
                a=restore(dest);np.testing.assert_array_equal(a['k'],k[i:j]);np.testing.assert_array_equal(a['x'],p[i:j]);files[m]=sha(dest)
            else:files[m]=save(dest,k=k[i:j],x=p[i:j])
        proof[str(year)]=dict(**meta,prefix=end)
    lock(ROOT/'forest_archive.json',dict(code=sha(Path(__file__)),context=sha(ROOT/'lagged_archive.py'),train=sha(PROJECT/'train.py'),years=proof,files=files))
if __name__=='__main__':run()


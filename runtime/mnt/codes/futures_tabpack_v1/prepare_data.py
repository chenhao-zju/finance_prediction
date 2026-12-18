"""Materialize audited pre2018 inputs with the original runtime before changing Torch."""
import json,hashlib,sys
from pathlib import Path
sys.path.insert(0,'/mnt/codes/futures_early_stop_replication_v1')
import replicate_early_stop as source
base=source.base
import numpy as np
from train import scaler,normalize,metrics
ROOT=Path('/mnt/logs/futures_tabpack_v1')
DATA=Path('/tmp/futures_tabpack_development_v1')

def main():
    ROOT.mkdir(exist_ok=True);DATA.mkdir(exist_ok=True);engine=base.base.engine
    plan=dict(folds=[2016,2017],train_start='2013-01-01',inputs='all original46features, same canonical mature rows; train-only mean/std then clip8, original runtime normalization materialized before newer Torch training',data_root=str(DATA),numerical_scope='timestamps strictly before2018; no target-year training or evaluation',source_sha256=engine.sha(Path(__file__)),feature_manifest_sha256=engine.sha(base.base.ROOT/'feature_manifest.json'),reference_audit_sha256=engine.sha(source.ROOT/'independent_audit.json'))
    assert json.loads((source.ROOT/'independent_audit.json').read_text())['passed'];assert not (ROOT/'preparation_plan.json').exists();engine.dump(ROOT/'preparation_plan.json',plan);features={}
    for s,e in json.loads((base.base.ROOT/'feature_manifest.json').read_text())['symbols'].items():
        path=base.base.FEATURES/f'{s}.npy';assert engine.sha(path)==e['sha256'];features[s]=np.load(path,mmap_mode='r')
    manifest={}
    for year in [2016,2017]:
        cutoff,stop=f'{year}-01-01',f'{year+1}-01-01';d=base.load_features('2013-01-01',cutoff,True,features);v=base.load_features(cutoff,stop,False,features);v['y'][v['end']>=engine.minute(stop)]=np.nan;mean,std=scaler(d['x']);folder=DATA/str(year);folder.mkdir(exist_ok=True);entry=dict(train_rows=len(d['y']),query_rows=len(v['y']),max_train_label_end=int(d['end'].max()),training_keys_sha256=hashlib.sha256(d['t'].tobytes()+d['sid'].tobytes()).hexdigest(),symbols=d['symbols'],files={},controls={});assert entry['max_train_label_end']<engine.minute(cutoff)
        def save(name,a):
            path=folder/(name+'.npy');np.save(path,a);entry['files'][name]=dict(shape=list(a.shape),dtype=str(a.dtype),sha256=engine.sha(path))
        save('mean',mean);save('std',std)
        for prefix,data in [('train',d),('query',v)]:
            for name in ['x','y','t','sid','end','close_valid']:save(prefix+'_'+name,normalize(data[name],mean,std) if name=='x' else data[name])
        for epoch in [4,8]:
            path=source.ROOT/str(year)/f'e{epoch:02d}.npz';record=json.loads((source.ROOT/'results.json').read_text())[str(year)][f'e{epoch:02d}'];assert engine.sha(path)==record['sha256']
            with np.load(path) as z:
                np.testing.assert_array_equal(z['timestamp_minute'],v['t']);np.testing.assert_array_equal(z['symbol_id'],v['sid']);p=z['ensemble'];assert z['symbols'].tolist()==d['symbols']
            tag=f'tabm_two_seed_e{epoch:02d}';save(tag,p);actual=metrics(p,v['y']);np.testing.assert_allclose(actual['ic'],record['ensemble_metrics']['ic'],rtol=1e-12,atol=1e-12);entry['controls'][tag]=dict(epoch=epoch,metrics=actual,path=str(path),source_sha256=record['sha256'])
        path=base.ROOT/str(year)/'plain.npz';record=json.loads((base.ROOT/'results.json').read_text())[str(year)]['plain'];assert engine.sha(path)==record['sha256']
        with np.load(path) as z:
            np.testing.assert_array_equal(z['timestamp_minute'],v['t']);np.testing.assert_array_equal(z['symbol_id'],v['sid']);p=z['prediction']
        save('native_global8',p);entry['controls']['native_global8']=dict(metrics=metrics(p,v['y']),path=str(path),source_sha256=record['sha256']);manifest[str(year)]=entry;print('PREPARED',year,entry['train_rows'],entry['query_rows'],flush=True);del d,v
    engine.dump(ROOT/'data_manifest.json',dict(plan=plan,years=manifest));print('TABPACK_DATA_READY',flush=True)
if __name__=='__main__':main()

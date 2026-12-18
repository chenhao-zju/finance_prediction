"""Train-only quantile-normal input recipe from official TabPack example; labels untouched."""
import copy,hashlib,json,os
from pathlib import Path
import numpy as np
import sklearn
from sklearn.preprocessing import QuantileTransformer
ROOT=Path('/mnt/logs/futures_tabpack_quantile_v1')
DATA=Path('/tmp/futures_tabpack_quantile_v1')
SOURCE=Path('/mnt/logs/futures_tabpack_supported_v1')

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def dump(path,data):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False));temp.replace(path)

def main():
    ROOT.mkdir(exist_ok=True);DATA.mkdir(exist_ok=True);source=json.loads((SOURCE/'data_manifest.json').read_text());assert json.loads((SOURCE/'data_audit.json').read_text())['passed'];assert json.loads((SOURCE/'independent_audit.json').read_text())['passed'];old=Path(source['plan']['data_root'])
    plan=dict(folds=[2016,2017],source_data_manifest_sha256=sha(SOURCE/'data_manifest.json'),source_data_audit_sha256=sha(SOURCE/'data_audit.json'),source_model_audit_sha256=sha(SOURCE/'independent_audit.json'),data_root=str(DATA),original_data_root=str(old),
        transform='sklearn QuantileTransformer,n_quantiles1000,outputnormal,subsample1e9; fit all mature traininginputrows plus independentGaussian1e-5fitnoise,PCG64seed0; transform clean inputs',
        scope='apply official inputnormalization recipe to existing46 normalized/clipped/imputed canonicalinputs; not a fullpaperHPO or rawfeature preprocessing reproduction; all labels,keys,validity and controlpredictions byteidentical',
        source='https://github.com/yandex-research/tabpack/blob/88b11b028417d57163604cff7b93f8643e49842f/examples/tabpack.py',numpy=np.__version__,sklearn=sklearn.__version__,source_sha256=sha(Path(__file__)))
    assert sklearn.__version__=='1.6.1' and np.__version__=='1.26.4'
    if (ROOT/'preparation_plan.json').exists():assert json.loads((ROOT/'preparation_plan.json').read_text())==plan
    else:dump(ROOT/'preparation_plan.json',plan)
    entries={}
    for year,entry in source['years'].items():
        folder=DATA/year;folder.mkdir(exist_ok=True);new=copy.deepcopy(entry)
        for name,e in entry['files'].items():
            path=old/year/(name+'.npy');assert sha(path)==e['sha256']
            if name not in ['train_x','query_x']:
                target=folder/path.name
                if target.exists():assert sha(target)==e['sha256']
                else:os.link(path,target)
        x=np.load(old/year/'train_x.npy',mmap_mode='r');assert np.isfinite(x).all();noise=np.random.default_rng(0).normal(0.,1e-5,x.shape).astype(x.dtype);fit=x+noise;transform=QuantileTransformer(n_quantiles=1000,output_distribution='normal',subsample=10**9,random_state=0);transform.fit(fit);del fit,noise
        path=folder/'normalizer.npz';np.savez_compressed(path,quantiles=transform.quantiles_,references=transform.references_);new['quantile_normalizer']=dict(sha256=sha(path),fit_rows=len(x),features=x.shape[1],fit_noise_std=1e-5,fit_noise_generator='numpy default_rng0 PCG64',query_rows_used_to_fit=0)
        for name in ['train_x','query_x']:
            original=np.load(old/year/(name+'.npy'),mmap_mode='r');temp=folder/(name+'.tmp.npy');mapped=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=original.shape)
            for left in range(0,len(original),65536):
                a=transform.transform(original[left:left+65536]);assert np.isfinite(a).all();mapped[left:left+len(a)]=a
            mapped.flush();del mapped;target=folder/(name+'.npy');temp.replace(target);new['files'][name]=dict(shape=list(original.shape),dtype='float32',sha256=sha(target));print('QUANTILE_INPUT',year,name,original.shape,flush=True)
        entries[year]=new;print('QUANTILE_YEAR_PREPARED',year,flush=True)
    dump(ROOT/'data_manifest.json',dict(plan=plan,years=entries));print('QUANTILE_DATA_READY',flush=True)
if __name__=='__main__':main()

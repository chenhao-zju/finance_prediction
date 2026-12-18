"""Official TabM numerical architecture: plain versus numerical embeddings.

Only pre-2018 development folds. This is a compute-limited task adaptation,
not the tuned recipe or reported results of the original paper.
"""
import fcntl
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor'))
sys.path.insert(0,'/mnt/codes/futures_microstructure_v1')

import numpy as np
import torch
from torch import nn
import tabm
import rtdl_num_embeddings as embeddings

import historical_microstructure as base
from train import load_partition,scaler,normalize,seed_all,metrics

ROOT=Path('/mnt/logs/futures_tabm_official_v1')
K=8
EPOCHS=8
SEED=17


def make_model(bins=None):
    embed=None if bins is None else embeddings.PiecewiseLinearEmbeddings(bins,8,activation=True,version='B')
    return tabm.TabM.make(n_num_features=46,d_out=1,k=K,n_blocks=2,d_block=128,dropout=0.,
        arch_type='tabm',start_scaling_init='normal' if bins is not None else 'random-signs',num_embeddings=embed)


def compute_bins(x):
    # Quantiles are a preprocessing statistic, calculated from training inputs
    # only. All finite original labels still take part in model fitting.
    rng=np.random.RandomState(913)
    idx=np.sort(rng.choice(len(x),min(1000000,len(x)),replace=False))
    quantile=np.quantile(x[idx],np.linspace(0,1,17),axis=0).astype(np.float32)
    result=[]
    for column in quantile.T:
        edges=np.unique(column)
        if len(edges)<2:
            edges=np.array([edges[0]-.001,edges[0]+.001],np.float32)
        result.append(torch.from_numpy(edges))
    return result


def load_features(start,stop,training,features):
    d=load_partition(start,stop,training,stride=1,max_rows=10**12)
    extra=np.empty((len(d['y']),9),np.float32)
    for sid,s in enumerate(d['symbols']):
        use=d['sid']==sid
        extra[use]=features[s][d['offset'][use]]
    d['x']=np.column_stack([d['x'],extra])
    assert (d['t']<base.engine.minute('2018-01-01')).all()
    return d


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compatibility=json.loads((HERE/'compatibility_check.json').read_text())
        for name in ['tabm.py','rtdl_num_embeddings.py']:
            assert base.engine.sha(HERE/'vendor'/name)==compatibility[name]['patched_sha256']
            assert compatibility[name]['all_other_source_ast_unchanged']
        plan=dict(folds=[2016,2017],methods=['plain','piecewise'],epochs=EPOCHS,seed=SEED,
            ensemble_members=K,width=128,depth=2,batch=2048,lr=.0005,weight_decay=.001,
            numerical_embedding_dimension=8,n_bins=16,bin_fit='at most 1M train input rows; all training outcomes retained',
            start_scaling_init=dict(plain='random-signs',piecewise='normal'),
            comparison='two package configurations, including their recommended scaling initialization; not an embedding-only ablation',
            loss='mean of individual-member raw return MSE, labels *1000; invert for scoring',
            gate='piecewise improves IC in both development years, mean delta >= .003',
            source_sha256=base.engine.sha(Path(__file__)),compatibility=compatibility,
            inputs_sha256=base.engine.sha(base.ROOT/'feature_manifest.json'),
            upstream='https://github.com/yandex-research/tabm',
            caveat='official architecture with Python syntax compatibility, task-specific reduced compute; not full paper recipe')
        if (ROOT/'plan.json').exists():
            assert json.loads((ROOT/'plan.json').read_text())==plan
        else:
            base.engine.dump(ROOT/'plan.json',plan)
        features={}
        for s,entry in json.loads((base.ROOT/'feature_manifest.json').read_text())['symbols'].items():
            path=base.FEATURES/f'{s}.npy'
            assert base.engine.sha(path)==entry['sha256']
            features[s]=np.load(path,mmap_mode='r')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        result={}
        for year in plan['folds']:
            cutoff,stop=f'{year}-01-01',f'{year+1}-01-01'
            d=load_features('2013-01-01',cutoff,True,features)
            v=load_features(cutoff,stop,False,features)
            v['y'][v['end']>=base.engine.minute(stop)]=np.nan
            audit=dict(train_rows=len(d['y']),validation_rows=len(v['y']),
                max_train_label_end=int(d['end'].max()),
                training_keys_sha256=hashlib.sha256(d['t'].tobytes()+d['sid'].tobytes()).hexdigest())
            assert audit['max_train_label_end']<base.engine.minute(cutoff)
            mean,std=scaler(d['x'])
            train_x=normalize(d['x'],mean,std)
            bins=compute_bins(train_x)
            tx=torch.from_numpy(train_x).cuda()
            vx=torch.from_numpy(normalize(v['x'],mean,std)).cuda()
            y=torch.from_numpy(d['y']*1000).cuda()
            del train_x,d
            result[str(year)]={}
            folder=ROOT/str(year)
            folder.mkdir(exist_ok=True)
            for method in plan['methods']:
                seed_all(SEED)
                model=make_model(bins if method=='piecewise' else None).cuda()
                optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.001)
                for epoch in range(EPOCHS):
                    total=0.
                    model.train()
                    for b in torch.randperm(len(y),device='cuda').split(2048):
                        optimizer.zero_grad(set_to_none=True)
                        loss=(model(tx[b]).squeeze(-1)-y[b,None]).square().mean()
                        assert torch.isfinite(loss)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(),5)
                        optimizer.step()
                        total+=float(loss.detach())
                    print('EPOCH',year,method,epoch+1,total,flush=True)
                model.eval()
                with torch.no_grad():
                    a=np.concatenate([model(b).mean(dim=1).flatten().cpu().numpy() for b in vx.split(2048)])/1000
                a[~v['close_valid']]=0
                path=folder/f'{method}.npz'
                np.savez_compressed(path,prediction=a,timestamp_minute=v['t'],symbol_id=v['sid'],symbols=np.array(v['symbols']))
                torch.save(dict(state=model.state_dict(),mean=mean,std=std,bins=bins if method=='piecewise' else None,
                    audit=audit,plan=plan),folder/f'{method}.pt')
                result[str(year)][method]=dict(metrics=metrics(a,v['y']),audit=audit,sha256=base.engine.sha(path))
                base.engine.dump(ROOT/'results.json',result)
                print('RESULT',year,method,result[str(year)][method]['metrics']['ic'],flush=True)
                del model,optimizer
            del v,tx,vx,y
            torch.cuda.empty_cache()


if __name__=='__main__':
    main()

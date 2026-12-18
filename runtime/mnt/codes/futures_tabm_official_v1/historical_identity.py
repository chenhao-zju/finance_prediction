"""Matched TabM with/without causal product identity, including unseen fallback."""
import fcntl
import hashlib
import json
from pathlib import Path

import historical_tabm as base
import numpy as np
import torch
from torch import nn

from train import scaler,normalize,seed_all,metrics

ROOT=Path('/mnt/logs/futures_tabm_identity_v1')
METHODS=['shared','identity']


def make_model(identity):
    return base.tabm.TabM.make(n_num_features=46,cat_cardinalities=[52] if identity else None,
        d_out=1,k=8,n_blocks=2,d_block=128,dropout=0.,arch_type='tabm',start_scaling_init='random-signs')


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compatibility=base.HERE/'compatibility_check.json'
        for name,entry in json.loads(compatibility.read_text()).items():
            if name in ['tabm.py','rtdl_num_embeddings.py']:
                assert base.base.engine.sha(base.HERE/'vendor'/name)==entry['patched_sha256']
        plan=dict(folds=[2016,2017],methods=METHODS,epochs=8,batch=2048,seed=17,
            width=128,depth=2,members=8,lr=.0005,weight_decay=.001,
            input='46 original/opening/turnover inputs, plus optional product one-hot identity',
            fallback='52nd category trained by masking 5% of historical rows, seed 913; unseen products map to it',
            batch_order='independent CUDA generator seed 913+year, same permutations across variants',
            primary_gate='identity improves IC in both development years, mean gain >=.003',
            loss='raw return *1000 MSE averaged across individual members; retain all finite outcomes',
            source_sha256=base.base.engine.sha(Path(__file__)),
            compatibility_sha256=base.base.engine.sha(compatibility),
            input_sha256=base.base.engine.sha(base.base.ROOT/'feature_manifest.json'),
            assessment='historical research after many earlier experiments; not a fresh blind test')
        if (ROOT/'plan.json').exists():
            assert json.loads((ROOT/'plan.json').read_text())==plan
        else:
            base.base.engine.dump(ROOT/'plan.json',plan)
        features={}
        for s,entry in json.loads((base.base.ROOT/'feature_manifest.json').read_text())['symbols'].items():
            path=base.base.FEATURES/f'{s}.npy'
            assert base.base.engine.sha(path)==entry['sha256']
            features[s]=np.load(path,mmap_mode='r')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        result={}
        for year in plan['folds']:
            cutoff,stop=f'{year}-01-01',f'{year+1}-01-01'
            d=base.load_features('2013-01-01',cutoff,True,features)
            v=base.load_features(cutoff,stop,False,features)
            assert len(d['symbols'])==51
            v['y'][v['end']>=base.base.engine.minute(stop)]=np.nan
            known=np.bincount(d['sid'],minlength=52)>0
            train_sid=d['sid'].copy()
            mask=np.random.RandomState(913).rand(len(train_sid))<.05
            train_sid[mask]=51
            val_sid=np.where(known[v['sid']],v['sid'],51)
            mean,std=scaler(d['x'])
            audit=dict(train_rows=len(d['y']),validation_rows=len(v['y']),
                max_train_label_end=int(d['end'].max()),
                training_keys_sha256=hashlib.sha256(d['t'].tobytes()+d['sid'].tobytes()).hexdigest())
            assert audit['max_train_label_end']<base.base.engine.minute(cutoff)
            x=torch.from_numpy(normalize(d['x'],mean,std)).cuda()
            vx=torch.from_numpy(normalize(v['x'],mean,std)).cuda()
            sid=torch.from_numpy(train_sid[:,None]).cuda()
            vsid=torch.from_numpy(val_sid[:,None]).cuda()
            y=torch.from_numpy(d['y']*1000).cuda()
            del d
            folder=ROOT/str(year)
            folder.mkdir(exist_ok=True)
            result[str(year)]={}
            for method in METHODS:
                identity=method=='identity'
                seed_all(17)
                batches=torch.Generator(device='cuda').manual_seed(913+year)
                model=make_model(identity).cuda()
                optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.001)
                for epoch in range(8):
                    model.train()
                    total=torch.zeros((),device='cuda')
                    for b in torch.randperm(len(y),generator=batches,device='cuda').split(2048):
                        optimizer.zero_grad(set_to_none=True)
                        out=model(x[b],sid[b] if identity else None).squeeze(-1)
                        loss=(out-y[b,None]).square().mean()
                        assert torch.isfinite(loss)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(),5)
                        optimizer.step()
                        total+=loss.detach()
                    print('EPOCH',year,method,epoch+1,float(total),flush=True)
                model.eval()
                a=[]
                with torch.no_grad():
                    for left in range(0,len(vx),2048):
                        xx=vx[left:left+2048]
                        ss=vsid[left:left+2048] if identity else None
                        a.append(model(xx,ss).mean(1).flatten().cpu().numpy()/1000)
                a=np.concatenate(a)
                a[~v['close_valid']]=0
                path=folder/f'{method}.npz'
                np.savez_compressed(path,prediction=a,timestamp_minute=v['t'],symbol_id=v['sid'],symbols=np.array(v['symbols']))
                torch.save(dict(state=model.state_dict(),mean=mean,std=std,known=known,audit=audit,plan=plan,
                    fallback_mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest()),folder/f'{method}.pt')
                result[str(year)][method]=dict(metrics=metrics(a,v['y']),audit=audit,sha256=base.base.engine.sha(path),
                    validation_unknown_rows=int((val_sid==51).sum()))
                base.base.engine.dump(ROOT/'results.json',result)
                print('RESULT',year,method,result[str(year)][method]['metrics']['ic'],flush=True)
                del model,optimizer
            del v,x,vx,sid,vsid,y
            torch.cuda.empty_cache()


if __name__=='__main__':
    main()

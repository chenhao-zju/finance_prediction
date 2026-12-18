"""Paired full-data CPU trees with/without delayed peer context.

Separate CPU run leaves the user's current GPU pipeline untouched. Both arms
share CPU implementation, keys and settings; GPU historical trees are not used
as a feature-ablation control. No post2017 labels are loaded.
"""
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
import run_expanded as common
from train import load_partition, minute, metrics

ROOT=Path('/mnt/logs/futures_context_tree_v1')
MODELS=Path('/mnt/models/futures_context_tree_v1')
CONFIG=dict(iterations=600,depth=8,learning_rate=.03,loss_function='RMSE',task_type='CPU',
            thread_count=6,random_seed=17,l2_leaf_reg=10,border_count=64,
            bootstrap_type='Bernoulli',subsample=.66,random_strength=1.,
            allow_writing_files=True,verbose=100)
PLAN=dict(folds=[2016,2017],kinds=['base','peer_delay1'],config=CONFIG,
          train_start='2013-01-01',stride=1,max_rows=None,
          selection='peer tree blend must improve both historical folds and mean>=.003 vs best same-CPU base blend or frozen GPU-tree/peer blend',
          blend='fixed .5 tree + .5 peerMLP in original return units',
          label_policy='original labels; training label end before cutoff; validation label end before next year',
          no_post2017_labels_read=True,limitation='reused development; CPU/GPU tree implementations differ')


def choose(results, historical_control):
    variants=['base','peer_delay1','base_blend','peer_delay1_blend']
    values={name:[results[str(y)][name]['ic'] for y in PLAN['folds']] for name in variants}
    controls=[dict(name='base_blend',fold_ic=values['base_blend']),
              dict(name='historical_gpu_tree_peer',fold_ic=historical_control)]
    control=max(controls,key=lambda x:np.mean(x['fold_ic']))
    delta=np.array(values['peer_delay1_blend'])-control['fold_ic']
    passed=bool((delta>=0).all() and delta.mean()>=.003)
    return dict(promoted='peer_delay1_blend' if passed else None,values=values,control=control,
                delta=delta.tolist(),no_post2017_labels_read=True,goal_achieved=False)


def fit_arm(kind,year,tr,va,plan,config):
    folder=ROOT/f'y{year}';folder.mkdir(parents=True,exist_ok=True)
    dest=MODELS/f'y{year}';dest.mkdir(parents=True,exist_ok=True)
    model_path=dest/(kind+'.cbm');manifest=folder/(kind+'_fit.json')
    columns=37 if kind=='base' else 46
    assert kind in ['base','peer_delay1'] and tr['x'].shape[1]==46
    x=np.array(tr['x'][:,:columns]);x[~np.isfinite(x)]=np.nan
    vx=np.array(va['x'][:,:columns]);vx[~np.isfinite(vx)]=np.nan
    keysha=__import__('hashlib').sha256(tr['t'].tobytes()+tr['sid'].tobytes()).hexdigest()
    provenance=dict(rows=len(tr['y']),max_label_end=int(tr['end'].max()),train_key_sha256=keysha,
                    validation_rows=len(va['y']),columns=columns,year=year,kind=kind)
    assert tr['end'].max()<minute(f'{year}-01-01')
    if manifest.exists():
        fit=json.loads(manifest.read_text())
        assert fit['plan']==plan and fit['provenance']==provenance and fit['sha256']==common.sha(model_path)
        model=CatBoostRegressor();model.load_model(str(model_path))
    else:
        train_dir=dest/(kind+'_snapshot');train_dir.mkdir(parents=True,exist_ok=True)
        model=CatBoostRegressor(**config,train_dir=str(train_dir))
        started=time.time()
        model.fit(x,tr['y']*1000,use_best_model=False,save_snapshot=True,
                  snapshot_file=str(train_dir/'state.cbsnapshot'),snapshot_interval=60)
        tmp=dest/(kind+'.tmp.cbm');model.save_model(str(tmp));tmp.replace(model_path)
        common.dump(manifest,dict(plan=plan,provenance=provenance,sha256=common.sha(model_path),seconds=time.time()-started))
    pred=(model.predict(vx,thread_count=6)/1000).astype(np.float32);pred[~va['close_valid']]=0
    restored=CatBoostRegressor();restored.load_model(str(model_path))
    ix=np.unique(np.linspace(0,len(pred)-1,1024).astype(int))
    check=(restored.predict(vx[ix],thread_count=2)/1000).astype(np.float32);check[~va['close_valid'][ix]]=0
    np.testing.assert_allclose(check,pred[ix],rtol=1e-6,atol=1e-10)
    path=dest/(kind+'_validation.npy');np.save(path,pred)
    common.dump(folder/(kind+'_result.json'),dict(metrics=metrics(pred,va['y']),
        rows=len(pred),model_sha256=common.sha(model_path),prediction_sha256=common.sha(path),
        sample_reproduction_rows=len(ix),max_error=float(np.max(np.abs(check-pred[ix])))))
    return pred


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    with open(ROOT/'run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/'plan.json').exists():assert json.loads((ROOT/'plan.json').read_text())==PLAN
        else:common.dump(ROOT/'plan.json',PLAN)
        common.dump(ROOT/'environment.json',dict(pid=os.getpid(),source_sha256=common.sha(Path(__file__))))
        results={}
        for year in PLAN['folds']:
            folder=ROOT/f'y{year}'
            if (folder/'completed.json').exists():
                results[str(year)]=json.loads((folder/'results.json').read_text());continue
            tr=load_partition(PLAN['train_start'],f'{year}-01-01',True,stride=1,max_rows=10**12)
            va=load_partition(f'{year}-01-01',f'{year+1}-01-01')
            va['y'][va['end']>=minute(f'{year+1}-01-01')]=np.nan
            assert va['t'].max()<minute('2018-01-01')
            for d in [tr,va]:common.add_context(d)
            old=Path('/mnt/models/futures_context_ablation_v1')/f'y{year}'
            context_log=Path('/mnt/logs/futures_context_ablation_v1')/f'y{year}'
            training=json.loads((context_log/'data_audit.json').read_text())
            assert len(tr['y'])==training['train_rows'] and len(va['y'])==training['validation_rows']
            assert __import__('hashlib').sha256(tr['t'].tobytes()+tr['sid'].tobytes()).hexdigest()==training['train_key_sha256']
            parts=[]
            for seed in [17,29]:
                name=f'peer_delay1_s{seed}_e12';ref=json.loads((context_log/(name+'.json')).read_text())
                assert common.sha(old/(name+'.pt'))==ref['checkpoint_sha256']
                a=np.load(old/(name+'_validation.npy'))
                assert a.shape==va['y'].shape and abs(metrics(a,va['y'])['ic']-ref['metrics']['ic'])<1e-10
                parts.append(a)
            peer=np.mean(parts,axis=0);result={}
            print('CONTEXT_TREE_DATA',year,len(tr['y']),len(va['y']),flush=True)
            for kind in PLAN['kinds']:
                pred=fit_arm(kind,year,tr,va,PLAN,CONFIG)
                result[kind]=metrics(pred,va['y']);result[kind+'_blend']=metrics(.5*pred+.5*peer,va['y'])
                print('CONTEXT_TREE_RESULT',year,kind,result[kind],result[kind+'_blend'],flush=True)
                common.dump(folder/'results.json',result)
            results[str(year)]=result;common.dump(ROOT/'results.json',results)
            common.dump(folder/'completed.json',dict(plan=PLAN,goal_achieved=False))
            del tr,va,peer,pred,parts
        frozen=json.loads(Path('/mnt/logs/futures_tree_peer_blend_v1/selection.json').read_text())
        selection=choose(results,frozen['promoted']['fold_ic']);common.dump(ROOT/'selection.json',selection)
        print('CONTEXT_TREE_SELECTION',selection,flush=True)


if __name__=='__main__':main()

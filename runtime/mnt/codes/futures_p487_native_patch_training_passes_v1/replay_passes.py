"""Cross two native sample densities with approximately one and four passes."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import replay_quarter_sample as quarter


patch = quarter.patch
BASE = quarter.BASE
ARMS = ('patch_1_16_one_pass', 'patch_1_4_one_pass', 'patch_1_16_four_passes', 'patch_1_4_four_passes')


def train(history, score_data, ids, previous, reference, device):
    hkeys, targets, ends, risk, raw, old = history
    score, scale, current = score_data
    dates = (ids//64).astype('datetime64[m]').astype('datetime64[M]')
    history_dates = (hkeys//64).astype('datetime64[m]').astype('datetime64[M]')
    digest = BASE.hash_keys(hkeys)>>np.uint64(32)
    assert (digest%quarter.SAMPLE==0).all()
    subset = digest%patch.SAMPLE==0
    result = np.empty_like(previous)
    result[:, 1] = previous[:, 3]
    result[:, 2] = previous[:, 2]
    folds = {}
    for label, f in reference['folds'].items():
        month = np.datetime64(label, 'M')
        cutoff = int((month-1).astype('datetime64[m]').astype(np.int64))
        wide = np.flatnonzero((ends<cutoff)&(history_dates>=month-61))
        narrow = wide[subset[wide]]
        use = np.flatnonzero((dates>=month)&(dates<month+3))
        assert (len(wide),len(narrow),len(use),cutoff)==(f['quarter_rows'],f['former_rows'],f['scored'],f['cutoff'])
        assert int(ends[wide].max())==f['last']<cutoff
        mean = np.nanmean(raw[narrow,2:],axis=0)
        width = np.maximum(.04,np.nanstd(raw[narrow,2:],axis=0))
        typical = np.median(risk[narrow])
        steps = ((len(narrow)+patch.EPOCHS*patch.BATCH-1)//(patch.EPOCHS*patch.BATCH),
                 (len(wide)+patch.BATCH-1)//patch.BATCH)
        for arm, rows, step in zip((0,3),(narrow,wide),steps):
            features = patch.xdata(raw[rows],mean,width)
            target = (targets[rows].astype(np.float64)/risk[rows]).clip(-3.,3.)
            weight = (risk[rows]/typical).clip(.5,3.)
            panel = old[rows]
            product = hkeys[rows]%64
            if arm==0:
                model = quarter.train_chronology(features,panel,target,weight,product,step,device)
            else:
                model = patch.train(features,panel,target,weight,None,product,step,3,device)
            del features, panel, target, weight, product
            for first in range(0,len(use),32768):
                ix = use[first:first+32768]
                q = patch.xdata(score[ix],mean,width)
                result[ix,arm] = scale[ix]*patch.predict(model,q,current[ix],ids[ix],3,device)
            del model
        updates = [steps[0]*patch.EPOCHS,f['updates'],f['updates'],steps[1]*patch.EPOCHS]
        row_counts = [len(narrow),len(wide),len(narrow),len(wide)]
        folds[label] = dict(cutoff=cutoff,last=f['last'],updates=updates,sample_rows=row_counts,scored=len(use),
                            passes=[a*patch.BATCH/b for a,b in zip(updates,row_counts)])
        print('NATIVE PATCH TRAINING PASSES FIT',label,updates,flush=True)
    assert np.isfinite(result).all()
    return dates,result,folds


def joined(raw,logs,out,dates,forecast,reference,expected,counts):
    standard = BASE.bank.summarize
    iterator = iter(enumerate(reference['months']))
    both = np.r_[np.arange(25),26,27,29]
    old = np.r_[np.arange(25),28,27,29]
    common = np.r_[np.arange(25),29]
    scores = []

    def summarize(x,group,size):
        i, month = next(iterator)
        use = dates==np.datetime64(month, 'M')
        grams, n = standard(np.column_stack((x[:,:-1],forecast[use],x[:,-1])),group,size)
        np.testing.assert_allclose(grams[:,both[:,None],both],expected[i][:,old[:,None],old],atol=3.e-12,rtol=4.e-11)
        np.testing.assert_array_equal(n,counts[i])
        scores.append(grams)
        return grams[:,common[:,None],common],n

    replay = out/'union_replay'
    replay.mkdir(exist_ok=True)
    BASE.bank.summarize = summarize
    try:
        BASE.bank.main(raw,logs,replay)
    finally:
        BASE.bank.summarize = standard
    assert next(iterator,None) is None
    return np.asarray(scores)


def main(raw,logs,out):
    torch.set_num_threads(3)
    assert torch.cuda.is_available()
    previous = logs/'futures_p484_native_quarter_sample_patch_v1'
    metadata = previous/'results.json'
    reference = json.loads(metadata.read_text())
    rows = previous/'quarter_sample_rows.npy'
    archive = previous/'quarter_sample_moments.npz'
    assert BASE.sha(rows)==reference['prediction_sha256'] and BASE.sha(archive)==reference['archive_sha256']
    keys,y,end,_,symbols,_ = BASE.anchor_data(logs)
    _,identity,_,base = BASE.incumbent(logs,keys,y)
    assert identity==reference['key_sha256']
    cached = np.load(rows,allow_pickle=False,mmap_mode='r')
    assert cached.shape==(len(keys),4)
    with np.load(archive,allow_pickle=False) as z:
        expected,counts = z['grams'],z['counts']
    recipe = BASE.module_at('p304_patch_training_passes',BASE.P304)
    history,score,scale,old,current,inputs = quarter.collect(raw,keys,y,end,symbols,recipe)
    assert inputs==reference['inputs']==base['inputs'] and len(inputs)==51
    dates,forecast,folds = train((*history,old),(score,scale,current),keys,cached,reference,torch.device('cuda'))
    del history,score,scale,old,current
    gram = joined(raw,logs,out,dates,forecast,reference,expected,counts)
    packet = out/'native_patch_pass_moments.npz'
    np.savez_compressed(packet,grams=gram,counts=counts)
    forecasts = out/'native_patch_pass_rows.npy'
    stage = forecasts.with_suffix('.tmp')
    with stage.open('wb') as f:
        np.save(f,forecast)
    stage.replace(forecasts)
    result = BASE.audit(gram,counts,reference['months'],BASE.NAMES)
    result.update(inputs=inputs,folds=folds,key_sha256=identity,source_sha256=BASE.sha(Path(__file__)),
                  archive_sha256=BASE.sha(packet),predictions_sha256=BASE.sha(forecasts),
                  baseline_sha256=BASE.sha(metadata),forecast_alias=dict(zip(BASE.NAMES,ARMS)))
    target = out/'results.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temp.replace(target)
    print('COMPLETE NATIVE PATCH TRAINING PASSES',len(folds),int(counts.sum()),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

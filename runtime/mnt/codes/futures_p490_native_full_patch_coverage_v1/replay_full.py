"""Run the original patch network on every eligible mature training label."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

import replay_passes as passes


patch = passes.patch
BASE = passes.BASE
ARMS = ('full_after_first_pass','quarter_four_passes','sixteenth_four_passes','full_four_passes')


def collect(raw, keys, y, ends, symbols, recipe):
    windows, sample = BASE.WINDOWS, BASE.historical.SAMPLE
    BASE.WINDOWS, BASE.historical.SAMPLE = patch.WINDOWS, 1
    try:
        return BASE.collect(raw, keys, y, ends, symbols, recipe)
    finally:
        BASE.WINDOWS, BASE.historical.SAMPLE = windows, sample


def batches(size, step, width, rng):
    order = rng.permutation(size)
    offset = 0
    for _ in range(step):
        if offset+width <= size:
            selected = order[offset:offset+width]
            offset += width
        else:
            remaining = order[offset:]
            order = rng.permutation(size)
            offset = width-len(remaining)
            selected = np.r_[remaining, order[:offset]]
        yield selected


def fit(x, board, labels, costs, product, device, save):
    torch.manual_seed(480)
    model = patch.PatchNet(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.035)
    rng = np.random.default_rng(480)
    steps = (len(x)+patch.BATCH-1)//patch.BATCH
    for epoch in range(patch.EPOCHS):
        model.train()
        optimizer.param_groups[0]['lr'] = .0017*(.85**epoch)
        for i in batches(len(x),steps,patch.BATCH,rng):
            raw = patch.put(x[i],device)
            ids = patch.put(product[i],device,torch.long)
            extra = patch.put(board[i],device)
            y = patch.put(labels[i],device,torch.float32)
            w = patch.put(costs[i],device,torch.float32)
            f = model(raw,ids,extra)
            loss = (w*(f-y).square()).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
        if epoch in (0,patch.EPOCHS-1):
            save(epoch,model.eval())
    return steps


def write(path, values):
    stage = path.with_suffix('.tmp')
    stage.write_text(json.dumps(values,indent=2,allow_nan=False)+'\n')
    stage.replace(path)


def score(history, scoring, keys, cached, prior, out, resume_key, device):
    hkeys,y,ends,risk,raw,old = history
    score_x, scale, current = scoring
    dates = (keys//64).astype('datetime64[m]').astype('datetime64[M]')
    hdates = (hkeys//64).astype('datetime64[m]').astype('datetime64[M]')
    digest = BASE.hash_keys(hkeys)>>np.uint64(32)
    rows_file = out/'full_patch_rows.npy'
    journal = out/'completed_folds.json'
    if journal.exists():
        entry = json.loads(journal.read_text())
        assert entry['resume_key']==resume_key
        folds = entry['folds']
        forecast = np.load(rows_file,mmap_mode='r+',allow_pickle=False)
        assert forecast.shape==cached.shape and forecast.dtype==cached.dtype
    else:
        folds = {}
        forecast = np.lib.format.open_memmap(rows_file,mode='w+',dtype=np.float32,shape=cached.shape)
        forecast[:,1] = cached[:,3]
        forecast[:,2] = cached[:,2]
        forecast.flush()

    for label,ref in prior['folds'].items():
        if label in folds:
            print('FULL NATIVE PATCH RESUMED',label,flush=True)
            continue
        month = np.datetime64(label,'M')
        cutoff = int((month-1).astype('datetime64[m]').astype(np.int64))
        selected = np.flatnonzero((ends<cutoff)&(hdates>=month-61))
        quarter = selected[digest[selected]%4==0]
        former = selected[digest[selected]%16==0]
        test = np.flatnonzero((dates>=month)&(dates<month+3))
        assert (len(former),len(quarter),len(test),cutoff)==(*ref['sample_rows'][:2],ref['scored'],ref['cutoff'])
        assert ref['last']<=int(ends[selected].max())<cutoff
        mean = np.nanmean(raw[former,2:],axis=0)
        width = np.maximum(.04,np.nanstd(raw[former,2:],axis=0))
        features = patch.xdata(raw[selected],mean,width)
        panel = old[selected]
        labels = (y[selected].astype(np.float64)/risk[selected]).clip(-3.,3.)
        costs = (risk[selected]/np.median(risk[former])).clip(.5,3.)

        def assess(epoch,model):
            arm = 0 if epoch==0 else 3
            for i in range(0,len(test),32768):
                use = test[i:i+32768]
                q = patch.xdata(score_x[use],mean,width)
                forecast[use,arm] = scale[use]*patch.predict(model,q,current[use],keys[use],3,device)
            assert np.isfinite(forecast[test,arm]).all()
            print('FULL NATIVE PATCH CHECKPOINT',label,epoch+1,len(selected),flush=True)

        updates = fit(features,panel,labels,costs,hkeys[selected]%64,device,assess)
        del features,panel,labels,costs
        forecast.flush()
        folds[label] = dict(cutoff=cutoff,last=int(ends[selected].max()),full_rows=len(selected),
                            quarter_rows=len(quarter),sixteenth_rows=len(former),scored=len(test),
                            steps_per_pass=updates,updates=updates*patch.EPOCHS)
        write(journal,dict(resume_key=resume_key,folds=folds))
        print('FULL NATIVE PATCH FOLD',label,folds[label],flush=True)
    return dates,forecast,folds


def main(raw,logs,out):
    torch.set_num_threads(3)
    assert torch.cuda.is_available()
    folder = logs/'futures_p487_native_patch_training_passes_v1'
    reference = folder/'results.json'
    prior = json.loads(reference.read_text())
    source = BASE.sha(Path(__file__))
    prior_sha = BASE.sha(reference)
    rows = folder/'native_patch_pass_rows.npy'
    archive = folder/'native_patch_pass_moments.npz'
    assert BASE.sha(rows)==prior['predictions_sha256'] and BASE.sha(archive)==prior['archive_sha256']
    cached = np.load(rows,mmap_mode='r',allow_pickle=False)
    with np.load(archive,allow_pickle=False) as pack:
        expected,counts = pack['grams'],pack['counts']
    keys,y,ends,_,symbols,_ = BASE.anchor_data(logs)
    _,identity,_,initial = BASE.incumbent(logs,keys,y)
    assert identity==prior['key_sha256'] and cached.shape==(len(keys),4)
    recipe = BASE.module_at('p304_native_full_patch_coverage',BASE.P304)
    history,score_x,scale,old,new,inputs = collect(raw,keys,y,ends,symbols,recipe)
    assert inputs==prior['inputs']==initial['inputs'] and len(inputs)==51
    dates,pred,folds = score((*history,old),(score_x,scale,new),keys,cached,prior,out,[source,prior_sha,identity],torch.device('cuda'))
    del history,score_x,scale,old,new
    gram = passes.joined(raw,logs,out,dates,pred,prior,expected,counts)
    saved = out/'full_patch_moments.npz'
    np.savez_compressed(saved,grams=gram,counts=counts)
    summary = BASE.audit(gram,counts,prior['months'],BASE.NAMES)
    summary.update(inputs=inputs,folds=folds,key_sha256=identity,source_sha256=source,
                   archive_sha256=BASE.sha(saved),predictions_sha256=BASE.sha(out/'full_patch_rows.npy'),
                   baseline_sha256=prior_sha,forecast_alias=dict(zip(BASE.NAMES,ARMS)))
    write(out/'results.json',summary)
    print('COMPLETE FULL NATIVE PATCH COVERAGE',len(folds),int(counts.sum()),flush=True)


def smoke():
    device = torch.device('cuda')
    patch.BATCH = 16
    rng = np.random.default_rng(490)
    x = rng.normal(size=(43,20)).astype(np.float32)
    board = rng.normal(size=(43,9,13)).astype(np.float16)
    board[3,-3:] = np.nan
    y,w = rng.normal(size=43),rng.uniform(.5,3.,size=43)
    ids = np.arange(43,dtype=np.int64)
    saved = {}

    def record(epoch,model):
        saved[epoch] = patch.predict(model,x,board,ids,3,device)

    steps = fit(x,board,y,w,ids,device,record)
    reference = patch.train(x,board,y,w,None,ids,steps,3,device)
    np.testing.assert_allclose(saved[patch.EPOCHS-1],patch.predict(reference,x,board,ids,3,device),atol=1.e-7,rtol=1.e-6)
    assert np.isfinite(saved[0]).all()
    print('VERIFIED HOST-BATCH TRAINING AGAINST DEVICE-RESIDENT ORIGINAL',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--smoke']:
        smoke()
    else:
        main(*map(Path,sys.argv[1:]))

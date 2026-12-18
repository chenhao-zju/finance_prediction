"""Expose the neural patch model to a quarter of mature labels at the old budget."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

import replay_patch_network as patch


BASE = patch.BASE
SAMPLE = 4
ARMS = ('context_1_16','context_1_4','patch_1_16','patch_1_4')


def collect(raw,keys,y,end,symbols,recipe):
    windows,denom = BASE.WINDOWS,BASE.historical.SAMPLE
    BASE.WINDOWS,BASE.historical.SAMPLE = patch.WINDOWS,SAMPLE
    try:
        return BASE.collect(raw,keys,y,end,symbols,recipe)
    finally:
        BASE.WINDOWS,BASE.historical.SAMPLE = windows,denom


def train_chronology(x,panel,y,cost,group,steps,device):
    data = patch.put(x,device)
    target = patch.put(y,device,torch.float32)
    weight = patch.put(cost,device,torch.float32)
    product = patch.put(group,device,torch.long)
    extra = patch.put(panel,device) if panel is not None else None
    torch.manual_seed(480)
    net = patch.PatchNet(data.shape[1]).to(device)
    adam = torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.035)
    rng = np.random.default_rng(480)
    choices = rng.permutation(len(x))
    cursor = 0
    for epoch in range(patch.EPOCHS):
        for parameter_group in adam.param_groups:
            parameter_group['lr'] = .0017*(.85**epoch)
        for _ in range(steps):
            end = cursor+patch.BATCH
            if end<=len(choices):
                choice = choices[cursor:end]
                cursor = end
            else:
                remainder = choices[cursor:]
                choices = rng.permutation(len(x))
                cursor = patch.BATCH-len(remainder)
                choice = np.r_[remainder,choices[:cursor]]
            i = patch.put(choice,device,torch.long)
            f = net(data[i],product[i],None if extra is None else extra[i])
            loss = (weight[i]*(f-target[i]).square()).mean()
            adam.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            adam.step()
    return net.eval()


def fit(past,score,scale,old,now,keys,old_patch,reference,device):
    hkeys,y,end,risk,raw = past
    dates = (keys//64).astype('datetime64[m]').astype('datetime64[M]')
    hdates = (hkeys//64).astype('datetime64[m]').astype('datetime64[M]')
    digest = BASE.hash_keys(hkeys)>>np.uint64(32)
    assert (digest%SAMPLE==0).all()
    former = digest%patch.SAMPLE==0
    result = np.empty((len(keys),4),np.float32)
    result[:,2] = old_patch
    folds = {}
    for month in np.unique(dates)[::3]:
        cutoff = int((month-1).astype('datetime64[m]').astype(np.int64))
        extended = np.flatnonzero((end<cutoff)&(hdates>=month-61))
        former_rows = extended[former[extended]]
        test = np.flatnonzero((dates>=month)&(dates<month+3))
        f = reference['folds'][str(month)]
        assert (len(former_rows),len(test),cutoff)==(f['dense_rows'],f['scored'],f['cutoff'])
        assert int(end[former_rows].max())==f['last']<=int(end[extended].max())<cutoff
        mean = np.nanmean(raw[former_rows,2:],axis=0)
        width = np.maximum(.04,np.nanstd(raw[former_rows,2:],axis=0))
        typical = np.median(risk[former_rows])
        steps = f['updates']//patch.EPOCHS
        assert steps==(len(former_rows)+patch.BATCH-1)//patch.BATCH
        for arm,rows in ((0,former_rows),(1,extended),(3,extended)):
            features = patch.xdata(raw[rows],mean,width)
            target = (y[rows].astype(np.float64)/risk[rows]).clip(-3.,3.)
            weight = (risk[rows]/typical).clip(.5,3.)
            if arm==0:
                net = patch.train(features,None,target,weight,None,hkeys[rows]%64,steps,0,device)
            else:
                net = train_chronology(features,old[rows] if arm==3 else None,target,weight,hkeys[rows]%64,steps,device)
            for offset in range(0,len(test),32768):
                use = test[offset:offset+32768]
                q = patch.xdata(score[use],mean,width)
                pred = patch.predict(net,q,now[use] if arm==3 else None,keys[use],arm,device)
                result[use,arm] = scale[use]*pred
        folds[str(month)] = dict(cutoff=cutoff,former_rows=len(former_rows),quarter_rows=len(extended),
                                 last=int(end[extended].max()),scored=len(test),updates=f['updates'],
                                 before_2018=int((hdates[extended]<np.datetime64('2018-01','M')).sum()),
                                 quarter_exposed=min(len(extended),steps*patch.EPOCHS*patch.BATCH))
        print('QUARTER SAMPLE PATCH FIT',month,len(former_rows),len(extended),f['updates'],flush=True)
    assert np.isfinite(result).all()
    return dates,result,folds


def join(raw,logs,out,dates,forecast,original,reference):
    p = logs/'futures_p480_native_dense_patch_network_v1/dense_patch_moments.npz'
    assert BASE.sha(p)==reference['archive_sha256']
    with np.load(p,allow_pickle=False) as z:
        previous,counts = z['grams'],z['counts']
    standard = BASE.bank.summarize
    months = iter(enumerate(original['months']))
    old = np.r_[np.arange(25),26,28,29]
    replay = np.r_[np.arange(25),25,27,29]
    baseline = np.r_[np.arange(25),29]
    matrices = []

    def measure(rows,group,size):
        i,month = next(months)
        use = dates==np.datetime64(month,'M')
        x = np.column_stack((rows[:,:-1],forecast[use],rows[:,-1]))
        g,n = standard(x,group,size)
        verified = g[:,replay[:,None],replay]
        # The ordered control is the archived neural input from P483. The no-patch
        # control is independently retrained from identical dense rows and steps.
        np.testing.assert_allclose(verified,previous[i][:,old[:,None],old],rtol=4.e-8,atol=3.e-11)
        np.testing.assert_array_equal(n,counts[i])
        matrices.append(g)
        return g[:,baseline[:,None],baseline],n

    folder = out/'union_replay'
    folder.mkdir(exist_ok=True)
    BASE.bank.summarize = measure
    try:
        BASE.bank.main(raw,logs,folder)
    finally:
        BASE.bank.summarize = standard
    assert next(months,None) is None
    return np.asarray(matrices),counts


def main(raw,logs,out):
    torch.set_num_threads(3)
    assert torch.cuda.is_available()
    old_file = logs/'futures_p480_native_dense_patch_network_v1/results.json'
    base_file = logs/'futures_p459_native_long_multiscale_history_v1/results.json'
    p480,prior = (json.loads(src.read_text()) for src in (old_file,base_file))
    cache = logs/'futures_p483_native_exact_patch_clock_v1/patch_rows.npy'
    info = json.loads(cache.with_suffix('.json').read_text())
    assert info['array_sha256']==BASE.sha(cache) and info['upstream_sha256']==BASE.sha(Path(patch.__file__))
    keys,y,end,_,symbols,_ = BASE.anchor_data(logs)
    _,identity,_,manifest = BASE.incumbent(logs,keys,y)
    assert identity==p480['key_sha256']==prior['key_sha256']==info['key_sha256']
    old_patch = np.load(cache,allow_pickle=False,mmap_mode='r')
    assert old_patch.shape==y.shape
    recipe = BASE.module_at('p304_quarter_sample_patch',BASE.P304)
    past,score,scale,old,extra,files = collect(raw,keys,y,end,symbols,recipe)
    assert files==manifest['inputs']==p480['inputs']
    dates,f,folds = fit(past,score,scale,old,extra,keys,old_patch,p480,torch.device('cuda'))
    del past,score,scale,old,extra
    g,n = join(raw,logs,out,dates,f,prior,p480)
    result = BASE.audit(g,n,prior['months'],BASE.NAMES)
    archive = out/'quarter_sample_moments.npz'
    np.savez_compressed(archive,grams=g,counts=n)
    prediction = out/'quarter_sample_rows.npy'
    stage = prediction.with_suffix('.tmp')
    with stage.open('wb') as handle:
        np.save(handle,f)
    stage.replace(prediction)
    result.update(inputs=files,key_sha256=identity,p480_sha256=BASE.sha(old_file),folds=folds,
                  source_sha256=BASE.sha(Path(__file__)),archive_sha256=BASE.sha(archive),
                  prediction_sha256=BASE.sha(prediction),legacy_patch_sha256=info['array_sha256'],
                  forecast_alias=dict(zip(BASE.NAMES,ARMS)))
    target = out/'results.json'
    stage = target.with_suffix('.tmp')
    stage.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    stage.replace(target)
    print('COMPLETE QUARTER SAMPLE PATCH',result['floor'],flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

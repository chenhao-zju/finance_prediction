"""Full pre-2018 training, fixed 12/24/48-epoch checkpoints, blind inference.

This is a predeclared historical comparison, not an untouched test or a
promise of IC >= .1. Original cache labels and every prediction row survive.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, '/mnt/codes/futures_project')
import numpy as np
import pandas as pd
import torch
from train import CACHE, Net, load_partition, metrics, minute, normalize, predict, scaler, seed_all

ROOT = Path('/mnt/logs/futures_expanded2017_v1')
MODELS = Path('/mnt/models/futures_expanded2017_v1')
OUTPUT = Path('/mnt/predictions/futures_expanded2017_v1')
CONTEXT = Path('/mnt/datasets/futures_peer_context_full_v1')
CFG = dict(width=128, depth=2, embedding=False, loss='mse', lr=.0005,
           batch=8192, weight_decay=.001)


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def add_context(d):
    extra = np.full((len(d['t']), 9), np.nan, np.float32)
    for sid, sym in enumerate(d['symbols']):
        rows = np.flatnonzero(d['sid'] == sid)
        if not len(rows): continue
        offsets = d['offset'][rows]
        t = np.load(CACHE/sym/'t.npy', mmap_mode='r')
        prev = np.maximum(offsets-1, 0)
        ok = (offsets > 0) & (t[prev] == d['t'][rows]-1)
        extra[rows[ok]] = np.load(CONTEXT/sym/'context.npy', mmap_mode='r')[prev[ok]]
        assert (t[prev[ok]] < d['t'][rows[ok]]).all()
    d['x'] = np.column_stack((d['x'], extra))


def checkpoint(path, net, opt, sc, history, plan, seed, kind):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(state=net.state_dict(), optimizer=opt.state_dict(), scaler=sc,
                    config=CFG, history=history, epoch=history[-1]['epoch'],
                    plan=plan, seed=seed, kind=kind,
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), tmp)
    tmp.replace(path)


def train_kind(kind, plan):
    d = load_partition(plan['train_start'], plan['train_end'], True,
                       stride=1, max_rows=10**12)
    assert np.isfinite(d['y']).all()
    assert (d['end'] < minute(plan['train_end'])).all()
    assert (d['end'] >= d['t']).all()
    n2017 = int(((d['t'] >= minute('2017-01-01')) & (d['t'] < minute('2018-01-01'))).sum())
    assert n2017 > 2_600_000, '2017 labels must actually enter fitting'
    before = len(d['y'])
    if kind == 'peer_delay1': add_context(d)
    mean, std = scaler(d['x'])
    sc = dict(mean=mean, std=std, known=np.bincount(d['sid'], minlength=52)>0,
              feature_indices=None)
    x = torch.from_numpy(normalize(d['x'], mean, std)).cuda()
    y = torch.from_numpy(d['y']*1000).cuda()
    sid = torch.from_numpy(d['sid']).cuda()
    audit = dict(kind=kind, rows=before, rows2017=n2017, cap_removed=True,
                 features=x.shape[1], max_label_end=int(d['end'].max()),
                 training_label_end_before=plan['train_end'],
                 symbol_count=len(d['symbols']),
                 row_keys_sha256=hashlib.sha256(d['t'].tobytes()+d['sid'].tobytes()).hexdigest())
    dump(ROOT/(kind+'_training_audit.json'), audit)
    print('TRAIN_DATA', audit, flush=True)
    del d
    for seed in plan['seeds']:
        seed_all(seed)
        net = Net(x.shape[1], CFG['width'], CFG['depth'], False).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
        hist = []
        resume = MODELS/f'{kind}_s{seed}_resume.pt'
        if resume.exists():
            ck = torch.load(resume, map_location='cpu')
            assert ck['plan'] == plan and ck['kind'] == kind
            net.load_state_dict(ck['state']); opt.load_state_dict(ck['optimizer'])
            np.testing.assert_array_equal(ck['scaler']['mean'], mean)
            np.testing.assert_array_equal(ck['scaler']['std'], std)
            torch.set_rng_state(ck['rng']); torch.cuda.set_rng_state_all(ck['cuda_rng'])
            hist = ck['history']
        for epoch in range(len(hist)+1, max(plan['epochs'])+1):
            net.train(); tick=time.time(); total=0.0
            for idx in torch.randperm(len(y), device='cuda').split(CFG['batch']):
                opt.zero_grad(set_to_none=True)
                pred = net(x[idx], sid[idx])
                loss = torch.nn.functional.mse_loss(pred, y[idx])
                assert torch.isfinite(loss)
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step(); total += loss.item()*len(idx)
            hist.append(dict(epoch=epoch, loss=total/len(y), seconds=time.time()-tick))
            checkpoint(resume, net, opt, sc, hist, plan, seed, kind)
            if epoch in plan['epochs']:
                checkpoint(MODELS/f'{kind}_s{seed}_e{epoch}.pt', net, opt, sc, hist, plan, seed, kind)
            dump(ROOT/f'{kind}_s{seed}_history.json', hist)
            print('EPOCH', kind, seed, hist[-1], flush=True)
        del net, opt
    del x, y, sid
    torch.cuda.empty_cache()


def evaluate(plan):
    results = {}
    for year in range(pd.Timestamp(plan['start']).year, pd.Timestamp(plan['end']).year+1):
        start=max(pd.Timestamp(plan['start']),pd.Timestamp(f'{year}-01-01'))
        end=min(pd.Timestamp(plan['end']),pd.Timestamp(f'{year+1}-01-01'))
        if start>=end: continue
        for kind in plan['kinds']:
            d=load_partition(str(start), str(end))
            if kind=='peer_delay1': add_context(d)
            blind=dict(d, y=np.full(len(d['y']),np.nan,np.float32),
                       end=np.full(len(d['end']),-1,np.int64))
            months=pd.to_datetime(d['t'],unit='m').strftime('%Y-%m').to_numpy()
            for epoch in plan['epochs']:
                parts=[]; refs=[]; checks=[]
                for seed in plan['seeds']:
                    path=MODELS/f'{kind}_s{seed}_e{epoch}.pt'
                    ck=torch.load(path,map_location='cpu')
                    assert ck['plan']==plan
                    net=Net(d['x'].shape[1],CFG['width'],CFG['depth'],False).cuda()
                    net.load_state_dict(ck['state']); a=predict(net,blind,ck['scaler'])
                    ix=np.unique(np.linspace(0,len(a)-1,128).astype(int))
                    cpu=net.cpu().eval()
                    with torch.no_grad():
                        b=cpu(torch.from_numpy(normalize(d['x'][ix],ck['scaler']['mean'],ck['scaler']['std'])),torch.from_numpy(d['sid'][ix])).numpy()/1000
                    b[~d['close_valid'][ix]]=0
                    np.testing.assert_allclose(b,a[ix],rtol=3e-4,atol=1e-7)
                    checks.append(float(np.max(np.abs(b-a[ix]))))
                    refs.append(dict(path=str(path),sha256=sha(path))); parts.append(a)
                    del net,cpu;torch.cuda.empty_cache()
                a=np.mean(parts,axis=0)
                assert np.isfinite(a).all()
                tag=f'{kind}_e{epoch}'
                annual=metrics(a,d['y'])
                monthly={}
                for month in sorted(set(months)):
                    mask=months==month
                    out=OUTPUT/tag/(month+'.npz');out.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(out,symbol_id=d['sid'][mask].astype(np.uint8),
                                        timestamp_minute=d['t'][mask],prediction=a[mask],symbols=np.array(d['symbols']))
                    monthly[month]=dict(metrics=metrics(a[mask],d['y'][mask]),rows=int(mask.sum()),sha256=sha(out))
                result=dict(year=year,scope='partial through 2021-02-02' if year==2021 else 'available calendar year',
                            metrics=annual,monthly=monthly,prediction_rows=len(a),checkpoints=refs,
                            cpu_reproduction_max_errors=checks,full_2021_available=False,
                            goal_achieved=False,evaluation='historical comparison; no test-selected ensemble')
                results.setdefault(tag,{})[str(year)]=result
                dump(ROOT/'results.json',results)
                print('YEAR',tag,year,annual,flush=True)
            del d,blind,parts,a
    dump(ROOT/'completed.json',dict(plan=plan,candidates=list(results),goal_achieved=False,
         all_available_annual_ic_above_target={k:all(v['metrics']['ic']>=.1 for v in ys.values()) for k,ys in results.items()},
         full_2021_available=False))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--start',default='2018-01-01');ap.add_argument('--end',default='2021-02-03')
    args=ap.parse_args()
    for p in [ROOT,MODELS,OUTPUT]:p.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    plan=dict(train_start='2013-01-01',train_end='2018-01-01',start=args.start,end=args.end,
              kinds=['base','peer_delay1'],epochs=[12,24,48],seeds=[17,29],config=CFG,
              max_rows=None,stride=1,model_policy='fixed checkpoints trained through 2017; no refitting on 2018+',
              target_ic=.1,selection='no post2017 choice of epochs or blend weights',
              score='all symbols pooled uncentered cosine; original finite labels',
              limitation='2018+ already inspected; 2021 data partial')
    assert pd.Timestamp(args.start)>=pd.Timestamp(plan['train_end'])
    path=ROOT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:dump(path,plan)
    dump(ROOT/'environment.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),
         gpu_bytes=torch.cuda.get_device_properties(0).total_memory,source_sha256=sha(Path(__file__)),pid=os.getpid()))
    for kind in plan['kinds']:train_kind(kind,plan)
    evaluate(plan)


if __name__=='__main__':main()

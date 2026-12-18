"""Predeclared annual expanding-window update; all epoch settings reported.

The 2018 fold reuses the identically specified fixed-cutoff experiment. Later
folds use only labels matured before the start of their prediction year.
No annual scores enter training, epoch choice or ensemble weights.
"""
import argparse
import json
import os
from pathlib import Path
import pandas as pd
import torch
import run_expanded as engine

BASE=Path('/mnt/logs/futures_expanded2017_v1')
ROOT=Path('/mnt/logs/futures_annual_expanded_v1')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--start',default='2018-01-01')
    parser.add_argument('--end',default='2021-02-03')
    args=parser.parse_args()
    assert pd.Timestamp(args.start)>=pd.Timestamp('2018-01-01')
    assert pd.Timestamp(args.end)>pd.Timestamp(args.start)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    protocol=dict(start=args.start,end=args.end,train_start='2013-01-01',
         refresh='annually at January 1',kinds=['base','peer_delay1'],
         epochs=[12,24,48],seeds=[17,29],config=engine.CFG,max_rows=None,
         selection='all predefined candidates reported; no test-selected weights',
         target_ic=.1,full_2021_available=False,
         comparison='fixed through2017 vs expanding historical yearly refresh',
         limitation='post2017 historical outcomes already inspected')
    planfile=ROOT/'protocol.json'
    if planfile.exists():assert json.loads(planfile.read_text())==protocol
    else:engine.dump(planfile,protocol)
    engine.dump(ROOT/'environment.json',dict(pid=os.getpid(),source_sha256=engine.sha(Path(__file__)),
                engine_sha256=engine.sha(Path(engine.__file__)),gpu=torch.cuda.get_device_name()))
    combined={}
    for year in range(pd.Timestamp(args.start).year,pd.Timestamp(args.end).year+1):
        begin=max(pd.Timestamp(args.start),pd.Timestamp(f'{year}-01-01'))
        stop=min(pd.Timestamp(args.end),pd.Timestamp(f'{year+1}-01-01'))
        if begin>=stop:continue
        if year==2018 and begin==pd.Timestamp('2018-01-01') and stop==pd.Timestamp('2019-01-01'):
            assert (BASE/'completed.json').exists(), 'Wait for source experiment completion'
            result=json.loads((BASE/'results.json').read_text())
            source_plan=json.loads((BASE/'plan.json').read_text())
            assert source_plan['train_end']=='2018-01-01'
            assert source_plan['config']==engine.CFG
            assert source_plan['epochs']==protocol['epochs'] and source_plan['seeds']==protocol['seeds']
            source=str(BASE/'results.json')
        else:
            fold=f'y{year}'
            engine.ROOT=ROOT/fold
            engine.MODELS=Path('/mnt/models/futures_annual_expanded_v1')/fold
            engine.OUTPUT=Path('/mnt/predictions/futures_annual_expanded_v1')/fold
            for p in [engine.ROOT,engine.MODELS,engine.OUTPUT]:p.mkdir(parents=True,exist_ok=True)
            plan=dict(train_start='2013-01-01',train_end=f'{year}-01-01',
                 start=str(begin.date()),end=str(stop.date()),kinds=protocol['kinds'],
                 epochs=protocol['epochs'],seeds=protocol['seeds'],config=engine.CFG,
                 max_rows=None,stride=1,model_policy='annual expanding historical training',
                 target_ic=.1,selection=protocol['selection'],
                 score='all symbols pooled uncentered cosine; original finite labels',
                 limitation=protocol['limitation'])
            path=engine.ROOT/'plan.json'
            if path.exists():assert json.loads(path.read_text())==plan
            else:engine.dump(path,plan)
            if not (engine.ROOT/'completed.json').exists():
                for kind in plan['kinds']:engine.train_kind(kind,plan)
                engine.evaluate(plan)
            result=json.loads((engine.ROOT/'results.json').read_text())
            source=str(engine.ROOT/'results.json')
        for tag,ys in result.items():
            combined.setdefault(tag,{})[str(year)]=dict(ys[str(year)],source=source)
        engine.dump(ROOT/'results.json',combined)
        print('ANNUAL_FOLD_COMPLETE',year,flush=True)
    engine.dump(ROOT/'completed.json',dict(protocol=protocol,goal_achieved=False,
          full_2021_available=False,all_available_annual_ic_above_target={
              k:all(v['metrics']['ic']>=.1 for v in ys.values()) for k,ys in combined.items()}))


if __name__=='__main__':main()

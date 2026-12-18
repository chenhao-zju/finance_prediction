"""Verify all development folds locally. Reads no post-2017 results or labels."""
from pathlib import Path
import json,hashlib
import numpy as np
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def cos(a):return a[...,0]/np.sqrt(a[...,1]*a[...,2])
def gain(a):
    x=cos(a)
    return x[...,1:]-x[...,0,None]
def review(name,source):
    base=ROOT/'历史验证凭据'/('dec16_'+name+'_dev')
    v=get(ROOT/(name+'_validation.json'))
    assert v['code']==sha(ROOT/(name+'_dev.py')) and v['rows']==6214577
    assert v['policy']==sha(base/'policy.json') and v['archive']==sha(ROOT/'timinglead_history.json')
    p=get(base/'policy.json');grid=p['grid']
    assert p['source']==v['archive'] and p['code']==v['code'] and p['minimum']==.0001
    assert len(grid)==v['grid_count'] and len(v['receipts'])==20 and v['prefix_checks']==48
    assert p['modules']==v['modules'] and all(sha(ROOT/f)==h for f,h in p['modules'].items())
    shortlist=[];passes=[];explain={};approved=[];rows={}
    for year in ['2016','2017']:
        a=v['report'][year]
        for t in range(3,13):
            m=year+'-%02d'%t;f=base/(m+'.json');h=get(f)
            assert sha(f)==v['receipts'][m] and h['month']==m and h['asof']<int(np.datetime64(m,'m').astype('i8'))
        path=base/(year+'-moments.npz');assert sha(path)==a['moments']
        with np.load(path) as z:s=z['s']
        assert s.shape==(10,3,len(grid)+1,3) and np.isfinite(s).all()
        merged=s.sum(0)
        halves=np.stack([s[:5].sum(0),s[5:].sum(0)])
        base_ic=cos(np.concatenate((halves,merged[None]),axis=0))[:,:,0]
        np.testing.assert_allclose(base_ic,source['scores'][year],rtol=0,atol=2.e-11)
        drop=gain(merged-s).min((0,1))
        weaker=gain(halves).min((0,1))
        win=(gain(s)[:,0]>0).sum(0)
        pooled=gain(merged)[0]
        positive=(drop>0)&(weaker>0);passes.append(int(positive.sum()))
        assert passes[-1]==a['all']
        if year=='2016':
            grouped=defaultdict(list)
            for j,g in enumerate(grid):
                if positive[j]:grouped[g[0]].append(j)
            shortlist=[max(ids,key=lambda j:weaker[j]) for ids in grouped.values()]
            assert shortlist==get(base/'shortlist.json')['tested']
        assert set(str(i) for i in shortlist)==set(a['tested'])
        if year=='2017' and shortlist:
            rng=np.random.default_rng(34851)
            indices=(rng.integers(0,10,size=(10000,4,1))+np.arange(3))%10
            draws=s[:,0,[0]+[j+1 for j in shortlist]][indices.reshape(-1,12)[:,:10]].sum(1)
            bounds=np.quantile(gain(draws),[.025,.975],axis=0).T
        for b,j in enumerate(shortlist):
            current=a['tested'][str(j)]
            np.testing.assert_allclose([pooled[j],weaker[j],drop[j],win[j]],[current[z] for z in ['total','min_period','min_omit','wins']],atol=1.e-12)
            assert grid[j]==current['rule']
            if year=='2017':
                low,high=bounds[b];np.testing.assert_allclose([low,high],current['interval'],atol=1.e-12)
                why=[]
                if weaker[j]<=0:why.append('分段')
                if drop[j]<=0:why.append('逐月剔除')
                if pooled[j]<p['minimum']:why.append('增量')
                if win[j]<6:why.append('胜月')
                if low<=0:why.append('区间')
                if not why:approved.append(j)
                rows[str(j)]=dict(rule=grid[j],wins=int(win[j]),min_omit=float(drop[j]),minimum=float(weaker[j]),gain=float(pooled[j]),
                    lower=float(low),upper=float(high),failed=why,early=v['report']['2016']['tested'][str(j)]['total'])
    assert approved==v['approved']
    return dict(entries=len(grid),nominated=len(shortlist),passing=passes,approved=approved,tested=rows,
              leader=max(rows,key=lambda i:rows[i]['gain'],default=None),hash=sha(ROOT/(name+'_validation.json')))







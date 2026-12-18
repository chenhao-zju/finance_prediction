"""Read locked 2016 configurations first. Review only the nominees in 2017."""
from bridgegru_plan import *
from carry24_review import interval
from carry24_nominate import R,sha,get,freeze,ic,gain,measures,origin
from pathlib import Path
import sys,json
D=R/'历史验证凭据/多目标循环网络与同期冲击'
P=D.parent/'扣除端点成交与首笔价格网络'
def data(mode,year,ids):
    assert year=='2017' or (year=='2016' and mode=='full')
    receipt=get(D/'grade.json');seal=get(D/'seal.json');spec=get(D/'policy.json')
    assert receipt['policy']==seal['policy']==sha(D/'policy.json') and receipt['seal']==sha(D/'seal.json')
    assert spec['plan']==json.loads(json.dumps(plan())) and spec['code']['bridgegru_review.py']==sha(Path(__file__))
    base=get(P/'grade.json')['records'][mode]
    take=[0]+[t+1 for t in ids]
    rows=[];symbols=[];daily=[];n=0
    for j in range(3,13):
        m=year+'-%02d'%j;tag=mode+m;f=D/mode/(m+'-stats.npz')
        a=receipt['stats'][tag];b=base[m]
        assert a['stats']==sha(f) and a['truth']==b['truth'] and a['valid']==b['valid']
        assert a['origin']==sha(D/mode/(m+'.json'))==seal['forecasts'][tag]
        n+=a['valid']
        with np.load(f) as z:
            M=z['panel'];S=z['symbols'];J=z['daily']
            assert M.shape==(3,97,3)
            np.testing.assert_allclose(S.sum(0),M[0],rtol=1.e-9,atol=1.e-10)
            np.testing.assert_allclose(J.sum(0),M[0],rtol=1.e-9,atol=1.e-10)
            rows.append(M[:,take]);symbols.append(S[:,take]);daily.append(J[:,take])
    assert n==(2234747 if year=='2016' else 2271011)
    return np.stack(rows),sum(symbols),np.concatenate(daily)
def nominate():
    both,_,_=data('full','2016',list(range(len(GRID))));met=measures(both)
    valid=(met['omit']>0)&(met['weak']>0);picks=[]
    for f,g in product(HEADS,['anchor','anchor_and_parent']):
        ix=[j for j,u in enumerate(GRID) if (u[0],u[2])==(f,g) and valid[j]]
        if ix:picks.append(max(ix,key=lambda j:(met['weak'][j],-j)))
    print('nominated',picks)
    return freeze(R/'bridgegru_short.json',dict(code=sha(Path(__file__)),plan=sha(D/'policy.json'),picks=picks,
      gains=met['pooled'].tolist(),wins=met['wins'].tolist(),passed=int(valid.sum()),base=float(ic(both.sum(0))[0,0])))
def decide():
    h=nominate();ids=get(R/'bridgegru_short.json')['picks'];ev={str(i):{} for i in ids};refs={}
    for mode in MODES:
        A,B,C=data(mode,'2017',ids)
        s=A;refs[mode]=float(ic(s.sum(0))[0,0])
        assert abs(refs[mode]-get(R/'pricejoin_overlap.json')['rows'][mode+'2017']['joint'])<1.e-10
        if not ids:continue
        met=measures(s);bounds=interval(s)
        syms=gain(B.sum(0)-B).min(0);days=gain(C.sum(0)-C).min(0)
        for j,i in enumerate(ids):
            q={k:v[j].item() for k,v in met.items()}
            q.update(day=days[j],lower=bounds[j,0],upper=bounds[j,1],symbol=syms[j],monthly=gain(s)[:,0,j].tolist(),ic=float(ic(s.sum(0))[0,j+1]))
            q['failed']=[k for k in ('weak','omit','symbol','day','lower') if q[k]<=0]+(['wins'] if q['wins']<6 else [])+(['pooled'] if q['pooled']<.0001 else [])
            ev[str(i)][mode]=q
    def rank(i):return tuple(min(t[k] for t in ev[str(i)].values()) for k in ('weak','omit','lower'))+(-i,)
    winners=sorted([i for i in ids if all(not t['failed'] for t in ev[str(i)].values())],key=rank,reverse=True)
    print('approved',winners)
    print(freeze(R/'bridgegru_decision.json',dict(grade=sha(D/'grade.json'),code=sha(Path(__file__)),short=h,evidence=ev,base=refs,approved=winners,winner=GRID[winners[0]] if winners else None)))
    for i in ids:print(GRID[i],[(round(t['pooled'],8),t['wins'],t['failed']) for t in ev[str(i)].values()])
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='nominate':nominate()
    elif sys.argv[1]=='decide':decide()
    else:raise ValueError()




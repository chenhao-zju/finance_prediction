"""2016 selects one. Validation uses 2017 and only the selected column versus both comparators."""
from singlebase_plan import *
from carry24_review import interval
from carry24_nominate import R,get,freeze,sha,origin,ic,gain,measures
from pathlib import Path
import json,sys
D=R/'历史验证凭据/年度底层与逐层重建'
def load(mode,y,choice=None):
    assert __debug__
    assert (y=='2016' and mode=='full' and choice is None) or (y=='2017' and choice is not None)
    d=D/mode;t=get(d/'grade.json');s=get(d/'seal.json');b=get(D/'all.json')
    assert s['plan']==sha(D/'plan.json')==b['plan'] and sha(d/'seal.json')==t['seal']==b['sealed'][mode]
    assert t['all']==sha(D/'all.json') and get(D/'plan.json')['code']['singlebase_review.py']==sha(Path(__file__))
    assert get(D/'plan.json')['plan']==json.loads(json.dumps(plan()))
    take=[1]+list(range(2,len(GRID)+1)) if choice is None else [0,1,choice+1]
    n=0;P=[];S=[];J=[]
    for i in range(3,13):
        m=y+'-%02d'%i;a=t['stats'][m];f=d/(m+'-stats.npz')
        assert a['origin']==s['ledger'][m]==sha(d/(m+'.json')) and sha(f)==a['stats'];n+=a['valid']
        with np.load(f) as z:
            P.append(z['P'][:,take])
            if choice is not None:
                S.append(z['S'][:,take]);J.append(z['J'][:,take])
    assert n==(2234747 if y=='2016' else 2271011)
    return np.stack(P),sum(S),np.concatenate(J) if J else None
def choose():
    r=load('full','2016')[0];h=measures(r)
    weak=ic(np.stack([r[:5].sum(0),r[5:].sum(0)])).min((0,1))
    scores=ic(r.sum(0))[0]
    valid=[i for i in range(1,len(GRID)) if min(h['weak'][i-1],h['omit'][i-1])>0]
    j=max(valid,key=lambda i:(weak[i],h['omit'][i-1],scores[i],-i)) if valid else None
    print('2016',len(valid),'selected',j,None if j is None else GRID[j],scores[0],None if j is None else scores[j])
    return freeze(R/'singlebase_choice.json',dict(code=sha(Path(__file__)),all=sha(D/'all.json'),valid=valid,pick=j,scores=scores.tolist(),
        minhalf=weak.tolist(),minomit=h['omit'].tolist(),weak=h['weak'].tolist()))
def confirm():
    a=get(R/'singlebase_choice.json');assert sha(R/'singlebase_choice.json')==choose();j=a['pick'];out={}
    if j is not None:
        for mode in MODES:
            r,S,J=load(mode,'2017',j)
            q=out[mode]=dict(score=ic(r.sum(0))[0].tolist(),monthly=ic(r)[:,0].tolist())
            for base,tag in enumerate(('main','annual')):
                V=r[:,:,[base,2]];h={k:v[0].item() for k,v in measures(V).items()}
                h.update(bounds=interval(V)[0].tolist(),symbol=float(gain((S.sum(0)-S)[:,[base,2]]).min()),day=float(gain((J.sum(0)-J)[:,[base,2]]).min()))
                h['passed']=bool(min(h['weak'],h['omit'],h['bounds'][0],h['symbol'],h['day'])>0 and h['pooled']>=.0001 and h['wins']>=6)
                q[tag]=h
            print(mode,q['score'],q['main']['passed'],q['annual']['passed'])
    checks={name:bool(out) and all(z[name]['passed'] for z in out.values()) for name in ('main','annual')}
    print(freeze(R/'singlebase_validation.json',dict(code=sha(Path(__file__)),pick=sha(R/'singlebase_choice.json'),results=out,passed=checks,deploy=all(checks.values()))))
if __name__=='__main__':{'select':choose,'confirm':confirm}[sys.argv[1]]()


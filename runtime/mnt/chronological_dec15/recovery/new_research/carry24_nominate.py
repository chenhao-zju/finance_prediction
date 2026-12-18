"""Offline verification. Nomination reads only the 2016 monthly moments."""
import hashlib,json
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent
B=R/'历史验证凭据/跨年逐层校准'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_bytes())
def freeze(p,v):
    b=(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    if p.exists():assert p.read_bytes()==b
    else:
        with p.open('xb') as f:f.write(b)
    return sha(p)
def origin(m):return int(np.datetime64(m,'m').astype(int))
def ic(s):return s[...,0]/np.sqrt(s[...,1]*s[...,2])
def gain(s):
    x=ic(s);return x[...,1:]-x[...,:1]
def measures(s):
    assert len(s)==10
    return dict(weak=gain(np.stack([s[:5].sum(0),s[5:].sum(0)])).min((0,1)),omit=gain(s.sum(0)-s).min((0,1)),pooled=gain(s.sum(0))[0],wins=(gain(s)[:,0]>0).sum(0))
def verify(mode,early=False):
    assert __debug__ and (not early or mode=='full')
    d=B/'dec16_carry24'/mode;f=B/'dayrisk16'/mode
    a=get(d/'policy.json');b=get(f/'policy.json')
    for policy in (a,b):
        for name,h in policy['code'].items():assert sha(R/name)==h,name
    p=sha(d/'policy.json');r=sha(f/'policy.json')
    assert a['mode']==mode and b['prior']==p and len(a['steps'])==24 and b['threshold']==.0001
    months=[str(m) for m in np.arange(np.datetime64({'full':'2016-01','half':'2016-07','reset':'2017-01'}[mode]),np.datetime64('2018-01'))]
    assert months==a['months']==b['months'] and len(b['grid'])==540
    if early:months=months[:12]
    files={};checks={};n=0;s=[];st=[];keys=[];err=[]
    for i,m in enumerate(months):
        path=d/(m+'.json');rf=f/(m+'.json');sf=f/(m+'-stats.npz')
        q=get(path);t=get(rf)
        assert q['history']==t['past']==months[:i] and q['prev']==p and t['previous']==r and m==q['month']==t['month']
        assert q['key']==t['key'] and q['rows']==t['rows'] and len(q['proof'])==len(q['last'])==24
        assert max(max(q['last'].values()),t['asof'])<origin(m)
        assert 0<t['cuts'][0]<t['cuts'][1]<q['rows']
        assert q['control']==(mode=='reset' or (mode=='full' and m<'2017-01'))
        if q['control']:
            assert len(q['errors'])==21 and max(q['errors'].values())<=1e-8
            err.extend(q['errors'].values())
        p=files[m]=sha(path);assert t['source']==p
        r=sha(rf);checks[m]=dict(receipt=r,stats=sha(sf))
        n+=q['rows'];keys.append(q['key'])
        with np.load(sf,allow_pickle=False) as z:
            v=z['s'];w=z['st']
        assert v.shape==(3,541,3) and w.shape==(3,25,3) and np.isfinite(v).all() and np.isfinite(w).all()
        np.testing.assert_allclose(v[:,0],w[:,-1],rtol=1e-10,atol=1e-12)
        s.append(v);st.append(w)
    if not early:
        assert get(d/'seal.json')==dict(policy=sha(d/'policy.json'),last=p,rows=n,files=files)
        assert get(f/'seal.json')==dict(policy=sha(f/'policy.json'),last=r,rows=n,checks=checks,source=sha(d/'seal.json'))
    if mode=='reset' or early:
        x=np.stack(st)[-10:,:,-1]
        np.testing.assert_allclose(ic(np.stack([x[:5].sum(0),x[5:].sum(0),x.sum(0)])),get(R/'habit_history.json')['scores'][months[-1][:4]],rtol=1e-6,atol=1e-9)
    return b,np.stack(s),np.stack(st),dict(rows=n,checks=checks,keys=keys,errors=len(err),maxerr=max(err,default=None),end=r)
def nominate():
    b,S,_,meta=verify('full',True);met=measures(S[2:]);picks=[]
    for g in sorted(b['group']):
        ids=[j for j,t in enumerate(b['grid']) if t[0]==g and met['weak'][j]>0 and met['omit'][j]>0]
        if ids:
            i=max(ids,key=lambda j:(met['weak'][j],-j))
            picks.append(dict(index=i,config=b['grid'][i],**{k:v[i].item() for k,v in met.items()}))
    out=dict(picks=picks,code=sha(Path(__file__)),inputs=meta)
    freeze(R/'carry24_shortlist.json',out);return out
if __name__=='__main__':
    q=nominate();print(q['inputs']['rows'],[(s['config'][0],s['index']) for s in q['picks']])

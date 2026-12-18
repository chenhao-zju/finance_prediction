"""Independent re-computation of the continuous-state and calendar-reset gates."""
from afterpack_review import *
from afterpack_review import review as reset
def review(name,source):
    q=reset(name,source)
    folder=ROOT/'历史验证凭据'/('dec16_'+name+'_dev')
    v=get(ROOT/(name+'_validation.json'))
    spec=get(folder/'policy.json')
    assert 'continuity' in spec and spec['modules']['amend_core.py']==sha(ROOT/'amend_core.py')
    proof=v['continuous'];jlist=get(folder/'shortlist.json')['tested']
    assert len(proof['proof'])==12
    for i in range(12):
        m='2017-%02d'%(i+1);f=folder/(m+'-carry.json');rec=get(f)
        assert rec['month']==m and sha(f)==proof['proof'][m]
        assert rec['previous']==[str(t) for t in np.arange(np.datetime64('2016-01'),np.datetime64(m))]
        assert rec['asof']<int(np.datetime64(m,'m').astype(int))
    path=folder/'carry-moments.npz';assert sha(path)==proof['moments']
    with np.load(path) as z:whole=z['s']
    assert whole.shape==(12,3,1+len(spec['grid']),3) and np.isfinite(whole).all()
    assert np.isfinite(gain(whole[:2])).all()
    s=whole[2:]
    with np.load(folder/'2017-moments.npz') as z:np.testing.assert_array_equal(s[:,:,0],z['s'][:,:,0])
    total=gain(s.sum(0))[0];drop=gain(s.sum(0)-s).min((0,1))
    half=gain(np.stack((s[:5].sum(0),s[5:].sum(0)))).min((0,1))
    wins=(gain(s)[:,0]>0).sum(0);year=gain(whole.sum(0))[0]
    if jlist:
        rng=np.random.default_rng(34851)
        ids=(rng.integers(0,10,size=(10000,4,1))+np.arange(3))%10
        samples=s[:,0,[0]+[j+1 for j in jlist]][ids.reshape(-1,12)[:,:10]].sum(1)
        bounds=np.quantile(gain(samples),[.025,.975],axis=0).T
    accepted=[]
    for ii,j in enumerate(jlist):
        low,high=bounds[ii];r=q['tested'][str(j)]
        r['reset']={x:r[x] for x in ('gain','min_omit','minimum','lower','upper','wins','failed')}
        why=[a for a,b in [('分段',half[j]<=0),('逐月剔除',drop[j]<=0),('增量',total[j]<spec['minimum']),('胜月',wins[j]<6),('区间',low<=0)] if b]
        if not why:accepted.append(j)
        r['continuous']=dict(gain=float(total[j]),min_omit=float(drop[j]),minimum=float(half[j]),lower=float(low),
                           upper=float(high),annual=float(year[j]),wins=int(wins[j]),failed=why)
        for key in ('minimum','min_omit','lower'):r[key]=min(r['reset'][key],r['continuous'][key])
        r['failed']=sorted(set(why+r['reset']['failed']))
    assert accepted==proof['approved']
    q['calendar']=q['approved'];q['continuous']=accepted
    q['approved']=[j for j in accepted if j in q['calendar']]
    return q

"""Review the locked shortlist on the same ten validation months for all histories."""
from carry24_nominate import *
def interval(s):
    z=np.random.default_rng(34851)
    idx=(z.integers(10,size=(10000,4,1))+np.arange(3))%10
    draw=s[:,0][idx.reshape(10000,12)[:,:10]].sum(1)
    return np.quantile(gain(draw),[.025,.975],axis=0).T
def run():
    pre=nominate();picks=pre['picks'];ids=[x['index'] for x in picks]
    cans={str(i):{} for i in ids};hist={};control={};modes=['reset','half','full']
    for mode in modes:
        b,S,T,info=verify(mode)
        assert b['grid']==get(B/'dayrisk16/full/policy.json')['grid']
        if mode=='full':
            assert info['rows']==6214577 and {k:info['checks'][k] for k in pre['inputs']['checks']}==pre['inputs']['checks']
        if mode=='reset':keys=info['keys'];base=T[:,:,0]
        assert info['keys'][-12:]==keys
        np.testing.assert_array_equal(T[-12:,:,0],base)
        v=S[-10:,:,[0]+[i+1 for i in ids],:]
        met=measures(v);bounds=interval(v);monthly=gain(v)[:,0]
        for j,i in enumerate(ids):
            u={k:arr[j].item() for k,arr in met.items()}
            lo,hi=bounds[j]
            failed=[n for n,x in [('weak',u['weak']<=0),('omit',u['omit']<=0),('pooled',u['pooled']<b['threshold']),('wins',u['wins']<6),('lower',lo<=0)] if x]
            cans[str(i)][mode]=dict(u,lower=lo,upper=hi,failed=failed,monthly=monthly[:,j].tolist(),ic=ic(v.sum(0))[0,j+1])
        t=T[-12:]
        control[mode]=dict(initial=ic(t[:2].sum(0)).tolist(),common=ic(t[2:].sum(0)).tolist(),year=ic(t.sum(0)).tolist(),monthly=ic(t[:,0,-1]).tolist(),rows=info['rows'],errors=info['errors'],maxerr=info['maxerr'],seal=sha(B/'dayrisk16'/mode/'seal.json'),steps=b['months'])
    approved=[i for i in ids if all(not v['failed'] for v in cans[str(i)].values())]
    def rank(i):
        a=list(cans[str(i)].values())
        return tuple(min(q[t] for q in a) for t in ('weak','omit','lower'))+(-i,)
    approved.sort(key=rank,reverse=True)
    out=dict(control=control,evidence=cans,approved=approved,chosen=approved[0] if approved else None,shortlist=sha(R/'carry24_shortlist.json'),validator=sha(Path(__file__)))
    freeze(R/'carry24_decision.json',out)
    print('approved',approved)
    for g in picks:
        print(g['config'][0],*(('%+.7f/%+.7f/%d'% (v['pooled'],v['lower'],v['wins'])) for v in cans[str(g['index'])].values()))
    for m,x in control.items():print(m,x['rows'],*[round(x[k][0][-1],8) for k in ('initial','common','year')])
if __name__=='__main__':run()

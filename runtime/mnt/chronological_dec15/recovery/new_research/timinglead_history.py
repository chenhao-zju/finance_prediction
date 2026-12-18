"""Deposit chronological historical outputs for research. Never load test forecasts or scores."""
import timinglead_live as prior
import barrevision_history as older
from tape import *
from synchronous_dev import read,save,ic
TRIAL=Path('/tmp/dec16_timinglead_history')
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def load(m,h):
    assert '2016-01'<=m<'2018-01'
    z=older.load(m,get(ROOT/'barrevision_history.json')['files'][m])
    s=read(TRIAL/(m+'.npz'),h);assert digest(z['k'])==s['keys']
    return dict(z,p=s['p'])
def run():
    a=get(ROOT/'barrevision_history.json')
    assert a['code']==sha(ROOT/'barrevision_history.py') and a['rows']==6214577
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    decision=get(ROOT/'timinglead_decision.json')
    assert decision['script']==sha(ROOT/'timinglead_decide.py') and decision['family']=='leadgap' and decision['choice']==160
    assert decision['evidence']['leadgap']['tested']['160']['lower']>0
    assert prior.policy()==['direct_1_average',0,3.,'mix',0]
    TRIAL.mkdir(exist_ok=False)
    files={};summary={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        moments=read(prior.dev.WORK/(year+'-moments.npz'),prior.choice['report'][year]['moments'])['s']
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=older.load(m,h);k,c,u,p=[z[i] for i in ['k','c','u','p']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            x=prior.transform(k,c,p,u,hist,m)
            if len(hist)>=2:
                w=prior.params(hist,m);p=prior.predict(k,p,x,w)
            files[m]=save(TRIAL/(m+'.npz'),keys=digest(k),p=p)
            if len(hist)>=2:
                y,e=truth(k,c);ok=np.isfinite(y);assert e.max()<end
                val=np.column_stack([p,y]).astype(float)
                sums.append(np.stack([val[q].T@val[q] for q in (ok,ok&(u[:,15]>0),ok&(u[:,20]>.95))]))
            hist.append(prior.settle(dict(m=m,key=k,close=c,x=x,p=z['p'],u=u),str(np.datetime64(m)+1)))
            print('ready',m,len(p),flush=True)
        assert len(sums)==10
        scores=ic(np.stack([sum(sums[:5]),sum(sums[5:]),sum(sums)]))
        ref=prior.dev.ic(np.stack([sum(moments[:5]),sum(moments[5:]),sum(moments)]))[:,:,161]
        np.testing.assert_allclose(scores[:,:,0],ref,rtol=1.e-7,atol=1.e-9)
        summary[year]=scores[:,:,0].tolist()
        if year=='2017':
            for old,new in zip(prior.initial(),hist):
                for key in old:np.testing.assert_array_equal(old[key],new[key])
    assert n==6214577
    lock(ROOT/'timinglead_history.json',dict(code=sha(Path(__file__)),archive=sha(ROOT/'barrevision_history.json'),live=sha(ROOT/'timinglead_live.py'),prior=sha(ROOT/'leadgap_validation.json'),selection=sha(ROOT/'timinglead_decision.json'),rows=n,scores=summary,files=files))
    print('matched',n,summary['2017'][2])
if __name__=='__main__':run()







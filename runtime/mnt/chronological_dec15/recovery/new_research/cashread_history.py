"""Historical replay of the deployed transform. No post-2017 data is read."""
import cashread_live as prior
import riskwise_history as older
from tape import *
from synchronous_dev import read,save,ic
from layers_source import BASE
from synchronous_core import emit
TRIAL=Path('/tmp/dec16_cashread_history')
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def load(m,h):
    assert '2016-01'<=m<'2018-01'
    z=older.load(m,get(ROOT/'riskwise_history.json')['files'][m])
    s=read(TRIAL/(m+'.npz'),h);assert digest(z['k'])==s['keys']
    return dict(z,p=s['p'])
def run():
    a=get(ROOT/'riskwise_history.json')
    assert a['code']==sha(ROOT/'riskwise_history.py') and a['rows']==6214577
    assert list(a['files'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    assert prior.policy()==['active',0,10.,0,0.]
    TRIAL.mkdir(exist_ok=False)
    prev=prior.choice;j=prev['winner'];files={};summary={};n=0
    for year in ['2016','2017']:
        hist=[];sums=[]
        for m,h in a['files'].items():
            if not m.startswith(year):continue
            z=older.load(m,h);k,c,u,p=[z[i] for i in ['k','c','u','p']]
            end=start(str(np.datetime64(m)+1));n+=len(k)
            assert k[-1]//64<end<=start('2018-01') and k[0]//64>=start(m)
            u=np.column_stack([u,prior.dev.network(m,k)])
            X=prior.transform(k,c,p,u)
            if len(hist)>=2:
                w=prior.params(hist,m)
                ref=read(prior.dev.TRIAL/(m+'-issued.npz'),prev['folds'][m])['w'][:,j]
                np.testing.assert_allclose(w,ref[prior.INDEX],rtol=1.e-12,atol=1.e-13)
                p=prior.predict(k,p,X,w)
            files[m]=save(TRIAL/(m+'.npz'),keys=digest(k),p=p)
            if len(hist)>=2:
                y,e=truth(k,c);ok=np.isfinite(y);assert e.max()<end
                val=np.column_stack([p,y]).astype(float)
                sums.append(np.stack([val[q].T@val[q] for q in (ok,ok&(u[:,15]>0),ok&(u[:,20]>.95))]))
            hist.append(prior.settle(dict(m=m,key=k,close=c,x=X,p=z['p'],u=u),str(np.datetime64(m)+1)))
            print('ready',m,len(p),flush=True)
        assert len(sums)==10
        scores=ic(np.stack([sum(sums[:5]),sum(sums[5:]),sum(sums)]))
        np.testing.assert_allclose(scores[:,:,0],np.array(prev['scores'][year]['scores'])[:,:,j+1],rtol=1.e-7,atol=1.e-9)
        summary[year]=scores[:,:,0].tolist()
    assert n==6214577
    lock(ROOT/'cashread_history.json',dict(code=sha(Path(__file__)),archive=sha(ROOT/'riskwise_history.json'),live=sha(ROOT/'cashread_live.py'),prior=sha(ROOT/'cashread_selection.json'),rows=n,scores=summary,files=files))
    print('matched',n,summary['2017'][2])
if __name__=='__main__':run()

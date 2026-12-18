from resselect import *
from issue import foundation
import peerres
BASE=Path(os.environ['OUT'])/'sealed';OUTBOX=RES/'sealed'
def candidate(z,p,nets,cfg):
 k=z['k'];P,A,i,s,d=build(z);x=P[i,s];del P
 a=past(k,z['c'],p,x[:,124]);X=combine(x,k,p,a)
 v=infer_all(X,nets)[:,0]
 return constrain(k,p,v,cfg)
def replay():
 setup();wait(W/'2018-01'/'seal.json')
 C=get(RES/'choice.json');cfg=C['config'];arm=cfg[0]
 assert sha(BASE/'seal.json')=='e897e694626b652685ea36afb7066067bf8819785ad0ae68f29c49f988e1fdcc'
 a=get(RES/'nominee.json')
 assert C['nominee']==sha(RES/'nominee.json') and a['policy']==sha(RES/'policy.json') and a['src']==sha(RES/'resselect.py')
 assert cfg==a['nominee'] and C['stats']==sha(RES/'confirm.npz') and a['stats']==sha(RES/'development.npz')
 assert all(sha(RES/n)==h for n,h in get(RES/'policy.json')['code'].items())
 nets=restore('2018-01',[arm]);models=peerres.loadnets()
 last=max(get(BANK/'matched2017-12.json')['last'])
 OUTBOX.mkdir(exist_ok=True);t0=time.time()
 plan=dict(source={n:sha(RES/n) for n in ['resdata.py','resfit.py','resselect.py','resfinal.py','resissue.py','resgrade.py']},baseline=sha(BASE/'seal.json'),choice=sha(RES/'choice.json'),accepted=C['accepted'],months=TEST,names=['base','unlimited','residual'],primary='last',status='accepted' if C['accepted'] else 'diagnostic only',config=cfg,weights=sha(W/'2018-01'/'seal.json'),upstream={str(f):sha(f) for f in [RUN/'panel.py',RUN/'issue.py',NEW/'causalnet.py',NEW/'folddata.py',B/'peerres.py']})
 if not (OUTBOX/'plan.json').exists():once(OUTBOX/'plan.json',plan)
 else:assert plan==get(OUTBOX/'plan.json')
 prev=sha(OUTBOX/'plan.json');ledger={}
 for m in TEST:
  assert last<start(m)
  f=OUTBOX/(m+'.npz');j=f.with_suffix('.json')
  if not j.exists():
   z=monthdata(m);p,b=foundation(z,m,models);k=z['k'];P=candidate(z,p,nets,cfg);err=None
   if m.endswith(('-01','-07')) or m=='2021-02':
    t=k//64;n=t.searchsorted(t[len(k)//3],side='right')
    cut={name:(a[:n] if len(a)==len(k) else a) for name,a in z.items()}
    small=candidate(cut,p[:n],nets,cfg);err=float(abs(P[:n]-small).max());assert err<1e-7
   assert np.isfinite(P).all();np.testing.assert_array_equal(P[:,0],p)
   ii=np.unique(k//64,return_inverse=True)[1];d=P[:,2].astype(float)-p
   scale=np.sqrt(np.bincount(ii,weights=d*d)/np.maximum(np.bincount(ii,weights=p.astype(float)**2),1e-35))
   assert scale.max()<=cfg[3]+2e-7
   sig=savefile(f,key=k,P=P)
   once(j,dict(month=m,prev=prev,pred=sig,base=b['pred'],weights=plan['weights'],config=cfg,history=12,latest=last,upstream=max(b['upstream'],b['latest'],b['quarter']),rows=len(p),prefix=err,maxratio=float(scale.max())))
  row=get(j);assert row['prev']==prev and row['pred']==sha(f) and row['latest']==last and row['config']==cfg and row['weights']==plan['weights']
  prev=ledger[m]=sha(j)
  print(m,row['rows'],row['prefix'],round(time.time()-t0,1))
 print(once(OUTBOX/'seal.json',dict(plan=sha(OUTBOX/'plan.json'),ledger=ledger,last=prev)))
if __name__=='__main__':replay()

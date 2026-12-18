import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from native import *
import gated
from selection import schema,train,stats,first,score,cmp
from join import wait
P=R/'new_weights';U=R/'experts';DEV=R/'dev'
def models():
 pulse.setup()
 a=get(P/'seal.json');b=get(U/'seal.json');c=get(P/'before.json')
 assert sha(P/'before.json')==a['training'] and c['model']==sha(ROOT/'nnpulse_model.py')
 assert c['target']==sha(ROOT/'tickcells_dev.py') and sha(R/'gated.py')==b['script']
 for info in [b['history'],c['training']]:
  assert all(q['last']<start(str(np.datetime64(m)+1))<=start('2017-01') for m,q in info.items())
 nets=[];experts=[]
 for n,q in sorted(a['weights'].items()):
  f=P/(n+'.pt');assert sha(f)==q['sha']
  v=torch.load(f,map_location='cpu');net=pulse.Patch();net.load_state_dict(v['state']);nets.append((net.cuda().eval(),v['mask'].cuda()))
 for n,q in sorted(b['trained'].items()):
  f=U/n;assert sha(f)==q['sha']
  v=torch.load(f,map_location='cpu');net=gated.Experts(v['dim']);net.load_state_dict(v['state']);experts.append(net.cuda().eval())
 return nets,experts
def pull(m):
 z=data(CACHE,DEPOT,m);k=z['k'];h={}
 if m<'2018-01':
  assert m in PRE[12:]
  f=R/'base'/(m+'.npz');assert sha(f)==get(f.with_suffix('.json'))['sha']
  with np.load(f) as d:np.testing.assert_array_equal(d['k'],k);p=d['p']
  K,A,stop,s=annual_hist('2017');assert stop<start('2017-01')
  i=K.searchsorted(k);np.testing.assert_array_equal(K[i],k);anchor=A[i]
 else:
  assert m in TEST
  f=Q/'sealed'/(m+'.npz');j=f.with_suffix('.json')
  assert sha(Q/'sealed/seal.json')=='bbb0167e375de6d526be583ba83fd4ab5072c0eaeb9b2a5c2abfdef62610e827'
  assert get(Q/'sealed/seal.json')['ledger'][m]==sha(j)
  r=get(j);assert r['pred']==sha(f) and max(r['latest'],r['inputs']['last'])<start(m)
  with np.load(f) as d:np.testing.assert_array_equal(d['key'],k);p=d['P'][:,-1]
  s=O/'locked'/(m+'.npz');assert sha(s)==r['inputs']['files'][str(s)]
  with np.load(s) as d:np.testing.assert_array_equal(d['key'],k);anchor=d['annual']
  h['annual']=sha(s);h['last']=max(r['latest'],r['inputs']['last'])
 a,b,h['networks']=archived(m,k);h['six']=sha(f)
 return z,p,anchor,a,b,h
def signals(z,p,anchor,A,B,prev,nets):
 k=z['k'];u=z['lq'];age=z['h'][:,22];t=k//64%1440;night=(t<360)|(t>=1080)
 early=age<15;trade=u[:,15]>0;v=z['micro'][:,11].clip(.00012,.003)
 def gate(x,g):return np.column_stack([x]+[x*b[:,None] for b in g]).astype('f4')
 delta=A[:,1:]-A[:,:1];native=np.column_stack([A,delta])
 X={}
 X['auction_levels']=A
 X['auction_spread']=delta
 X['auction_flow']=gate(delta,[trade,u[:,20]>.95,age<30,np.tanh(u[:,18]),u[:,12]+u[:,13]>0,np.tanh(u[:,0]/v),np.tanh(u[:,7]),u[:,11]<1.25,np.sign(A[:,0]*p)])
 X['auction_start']=gate(native,[age<5,early,early&night,early&trade])
 short=B[:,:2].mean(1);long=B[:,2:].mean(1)
 pair=np.column_stack([short,long,long-short]);diff=np.column_stack([long-short,(B[:,0]-B[:,1])*.5,(B[:,2]-B[:,3])*.5])
 X['session_pair']=pair;X['session_prior']=diff
 X['session_context']=gate(pair,[age<5,age<30,trade,u[:,20]>.95,np.tanh(u[:,18]),np.tanh(u[:,16]/2),np.sign(short*long),np.tanh(abs(long-short)/v)])
 X['session_clock']=gate(pair,[early,night,(t>=360)&(t<720),age>=60])
 pred=gated.apply(nets[1],z);shared=pred[:,::2];expert=pred[:,1::2]
 X['session_deep']=np.column_stack([shared,expert]);X['session_specialist']=expert-shared
 X['session_learned']=gate(np.column_stack([shared.mean(1),expert.mean(1)]),[early,trade,night])
 x,scale=pulse.design(k,z['c'],anchor,u,prev)
 resp=np.stack([pulse.predict(net,mask,k,x,scale) for net,mask in nets[0]],axis=1)
 q=resp.mean(1)
 X['pulse_direct']=resp[:,:,2];X['pulse_short']=resp[:,:,:2].reshape(len(p),-1)
 X['pulse_all']=resp.reshape(len(p),-1);X['pulse_mean']=q
 X['pulse_conditional']=gate(q,[early,trade,night,np.tanh(u[:,18]),np.sign(q[:,2]*p)])
 assert all(len(xx)==len(k) and np.isfinite(xx).all() for xx in X.values())
 return X
def check(z,p,anc,a,b,prev,nets,X):
 k=z['k'];t=k//64;n=t.searchsorted(t[len(k)//3],side='right')
 part={i:(v[:n] if len(v)==len(k) else v) for i,v in z.items()}
 y=signals(part,p[:n],anc[:n],a[:n],b[:n],prev,nets)
 diff={i:float(np.max(abs(y[i]-x[:n]))) for i,x in X.items()}
 assert max(diff.values())<1e-7,diff
 return dict(rows=int(n),err=diff)
def seed():
 z=data(CACHE,DEPOT,'2016-12')
 return pulse.summary(z['k'],z['lq'])
def develop():
 DEV.mkdir(exist_ok=True);nets=models();prev=seed();t=time.time()
 for m in PRE[12:]:
  f=DEV/(m+'.npz');j=f.with_suffix('.json')
  if j.exists():
   assert sha(f)==get(j)['sha'];prev=np.load(f)['summary'];continue
  z,p,anc,a,b,h=pull(m);X=signals(z,p,anc,a,b,prev,nets)
  e=check(z,p,anc,a,b,prev,nets,X) if m in ('2017-01','2017-07','2017-12') else {}
  g,n,due=gram(z,p,X,m);prev=pulse.summary(z['k'],z['lq'])
  digest=savefile(f,g=g,summary=prev)
  once(j,dict(sha=digest,names=list(X),sizes=[x.shape[1] for x in X.values()],rows=len(p),n=n,due=due,inputs=h,prefix=e,code=sha(Path(__file__))))
  print(m,len(X),g.shape,round(time.time()-t,1))
if __name__=='__main__':develop()

from marked import *
from reference import base
from selection import schema,stats,score,train as add,cmp,first
OLD=Path(os.environ['OUT']);DEV=RUN/'dev'
CATEGORIES={
 'joint':['joint_mean','joint_term','joint_path','joint_spread','joint_diff'],
 'attention':['attention_mean','attention_term','attention_path','attention_spread','attention_diff'],
 'regime':['regime_mean','regime_term','regime_path','regime_spread','regime_diff'],
 'marked':['marked_mean','marked_term','marked_path','marked_spread','marked_blend'],
 'adaptive':['adaptive_clock','adaptive_liquidity','adaptive_risk','adaptive_market','adaptive_conflict']}
def loadnets(arms):
 setup();nets={}
 for arm in arms:
  root=MW if arm=='marked' else W
  wait(root/'seal.json');seal=get(root/'seal.json');r=get(root/'plan.json')
  assert sha(root/'plan.json')==seal['plan'] and r['features']==sha(RUN/'panel.py')
  assert r['source']==sha(RUN/('marked.py' if arm=='marked' else 'networks.py'))
  for m,h in r['history'].items():
   j=(MD if arm=='marked' else DATA)/(m+'.json')
   assert sha(j)==h and m<'2017-01' and max(get(j)['last'])<start(str(np.datetime64(m)+1))
  real='regime' if arm=='marked' else arm;nets[arm]=[]
  for i in range(1,4):
   f=root/(real+str(i)+'.pt');assert sha(f)==seal['checkpoints'][f.name]['sha']
   net=Model(r['dims'],real);net.load_state_dict(torch.load(f,map_location='cpu'));nets[arm].append(net.cuda().eval())
 return nets
@torch.no_grad()
def compute(z,nets,H):
 P,A,idx,s,d=build(z);panels={False:P}
 if 'marked' in nets:panels[True]=enrich(z,P,idx,s,d,H)[0]
 pred={};a=torch.from_numpy(A).cuda()
 for arm,models in nets.items():
  X=panels[arm=='marked'];p=[]
  for l in range(0,len(X),192):
   x=torch.from_numpy(X[l:l+192]).cuda();v=torch.stack([net(x,a) for net in models],2)
   p.append(v.cpu().numpy())
  value=np.concatenate(p)[idx,s]*P[idx,s,-2,None,None]*np.sqrt(np.array(HORIZONS,dtype='f4'))
  assert np.isfinite(value).all()
  pred[arm]=value
 return pred
def features(z,p,nets,m,check=False):
 k=z['k'];H=quarter(m,k) if 'marked' in nets else None
 v=compute(z,nets,H);proof={}
 if check:
  t=k//64;n=t.searchsorted(t[len(k)//3],side='right')
  cut={i:(a[:n] if len(a)==len(k) else a) for i,a in z.items()}
  b=compute(cut,nets,None if H is None else H[:n])
  proof={name:float(abs(x[:n]-b[name]).max()) for name,x in v.items()}
  assert max(proof.values(),default=0)<1e-7,proof
 X={};u=z['lq'];risk=np.maximum(z['micro'][:,11],.45*u[:,0]).clip(.00007,.003)
 for arm,t in v.items():
  y=t.mean(axis=1);X[arm+'_mean']=y[:,3:4]
  if arm=='single':continue
  X[arm+'_term']=t[:,:,3];X[arm+'_path']=y
  X[arm+'_spread']=t.reshape(len(p),-1)
  prev={'joint':'single','attention':'joint','regime':'attention'}.get(arm)
  if prev in v:X[arm+'_diff']=t[:,:,3]-v[prev][:,:,3]
  if arm=='marked':X['marked_blend']=np.column_stack([y[:,3],y[:,0],y[:,1]-y[:,0],y[:,2]-y[:,1],y[:,3]-y[:,2]])
 if all(n in v for n in ['joint','attention','regime','marked']):
  t=k//64%1440;age=z['h'][:,22];r=np.log(risk/.0004);idx=np.unique(k//64,return_inverse=True)[1]
  def avg(x):return (np.bincount(idx,weights=x)/np.bincount(idx))[idx]
  mult=np.column_stack([p,*[v[n][:,:,3].mean(1) for n in ('joint','attention','regime','marked')]])
  def gate(*gg):return np.column_stack([mult]+[mult*np.asarray(g)[:,None] for g in gg])
  X['adaptive_clock']=gate((t>=1080)|(t<480),age<15,age>120)
  X['adaptive_liquidity']=gate(u[:,15]>0,np.tanh(u[:,18]),np.tanh(u[:,0]/risk))
  X['adaptive_risk']=gate(np.tanh(r),np.tanh(abs(z['micro'][:,0])/risk),np.tanh(abs(u[:,1])/risk))
  X['adaptive_market']=gate(np.tanh(avg(r)),avg(u[:,15]>0),np.tanh(avg(abs(z['micro'][:,0])/risk)))
  X['adaptive_conflict']=gate(np.tanh(mult.std(1)/risk),np.sign(mult[:,1]*p),np.tanh(abs(mult[:,2]-mult[:,3])/risk))
 return X,proof
def needs(stages):
 arms=set()
 for st in stages:
  name=st[0];a=name.split('_')[0]
  if a=='adaptive':arms.update(['joint','attention','regime','marked'])
  else:arms.add(a)
  if name.endswith('_diff'):arms.add({'joint':'single','attention':'joint','regime':'attention'}[a])
 return [a for a in ARMS+['marked'] if a in arms]
def develop():
 DEV.mkdir(exist_ok=True);nets=loadnets(ARMS+['marked']);t0=time.time()
 for m in VAL:
  f=DEV/(m+'.npz');j=f.with_suffix('.json')
  if j.exists():assert sha(f)==get(j)['sha'];continue
  z=data(CACHE,DEPOT,m);k,p=base(m);np.testing.assert_array_equal(k,z['k'])
  x,proof=features(z,p,nets,m,m in ['2017-01','2017-07','2017-12'])
  g,n,end=gram(z,p.astype(float),x,m);h=savefile(f,g=g)
  once(j,dict(names=list(x),sizes=[v.shape[1] for v in x.values()],rows=len(k),n=n,due=end,sha=h,prefix=proof,base=sha(RUN/'reference'/(m+'.json')),script=sha(Path(__file__))))
  print(m,g.shape,round(time.time()-t0,1))
if __name__=='__main__':develop()

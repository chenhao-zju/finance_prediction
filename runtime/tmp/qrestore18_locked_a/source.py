from horizons import data,CACHE,DEPOT
from tape import *
import os, time, functools
from singlebase_run import annual,hx
import refreshclock_model as rc,sharedgap_model as sg,phaselead_model as ph,nnpulse_model as pulse
import torch
torch.set_num_threads(2)
Q=Path(os.environ['Q']); O=Path('/tmp/qclean18_wf_01')
V=Path('/dev/shm/dec17_volcache'); D=Path('/tmp/dec17_prequarters_eval')
T=Path('/dev/shm/dec17_monthlymatch')
def months(a,b):return list(map(str,np.arange(np.datetime64(a,'M'),np.datetime64(b,'M'))))
PRE=months('2016-01','2018-01');TEST=months('2018-01','2021-03')
def once(f,a):
 with f.open('x') as s:json.dump(a,s,sort_keys=True,allow_nan=False)
 f.chmod(0o444);return sha(f)
def savefile(f,**x):
 with f.open('xb') as s:np.savez(s,**x)
 f.chmod(0o444);return sha(f)
annual_hist=functools.lru_cache(1)(annual)
def inputs(m):
 z=data(CACHE,DEPOT,m);k,c=z['k'],z['c'];f=m+'.npz'
 eq=np.testing.assert_array_equal
 if m in PRE:
  b=(Q/'clean2016' if m[:4]=='2016' else O/'clean2017')/f
  with np.load(b) as a:
   eq(k,a['key']);eq(c,a['c']);p=a['prediction']
  K,A,end,_=annual_hist(m[:4]);j=K.searchsorted(k);eq(k,K[j]);anchor=A[j]
  g=V/f;assert sha(g)==get(V/'seal.json')['months'][m]['digest']
  cert=D/'full'/(m+'.json');assert sha(cert)==get(D/'seal.json')['forecasts']['full'+m]
  q=O/'preQ'/f
  with np.load(q) as a,np.load(g) as v:
   eq(k,a['key']);eq(k,v['k']);H=a['H'].astype(float);F=v['F']
   assert hx(np.column_stack([v['full'],H]))==get(cert)['design']
  qm=m[:5]+'%02d'%(1+3*((int(m[5:])-1)//3))
  info=get(Path('/dev/shm/dec17_prequarters')/(qm+'.json'))['meta']
  assert info['last']<info['cut']<=start(qm)
  d=get(T/(m+'-locked.json'));s=T/(m+'-input.json');t=T/(m+'-pred.npy');tree=np.load(t)
  assert sha(s)==d['input'] and d['keys']==hx(k) and d['pred']==hx(tree)
  last=max(end,info['last'],get(s)['training']['last'])
 else:
  assert m in TEST
  b=O/'locked'/f;log=b.with_suffix('.json');seal=O/'locked'/'seal.json'
  assert sha(seal)=='9fa366f7b2c857addee45069d6098487cd3d4610a0cbaa188cd2d739a80a9e4e'
  assert sha(log)==get(seal)['months'][m]
  d=get(log);assert sha(b)==d['locked']
  with np.load(b) as a:eq(k,a['key']);p=a['prediction'];anchor=a['annual']
  q=O/'testQ'/f;info=get(q.parent/'proof.json')['records'][m]
  assert sha(q)==info['sha'] and info['maxerr']==0
  with np.load(q) as a:eq(k,a['key']);H=a['H'].astype(float)
  g=O/(m+'-gru.npz')
  with np.load(g) as a:eq(k,a['k']);eq(c,a['c']);F=a['F']
  t=Path('/tmp/dec15_raw_only')/f;rec=get(t.parent/'heads.json')['files'][m]
  assert sha(t)==rec['sha']
  with np.load(t) as a:eq(k,a['key']);eq(c,a['close']);tree=a['pred'][:,-1]
  last=max(d['last'],max(d['cuts'].values()),info['latest'],rec['latest'])
 assert last<start(m) and np.all(np.diff(k)>0)
 return z,p.astype(float),anchor,H,F,tree,dict(last=int(last),files={str(x):sha(x) for x in (b,g,q,t)})
def encode(z,p,annual,H,F,tree,hist,m,only=None):
 k,c,u=z['k'],z['c'],z['lq'];n=len(k);a={};sel=lambda name:only is None or name in only
 def add(name,*arr):
  if sel(name):
   b=np.column_stack(arr).astype('f4');assert len(b)==n and np.isfinite(b).all(),name
   a[name]=b
 traded=(u[:,15]>0).astype(float);risk=np.clip(np.maximum(.6*u[:,0],1.35*u[:,24]),.00008,.003)
 tm=k//64%1440;sid=k%64;avg=H.mean(1)
 add('qmean',avg)
 add('distribution',H[:,:8:2],H[:,1:8:2]-H[:,:8:2])
 add('mixer',H[:,8:16:2],H[:,9:16:2]-H[:,8:16:2])
 add('passes',H[:,6:8]-H[:,0:2],H[:,14:16]-H[:,8:10],H[:,4:6]-H[:,2:4],H[:,12:14]-H[:,10:12])
 add('clock',H[:,16:20],H[:,18:20]-H[:,16:18])
 add('paths',H[:,20:24],H[:,22:24]-H[:,20:22])
 add('tree',tree,tree*traded)
 add('activegru',F,F*traded[:,None])
 h=np.column_stack([p,avg,tree,annual,H[:,18:20].mean(1),H[:,22:24].mean(1)])
 gates=np.column_stack([tm<360,(tm>=360)&(tm<630),(tm>=630)&(tm<720),(tm>=720)&(tm<840),(tm>=840)&(tm<1080),tm>=1080])
 add('session',(h[:,:,None]*gates[:,None,:]).reshape(n,-1))
 if sel('symbol'):add('symbol',np.eye(51,dtype='f4')[sid]*p[:,None],np.eye(51,dtype='f4')[sid]*avg[:,None])
 speed=np.column_stack([traded,np.tanh(u[:,18]),np.tanh(u[:,26]),np.tanh(np.log(risk/.0004)),np.tanh(abs(avg)/risk),np.tanh(abs(p-avg)/risk),np.tanh(H.std(1)/risk),np.tanh(u[:,0]/risk),np.tanh(u[:,3]/risk)])
 add('risk',(h[:,:,None]*speed[:,None,:]).reshape(n,-1))
 if sel('pulse'):
  X,r=pulse.design(k,c,p,u,hist[-1]['summary'] if hist else np.zeros((51,4)))
  add('pulse',X*r[:,None])
 if sel('events') or sel('price'):
  B=rc.matrix(hist,m)
  if sel('events'):add('events',rc.events(k,c,p,u,B))
  if sel('price'):add('price',rc.price(k,c,p,u,B))
 if sel('bridge'):add('bridge',sg.design(k,c,p,u,sg.matrix(hist,m,'traded'),'traded'))
 if sel('lead'):add('lead',ph.design(k,c,p,u,ph.matrix(hist,m,'between'),'between'))
 return a
def settle(z,m):
 return dict(m=m,last=int(z['k'][-1]//64),cov=rc.covariance(z['k'],z['c']),summary=pulse.summary(z['k'],z['lq']))
def gram(z,p,a,m):
 y,due=truth(z['k'],z['c']);mask=np.isfinite(y)
 assert np.all(due[mask]>z['k'][mask]//64) and due[mask].max()<start(str(np.datetime64(m)+1))
 X=np.column_stack([p,*a.values(),y])
 g=0.
 for i in range(0,len(y),32000):
  x=torch.from_numpy(X[i:i+32000][mask[i:i+32000]]).cuda()
  g=g+x.T@x
 return g.cpu().numpy(),int(mask.sum()),int(due[mask].max())
def develop():
 t=time.time();hist=[];folder=Q/'dev';folder.mkdir(exist_ok=True)
 for m in PRE:
  f=folder/(m+'.npz');j=f.with_suffix('.json')
  if j.exists():
   assert sha(f)==get(j)['digest']
   with np.load(f) as a:hist.append(dict(m=m,last=int(a['last']),cov=a['cov'],summary=a['summary']))
   continue
  z,p,A,H,F,tr,pins=inputs(m);a=encode(z,p,A,H,F,tr,hist,m)
  g,n,end=gram(z,p,a,m);s=settle(z,m);hist.append(s)
  names=list(a);sizes=[v.shape[1] for v in a.values()]
  digest=savefile(f,g=g,**s)
  once(j,dict(names=names,sizes=sizes,n=n,due=end,pins=pins,digest=digest,rows=len(p),source=sha(Path(__file__))))
  print(m,len(p),g.shape,n,round(time.time()-t,1))
if __name__=='__main__':develop()

import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from folddata import *
from join import wait
from torch import nn
import gc
WEIGHT=NEW/'causal_weights';DEV=NEW/'annual';VER=['2015','2016','2017']
ARMS=['single_mse','joint_mse','joint_huber','joint_shape','temporal_mse','temporal_huber','temporal_shape']
EPOCHS=3;BANDS=[(0,1),(1,5),(5,15),(15,30),(30,90)]
def setup():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def token(x,k):
 # one-sided windows of signed microstructure features within session
 s=k%64;t=k//64;o=s.argsort(kind='stable');j=np.arange(len(o))
 edge=np.r_[True,(s[o][1:]!=s[o][:-1])|((t[o][1:]-360)//720!=(t[o][:-1]-360)//720)]
 begin=np.maximum.accumulate(j*edge)
 z=x[o][:,[0,8,9,10,12,13,14,17,37,39,50,58,63,71]]
 ps=np.empty((len(z),z.shape[1]),float)
 cuts=np.r_[0,np.flatnonzero(np.diff(s[o]))+1,len(o)]
 for a,b in zip(cuts[:-1],cuts[1:]): np.cumsum(z[a:b],axis=0,dtype=float,out=ps[a:b])
 def at(ix):
  out=ps[np.maximum(ix-1,0)];out[ix==cuts[srch]]=0;return out
 srch=np.searchsorted(cuts,j,side='right')-1
 out=[]
 for l,r in BANDS:
  b=np.maximum(begin,j+1-l);a=np.maximum(begin,j+1-r);n=b-a
  out.append(np.column_stack([np.arcsinh((at(b)-at(a))/np.sqrt(n.clip(1)[:,None])),n/(r-l)]))
 w=np.empty((len(o),75),'f4');w[o]=np.column_stack(out);assert np.isfinite(w).all()
 return w
def inputs(m):
 f=D/(m+'.npz');j=f.with_suffix('.json');wait(j);r=get(j)
 assert r['sha']==sha(f) and r['code']==sha(NEW/'folddata.py') and max(r['last'])<start(str(np.datetime64(m)+1))<=start('2018-01')
 with np.load(f) as a:rows=a['rows'];sid=a['sid'];slot=a['slot']
 kfile=CACHE/(m+'.npz');assert sha(kfile)==get(CACHE/'catalog.json')['files'][m]['sha']
 with np.load(kfile) as a:k=a['k']
 np.testing.assert_array_equal(sid,k%64);np.testing.assert_array_equal(slot,np.unique(k//64,return_inverse=True)[1])
 return rows,k,r
def augment(x,k):
 return np.column_stack([x[:,:124],token(x,k),k%64,x[:,124]]).astype('f4')
class Joint(nn.Module):
 def __init__(self,arm):
  super().__init__();self.temporal=arm.startswith('temporal');self.emb=nn.Embedding(51,8)
  self.ctx=nn.Sequential(nn.Linear(39,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
  self.side=nn.Linear(76,64,bias=False);self.mod=nn.Linear(48,64)
  self.head=nn.Sequential(nn.Linear(64,48,bias=False),nn.Tanh(),nn.Linear(48,4,bias=False))
  nn.init.zeros_(self.head[-1].weight)
  if self.temporal:
   self.bands=nn.Linear(14,24,bias=False)
   self.gate=nn.Sequential(nn.Linear(48+17+5,48),nn.SiLU(),nn.Linear(48,20))
   self.combine=nn.Linear(96,64,bias=False)
   self.shortcut=nn.Linear(76,4,bias=False);nn.init.zeros_(self.shortcut.weight)
 def forward(self,x):
  a=x[:,:76];ctx=self.ctx(torch.cat([x[:,76:107],self.emb(x[:,199].long())],1))
  z=torch.tanh(self.side(a))*torch.sigmoid(self.mod(ctx))
  if not self.temporal:return self.head(z)
  windows=x[:,124:199].reshape(-1,5,15);cover=windows[:,:,14]
  logits=self.gate(torch.cat([ctx,x[:,107:124],cover],1)).reshape(-1,4,5)
  att=logits.masked_fill(cover[:,None,:]==0,-1e4).softmax(-1)
  v=torch.tanh(self.bands(windows[:,:,:14]))
  z=z+self.combine((att@v).flatten(1))
  return self.head(z)+self.shortcut(a)
def loss(out,y,mask,cost,arm,coef):
 dif=out-y
 if arm.endswith('huber'):err=2*(torch.sqrt(1+dif.square())-1)
 else:err=dif.square()
 v=(err*mask*cost).sum(0)/mask.sum(0).clamp_min(1)
 if arm.endswith('shape'):
  # Stable energy-normalized alignment, plus a path-difference loss.
  xy=(out*y*mask).sum(0);p2=(out.square()*mask).sum(0);y2=(y.square()*mask).sum(0)
  cos=xy/torch.sqrt((p2+.01*mask.sum(0)).clamp_min(1e-5)*y2.clamp_min(1e-5))
  v=v-.10*cos
  step=(dif[:,1:]-dif[:,:-1]).square()*mask[:,1:]*mask[:,:-1]
  return (v*coef).sum()+.08*step.sum()/mask[:,1:].sum().clamp_min(1)
 return (v*coef).sum()
def fitfold(y,arms):
 dest=WEIGHT/y;dest.mkdir(exist_ok=True);records={};bank=[];t0=time.time()
 for m in months(str(int(y)-1)+'-01',y+'-01'):
  x,k,r=inputs(m);assert max(r['last'])<start(y+'-01')
  bank.append(np.column_stack([augment(x,k),x[:,-8:]]));records[m]=sha(D/(m+'.json'))
 B=torch.as_tensor(np.concatenate(bank),device='cuda');del bank
 med=B[:,200].median();assert med>0 and torch.isfinite(B).all()
 plan=once(dest/'plan.json',dict(arms=arms,seed=480,epochs=EPOCHS,fold=y,source=sha(Path(__file__)),history=records,n=len(B),median=med.item()))
 weights={};print('fold',y,len(B),round(time.time()-t0,1))
 for arm in arms:
  torch.manual_seed(480);net=Joint(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.035)
  rng=np.random.default_rng(480);coef=torch.tensor([0.,0.,0.,1.] if arm=='single_mse' else [.1,.15,.25,.5],device='cuda')
  for ep in range(EPOCHS):
   order=rng.permutation(len(B));n=(len(B)+8191)//8192
   for j,ix in enumerate(np.array_split(order,n)):
    opt.param_groups[0]['lr']=.0017*.85**(4*ep+min(3,4*j//n))
    b=B.index_select(0,torch.as_tensor(ix,device='cuda'));pred=net(b[:,:201])
    error=loss(pred,b[:,-8:-4],b[:,-4:],(b[:,200:201]/med).clamp(.5,3.),arm,coef)
    opt.zero_grad(set_to_none=True);error.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
   assert torch.isfinite(error)
   f=dest/(arm+str(ep+1)+'.pt')
   with f.open('xb') as h:torch.save(net.state_dict(),h)
   f.chmod(0o444);weights[f.name]=dict(sha=sha(f),permutation=hx(order),steps=n)
  print(y,arm,round(time.time()-t0,1))
 print(once(dest/'seal.json',dict(plan=plan,weights=weights)))
def load(y,arms,epochs=EPOCHS):
 f=WEIGHT/y;seal=get(f/'seal.json');plan=get(f/'plan.json')
 assert seal['plan']==sha(f/'plan.json') and plan['source']==sha(Path(__file__)) and plan['fold']==y
 for m,h in plan['history'].items():
  j=D/(m+'.json');assert sha(j)==h and max(get(j)['last'])<start(y+'-01')
 nets={}
 for arm in arms:
  nets[arm]=[]
  for ep in range(1,epochs+1):
   path=f/(arm+str(ep)+'.pt');assert sha(path)==seal['weights'][path.name]['sha']
   net=Joint(arm);net.load_state_dict(torch.load(path,map_location='cpu'));nets[arm].append(net.cuda().eval())
 return nets
@torch.no_grad()
def predict(nets,x):
 out=[]
 for j in range(0,len(x),16384):
  b=torch.from_numpy(x[j:j+16384]).cuda()
  out.append(torch.stack([torch.stack([model(b) for model in group],1) for group in nets.values()],1).cpu().numpy())
 v=np.concatenate(out)*x[:,200,None,None,None]*np.sqrt(np.array(HORIZONS,dtype='f4'))
 assert np.isfinite(v).all();return v
def forecast(y):
 nets=load(y,ARMS);dev=DEV/y;dev.mkdir(parents=True);history={};errs={}
 for m in months(y+'-01',str(int(y)+1)+'-01'):
  rows,k,_=inputs(m);x=augment(rows,k);V=predict(nets,x)
  if m.endswith(('-01','-07','-12')):
   t=k//64;n=t.searchsorted(t[len(t)//3],side='right')
   a=augment(rows[:n],k[:n]);np.testing.assert_array_equal(x[:n],a)
   errs[m]=float(abs(predict(nets,a)-V[:n]).max());assert errs[m]<1e-7
  history[m]=savefile(dev/(m+'.npz'),key=k,pred=V)
  print('forecast',m)
 once(dev/'seal.json',dict(files=history,model=sha(WEIGHT/y/'seal.json'),prefix=errs))
if __name__=='__main__':
 setup();WEIGHT.mkdir(exist_ok=True)
 for y in VER:
  fitfold(y,ARMS);gc.collect();torch.cuda.empty_cache();forecast(y)


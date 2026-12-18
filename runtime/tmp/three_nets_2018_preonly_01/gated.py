import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from source import *
from torch import nn
R=Path(os.environ['OUT']);U=R/'experts'
def feature(z):
 k=z['k'];t=k//64;tm=t%1440;h=z['h'];m=z['micro'];u=z['lq'];a=h[:,22]
 risk=np.maximum(m[:,11],u[:,0]*.35).clip(.00007,.003);r=risk[:,None]
 # independent of the old chain. All returns are available at the bar close.
 px=np.column_stack([m[:,:8]/np.sqrt([1,3,5,15,30,60,30,30]),m[:,9:11],m[:,20:22],u[:,[1,2,4,5,6]],h[:,[0,1,4,7]]/5.5])
 sd,(_,near,partial)=graphs(z['g2'])
 nb=peers(k,px,sd,near);pc=peers(k,px,sd,partial)
 sign=np.where(abs(u[:,1])>.03*risk,np.sign(u[:,1]),np.where(abs(m[:,0])>1e-9,np.sign(m[:,0]),np.where(nb[:,0]>=0.,1.,-1.)))
 side=sign[:,None]
 past=h[:,48:64]/(5.5*r)
 time=np.column_stack([np.sin(tm*np.pi/720),np.cos(tm*np.pi/720),np.log1p(a)/5,a<3,a<15,a<45,a>=90,(tm>=1080)|(tm<360)])
 env=np.column_stack([u[:,0]/risk,u[:,3]/risk,np.log(risk/.00035),m[:,12:17],u[:,[11,12,13,15,16,18,19,20,25,26]],time])
 block=np.column_stack([side*px/r,side*nb/r,side*pc/r,side*(px-nb)/r,side*past,side*m[:,17:20],side*u[:,27:30],env])
 X=np.arcsinh(block.clip(-10,10)).astype('f4')
 regime=np.where(a<15,0,np.where((tm>=1080)|(tm<360),1,np.where(tm<720,2,3)))
 scale=(risk*5.5*sign).astype('f4')
 assert np.isfinite(X).all()
 return X,regime,scale
class Experts(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.product=nn.Embedding(51,8)
  self.shared=nn.Sequential(nn.Linear(d+8,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
  self.head=nn.Linear(64,5*10);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
 def forward(self,x,s,g):
  h=self.shared(torch.cat([x,self.product(s)],1))
  v=self.head(h).view(-1,5,10)
  return torch.stack([v[:,0],v[torch.arange(len(v),device=x.device),g+1]],dim=1)
def run():
 pulse.setup();U.mkdir();t=time.time();buf=[];log={}
 for m in months('2015-01','2017-01'):
  z=data(CACHE,DEPOT,m);k=z['k'];X,g,scale=feature(z)
  y,due=truth(k,z['c']);ok=np.isfinite(y)
  assert due[ok].max()<start(str(np.datetime64(m)+1))<=start('2017-01')
  value=(y[ok]/scale[ok]).clip(-3,3)
  table=np.column_stack([X[ok],k[ok]%64,g[ok],value,np.searchsorted(pulse.CUTS,value),abs(scale[ok])]).astype('f4')
  assert np.isfinite(table).all();buf.append(table)
  log[m]=dict(n=len(table),sha=hx(table),last=int(due[ok].max()))
  print(m,len(table),round(time.time()-t,1))
 a=torch.from_numpy(np.concatenate(buf)).cuda();del buf
 torch.manual_seed(480);model=Experts(a.shape[1]-5).cuda()
 opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.035)
 rng=np.random.default_rng(480);med=a[:,-1].median();trained={}
 for epoch in range(3):
  perm=rng.permutation(len(a));steps=(len(a)+8191)//8192
  for j,ix in enumerate(np.array_split(perm,steps)):
   opt.param_groups[0]['lr']=.0017*.85**(epoch*4+min(3,j*4//steps))
   d=a.index_select(0,torch.as_tensor(ix,device='cuda'))
   v=model(d[:,:-5],d[:,-5].long(),d[:,-4].long())
   cost=(d[:,-1]/med).clamp(.5,3.)
   ce=nn.functional.cross_entropy(v[:,:,1:].reshape(-1,9),d[:,-2].long().repeat_interleave(2),reduction='none').reshape(-1,2)
   loss=(((v[:,:,0]-d[:,-3,None]).square()+.25*ce)*cost[:,None]).mean()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
  assert torch.isfinite(loss)
  f=U/('epoch%d.pt'%(epoch+1))
  with f.open('xb') as h:torch.save(dict(state=model.state_dict(),dim=a.shape[1]-5),h)
  f.chmod(0o444);trained[f.name]=dict(sha=sha(f),permutation=hx(perm),steps=steps)
  print(f.name,loss.item(),round(time.time()-t,1))
 print(once(U/'seal.json',dict(history=log,n=len(a),trained=trained,script=sha(Path(__file__)))))
@torch.no_grad()
def apply(nets,z):
 X,g,scale=feature(z);p=[]
 for i in range(0,len(X),16384):
  j=slice(i,i+16384);v=torch.from_numpy(X[j]).cuda();s=torch.as_tensor(z['k'][j]%64,device='cuda').long();a=torch.as_tensor(g[j],device='cuda').long()
  p.append(torch.cat([net(v,s,a)[:,:,0] for net in nets],1).cpu().numpy())
 return np.vstack(p)*scale[:,None]
if __name__=='__main__':run()

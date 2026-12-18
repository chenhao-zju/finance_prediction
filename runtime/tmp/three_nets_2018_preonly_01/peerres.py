import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from source import *
from torch import nn
R=Path(os.environ['OUT']);D1=R/'cross'
def input_of(m):
 z=data(CACHE,DEPOT,m);k=z['k']
 f=O/('preQ' if m in PRE else 'testQ')/(m+'.npz')
 if m in PRE:assert sha(f)==get(Q/'joint'/(m+'.json'))['pins']['files'][str(f)]
 else:
  proof=get(O/'testQ/proof.json')['records'][m]
  assert sha(f)==proof['sha'] and proof['latest']<start(m)
 with np.load(f) as u:np.testing.assert_array_equal(k,u['key']);H=u['H'].astype('f4')
 return z,H
def design(z,H):
 k=z['k'];u=z['lq'];x=z['micro'];age=z['h'][:,22];p=H.mean(1)
 v=np.maximum(x[:,11],.5*u[:,0]).clip(.00008,.003);t=k//64
 anchor=np.column_stack([p,H[:,:8].mean(1),H[:,8:16].mean(1),H[:,18:20].mean(1),H[:,22:].mean(1)])
 q=np.column_stack([anchor,x[:,[0,1,2,3,4,6,7,9,10,20]],u[:,[1,2,4,5]],p+u[:,1],p+u[:,2]])
 sd,(_,near,partial)=graphs(z['g2']);n=peers(k,q,sd,near);c=peers(k,q,sd,partial)
 j=k.searchsorted(k-64);ok=(k[j]==k-64)&(age>0)
 diff=(q[:,:5]-q[j,:5])*ok[:,None];gap=(n[:,:5]-n[j,:5])*ok[:,None]
 signed=np.column_stack([q,n,c,q-n,diff,gap,anchor-p[:,None]])
 a=t%1440
 env=np.column_stack([u[:,0]/v,u[:,3]/v,np.log(v/.0004),H.std(1)/v,u[:,[11,12,13,15,16,18,19,20,26]],np.log1p(age),age<15,np.sin(a*np.pi/720),np.cos(a*np.pi/720)])
 return np.arcsinh((signed/v[:,None]).clip(-20,20)).astype('f4'),np.arcsinh(env.clip(-10,10)).astype('f4'),v*5.5,p
class Net(nn.Module):
 def __init__(self,d,e):
  super().__init__();self.sym=nn.Embedding(51,8)
  self.d=nn.Linear(d,96,bias=False);self.c=nn.Sequential(nn.Linear(e+8,48),nn.SiLU(),nn.Linear(48,96))
  self.p=nn.Sequential(nn.Linear(96,48,bias=False),nn.Tanh(),nn.Linear(48,1,bias=False))
  nn.init.zeros_(self.p[-1].weight)
 def forward(self,x,u,s):
  return self.p(torch.tanh(self.d(x))*torch.sigmoid(self.c(torch.cat([u,self.sym(s)],1)))).flatten()
def run():
 D1.mkdir();pulse.setup();t=time.time();rows=[];ledger={}
 for m in PRE[:12]:
  z,H=input_of(m);k=z['k'];x,u,r,p=design(z,H)
  y,end=truth(k,z['c']);ok=np.isfinite(y);assert end[ok].max()<start(str(np.datetime64(m)+1))<=start('2017-01')
  table=np.column_stack([x[ok],u[ok],k[ok]%64,((y[ok]-p[ok])/r[ok]).clip(-3,3),r[ok]]).astype('f4')
  assert np.isfinite(table).all()
  rows.append(table);ledger[m]=dict(digest=hx(table),last=int(end[ok].max()),n=len(table));print(m,round(time.time()-t,1))
 a=torch.as_tensor(np.concatenate(rows),device='cuda');del rows;med=a[:,-1].median()
 d=x.shape[1];e=u.shape[1];torch.manual_seed(480);net=Net(d,e).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.035)
 rng=np.random.default_rng(480);weights={}
 for epoch in range(3):
  perm=rng.permutation(len(a));steps=(len(a)+8191)//8192
  for j,ix in enumerate(np.array_split(perm,steps)):
   opt.param_groups[0]['lr']=.0017*.85**(epoch*4+min(3,j*4//steps))
   b=a.index_select(0,torch.as_tensor(ix,device='cuda'))
   out=net(b[:,:d],b[:,d:d+e],b[:,-3].long())
   loss=((out-b[:,-2]).square()*(b[:,-1]/med).clamp(.5,3)).mean()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
  assert torch.isfinite(loss)
  f=D1/('net%d.pt'%(epoch+1))
  with f.open('xb') as h:torch.save(dict(state=net.state_dict(),d=d,e=e),h)
  f.chmod(0o444);weights[f.name]=sha(f);print(epoch,float(loss),round(time.time()-t,1))
 print(once(D1/'seal.json',dict(weights=weights,training=ledger,code=sha(Path(__file__)))))
def loadnets():
 j=get(D1/'seal.json');assert j['code']==sha(Path(__file__)) and max(v['last'] for v in j['training'].values())<start('2017-01')
 result=[]
 for n,h in j['weights'].items():
  f=D1/n;assert sha(f)==h
  b=torch.load(f,map_location='cpu');net=Net(b['d'],b['e']);net.load_state_dict(b['state']);result.append(net.cuda().eval())
 return result
@torch.no_grad()
def apply(nets,z,H):
 x,u,r,p=design(z,H);s=z['k']%64;out=[]
 for l in range(0,len(p),16384):
  i=slice(l,l+16384);a,b,c=[torch.from_numpy(v[i]).cuda() for v in [x,u,s]]
  out.append(torch.stack([net(a,b,c.long()) for net in nets],dim=1).cpu().numpy())
 return np.vstack(out)*r[:,None]
if __name__=='__main__':run()

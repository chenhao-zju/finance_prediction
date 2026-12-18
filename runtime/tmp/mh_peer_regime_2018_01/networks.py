import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from panel import *
from torch import nn
from join import wait
ARMS=['single','joint','attention','regime'];W=RUN/'weights';EPOCHS=3
class Model(nn.Module):
 def __init__(self,dims,arm):
  super().__init__()
  self.dims=dims;self.arm=arm;d,c,e=dims
  self.product=nn.Embedding(51,8)
  self.state=nn.Sequential(nn.Linear(c+8,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
  self.signed=nn.Linear(d,64,bias=False);self.gate=nn.Linear(48,64)
  self.graph=arm in ('attention','regime');self.moe=arm=='regime'
  if self.graph:
   self.qk=nn.Linear(48+16,32);self.value=nn.Linear(64,32,bias=False)
   self.beta=nn.Parameter(torch.tensor([1.,.5]));self.read=nn.Linear(96,64,bias=False)
  self.out=nn.Sequential(nn.Linear(64,48,bias=False),nn.Tanh(),nn.Linear(48,4,bias=False))
  nn.init.zeros_(self.out[-1].weight)
  if self.moe:
   self.router=nn.Sequential(nn.Linear(e,24),nn.SiLU(),nn.Linear(24,4))
   self.heads=nn.Sequential(nn.Linear(64,64,bias=False),nn.Tanh(),nn.Linear(64,16,bias=False))
   nn.init.zeros_(self.heads[-1].weight)
 def forward(self,X,A):
  d,c,e=self.dims;b=X.shape[0];valid=X[:,:,-1]>0
  v=X[:,:,:d];u=X[:,:,d:d+c];state=X[:,:,d+c:d+c+e]
  ctx=self.state(torch.cat([u,self.product.weight[None].expand(b,-1,-1)],2))
  h=torch.tanh(self.signed(v))*torch.sigmoid(self.gate(ctx))
  if self.graph:
   q,k=self.qk(torch.cat([ctx,v[:,:,:16].abs()],2)).view(b,51,2,2,8).permute(2,0,3,1,4).unbind(0)
   logits=(q@k.transpose(-1,-2))*(8**-.5)+A*self.beta.clamp(0,2)[None,:,None,None]
   mask=valid[:,None,None,:]&~torch.eye(51,device=X.device,dtype=torch.bool)[None,None]
   prob=logits.masked_fill(~mask,-1e4).softmax(-1)*mask
   values=self.value(h).view(b,51,2,16).transpose(1,2)
   peers=(prob@values).transpose(1,2).reshape(b,51,32)
   h=h+self.read(torch.cat([h,peers],2))
  y=self.out(h)
  if self.moe:
   route=self.router(state).softmax(-1)
   y=y+(route.unsqueeze(-1)*self.heads(h).view(b,51,4,4)).sum(2)
  return y
def setup():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
def train():
 setup();W.mkdir(exist_ok=False);t0=time.time();rows=[];lookup=[];As=[];which=[];count=1;hashes={}
 for i,m in enumerate(TRAIN):
  f=DATA/(m+'.npz');j=f.with_suffix('.json');wait(j);r=get(j);hashes[m]=sha(j)
  assert r['code']==sha(RUN/'panel.py') and r['sha']==sha(f) and max(r['last'])<start(str(np.datetime64(m)+1))<=start('2017-01')
  with np.load(f) as z:X=z['X'];Y=z['Y'];As.append(z['A'])
  valid=X[:,:,-1]>0;n=int(valid.sum());assert n==r['rows']
  d=np.zeros(valid.shape,'i8');d[valid]=np.arange(count,count+n);lookup.append(d);count+=n
  rows.append(np.column_stack([X[valid],Y[valid]]));which.append(np.full(len(X),i,'i8'))
 dims=r['dims'];shape=rows[0].shape[1]
 batch=torch.as_tensor(np.vstack([np.zeros((1,shape),'f4')]+rows),device='cuda');del rows
 lookup=torch.from_numpy(np.concatenate(lookup)).cuda();which=torch.from_numpy(np.concatenate(which)).cuda();As=torch.from_numpy(np.stack(As)).cuda()
 med=batch[1:,-10].median();assert med>0
 plan=once(W/'plan.json',dict(dims=dims,arms=ARMS,history=hashes,source=sha(Path(__file__)),features=sha(RUN/'panel.py'),rows=count-1,minutes=len(lookup),median=med.item(),epochs=EPOCHS,seed=480))
 print('ready',batch.shape,len(lookup),time.time()-t0)
 checkpoints={}
 for arm in ARMS:
  torch.manual_seed(480);net=Model(dims,arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.035)
  rng=np.random.default_rng(480)
  coeff=torch.tensor([0.,0.,0.,1.] if arm=='single' else [.10,.15,.25,.50],device='cuda')
  for ep in range(EPOCHS):
   perm=rng.permutation(len(lookup));steps=(len(lookup)+191)//192
   for j,idx in enumerate(np.array_split(perm,steps)):
    opt.param_groups[0]['lr']=.0017*.85**(4*ep+min(3,4*j//steps))
    take=torch.as_tensor(idx,device='cuda');ref=lookup.index_select(0,take)
    block=batch.index_select(0,ref.flatten()).view(len(take),51,-1)
    y=block[:,:,-8:-4];mask=block[:,:,-4:];risk=block[:,:,-10:-9]
    pred=net(block[:,:,:-8],As.index_select(0,which.index_select(0,take)))
    loss=((((pred-y)**2)*mask*(risk/med).clamp(.5,3.)).sum((0,1))/mask.sum((0,1)).clamp_min(1)*coeff).sum()
    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
   assert torch.isfinite(loss)
   f=W/(arm+str(ep+1)+'.pt')
   with f.open('xb') as stream:torch.save(net.state_dict(),stream)
   f.chmod(0o444);checkpoints[f.name]=dict(sha=sha(f),permutation=hx(perm),steps=steps)
   print(f.name,loss.item(),round(time.time()-t0,1))
 print(once(W/'seal.json',dict(plan=plan,checkpoints=checkpoints)))
if __name__=='__main__':train()

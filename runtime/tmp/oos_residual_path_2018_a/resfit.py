from resdata import *
import itertools
W=RES/'weights';VALS=RES/'pred'
ARMS=['single','joint','robust','decor','gated','gated_decor','increments']
EXPS=list(itertools.product(ARMS[1:],[False,True],[.10,.30,.60],[.05,.12]))
FOLDS=['2016-05','2016-09','2017-05','2017-09']
POLICY=dict(folds=FOLDS,arms=ARMS,candidates=EXPS,rule='May-Aug and Sep-Dec 2016 plus May-Aug 2017. Rank by min(2016,2017) incremental pooled IC + half mean. Require both positive. Hold out Sep-Dec 2017. Require gain >=0.00010 and >=3/4 wins. No replacement. Only nominated joint model refit on the fixed stack 2017 reconstruction. Candidate also issued as paired diagnostic if rejected.',train='January until month before each fold. Residual target is return_h - p30*h/30. Same-month label maturity only. Final network trained through Dec 2017; model, scale, projection and cap frozen throughout replay. Original baseline rolling rule unchanged.')
class Residual(nn.Module):
 def __init__(self,arm):
  super().__init__();self.arm=arm;self.gated=arm.startswith('gated')
  self.emb=nn.Embedding(51,8)
  self.ctx=nn.Sequential(nn.Linear(61,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
  self.side=nn.Linear(85,64,bias=False);self.gate=nn.Linear(48,64)
  self.head=nn.Sequential(nn.Linear(64,40,bias=False),nn.Tanh(),nn.Linear(40,4,bias=False))
  nn.init.zeros_(self.head[-1].weight)
  if self.gated:
   self.innov=nn.Linear(9,32,bias=False);self.interact=nn.Linear(32,64,bias=False)
   self.router=nn.Sequential(nn.Linear(57,48),nn.SiLU(),nn.Linear(48,64))
  self.register_buffer('root',torch.tensor([1.,5.,15.,30.]).sqrt())
 def forward(self,x):
  a=x[:,:76];b=x[:,124:133]
  c=self.ctx(torch.cat([x[:,76:124],x[:,133:138],self.emb(x[:,138].long())],1))
  z=torch.tanh(self.side(torch.cat([a,b],1)))*torch.sigmoid(self.gate(c))
  if self.gated:
   z=z+self.interact(torch.tanh(self.innov(b)))*torch.sigmoid(self.router(torch.cat([c,abs(b)],1)))
  out=self.head(z)
  if self.arm=='increments':
   a,b,c,d=out.unbind(1);b=a+2*b;c=b+3.16227766*c;d=c+3.87298335*d
   out=torch.stack([a,b,c,d],1)/self.root
  return out
def objective(pred,b,arm,coef,median):
 y=b[:,-8:-4];g=b[:,-4:];dif=pred-y;w=(b[:,139:140]/median).clamp(.5,3.)
 loss=(2*((1+dif.square()).sqrt()-1) if arm=='robust' else dif.square())
 obj=(((loss*w*g).sum(0)/g.sum(0).clamp_min(1))*coef).sum()
 if arm.endswith('decor'):
  p=pred[:,3];a=b[:,140];t=g[:,3]*w[:,0]
  # Remove a component predictable from the incumbent in each random batch.
  cov=(t*a*p).sum();den=(t*a*a).sum().clamp_min(1e-6)
  obj=obj+.40*cov.square()/den/t.sum().clamp_min(1)
  step=(dif[:,1:]-dif[:,:-1]).square()*g[:,1:]*g[:,:-1]
  obj=obj+.06*step.sum()/g[:,1:].sum().clamp_min(1)
 return obj
def combine(x,k,p,a):
 return np.column_stack([x[:,:124],a,k%64,x[:,124],p/(x[:,124]*np.sqrt(30.))]).astype('f4')
def batch(m,kind):
 f=BANK/(kind+m+'.npz');j=f.with_suffix('.json');wait(j);u=get(j)
 assert u['code']==sha(RES/'resdata.py') and sha(f)==u['sha'] and u['month']==m and u['kind']==kind
 assert u['proof']['last']<start(m) and max(u['last'])<start(str(np.datetime64(m)+1))<=start('2018-01')
 rows,k,_=inputs(m);assert sha(D/(m+'.json'))==u['proof']['panel']
 with np.load(f) as z:p=z['p'];a=z['x'];y=z['y']
 return combine(rows,k,p,a),y,k,p,sha(j)
def train(fold,kind,arms):
 d=W/fold;d.mkdir(parents=True);proof={};chunks=[];t0=time.time()
 for m in months(('2017' if kind=='matched' else fold[:4])+'-01',fold):
  x,y,k,p,proof[m]=batch(m,kind);chunks.append(np.column_stack([x,y]))
  assert max(get(BANK/(kind+m+'.json'))['last'])<start(fold)
 X=torch.as_tensor(np.concatenate(chunks),device='cuda');del chunks
 assert torch.isfinite(X).all();med=X[:,139].median()
 plan=once(d/'plan.json',dict(fold=fold,kind=kind,proof=proof,src=sha(RES/'resfit.py'),protocol=sha(RES/'policy.json'),n=len(X),arms=arms,median=med.item()))
 print('fit',fold,kind,len(X),round(time.time()-t0,1));files={}
 for arm in arms:
  torch.manual_seed(480);rng=np.random.default_rng(480);net=Residual(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.035)
  coef=torch.tensor([0.,0.,0.,1.] if arm=='single' else [.08,.14,.23,.55],device='cuda')
  for ep in range(3):
   order=rng.permutation(len(X));n=(len(X)+8191)//8192
   for j,ix in enumerate(np.array_split(order,n)):
    opt.param_groups[0]['lr']=.0017*.85**(4*ep+min(3,4*j//n))
    b=X.index_select(0,torch.as_tensor(ix,device='cuda'))
    loss=objective(net(b[:,:141]),b,arm,coef,med)
    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
   assert torch.isfinite(loss)
   path=d/(arm+str(ep+1)+'.pt')
   with path.open('xb') as h:torch.save(net.state_dict(),h)
   path.chmod(0o444);files[path.name]=sha(path)
  print(fold,arm,round(time.time()-t0,1))
 once(d/'seal.json',dict(files=files,plan=plan))
def restore(fold,arms):
 d=W/fold;seal=get(d/'seal.json');u=get(d/'plan.json')
 assert sha(d/'plan.json')==seal['plan'] and u['src']==sha(RES/'resfit.py') and u['protocol']==sha(RES/'policy.json')
 for m,h in u['proof'].items():
  f=BANK/(u['kind']+m+'.json');assert sha(f)==h and max(get(f)['last'])<start(fold)
 nets=[]
 for arm in arms:
  for ep in range(1,4):
   f=d/(arm+str(ep)+'.pt');assert sha(f)==seal['files'][f.name]
   net=Residual(arm);net.load_state_dict(torch.load(f,map_location='cpu'));nets.append(net.cuda().eval())
 return nets
@torch.no_grad()
def infer_all(x,nets):
 v=[]
 for j in range(0,len(x),16384):
  b=torch.from_numpy(x[j:j+16384]).cuda()
  t=torch.stack([net(b)[:,3] for net in nets],1).reshape(len(b),-1,3).mean(2)
  v.append((t*b[:,139:140]*np.sqrt(30.)).cpu().numpy())
 out=np.concatenate(v);assert np.isfinite(out).all();return out
def validate(fold,kind):
 d=VALS/fold;d.mkdir(parents=True);nets=restore(fold,ARMS);ledger={}
 for m in months(fold,str(np.datetime64(fold)+4)):
  x,_,k,p,proof=batch(m,kind);v=infer_all(x,nets)
  n=(k//64).searchsorted(k[len(k)//3]//64,side='right');err=float(abs(v[:n]-infer_all(x[:n],nets)).max());assert err<1e-7
  ledger[m]=dict(sha=savefile(d/(m+'.npz'),key=k,p=p,v=v),proof=proof,err=err)
 once(d/'seal.json',dict(ledger=ledger,model=sha(W/fold/'seal.json')))
 print('sealed',fold)
if __name__=='__main__':
 setup()
 if not (RES/'policy.json').exists():once(RES/'policy.json',dict(plan=POLICY,code={n:sha(RES/n) for n in ['resdata.py','resfit.py']}))
 for fold in FOLDS:
  kind='annual' if fold.startswith('2016') else 'core'
  if not (W/fold/'seal.json').exists():train(fold,kind,ARMS)
  gc.collect();torch.cuda.empty_cache()
  if not (VALS/fold/'seal.json').exists():validate(fold,kind)


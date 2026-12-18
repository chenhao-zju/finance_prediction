"""Causal multi-window neural residual. No upstream parameters are loaded into an optimizer."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
import numpy as np
from torch import nn
from nnpatch_roster import ROOT,D,sha,get,record
from frontier_dev import layout
from tickcells_dev import target
from tape import start
from hashlib import sha256
def hx(x):return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
BATCH=8192
WIDTH=24
N=4
WINDOWS=((0,4),(4,8),(8,16),(16,32))
CUTS=np.array([-2.,-1.,-.5,-.15,.15,.5,1.,2.])
def summary(k,u):
    idx=k%64
    risk=np.maximum(.6*u[:,0].astype(float),1.35*u[:,24]).clip(.00008,.003)
    a=np.column_stack([np.log(risk/.0004),u[:,15]>0,u[:,17]/5.,np.abs(u[:,26])])
    cnt=np.bincount(idx,minlength=51)
    return np.column_stack([np.bincount(idx,x,minlength=51)/cnt.clip(1) for x in a.T]).astype('f4')
from numba import njit
@njit
def windows(first,src,v,side,r):
    # Fixed summation order inside each symbol and session. No reductions over other symbols.
    X=np.empty((len(first),4,13),np.float64)
    for i in range(len(first)):
        for h in range(4):
            lo,hi=WINDOWS[h];beg=max(first[i],i+1-hi);end=max(first[i],i+1-lo)
            n=end-beg
            for f in range(12):
                s=0.
                for j in range(beg,end):s+=src[j,f]
                if n:
                    s/=n
                    if f<2:s-=v[i]-v[first[i]]
                    if f<4 or f==6 or f==11:s*=side[i]/r[i]
                    elif f<6:s/=r[i]
                X[i,h,f]=s
            X[i,h,12]=n/(hi-lo)
    return X.reshape(len(first),52)
def design(k,c,p,u,prev):
    assert len(k)==len(c)==len(p)==len(u) and prev.shape==(51,4)
    o,i,first,v=layout(k,c)
    s=k[o]%64;t=k[o]//64
    z=u[o].astype(float);q=p[o].astype(float)
    r=np.maximum(.6*z[:,0],1.35*z[:,24]).clip(.00008,.003)
    a=np.maximum(first,i-1);dv=v-v[a]
    # Reflect prices, the frozen prediction, returns and targets together.
    d=np.sign(np.where(abs(z[:,1])>r*.025,z[:,1],np.where(abs(q)>r*.025,-q,np.where(abs(dv)>0,dv,z[:,4]))))
    side=np.where(d==0,1.,d)
    tm=t%1440
    base=np.column_stack([q*side/r,z[:,1]*side/r,z[:,2]*side/r,z[:,4]*side/r,dv*side/r,(dv+q-q[a])*side/r,
        z[:,0]/r,z[:,3]/r,z[:,15]>0,z[:,17]/5.,z[:,18],z[:,19],z[:,20],z[:,25],z[:,26],
        np.log(r/.0004),np.sin(tm*np.pi/720.),np.cos(tm*np.pi/720.),np.log1p(i-first)/4.,d==0,prev[s]])
    assert base.shape[1]==WIDTH
    # Within-session windows, closed on the observed end. Last element of each token is support.
    src=np.column_stack([v-v[first],v-v[first]-z[:,1],q,dv,abs(dv),z[:,3],z[:,4],z[:,15]>0,z[:,18],z[:,25],z[:,26],z[:,26]*dv])
    blocks=windows(first,src,v,side,r)
    X=np.empty((len(k),WIDTH+N*13),np.float32);X[o]=np.column_stack([base,blocks]).clip(-8.,8.)
    scale=np.empty(len(k),'f4');scale[o]=r*side
    assert np.isfinite(X).all() and np.isfinite(scale).all()
    return X,scale
def observe(m,k,c,p,X,scale):
    end=start(str(np.datetime64(m)+1))
    ix,t,_,last=target(k,c,p,end)
    assert last<end and start(m)<=k[0]//64<=k[-1]//64<end
    # Mature labels only. The first two objectives are implied-mark revisions. Third is 30-bar residual.
    y=(t/scale[ix,None]/np.array([1.,1.7,4.5])).clip(-3.,3.)
    code=np.searchsorted(CUTS,y,side='right')
    a=np.column_stack((X[ix],k[ix]%64,abs(scale[ix]),y,code)).astype('f4')
    assert np.isfinite(a).all()
    return dict(m=m,last=max(int(last),int(k[-1]//64)),keys=hx(k[ix]),data=hx(a),rows=len(ix)),a
class Patch(nn.Module):
    def __init__(self):
        super().__init__()
        self.product=nn.Embedding(64,8)
        self.context=nn.Sequential(nn.Linear(WIDTH+8,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.patch=nn.Sequential(nn.Linear(13,20),nn.LayerNorm(20),nn.SiLU())
        self.position=nn.Parameter(torch.empty(4,20));nn.init.normal_(self.position,std=.05)
        self.mix=nn.Linear(4,4,bias=False);nn.init.zeros_(self.mix.weight)
        self.channel=nn.Sequential(nn.LayerNorm(20),nn.Linear(20,40),nn.SiLU(),nn.Linear(40,20))
        nn.init.zeros_(self.channel[-1].weight);nn.init.zeros_(self.channel[-1].bias)
        self.key=nn.Linear(20,16);self.query=nn.Linear(32,16)
        self.head=nn.Sequential(nn.Linear(72,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,30))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,s,context):
        core=self.context(torch.cat([x[:,:WIDTH]*context,self.product(s)],1))
        f=x[:,WIDTH:].reshape(-1,4,13);ok=f[:,:,12:]>0
        z=(self.patch(f)+self.position)*ok
        z=z+self.mix(z.transpose(1,2)).transpose(1,2)
        z=z+self.channel(z)
        logits=(self.key(z)*self.query(core)[:,None,:]).sum(2)/4.
        wt=logits.masked_fill(~ok[:,:,0],-1.e4).softmax(1)
        return self.head(torch.cat([core,(wt[:,:,None]*z).sum(1),(z*ok).sum(1)/ok.sum(1).clamp_min(1)],1)).view(-1,3,10)
def setup():
    assert __debug__ and torch.cuda.is_available()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def train(data,arm,emit):
    torch.manual_seed(480);model=Patch().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.035)
    rng=np.random.default_rng(480);steps=(len(data)+BATCH-1)//BATCH
    mask=torch.ones(WIDTH,device='cuda')
    if arm=='plain':mask[-4:]=0.
    else:assert arm=='regime'
    median=data[:,-7].median().clamp_min(1.e-7)
    for epoch in range(2):
        model.train()
        perm=rng.permutation(len(data))
        for j,ind in enumerate(np.array_split(perm,steps)):
            level=4*epoch+min(3,(4*j)//steps)
            opt.param_groups[0]['lr']=.0017*.85**level
            a=data.index_select(0,torch.as_tensor(ind,device='cuda'))
            y=a[:,-6:-3];code=a[:,-3:].long()
            cost=(a[:,-7]/median).clamp(.5,3.)
            out=model(a[:,:-8],a[:,-8].long(),mask)
            ce=nn.functional.cross_entropy(out[:,:,1:].reshape(-1,9),code.flatten(),reduction='none').view(-1,3)
            loss=(((out[:,:,0]-y).square()+.25*ce)*cost[:,None]).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        assert torch.isfinite(loss).item()
        emit(model.eval(),epoch+1,mask,dict(permutation=hx(perm),steps=steps,median=median.item(),loss=loss.item()))
@torch.no_grad()
def predict(model,mask,k,X,scale):
    d=next(model.parameters()).device;parts=[]
    for i in range(0,len(X),BATCH):
        sl=slice(i,i+BATCH)
        x=torch.as_tensor(X[sl],device=d);s=torch.as_tensor(k[sl]%64,device=d).long()
        parts.append(model(x,s,mask)[:,:,0].cpu().numpy())
    y=np.vstack(parts)
    return (y*scale[:,None]*np.array([1.,1.7,4.5],dtype='f4')).astype('f4')



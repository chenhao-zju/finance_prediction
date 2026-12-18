"""Exact training and calibration functions from the preserved historical source. No score or archive readers."""
import torch,numpy as np
from torch import nn
REFERENCE='1482fd67557d97ca907ae4b648d41ceeca4441d49c24f53077cbb13934f8f125'
CAPS=(.025,.075,.20)

FIT_LIMIT=320_000

BATCH=4096

EPOCHS=3

class Head(nn.Module):
    def __init__(self, directions, states, conditional):
        super().__init__()
        self.linear=nn.Linear(directions,1,bias=False)
        self.directions=nn.Linear(directions,24,bias=False)
        self.gate=nn.Sequential(nn.Linear(states,32),nn.SiLU(),nn.Linear(32,24)) if conditional else None
        self.output=nn.Linear(24,1,bias=False)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x, state):
        response=torch.tanh(self.directions(x))
        if self.gate is not None:
            response=response*(.5+torch.sigmoid(self.gate(state)))
        return (self.linear(x)+self.output(response))[:,0]

def context(state,key,rows,layout,shuffled):
    base=state[layout] if shuffled else state[rows]
    minute=(key[rows]//64)%1440
    symbol=np.eye(64,dtype=np.float32)[key[rows]%64]
    angle=minute*(2*np.pi/1440.)
    return np.column_stack((base,np.sin(angle),np.cos(angle),symbol)).astype(np.float32)

def same_clock_relabel(key):
    minute=key//64
    order=np.argsort(minute,kind='stable')
    loc=np.arange(len(key))
    same=minute[order]==np.roll(minute[order],-1)
    loc[order[same]]=np.roll(order,-1)[same]
    # Close each synchronous group to avoid changing coverage.
    begin=np.r_[0,np.flatnonzero(np.diff(minute[order]))+1]
    stop=np.r_[begin[1:]-1,len(order)-1]
    loc[order[stop]]=order[begin]
    assert (minute[loc]==minute).all()
    return loc

def network(x, ctx, y, w, seed, conditional):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    model=Head(x.shape[1],ctx.shape[1],conditional).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.006)
    rng=np.random.default_rng(seed)
    xx,cc,yy,ww=(torch.as_tensor(a,dtype=torch.float32,device=device) for a in (x,ctx,y,w))
    for _ in range(EPOCHS):
        order=rng.permutation(len(y))
        for i in range(0,len(order),BATCH):
            take=torch.as_tensor(order[i:i+BATCH],device=device)
            delta=model(xx[take],cc[take])-yy[take]
            # Squared near zero, linear for large standardized surprises.
            loss=(torch.nn.functional.huber_loss(delta,torch.zeros_like(delta),delta=2.5,
                                reduction='none')*ww[take]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
    return model

def predict(model,x,c):
    device=next(model.parameters()).device
    result=np.empty(len(x),np.float32)
    with torch.no_grad():
        for low in range(0,len(x),32000):
            rows=slice(low,low+32000)
            xt,ct=(torch.as_tensor(z[rows],dtype=torch.float32,device=device) for z in (x,c))
            result[rows]=model(xt,ct).cpu().numpy()
    return result

def calibrate(f,y,a):
    f,y,a=(z.astype(float) for z in (f,y,a))
    power=max(a@a,1e-24)
    orth=(f@a)/power
    d=f-orth*a
    d2=max(d@d,1e-24)
    ac=float(a@y)
    rms=np.sqrt(d2/power)
    raw=((d@y)*power)/(max(ac,1e-20)*d2) if ac>0. else 0.
    return orth,np.clip(raw,0.,np.asarray(CAPS)/rms)

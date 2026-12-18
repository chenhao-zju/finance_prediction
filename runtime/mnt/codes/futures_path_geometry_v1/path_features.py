"""Scale-free close-path statistics, reset at canonical main-session boundaries."""
import numpy as np
from numba import njit
WINDOWS=np.array([5,10,20,30,60],np.int64)
TYPES=['slope','rsquare','linear_residual','rank','max_deviation','min_deviation','signed_movement','uptick_balance']
NAMES=[f'{name}_{w}' for w in WINDOWS for name in TYPES]

@njit(cache=True)
def transform(close,block):
    out=np.full((len(close),40),np.nan,np.float32);start=0
    for i in range(len(close)):
        if i==0 or block[i]!=block[i-1]:start=i
        if not np.isfinite(close[i]) or close[i]<=0:continue
        for k in range(5):
            w=WINDOWS[k];left=i-w+1
            if left<start:continue
            mid=(w-1)*.5;sx2=w*(w*w-1)/12.;sy=0.;sy2=0.;sxy=0.;less=0;equal=0;hi=-np.inf;lo=np.inf;change=0.;absolute=0.;balance=0.;valid=True;changevalid=left>start
            for j in range(left,i+1):
                if not np.isfinite(close[j]) or close[j]<=0:valid=False;break
                v=close[j]/close[i]-1.;sy+=v;sy2+=v*v;sxy+=(j-left-mid)*v;hi=max(hi,v);lo=min(lo,v)
                less+=close[j]<close[i];equal+=close[j]==close[i]
                if j>start:
                    delta=close[j]-close[j-1]
                    if not np.isfinite(delta):changevalid=False
                    else:change+=delta;absolute+=abs(delta);balance+=(delta>0)-(delta<0)
            if not valid:continue
            slope=sxy/sx2;variance=max(0.,sy2-sy*sy/w);rsq=min(1.,max(0.,sxy*sxy/(sx2*variance))) if variance>1e-24 else 0.
            col=k*8;out[i,col]=slope;out[i,col+1]=rsq;out[i,col+2]=-sy/w-slope*mid;out[i,col+3]=(less+(equal+1)*.5)/w;out[i,col+4]=hi;out[i,col+5]=lo
            if changevalid:out[i,col+6]=change/absolute if absolute>0 else 0.;out[i,col+7]=balance/w
    return out

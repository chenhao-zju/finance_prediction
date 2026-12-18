"""Causal bivariate random-walk filters. No asset metadata; edges frozen at the month boundary."""
from tape import *
from frontier_dev import layout
from numba import njit
def covariance(k,c):
    o,row,first,v=layout(k,c)
    a=np.maximum(row-5,first);ok=(row-a==5)&((k[o]//64-k[o[a]]//64)==5)
    r=(v-v[a]).clip(-.012,.012)
    _,ii=np.unique(k//64,return_inverse=True)
    b=np.zeros((ii[-1]+1,51));mask=b.copy()
    b[ii[o],k[o]%64]=r*ok;mask[ii[o],k[o]%64]=ok
    return np.stack((b.T@b,(b*b).T@mask,mask.T@mask))
def environment(history,m):
    assert all(x[0]<m and x[1]<start(m) for x in history)
    if not history:return np.zeros((51,51)),np.full(51,2.5e-7)
    xy,xx,n=sum(x[2] for x in history)
    rho=xy/np.sqrt(np.maximum(xx*xx.T,1.e-24))*n/(n+1200)
    np.fill_diagonal(rho,0.)
    var=(np.diag(xx)/np.maximum(1,np.diag(n))/5.).clip(4.e-10,9.e-6)
    var=np.where(np.diag(n)>=300,var,2.5e-7)
    return rho.clip(-.96,.96),var
@njit
def engine(tm,idx,rho,var,partners,price,noise,trade,ok):
    out=np.zeros((len(price),36),np.float64)
    for s in range(51):
        for j in range(3):
            b=partners[s,j];rel=rho[s,b]
            if s==b or abs(rel)<.03:continue
            ab=rel*np.sqrt(var[s]*var[b])
            for ch in range(3):
                for level in range(3):
                    g=4*(ch*3+level);mul=(.25 if level==0 else (1. if level==1 else 4.))
                    alive=False
                    x=0.;y=0.;xx=0.;yy=0.;xy=0.;solo=0.;vv=0.
                    for t in range(len(tm)):
                        ia=idx[t,s];ib=idx[t,b]
                        if ia<0 or ib<0 or not ok[ia] or not ok[ib]:
                            alive=False
                            continue
                        z=price[ia,ch];h=price[ib,ch];ra=noise[ia]*mul;rb=noise[ib]*mul
                        if not alive or t==0 or tm[t]-tm[t-1]!=1 or (tm[t]-360)//720!=(tm[t-1]-360)//720:
                            x=z;y=h;xx=ra;yy=rb;xy=0.;solo=z;vv=ra;alive=True
                            continue
                        xx+=var[s];yy+=var[b];xy+=ab;vv+=var[s]
                        if trade[ia]:
                            dx=z-x;ka=xx/(xx+ra);kb=xy/(xx+ra)
                            x+=ka*dx;y+=kb*dx
                            yy-=kb*xy;xx*=1.-ka;xy*=1.-ka
                            gain=vv/(vv+ra);solo+=gain*(z-solo);vv*=1.-gain
                        update=0.
                        if trade[ib]:
                            dy=h-y;kb=yy/(yy+rb);ka=xy/(yy+rb)
                            update=ka*dy;x+=update;y+=kb*dy
                            xx-=ka*xy;yy*=1.-kb;xy*=1.-kb
                        # Counterfactual same-instrument filter subtracts ordinary price smoothing.
                        d=x-solo
                        if j==0:
                            out[ia,g]=d
                            out[ia,g+1]=update
                        out[ia,g+2]+=d/3.
                        out[ia,g+3]+=update/3.
    return out
def design(k,c,p,u,env):
    assert (np.diff(k)>0).all()
    rho,var=env
    partners=np.argsort(-abs(rho),axis=1,kind='stable')[:,:3].copy()
    tm,ii=np.unique(k//64,return_inverse=True)
    idx=np.full((len(tm),51),-1,dtype=np.int64);idx[ii,k%64]=np.arange(len(k))
    valid=np.isfinite(c)&(c>0)
    v=np.log(np.where(valid,c,1.).astype(float))
    price=np.column_stack([v,v+np.log1p(p.astype(float)),v-u[:,1]])
    tick=u[:,0].astype(float).clip(.000002,.004)
    noise=tick**2/6.+(u[:,3].astype(float).clip(0,.02)**2)/36.
    raw=engine(tm,idx,rho,var,partners,price,noise,u[:,15]>0,valid)
    base=raw[:,[1,2,5,6,9,10,13,14,17,18,21,22,25,26,29,30,33,34]]
    a=np.column_stack([raw,base*(u[:,15:16]==0),base*(u[:,20:21]>.95),base*np.tanh(u[:,18:19]),base*(abs(u[:,5:6])<tick[:,None]*.2)])
    assert a.shape==(len(k),108) and np.isfinite(a).all()
    return a.clip(-.02,.02).astype('f4')


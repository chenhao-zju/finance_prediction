"""Time-ordered liquidity and instantaneous cross-contract shocks, no future prices."""
from signals import *
def impact(z):
    k=z['k'];t=k//64;a=z['micro'];age=z['h'][:,22]
    risk=a[:,11].clip(.00002)
    tick=np.minimum(a[:,14],6*risk)
    r=a[:,0];prev=a[:,21]
    move=np.where(age>0,r,a[:,20])
    # Price levels, close versus traded average, and direction of each execution proxy.
    ticks=np.maximum(tick,risk*.15)
    loc=a[:,9];ticket=a[:,10];width=a[:,8]
    d=np.column_stack((move,a[:,1],a[:,2],a[:,3],a[:,6],a[:,7],a[:,20],loc,ticket,
      np.sign(move)*tick,np.sign(ticket)*tick,np.sign(loc)*tick,
      (ticket-loc),risk*np.tanh(ticket/ticks),risk*np.tanh(loc/ticks)))
    sd,(_,near,partial)=graphs(z['g2'])
    b=peers(k,d,sd,near);c=peers(k,d,sd,partial)
    # A causal innovation relative to correlated contracts and contemporaneous pressure.
    delta=d-b
    direct=np.column_stack((d,b,c,delta,np.tanh(delta/risk[:,None])*risk[:,None]))
    v=np.column_stack((d[:,[0,1,4,5,6,7,8,12]],b[:,[0,1,4,5,7,8]],c[:,[0,1,4,5]]))
    state=[np.clip(a[:,12],-3,3),np.clip(width/ticks,0,4),np.clip(tick/risk,0,4),
           a[:,13],abs(a[:,13]),a[:,15]>0,abs(move)>1.5*ticks,abs(ticket)<.2*ticks,
           width<.25*ticks,age==0,age<4,age<15,age<30,(t%1440>=1080)|(t%1440<360),
           a[:,16]>.7,np.sign(b[:,0]*move),np.sign(loc*ticket),np.sign(move*ticket),
           (t%1440>=810)&(t%1440<840),(t%1440>=660)&(t%1440<690)]
    return np.column_stack((direct,*[v*s[:,None] for s in state])).astype('f4')
def lead(z):
    k=z['k'];a=z['micro'];t=k//64;age=z['h'][:,22]
    sd,(_,near,partial)=graphs(z['g1'])
    v=a[:,11].clip(.00002)
    d=np.column_stack((a[:,:8],a[:,9:11],np.sign(a[:,0])*v))
    b=peers(k,d,sd,near);c=peers(k,d,sd,partial)
    src=np.column_stack((d,b,c))
    acc=[src]
    for lag in [1,2,5,15,30]:
        j=k.searchsorted(k-lag*64);ok=(k[j]==k-lag*64)&(age>=lag)
        acc.append(src[j]*ok[:,None])
    # Estimate lagged versus current common returns in high and low price discreteness states.
    edge=np.column_stack((d[:,:5]-b[:,:5],d[:,:5]-c[:,:5],b[:,:5],c[:,:5]))
    for gate in [age==0,age<5,age<30,a[:,12]<0,a[:,14]>v,(a[:,8]<.3*v),a[:,15]>0,
                 np.sign(a[:,0]*b[:,0]),np.sign(a[:,9]*b[:,0]),np.sign(a[:,7]*b[:,5])]:
        acc.append(edge*gate[:,None])
    return np.column_stack(acc).astype('f4')
def check():
    data=[];pred=[];ys=[]
    # Development design and choice are isolated from every 2018+ record.
    for m in [str(d) for d in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]:
        z=load_month(CACHE,m);assert z['k'][-1]//64<start('2018-01')
        x=[impact(z),lead(z),micro_design(z['k'],z['h'][:,:23],z['micro'],z['g2'])]
        assert all(np.isfinite(v).all() for v in x)
        if m>='2017-01':
            p=np.column_stack([multiply(v,np.column_stack([fit(sum(g[i] for g in data[-h:]),r,0) for h,r in OPTIONS])) for i,v in enumerate(x)])
            pred.append(p.astype('f4'))
        y,ok,last=mature(z['k'],z['c'],start(str(np.datetime64(m)+1)))
        if m>='2017-01':ys.append(y)
        data.append([products(v,y,np.zeros(len(y),'f4'),ok) for v in x])
        print('development',m,len(y),flush=True)
        del x
    v=np.concatenate(ys);p=np.concatenate(pred);ok=np.isfinite(v)
    a=p[ok].astype(float);v=v[ok].astype(float)
    scores=(v@a)/np.sqrt((v@v)*(a*a).sum(0))
    result=dict(year=2017,valid=len(v),grid=OPTIONS,scores=dict(zip(['impact','lead','trade'],scores.reshape(3,-1).tolist())))
    lock(ROOT/'impact_dev.json',result);print(result,flush=True)
if __name__=='__main__':check()


from source import *
RUN=Path(os.environ['RUN']);DATA=RUN/'panels';HORIZONS=(1,5,15,30)
TRAIN=months('2015-01','2017-01');VAL=months('2017-01','2018-01')
def build(z):
 k=z['k'];t=k//64;s=k%64;u=z['lq'];m=z['micro'];h=z['h']
 times,idx=np.unique(t,return_inverse=True);age=h[:,22]
 risk=np.maximum(m[:,11],.45*u[:,0]).clip(.00007,.003)
 v=risk[:,None];tick=np.maximum(u[:,0],risk*.15)
 signed=np.column_stack([m[:,:8]/np.sqrt([1,3,5,15,30,60,30,30]),m[:,9:11],m[:,20:22],u[:,[1,2,4,5,6]],h[:,[0,1,2,4,5,6,7,8,9,10,11]]/np.sqrt(30.),z['u'][:,:6]/np.sqrt(30.),u[:,27:30]*tick[:,None]])
 prior,(_,near,part)=graphs(z['g2'])
 # Summaries in the same minute. Correlations use only earlier months.
 core=signed[:,[0,1,3,4,6,7,8,9,10,12,13,14,17]]
 nb=peers(k,core,prior,near)
 j=k.searchsorted(k-64);ok=(k[j]==k-64)&(age>=1)
 drift=(core-core[j])*ok[:,None]
 tm=t%1440
 context=np.column_stack([np.log(risk/.0004),tick/risk,u[:,3]/risk,abs(m[:,0])/risk,abs(m[:,4])/(5.5*risk),np.log1p(age)/5,
     age<5,age<30,age>=120,np.sin(tm*np.pi/720),np.cos(tm*np.pi/720),tm<480,tm>=1080,
     u[:,[11,12,13,15,16,17,18,19,20,21,25,26]],m[:,[12,13,15,16]],m[:,8]/risk,h[:,21]/(5.5*risk)])
 signed=np.arcsinh((np.column_stack([signed,drift,nb,core-nb])/v).clip(-15,15)).astype('f4')
 context=np.arcsinh(context.clip(-12,12)).astype('f4')
 # State variables do not depend on the rest of the session.
 state=np.column_stack([np.log(risk/.0004),abs(m[:,0])/risk,abs(m[:,4])/(5.5*risk),u[:,15]>0,u[:,18],tick/risk,age<15,(tm>=1080)|(tm<480)]).clip(-8,8)
 cnt=np.bincount(idx);global_state=np.column_stack([np.bincount(idx,weights=x)/cnt for x in state.T]+[cnt/51.])
 rows=np.column_stack([signed,context,state,global_state[idx],risk,np.ones(len(k))]).astype('f4')
 assert np.isfinite(rows).all() and (np.diff(k)>0).all()
 P=np.zeros((len(times),51,rows.shape[1]),'f4');P[idx,s]=rows
 affinity=np.stack([np.log(.01+near),np.log(.01+abs(part))]).astype('f4')
 assert np.isfinite(affinity).all()
 return P,affinity,idx,s,(signed.shape[1],context.shape[1],17)
def label(z,idx,s,P,m):
 k=z['k'];t=k//64;c=z['c'];risk=P[idx,s,-2];end=start(str(np.datetime64(m)+1))
 valid=(c>0)&np.isfinite(c)
 last=[];counts=[];Y=np.zeros((*P.shape[:2],8),'f4')
 order=np.argsort(s,kind='stable');u=(t-360)//720
 for j,h in enumerate(HORIZONS):
  a,b=order[:-h],order[h:];gate=valid[a]&valid[b]&(s[a]==s[b])&(u[a]==u[b]);a,b=a[gate],b[gate]
  assert (t[a]<t[b]).all() and t[b].max()<end<=start('2017-01')
  y=(c[b]/c[a]-1)/(risk[a]*np.sqrt(h));Y[idx[a],s[a],j]=y.clip(-3.,3.);Y[idx[a],s[a],4+j]=1
  last.append(int(t[b].max()));counts.append(int(len(a)))
 assert np.isfinite(Y).all()
 return Y,last,counts
if __name__=='__main__':
 DATA.mkdir(exist_ok=True);t0=time.time()
 for m in TRAIN:
  f=DATA/(m+'.npz');j=f.with_suffix('.json')
  if j.exists():assert sha(f)==get(j)['sha'];continue
  z=data(CACHE,DEPOT,m);P,A,ix,s,d=build(z);y,last,n=label(z,ix,s,P,m)
  digest=savefile(f,X=P,Y=y,A=A)
  once(j,dict(n=n,last=last,sha=digest,dims=d,code=sha(Path(__file__)),rows=len(ix),minutes=len(P)))
  print(m,P.shape,n[-1],round(time.time()-t0,1))


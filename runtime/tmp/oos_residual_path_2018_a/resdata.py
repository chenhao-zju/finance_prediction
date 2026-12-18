from causalnet import *
from source import annual_hist
from reference import base
RES=Path(os.environ['RES']);BANK=RES/'residuals';B=Path(os.environ['OUT'])
def historical(m,kind):
 assert '2016-01'<=m<'2018-01';rows,k,r=inputs(m)
 y=m[:4];K,A,last,digest=annual_hist(y);j=K.searchsorted(k)
 np.testing.assert_array_equal(k,K[j]);assert last<start(y+'-01')
 proof=dict(annual=digest,last=int(last),panel=sha(D/(m+'.json')))
 if kind=='annual':
  assert y=='2016';p=A[j]
 elif kind=='core':
  assert y=='2017';f=O/'clean2017'/(m+'.npz');a=get(Q/'joint'/(m+'.json'))['pins']
  assert a['last']<start(m) and sha(f)==a['files'][str(f)]
  with np.load(f) as z:np.testing.assert_array_equal(k,z['key']);p=z['prediction']
  proof.update(last=int(a['last']),archive=sha(f))
 else:
  assert y=='2017' and kind=='matched'
  f=RUN/'reference'/(m+'.json');row=get(f);g=B/'base'/(m+'.npz')
  assert sha(f)==get(RUN/'dev'/(m+'.json'))['base']
  assert row['base']==sha(g)==get(g.with_suffix('.json'))['sha'] and row['trained']==int(m[-2:])-1
  assert get(Q/'joint'/(m+'.json'))['pins']['last']<start(m)
  assert get(g.with_suffix('.json'))['trained']==12+row['trained']
  if m!='2017-01':
   pm=str(np.datetime64(m)-1)
   assert get(RUN/'reference'/(pm+'.json'))['due']<start(m) and get(B/'base'/(pm+'.json'))['due']<start(m)
  u,p=base(m);np.testing.assert_array_equal(k,u);proof.update(archive=sha(f),cross=sha(B/'choice2.json'),prior=row['trained'])
 f=CACHE/(m+'.npz')
 with np.load(f) as z:c=z['c']
 assert np.isfinite(p).all()
 return rows,k,c,p.astype('f4'),proof
def past(k,c,p,risk):
 s=k%64;t=k//64;order=s.argsort(kind='stable');session=(t-360)//720
 z=np.zeros((len(k),14),'f4');z[:,0]=p/risk
 for j,h in enumerate([1,5,15,30]):
  a,b=order[:-h],order[h:];ok=(s[a]==s[b])&(session[a]==session[b])&(c[a]>0)&(c[b]>0)&np.isfinite(c[a])&np.isfinite(c[b])
  a,b=a[ok],b[ok];assert (t[a]<t[b]).all()
  z[b,1+j]=(p[b]-p[a])/risk[b]
  z[b,5+j]=((c[b]/c[a]-1)-p[a]*(h/30))/(risk[b]*np.sqrt(h))
  z[b,9+j]=1
 z[:,13]=abs(z[:,0])
 z[:,:9]=np.arcsinh(z[:,:9].clip(-15,15));z[:,13]=np.arcsinh(z[:,13].clip(0,15))
 assert np.isfinite(z).all();return z
def labels(m,k,c,p,risk):
 s=k%64;t=k//64;o=s.argsort(kind='stable');u=(t-360)//720
 y=np.zeros((len(k),8),'f4');last=[];counts=[]
 for j,h in enumerate(HORIZONS):
  a,b=o[:-h],o[h:];g=(s[a]==s[b])&(u[a]==u[b])&(c[a]>0)&(c[b]>0)&np.isfinite(c[a])&np.isfinite(c[b])
  a,b=a[g],b[g];assert (t[a]<t[b]).all() and t[b].max()<start(str(np.datetime64(m)+1))<=start('2018-01')
  ret=c[b]/c[a]-1
  y[a,j]=((ret-p[a]*(h/30))/(risk[a]*np.sqrt(h))).clip(-3,3);y[a,4+j]=1
  last.append(int(t[b].max()));counts.append(len(a))
 yy,due=truth(k,c);idx=np.isfinite(yy)
 np.testing.assert_array_equal(idx,y[:,7].astype(bool))
 np.testing.assert_allclose(y[idx,3],((yy[idx]-p[idx])/(risk[idx]*np.sqrt(30))).clip(-3,3),atol=2e-6)
 return y,last,counts
def arrange(m,kind):
 rows,k,c,p,proof=historical(m,kind);risk=rows[:,124]
 a=past(k,c,p,risk);y,last,counts=labels(m,k,c,p,risk)
 n=(k//64).searchsorted(k[len(k)//2]//64,side='right')
 np.testing.assert_array_equal(a[:n],past(k[:n],c[:n],p[:n],risk[:n]))
 np.testing.assert_array_equal(rows[:,-4:],y[:,4:])
 f=BANK/(kind+m+'.npz');sig=savefile(f,p=p,x=a,y=y)
 once(f.with_suffix('.json'),dict(sha=sig,kind=kind,month=m,proof=proof,last=last,counts=counts,rows=len(k),code=sha(Path(__file__))))
 print(kind,m,len(p),counts[-1])
if __name__=='__main__':
 BANK.mkdir(exist_ok=True)
 for kind,y in [('annual','2016'),('core','2017'),('matched','2017')]:
  for m in months(y+'-01',str(int(y)+1)+'-01'):
   if not (BANK/(kind+m+'.json')).is_file():arrange(m,kind)

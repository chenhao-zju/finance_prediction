from panel import *
from liquidity import infer,RAW
import pandas as pd
NEW=Path(os.environ['NEW']);YEAR=NEW/'early'
D=NEW/'inputs'
def raw14():
 cat=get(CACHE/'catalog.json');parts=[];tested={}
 YEAR.mkdir()
 for sid,n in enumerate(cat['names']):
  f=RAW/(n+'.csv');assert sha(f)==cat['raw'][n]['sha']
  d=Path('/mnt/datasets/futures_cache')/n
  t=np.load(d/'t.npy',mmap_mode='r');a,b=t.searchsorted([start('2014-01'),start('2015-01')])
  if b==a:continue
  frame=pd.read_csv(f,nrows=int(b));T=frame.Time.str[:16].to_numpy('datetime64[m]').astype('i8')
  np.testing.assert_array_equal(T,t[:b]);u=infer(T,frame);mid=(a+b)//2
  np.testing.assert_allclose(u[:mid],infer(T[:mid],frame.iloc[:mid]),rtol=1e-6,atol=1e-9)
  assert np.isfinite(u).all();parts.append((T[a:]*64+sid,u[a:]));tested[n]=int(mid)
  print(n,int(b-a),flush=True)
 K,A=map(np.concatenate,zip(*parts));o=K.argsort();K=K[o];A=A[o];files={}
 for m in months('2014-01','2015-01'):
  a,b=K.searchsorted([start(m)*64,start(str(np.datetime64(m)+1))*64])
  with np.load(CACHE/(m+'.npz')) as z:np.testing.assert_array_equal(K[a:b],z['k'])
  f=YEAR/(m+'.npy')
  with f.open('xb') as h:np.save(h,A[a:b])
  files[m]=sha(f)
 once(YEAR/'manifest.json',dict(script=sha(ROOT/'liquidity.py'),cache=sha(CACHE/'catalog.json'),files=files,tested=tested))
def label(z,idx,s,P,m):
 k=z['k'];t=k//64;c=z['c'];risk=P[idx,s,-2];end=start(str(np.datetime64(m)+1))
 valid=(c>0)&np.isfinite(c)
 last=[];counts=[];Y=np.zeros((*P.shape[:2],8),'f4')
 order=np.argsort(s,kind='stable');u=(t-360)//720
 for j,h in enumerate(HORIZONS):
  a,b=order[:-h],order[h:];gate=valid[a]&valid[b]&(s[a]==s[b])&(u[a]==u[b]);a,b=a[gate],b[gate]
  assert (t[a]<t[b]).all() and t[b].max()<end<=start('2018-01')
  y=(c[b]/c[a]-1)/(risk[a]*np.sqrt(h));Y[idx[a],s[a],j]=y.clip(-3.,3.);Y[idx[a],s[a],4+j]=1
  last.append(int(t[b].max()));counts.append(int(len(a)))
 assert np.isfinite(Y).all()
 return Y,last,counts

def monthdata(m):
 return data(CACHE,YEAR if m[:4]=='2014' else DEPOT,m)
def arrange(m):
 z=monthdata(m);P,A,i,s,d=build(z);Y,last,n=label(z,i,s,P,m)
 mask=P[:,:,-1]>0
 assert np.array_equal(P[i,s],P[mask])
 f=D/(m+'.npz')
 if m[:4] in ['2015','2016']:
  p=DATA/(m+'.npz');assert sha(p)==get(p.with_suffix('.json'))['sha']
  with np.load(p) as a:
   np.testing.assert_array_equal(P,a['X']);np.testing.assert_array_equal(Y,a['Y']);np.testing.assert_array_equal(A,a['A'])
 h=savefile(f,rows=np.column_stack([P[mask],Y[mask]]),slot=i.astype('i4'),sid=s.astype('i4'))
 once(f.with_suffix('.json'),dict(sha=h,dims=d,n=n,last=last,rows=len(i),code=sha(Path(__file__))))
 print('packed',m,len(i))
if __name__=='__main__':
 D.mkdir(exist_ok=True)
 if not (YEAR/'manifest.json').exists():raw14()
 for m in months('2014-01','2018-01'):
  if not (D/(m+'.json')).exists():arrange(m)


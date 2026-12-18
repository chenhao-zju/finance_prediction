"""No quarter-derived prediction, residual, parameter or score enters issuance."""
from singlebase_run import *
from synchronous_dev import CACHE as market, DEPOT
import pickle,time,torch,concurrent.futures
Q=Path(os.environ['Q']); torch.set_num_threads(2)
annual_root=Path('/tmp/recover_dec15')
ready=get(annual_root/'ready.json')
inv=get(ROOT.parent/'inventory.json')['weights']
D0=Q/'locked'
months=[str(i) for i in np.arange(np.datetime64('2018-01'),np.datetime64('2021-03'))]
choice=ROOT/'singlebase_choice.json'
assert sha(choice)=='89812e13ebb03bd61a2079ad4cc4b0321636421c80464aebf3114fe0572108e8'
j=get(choice)['pick'];assert GRID[j]==(24,'joint',0,0.15)
assert code()==get(D/'plan.json')['code']
cat=get(market/'catalog.json');marketsha=sha(market/'catalog.json')
man=get(DEPOT/'manifest.json');assert man['script']==sha(ROOT/'liquidity.py') and man['cache']==marketsha
sources={n:e.MOD[n].INPUT for n in ['memory','forest','parity']}
sources['trajectory']=e.MOD['trajectory'].EXTRA
sources.update({n:e.MOD[n].PATHS for n in 'ampfit survivalcurve geogate barrevision identity pack habit'.split()})
def readarr(m):
 name=m+'.npz';rec=ready['files'][m];file=annual_root/name;assert sha(file)==rec['sha']
 a,=[(f,v) for f,v in rec['models'].items() if f.endswith('plain_8.pt')]
 assert a[1]==inv[a[0]] and a[1][1]<origin(m[:4]) and sha(Path(a[0]))==a[1][0]
 with np.load(file) as f:k=f['key'];c=f['close'];p=f['opinion'][:,0].copy()
 assert np.isfinite(p).all() and (np.diff(k)>0).all() and origin(m)<=k[0]//64<=k[-1]//64<origin(str(np.datetime64(m)+1))
 p[~(np.isfinite(c)&(c>0))]=0
 assert sha(market/name)==cat['files'][m]['sha']
 with np.load(market/name) as f:
  np.testing.assert_array_equal(k,f['k']);np.testing.assert_array_equal(c,f['c']);vol=f['micro'][:,11].copy()
 liq=DEPOT/(m+'.npy');assert sha(liq)==man['files'][m];u=np.load(liq)
 ctx=market/(m+'-context.npz');h=get(market/'context.json')['files'][m];assert sha(ctx)==h['sha'] and h['cut']<origin(m)
 with np.load(ctx) as f:age=f['h'][:,22].copy()
 cut={'annual':a[1][1],'context':h['cut']};pins={'annual':rec['sha'],'context':h['sha'],'market':cat['files'][m]['sha'],'liquidity':man['files'][m]}
 extra={}
 for n,d in sources.items():
  b=get(d/'ready.json');assert b['cache']==marketsha and b['script']==sha(ROOT/(n+'_run.py')),n
  cut[n]=b['cut'] if 'cut' in b else b['cutoffs'][m];assert cut[n]<origin(m)
  pins[n]=b['files'][m];assert sha(d/name)==pins[n]
  with np.load(d/name) as f:np.testing.assert_array_equal(k,f['key']);extra[n]=f['a']
 with np.load(Q/(m+'-gru.npz')) as f:
  np.testing.assert_array_equal(k,f['k']);np.testing.assert_array_equal(c,f['c']);tr=f['tr'];F=f['F']
 np.testing.assert_array_equal(tr,u[:,15]>0)
 return dict(k=k,c=c,vol=vol,age=age,u=u,x=p[:,None],extra=extra),F,tr,cut,pins
old=e.features
def live(name,mod,m,z,stack,book,w):
 k,c,u,age,vol=[z[n] for n in ('k','c','u','age','vol')];p=stack[-1];extra=z['extra']
 if name=='cashread':return mod.transform(k,c,p,np.column_stack([u,extra['trajectory']]))
 if name not in extra:return old(name,mod,m,z,stack,book,w)
 v=extra[name]
 if name in ('parity','ampfit'):return v
 if name in ('memory','forest'):return mod.design(p,u,vol,age,v)
 if name=='trajectory':return mod.design(v)
 if name=='habit':
  env=np.zeros((len(k),12),'f4');env[:,[0,1,2,4,5]]=v;v=env
 return mod.dev.design(k,c,p,u,v)[:,mod.INDEX].copy()
e.features=live
def main():
 t=monotonic()
 while not all((Q/n).exists() for n in ['gru.json','seed.json']):time.sleep(2)
 seed=get(Q/'seed.json');assert sha(Q/'books.bin')==seed['hash']
 with (Q/'books.bin').open('rb') as f:books,hist=pickle.load(f)
 assert len(hist)==12 and all([q['m'] for q in v]==['2017-%02d'%i for i in range(1,13)] for v in books.values())
 D0.mkdir();prev=record(D0/'plan.json',dict(months=months,primary='annual_24_joint',diagnostics=['annual','stage24'],choice=sha(choice),choice2017='3dfbb54c0f53acd378f3156432854a1bac14816038d57f3f57dbc84bbc0e4012',historical=sha(D/'plan.json'),script=sha(Path(__file__)),config=GRID[j],seed=seed,gru=sha(Q/'gru.json'),source={n:sha(d/'ready.json') for n,d in sources.items()}))
 print('locked plan',prev);ledger={}
 pool=concurrent.futures.ThreadPoolExecutor(1)
 nextjob=pool.submit(readarr,months[0])
 for i,m in enumerate(months):
  nxt=str(np.datetime64(m)+1);cut=origin(nxt)
  assert len(hist)==i+12 and all(len(v)==len(hist) for v in books.values())
  last=max(x['last'] for v in books.values() for x in v);assert last<origin(m)
  W=weights(hist)[:,j].copy()
  z,F,tr,cuts,pins=nextjob.result()
  if i+1<len(months):nextjob=pool.submit(readarr,months[i+1])
  k,c=z['k'],z['c'];stack,todo,stages=path(z,m,books)
  X=np.column_stack(stack+[F]).astype(float);assert X.shape==(len(k),34)
  pred=np.where(tr,X@W,stack[-1]).astype('f4');assert np.isfinite(pred).all()
  lock=save(D0/(m+'.npz'),key=k,prediction=pred,annual=stack[0],stage24=stack[-1])
  prev=ledger[m]=record(D0/(m+'.json'),dict(m=m,rows=len(k),prev=prev,locked=lock,coef=W.tolist(),last=int(last),closed=len(hist),cuts=cuts,pins=pins,stages=stages,design=hx(X),tr=hx(tr)))
  print('issued',m,len(k),round(monotonic()-t,1),flush=True)
  if i+1<len(months):
   pending={n:e.MOD[n].settle(todo.pop(n),nxt) for n in e.ORDER}
   assert all(r['last']<cut and r['m']==m for r in pending.values())
   e.commit(books,pending)
   y,due=e.truth(k,c);np.testing.assert_array_equal(y,challenge(k,c));ok=tr&np.isfinite(y)
   assert np.all(due[ok]<cut) and np.all(due[ok]>k[ok]//64)
   Z=np.column_stack([X[ok],y[ok]]);G=Z.T@Z;hist.append(G)
   digest=save(D0/(m+'-closed.npz'),G=G)
   prev=record(D0/(m+'-closed.json'),dict(issue=prev,last=int(due[ok].max()),n=int(ok.sum()),stats=digest))
   del Z,pending
  del stack,todo,z,X,F
 print('sealed',record(D0/'seal.json',dict(last=prev,months=ledger,plan=sha(D0/'plan.json'))))
if __name__=='__main__':main()

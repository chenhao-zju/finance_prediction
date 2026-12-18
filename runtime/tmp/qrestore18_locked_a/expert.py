from source import *
import signals as sig,shock_signals as sh,horizons as hz
SPECS=[('warm_valid',sig),('warm_shock',sh)]
E=Q/'experts'
R=[.03,.3,3.,30.]
@functools.lru_cache(3)
def book(name):
 d=CACHE/name if name!='horizon' else hz.DEV
 a=get(d/('warm.json' if name!='horizon' else 'ready.json'))
 assert a['script']==sha(ROOT/({'warm_valid':'signals','warm_shock':'shock_signals','horizon':'horizons'}[name]+'.py'))
 if name=='warm_shock':assert a['impact']==sha(ROOT/'impact.py')
 out=[]
 for m,key in sorted(a['files'].items()):
  if m>='2018-01':continue
  f=d/(m+'.npz');assert key==sha(f);rec=sig.restore(f)
  assert rec['m']==m and rec['last']<start(str(np.datetime64(m)+1))
  out.append(rec)
 return out
@functools.lru_cache(2)
def weights(cut):
 w={}
 for name,mod in SPECS:
  h=[a for a in book(name) if a['m']<cut]
  assert all(a['last']<start(cut) for a in h)
  for n,width in zip(mod.NAMES,mod.WIDTH):
   w[n]=np.column_stack([sig.fit(sum(a[n] for a in h[-j:]),r,0.) for j in (6,0) for r in R]) if h else np.zeros((width,8))
 return w
def extra(z,m,only=None):
 cut=min(m,'2018-01');w=weights(cut);out={}
 for name,mod in SPECS:
  if only is not None and all('raw_'+n not in only for n in mod.NAMES):continue
  x=mod.make(z)
  for n in mod.NAMES:
   if only is None or 'raw_'+n in only:out['raw_'+n]=sig.multiply(x[n],w[n]).astype('f4')
  del x
 if only is None or 'execution' in only or 'relative' in only:
  if m in PRE:
   f=hz.DEV/(m+'-signal.npz');assert sha(f)==get(hz.DEV/'ready.json')['outputs'][m]
   with np.load(f) as a:np.testing.assert_array_equal(a['key'],z['k']);b=a['p']
  else:
   b=hz.apply_weights(hz.features(z),hz.coefficients(book('horizon'),cut))
  for i,n in enumerate(['execution','relative']):
   if only is None or n in only:out[n]=b[:,48*i:48*(i+1)]
 assert all(np.isfinite(v).all() for v in out.values())
 return out
if __name__=='__main__':
 E.mkdir(exist_ok=True);t=time.time()
 for m in PRE:
  f=E/(m+'.npz');j=f.with_suffix('.json')
  if j.exists():assert sha(f)==get(j)['sha'];continue
  z=data(CACHE,DEPOT,m);a=extra(z,m)
  once(j,dict(sha=savefile(f,key=z['k'],**a),source=sha(Path(__file__))))
  print(m,round(time.time()-t,1))

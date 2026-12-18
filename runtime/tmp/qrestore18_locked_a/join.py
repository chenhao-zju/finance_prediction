from expert import *
def wait(f):
 for i in range(1200):
  if f.is_file() and not f.stat().st_mode&0o222:return
  time.sleep(2)
 raise RuntimeError(str(f))
def closed(f):
 with np.load(f) as a:return dict(m=str(a['m']),last=int(a['last']),cov=a['cov'],summary=a['summary'])
def join():
 t=time.time();hist=[];folder=Q/'joint';folder.mkdir(exist_ok=True)
 for m in PRE:
  f=folder/(m+'.npz');j=f.with_suffix('.json')
  if j.exists():
   assert sha(f)==get(j)['digest'];hist.append(closed(f));continue
  g0=Q/'dev'/(m+'.npz');e=E/(m+'.npz')
  for path,key in ((g0,'digest'),(e,'sha')):
   doc=path.with_suffix('.json');wait(doc);assert sha(path)==get(doc)[key]
  z,p,A,H,F,tr,pins=inputs(m);a=encode(z,p,A,H,F,tr,hist,m)
  with np.load(e) as b:
   np.testing.assert_array_equal(z['k'],b['key'])
   a.update({i:b[i] for i in b.files if i!='key'})
  G,n,end=gram(z,p,a,m)
  with np.load(g0) as b:
   g=b['g'];ix=list(range(len(g)-1))+[-1]
   np.testing.assert_allclose(G[np.ix_(ix,ix)],g,rtol=1e-8,atol=1e-12)
  s=settle(z,m);hist.append(s)
  digest=savefile(f,g=G,**s)
  once(j,dict(names=list(a),sizes=[v.shape[1] for v in a.values()],n=n,due=end,pins=pins,digest=digest,rows=len(p),source=sha(Path(__file__)),extra=sha(e)))
  print(m,G.shape,round(time.time()-t,1))
if __name__=='__main__':join()

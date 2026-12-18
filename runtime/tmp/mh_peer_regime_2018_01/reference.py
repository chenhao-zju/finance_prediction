from extend import *
T=Path(os.environ['RUN']);B=T/'reference'
def base(m):
 f=B/(m+'.npz');assert sha(f)==get(f.with_suffix('.json'))['sha']
 with np.load(f) as d:return d['key'],d['p']
def run():
 B.mkdir(exist_ok=True);t=time.time()
 assert sha(R/'choice2.json')=='309d6398c0e478482e18929c20e2351211d5f0f16b7b7c1a4c0b8e3cf280d1c8'
 G,ids,proof=history(PRE[12:]);st,=get(R/'choice2.json')['accepted'];assert proof==get(R/'choice2.json')['proof']
 col=[0]+list(ids[st[0]])+[-1];I={st[0]:np.arange(1,len(col)-1)}
 nets=peerres.loadnets();H=[]
 for i,m in enumerate(PRE[12:]):
  w=first(len(col)-1)
  if H:w=train(w,st,I,H)
  f=R/'base'/(m+'.npz');assert sha(f)==get(f.with_suffix('.json'))['sha']
  with np.load(f) as a:k=a['k'];p=a['p']
  z=data(CACHE,DEPOT,m);np.testing.assert_array_equal(k,z['k'])
  X,info=frozen(m,z,nets,['cross']);x=X[st[0]]
  y=(np.column_stack([p.astype(float),x])@w).astype('f4')
  assert np.isfinite(y).all()
  digest=savefile(B/(m+'.npz'),key=k,p=y)
  g,n,last=gram(z,p,{st[0]:x},m)
  np.testing.assert_allclose(g,G[i][np.ix_(col,col)],rtol=2e-5,atol=2e-8)
  once(B/(m+'.json'),dict(sha=digest,n=n,rows=len(k),due=last,trained=len(H),base=sha(f),coef=w.tolist()))
  H.append(G[i][np.ix_(col,col)]);print(m,round(time.time()-t,1))
if __name__=='__main__':run()

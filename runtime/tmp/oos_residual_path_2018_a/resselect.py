from resfit import *
ALL=list(itertools.product(ARMS,[False,True],[.10,.30,.60],[.05,.12]))
def reduce_minute(k,p,x):
 i=np.unique(k//64,return_inverse=True)[1];p=p.astype(float);x=x.astype(float)
 e=np.bincount(i,weights=p*p)
 beta=np.bincount(i,weights=p*x)/np.maximum(e,1e-30)
 h=x-beta[i]*p
 return i,e,x,h
def constrain(k,p,x,cfg):
 name,proj,alpha,cap=cfg;i,e,r,h=reduce_minute(k,p,x)
 b=h if proj else r
 s=np.minimum(alpha,cap*np.sqrt(e/np.maximum(np.bincount(i,weights=b*b),1e-30)))
 d=b*s[i]
 assert np.all(np.bincount(i,weights=d*d)<=cap**2*e+1e-16)
 return np.column_stack([p,p+alpha*r,p+d]).astype('f4')
def ic(g):return g[...,0]/np.sqrt(g[...,1]*g[...,2])
def pooled(g):return ic(g.sum(0))
def observe(fold,grid):
 d=VALS/fold;j=d/'seal.json';wait(j);proof=get(j);assert proof['model']==sha(W/fold/'seal.json')
 book=[]
 for m,rec in sorted(proof['ledger'].items()):
  f=d/(m+'.npz');assert sha(f)==rec['sha'] and m<'2018-01'
  with np.load(f) as a:k=a['key'];p=a['p'].astype(float);v=a['v']
  f=CACHE/(m+'.npz');assert sha(f)==get(CACHE/'catalog.json')['files'][m]['sha']
  with np.load(f) as a:np.testing.assert_array_equal(k,a['k']);y,t=truth(k,a['c'])
  mask=np.isfinite(y);assert t[mask].max()<start(str(np.datetime64(m)+1))
  y=np.where(mask,y,0.).astype(float);b=np.array([p@y,p[mask]@p[mask],y@y])
  G=[b];current=None
  for name,proj,alpha,cap in grid:
   if current!=(name,proj):
    i,e,x,h=reduce_minute(k,p,v[:,ARMS.index(name)])
    h=h if proj else x
    norm=np.sqrt(e/np.maximum(np.bincount(i,weights=h*h),1e-30))
    by=np.bincount(i,weights=h*y);bp=np.bincount(i,weights=h*p*mask);hh=np.bincount(i,weights=h*h*mask)
    current=(name,proj)
   s=np.minimum(alpha,cap*norm)
   G.append(b+np.array([s@by,2*(s@bp)+(s*s)@hh,0.]))
  book.append(G)
 print(fold,len(grid),flush=True)
 return np.array(book)
def run():
 r=get(RES/'policy.json')
 for n,h in r['code'].items():assert sha(RES/n)==h
 A,L,M=[observe(f,ALL) for f in FOLDS[:3]]
 dev=np.concatenate([A,L,M]);u=pooled(dev[:8]);v=pooled(dev[8:])
 gains=np.stack([u[1:]-u[0],v[1:]-v[0]],1);score=gains.min(1)+.5*gains.mean(1)
 options=[i for i,cfg in enumerate(ALL) if cfg in EXPS]
 idx=max(options,key=lambda j:score[j]);cfg=ALL[idx]
 summaries={n:ALL[max([j for j,k in enumerate(ALL) if k[0]==n],key=lambda j:score[j])] for n in ARMS}
 sig=savefile(RES/'development.npz',g=dev)
 dig=once(RES/'nominee.json',dict(src=sha(Path(__file__)),policy=sha(RES/'policy.json'),folds={f:sha(VALS/f/'seal.json') for f in FOLDS[:3]},configs=ALL,nominee=cfg,idx=idx,base=[u[0],v[0]],gains=gains.tolist(),rank=score.tolist(),summaries=summaries,stats=sig))
 print('selected',cfg,gains[idx])
 H=observe(FOLDS[-1],[cfg]);ref,chall=pooled(H);win=int((ic(H)[:,1]>ic(H)[:,0]).sum())
 ok=bool(min(gains[idx])>0 and chall-ref>=.00010 and win>=3)
 z=dict(nominee=dig,config=cfg,base=ref,ic=chall,gain=chall-ref,wins=win,accepted=ok,holdout=sha(VALS/FOLDS[-1]/'seal.json'),stats=savefile(RES/'confirm.npz',g=H))
 print(once(RES/'choice.json',z),z)
if __name__=='__main__':run()

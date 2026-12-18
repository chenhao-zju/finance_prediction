from signals3 import *
import peerres
def basis(z,day,adapt,control,cross):
 k=z['k'];u=z['lq'];age=z['h'][:,22];tm=k//64%1440;night=(tm<480)|(tm>=1080);early=age<15;trade=u[:,15]>0
 def gate(x,gs):return np.column_stack([x]+[x*g[:,None] for g in gs]).astype('f4')
 X={}
 if adapt is not None:
  loc=adapt[:,:2]-control;gap=adapt[:,2:4]-control;head=adapt[:,4:6]
  X['open_location']=loc;X['open_gap']=gap;X['open_joint']=np.column_stack([loc,gap,head])
  X['open_early']=gate(np.column_stack([gap-loc,head]),[early,age<5,trade])
 if day is not None:
  X['split_all']=day;X['split_mean']=day[:,1:].mean(1,keepdims=True)
  X['split_route']=gate(day,[night,early]);X['split_prior']=gate(day[:,1:].mean(1,keepdims=True),[early,trade,night,age<5])
 if cross is not None:
  X['cross_all']=cross;X['cross_mean']=cross.mean(1,keepdims=True)
  X['cross_gate']=gate(cross,[night,early,trade]);X['cross_step']=np.column_stack([cross[:,-1],cross[:,-1]-cross[:,0]])
 return X
def frozen(m,z,nets,requests):
 k=z['k'];day=adapt=control=cross=None;proof={}
 for name in ['day','adapt']:
  if name not in requests:continue
  d=R/(name+('_dev' if m<'2018-01' else '_test'));f=d/(m+'.npz');j=get(d/'seal.json')
  assert j['files'][m]==sha(f)
  if name=='day':assert j['weights']==get(R/'day_dev/seal.json')['weights'] and max(q['last'] for q in j['weights'].values())<start('2017-01')
  else:assert j['quarter']=='2016-10' and j['cut']<start('2016-10')
  proof[name]=sha(f)
  with np.load(f) as d0:
   np.testing.assert_array_equal(k,d0['k'])
   if name=='day':day=d0['p']
   else:adapt=d0['v'];control=d0['control']
 if 'cross' in requests:
  f=O/('preQ' if m in PRE else 'testQ')/(m+'.npz')
  if m in PRE:assert sha(f)==get(Q/'joint'/(m+'.json'))['pins']['files'][str(f)]
  else:
   row=get(O/'testQ/proof.json')['records'][m];assert row['latest']<start(m) and sha(f)==row['sha']
  with np.load(f) as d:
   np.testing.assert_array_equal(k,d['key']);H=d['H'].astype('f4')
  cross=peerres.apply(nets,z,H);proof['cross']=sha(f)
  if m.endswith('-01') or m=='2021-02':
   t=k//64;i=t.searchsorted(t[len(k)//3],side='right')
   part={n:(v[:i] if len(v)==len(k) else v) for n,v in z.items()}
   s=peerres.apply(nets,part,H[:i]);err=float(abs(s-cross[:i]).max());assert err<1e-7;proof['prefix_err']=err
 X=basis(z,day,adapt,control,cross)
 assert all(np.isfinite(x).all() for x in X.values())
 return X,proof
def rebuild():
 d=R/'independent';d.mkdir();nets=peerres.loadnets()
 for m in PRE[12:]:
  z=data(CACHE,DEPOT,m)
  f=R/'base'/(m+'.npz');assert sha(f)==get(f.with_suffix('.json'))['sha']
  with np.load(f) as b:np.testing.assert_array_equal(b['k'],z['k']);p=b['p']
  X,h=frozen(m,z,nets,['day','adapt','cross']);g,n,last=gram(z,p,X,m)
  digest=savefile(d/(m+'.npz'),g=g)
  once(d/(m+'.json'),dict(sha=digest,names=list(X),sizes=[x.shape[1] for x in X.values()],n=n,rows=len(p),inputs=h,due=last,code=sha(Path(__file__))))
  print(m,g.shape)
if __name__=='__main__':rebuild()

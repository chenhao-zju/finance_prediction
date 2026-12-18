from choose import *
import other,peerres
D=RUN/'sealed';B=OLD/'sealed'
def foundation(z,m,models):
 f=B/(m+'.npz');j=f.with_suffix('.json');b=get(j);k=z['k']
 assert sha(j)==get(B/'seal.json')['ledger'][m] and sha(f)==b['pred']
 assert max(b['latest'],b['upstream'],b['quarter'])<start(m)
 old=Q/'sealed'/(m+'.npz')
 assert sha(old)==b['base']
 with np.load(old) as v:
  np.testing.assert_array_equal(k,v['key']);p=v['P'][:,-1]
 x,info=other.frozen(m,z,models,['cross'])
 assert b['input']['cross']==info['cross']
 w=np.array(b['w']);assert hx(w)==b['coef']
 y=(np.column_stack([p.astype(float),x['cross_gate']])@w).astype('f4')
 with np.load(f) as a:
  np.testing.assert_array_equal(k,a['key']);np.testing.assert_array_equal(y,a['prediction'])
 return y,b
def run_test():
 wait(RUN/'choice.json')
 assert sha(B/'seal.json')=='e897e694626b652685ea36afb7066067bf8819785ad0ae68f29c49f988e1fdcc'
 for n,h in get(RUN/'rule.json')['hashes'].items():assert sha(RUN/n)==h
 for n,h in get(RUN/'rule.json')['source'].items():assert sha(Q/n)==h
 C=get(RUN/'choice.json');stages=C['accepted'];names=[s[0] for s in stages];G,columns,proof=history(VAL)
 assert C['proof']==proof and C['nominees']==sha(RUN/'nominees.json') and get(RUN/'nominees.json')['rule']==sha(RUN/'rule.json')
 assert stages==[z['stage'] for z in C['checked'] if z['keep']]
 for n,h in C['trained'].items():assert sha(RUN/n/'seal.json')==h
 nets=loadnets(needs(stages));models=peerres.loadnets()
 cols=[0]+[int(j) for n in names for j in columns[n]]+[-1]
 ids=schema(dict(names=names,sizes=[len(columns[n]) for n in names]))
 G=[x[np.ix_(cols,cols)] for x in G];last=get(DEV/'2017-12.json')['due']
 D.mkdir(exist_ok=True);t0=time.time()
 plan=dict(source={n:sha(RUN/n) for n in ['issue.py','choose.py','networks.py','panel.py','inference.py','marked.py']},baseline=sha(B/'seal.json'),choice=sha(RUN/'choice.json'),accepted=stages,arms=list(nets),months=TEST,names=['base']+names,primary='last',history=proof)
 if not (D/'plan.json').exists():once(D/'plan.json',plan)
 else:assert plan==get(D/'plan.json')
 prev=sha(D/'plan.json');ledger={}
 for i,m in enumerate(TEST):
  assert last<start(m) and len(G)==12+i
  weights=[first(len(cols)-1)]
  for st in stages:weights.append(add(weights[-1],st,ids,G))
  weights=np.column_stack(weights)
  f=D/(m+'.npz');j=f.with_suffix('.json');closed=D/(m+'-closed.json')
  if not j.exists() or (i<37 and not closed.exists()):
   z=data(CACHE,DEPOT,m);p,b=foundation(z,m,models)
   X,error=features(z,p,nets,m,m.endswith('-01') or m=='2021-02') if nets else ({},{})
   xx={name:X[name] for name in names}
   P=(np.column_stack([p.astype(float),*xx.values()])@weights).astype('f4')
   assert np.isfinite(P).all();np.testing.assert_array_equal(P[:,0],p)
   if not j.exists():
    sig=savefile(f,key=z['k'],P=P,W=weights)
    once(j,dict(month=m,prev=prev,pred=sig,base=b['pred'],w=weights.tolist(),coef=hx(weights),history=len(G),latest=last,upstream=max(b['upstream'],b['latest'],b['quarter']),rows=len(p),prefix=error))
   else:np.testing.assert_array_equal(P,np.load(f)['P'])
  row=get(j);assert row['prev']==prev and row['pred']==sha(f) and row['coef']==hx(weights) and row['latest']==last
  prev=ledger[m]=sha(j)
  if i<37:
   if not closed.exists():
    g,n,due=gram(z,p.astype(float),xx,m)
    once(closed,dict(pred=prev,due=due,n=n,stats=savefile(closed.with_suffix('.npz'),g=g)))
   q=get(closed);assert q['pred']==prev and q['stats']==sha(closed.with_suffix('.npz'))
   G.append(np.load(closed.with_suffix('.npz'))['g']);last=q['due'];assert last<start(TEST[i+1]);prev=sha(closed)
  print(m,row['rows'],len(stages),round(time.time()-t0,1))
 print(once(D/'seal.json',dict(plan=sha(D/'plan.json'),ledger=ledger,last=prev)))
if __name__=='__main__':run_test()

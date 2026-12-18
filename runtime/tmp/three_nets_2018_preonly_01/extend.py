from other import *
DEV=R/'independent'
import itertools
families=dict(adapt=['open_location','open_gap','open_joint','open_early'],day=['split_all','split_mean','split_route','split_prior'],cross=['cross_all','cross_mean','cross_gate','cross_step'])
grid=list(itertools.product([0,3],[.03,.3,3.,30.],[.05,.15,.30]))
rule=dict(families=families,order=list(families),grid=grid,selection='Each family separately vs fixed six-stage, pooled IC gain + half worst two-month gain in 2017-04:07, both halves positive. 2017-01:03 warm up. No substitutes.',confirmation='2017-08:12, sequential marginal pooled gain >= .0001 and both Aug-Sep and Oct-Dec positive and at least 3 month wins. Reject if nomination ineligible. No test selection.',final='Only accepted families in order. The final predeclared stack is primary even if some earlier stage performs better. Training updates from same-month matured returns only after monthly seal. All project rows in final score.')
def history(M):
 G=[];records={};previous=None
 for m in M:
  assert m in PRE[12:]
  f=DEV/(m+'.npz');j=f.with_suffix('.json');wait(j);meta=get(j);assert meta['sha']==sha(f) and meta['due']<start(str(np.datetime64(m)+1))
  assert meta['code']==sha(R/'other.py')
  if previous:assert previous['names']==meta['names'] and previous['sizes']==meta['sizes']
  previous=meta
  with np.load(f) as a:G.append(a['g'])
  records[m]=sha(j)
 return G,schema(meta),records
def run():
 configs={n:sha(R/n) for n in ['choice.json','day_dev/seal.json','adapt_dev/seal.json','cross/seal.json','other.py','peerres.py','openadapter.py','daynet.py','extend.py']}
 assert not get(R/'choice.json')['accepted']
 once(R/'rule2.json',dict(rule=rule,hashes=configs,source={n:sha(Q/n) for n in ['choice.json','source.py','selection.py','join.py','expert.py']}))
 G,ids,proof=history(PRE[12:19]);w=first(len(G[0])-1)
 base=np.stack([stats(g,w) for g in G[3:]])
 plans=[];runs={}
 for family,names in families.items():
  full=[]
  for n in names:
   for l,r,c in grid:
    st=[n,l,r,c];g=np.stack([stats(G[i],train(w,st,ids,G[:i])) for i in range(3,7)])
    z=cmp(g,base);a,b,d=z['gain'];full.append(dict(stage=st,dev=z,qualified=min(a,b,d)>0,rank=a+.5*min(b,d)))
  ok=[x for x in full if x['qualified']]
  plans.append(dict(family=family,**max(ok or full,key=lambda x:x['rank'])));runs[family]=full
 plan=once(R/'nominees2.json',dict(rule=sha(R/'rule2.json'),proof=proof,base=cmp(base,base),trials=runs,nominees=plans))
 print('nominees',plan)
 G,ids,proof=history(PRE[12:]);W=[w.copy() for i in range(5)]
 b=np.stack([stats(g,w) for g in G[7:]]);reference=b.copy();out=[];kept=[]
 for q in plans:
  st=q['stage'];new=[train(u,st,ids,G[:i]) for i,u in enumerate(W,7)]
  g=np.stack([stats(G[i],u) for i,u in enumerate(new,7)])
  z=cmp(g,b);d,l,r=z['gain'];ok=q['qualified'] and d>=.0001 and min(l,r)>0 and z['wins']>=3
  out.append(dict(**q,check=z,keep=ok))
  if ok:W=new;b=g;kept.append(st)
  print(st,q['qualified'],q['dev']['gain'],z['gain'],z['wins'],ok)
 print(cmp(b,reference))
 print(once(R/'choice2.json',dict(proof=proof,nominees=plan,checked=out,accepted=kept,base=cmp(reference,reference),final=cmp(b,reference))))
if __name__=='__main__':run()

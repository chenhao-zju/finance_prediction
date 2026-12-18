from join import *
import itertools
GRID=list(itertools.product([0,6],[.03,.3,3.,30.],[.10,.30,.60]))
RULE=dict(grid=GRID,initial='2016-01:03',nomination='2016-04:12 independently vs baseline, rank by gain + half of worst subperiod gain; positive overall and both Apr-Jul & Aug-Dec',confirmation='2017 in order, vs current: gain >= 0.00010, both halves > 0 and at least 6 positive months. No replacements.',inference='matured monthly updates; all accepted cumulative checkpoints for reporting, last only is primary. Fixed pre-2018 raw expert weights from Jan 2018. No test score selection.')
def schema(j):
 bounds=np.cumsum([1]+j['sizes']);return {n:np.arange(l,r) for n,l,r in zip(j['names'],bounds[:-1],bounds[1:])}
def first(d):
 w=np.zeros(d);w[0]=1.;return w
def more(G,w,cols,r,limit):
 # Fit to the unexplained component. Scale in original return units.
 V=G[:-1,:-1];s=G[:-1,-1];b=V@w;v=w@b;assert v>0
 a=b[cols]/v;C=V[np.ix_(cols,cols)]-v*np.outer(a,a)
 d=np.sqrt(np.maximum(np.diag(C),np.maximum(V.diagonal()[cols]*1e-6,1e-18)))
 h=np.linalg.solve(C/np.outer(d,d)+r*np.eye(len(d)),(s[cols]-a*(w@s))/d)/d
 step=min(1.,limit*np.sqrt(v/max(1e-30,h@C@h)))
 out=w*(1.-step*(a@h));out[cols]+=step*h
 assert np.isfinite(out).all()
 return out
def train(w,stage,ids,history):
 n,l,r,c=stage
 return more(sum(history[-l:]),w,ids[n],r,c)
def stats(G,w):return np.array([w@G[:-1,-1],w@G[:-1,:-1]@w,G[-1,-1]])
def score(g):return g[...,0]/np.sqrt(g[...,1]*g[...,2])
def cmp(g,b):
 split=len(g)//2
 levels=[float(score(x.sum(0))) for x in (g,g[:split],g[split:])]
 delta=[a-float(score(y.sum(0))) for a,y in zip(levels,(b,b[:split],b[split:]))]
 return dict(ic=levels,gain=delta,wins=int((score(g)>score(b)).sum()))
def gethist(M):
 rows=[];man={};ref=None
 for m in M:
  assert m<'2018-01'
  f=Q/'joint'/(m+'.npz');j=f.with_suffix('.json');wait(j);r=get(j)
  assert r['digest']==sha(f) and r['due']<start(str(np.datetime64(m)+1)) and r['pins']['last']<start(m)
  if ref is None:ref=r
  assert ref['names']==r['names'] and ref['sizes']==r['sizes']
  with np.load(f) as a:rows.append(a['g'])
  man[m]=sha(j)
 return rows,schema(ref),man
def nominate():
 G,ids,hashes=gethist(PRE[:12]);w=first(len(G[0])-1)
 base=np.stack([stats(g,w) for g in G[3:]])
 past={(i,l):sum(G[max(0,i-l) if l else 0:i]) for i in range(3,12) for l in [0,6]}
 trials={};nominations=[]
 for n,cols in ids.items():
  runs=[]
  for l,r,c in GRID:
   g=np.stack([stats(G[i],more(past[i,l],w,cols,r,c)) for i in range(3,12)])
   z=cmp(g,base);a,b,d=z['gain'];runs.append(dict(stage=[n,l,r,c],result=z,value=a+.5*min(b,d),qualified=min(a,b,d)>0))
  trials[n]=runs
  passing=[s for s in runs if s['qualified']]
  nominations.append(max(passing or runs,key=lambda s:s['value']))
 return dict(plan=sha(Q/'rules.json'),months=hashes,base=cmp(base,base),trials=trials,nominations=nominations)
def confirm(N):
 G,ids,hashes=gethist(PRE);w=first(len(G[0])-1);weights=[w.copy() for _ in range(12)]
 b=np.stack([stats(g,w) for g in G[12:]]);baseline=cmp(b,b);out=[];kept=[]
 for pick in N['nominations']:
  st=pick['stage'];new=[train(u,st,ids,G[:i]) for i,u in enumerate(weights,12)]
  g=np.stack([stats(x,v) for x,v in zip(G[12:],new)])
  z=cmp(g,b);d,l,r=z['gain'];ok=pick['qualified'] and d>=.00010 and min(l,r)>0 and z['wins']>=6
  out.append(dict(stage=st,dev=pick['result'],eligible=pick['qualified'],check=z,keep=ok))
  if ok:weights=new;b=g;kept.append(st)
  print(st[0],round(pick['result']['gain'][0],7),round(d,7),z['wins'],ok)
 return dict(pre=hashes,base=baseline,stages=out,accepted=kept,final=cmp(b,b),nominations=sha(Q/'nomination.json'))
if __name__=='__main__':
 once(Q/'rules.json',dict(rule=RULE,files={f.name:sha(f) for f in Q.glob('*.py')}))
 N=nominate();print('2016 seal',once(Q/'nomination.json',N))
 C=confirm(N);print('2017 seal',once(Q/'choice.json',C));print(C['final'])

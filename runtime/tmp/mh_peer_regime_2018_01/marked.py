from networks import *
MD=RUN/'mark_data';MW=RUN/'mark_weights'
def quarter(m,k):
 f=O/('preQ' if m in PRE else 'testQ')/(m+'.npz')
 if m in PRE:
  assert sha(f)==get(Q/'joint'/(m+'.json'))['pins']['files'][str(f)]
 else:
  proof=get(O/'testQ/proof.json')['records'][m]
  assert sha(f)==proof['sha'] and proof['latest']<start(m) and proof['maxerr']==0
 with np.load(f) as a:np.testing.assert_array_equal(k,a['key']);return a['H'].astype('f4')
def enrich(z,P,idx,s,d,H):
 k=z['k'];a=z['h'][:,22];risk=P[idx,s,-2];p=H.mean(1);q=np.column_stack([p,H[:,::2].mean(1),H[:,1::2].mean(1),H[:,:8].mean(1),H[:,8:16].mean(1),H[:,16:20].mean(1),H[:,20:].mean(1)])
 prior,(_,near,part)=graphs(z['g2'])
 out=[q,peers(k,q,prior,near),peers(k,q,prior,part)]
 for j in (1,5,15):
  ix=k.searchsorted(k-j*64);ok=(k[ix]==k-j*64)&(a>=j)
  out.append((q-q[ix])*ok[:,None])
 extra=np.arcsinh((np.column_stack(out)/risk[:,None]).clip(-10,10)).astype('f4')
 E=np.zeros((*P.shape[:2],extra.shape[1]),'f4');E[idx,s]=extra
 X=np.concatenate([P[:,:,:d[0]],E,P[:,:,d[0]:]],axis=-1)
 return X,(d[0]+E.shape[2],d[1],d[2])
def prep():
 MD.mkdir();t0=time.time()
 for m in PRE[:12]:
  z=data(CACHE,DEPOT,m);k=z['k'];H=quarter(m,k);p=H.mean(1).astype(float)
  P,A,idx,s,d=build(z);X,dims=enrich(z,P,idx,s,d,H);Y,last,n=label(z,idx,s,P,m)
  c=z['c'];valid=np.isfinite(c)&(c>0);o=s.argsort(kind='stable');session=(k//64-360)//720
  for j,h in enumerate(HORIZONS):
   a,b=o[:-h],o[h:];gate=valid[a]&valid[b]&(s[a]==s[b])&(session[a]==session[b]);a,b=a[gate],b[gate]
   assert len(a)==n[j] and (k[b]//64).max()==last[j]
   y=(c[b]/c[a])*(1.+p[b] if h<30 else 1.)-1.-p[a]
   Y[idx[a],s[a],j]=(y/(P[idx[a],s[a],-2]*np.sqrt(h))).clip(-3,3)
  assert np.isfinite(Y).all() and np.isfinite(X).all()
  digest=savefile(MD/(m+'.npz'),X=X,Y=Y,A=A)
  once(MD/(m+'.json'),dict(n=n,last=last,sha=digest,dims=dims,code=sha(Path(__file__)),rows=len(idx),minutes=len(P)))
  print(m,X.shape,round(time.time()-t0,1))
def train():
 setup();MW.mkdir(exist_ok=False);t0=time.time();rows=[];lookup=[];As=[];which=[];count=1;hashes={}
 for i,m in enumerate(PRE[:12]):
  f=MD/(m+'.npz');j=f.with_suffix('.json');wait(j);r=get(j);hashes[m]=sha(j)
  assert r['code']==sha(Path(__file__)) and r['sha']==sha(f) and max(r['last'])<start(str(np.datetime64(m)+1))<=start('2017-01')
  with np.load(f) as z:X=z['X'];Y=z['Y'];As.append(z['A'])
  valid=X[:,:,-1]>0;n=int(valid.sum());assert n==r['rows']
  d=np.zeros(valid.shape,'i8');d[valid]=np.arange(count,count+n);lookup.append(d);count+=n
  rows.append(np.column_stack([X[valid],Y[valid]]));which.append(np.full(len(X),i,'i8'))
 dims=r['dims'];shape=rows[0].shape[1]
 batch=torch.as_tensor(np.vstack([np.zeros((1,shape),'f4')]+rows),device='cuda');del rows
 lookup=torch.from_numpy(np.concatenate(lookup)).cuda();which=torch.from_numpy(np.concatenate(which)).cuda();As=torch.from_numpy(np.stack(As)).cuda()
 med=batch[1:,-10].median();assert med>0
 plan=once(MW/'plan.json',dict(dims=dims,arms=['regime'],history=hashes,source=sha(Path(__file__)),features=sha(RUN/'panel.py'),rows=count-1,minutes=len(lookup),median=med.item(),epochs=EPOCHS,seed=480))
 print('ready',batch.shape,len(lookup),time.time()-t0)
 checkpoints={}
 for arm in ['regime']:
  torch.manual_seed(480);net=Model(dims,arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.035)
  rng=np.random.default_rng(480)
  coeff=torch.tensor([0.,0.,0.,1.] if arm=='single' else [.10,.15,.25,.50],device='cuda')
  for ep in range(EPOCHS):
   perm=rng.permutation(len(lookup));steps=(len(lookup)+191)//192
   for j,idx in enumerate(np.array_split(perm,steps)):
    opt.param_groups[0]['lr']=.0017*.85**(4*ep+min(3,4*j//steps))
    take=torch.as_tensor(idx,device='cuda');ref=lookup.index_select(0,take)
    block=batch.index_select(0,ref.flatten()).view(len(take),51,-1)
    y=block[:,:,-8:-4];mask=block[:,:,-4:];risk=block[:,:,-10:-9]
    pred=net(block[:,:,:-8],As.index_select(0,which.index_select(0,take)))
    loss=((((pred-y)**2)*mask*(risk/med).clamp(.5,3.)).sum((0,1))/mask.sum((0,1)).clamp_min(1)*coeff).sum()
    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
   assert torch.isfinite(loss)
   f=MW/(arm+str(ep+1)+'.pt')
   with f.open('xb') as stream:torch.save(net.state_dict(),stream)
   f.chmod(0o444);checkpoints[f.name]=dict(sha=sha(f),permutation=hx(perm),steps=steps)
   print(f.name,loss.item(),round(time.time()-t0,1))
 print(once(MW/'seal.json',dict(plan=plan,checkpoints=checkpoints)))
if __name__=='__main__':
 prep();wait(W/'seal.json');train()

from source import *
import previous_session as se,auction_archive as au
R=Path(os.environ['OUT'])
def archived(m,k):
 assert m in PRE[12:]+TEST
 if m<'2018-01':
  spec=[(au.DATES,get(ROOT/'auction_evidence.json')['files']),(se.SFILES,get(ROOT/'previous_audit.json')['pairs'])]
 else:
  x=Path('/tmp/dec15_auction_signals');y=Path('/tmp/dec15_session_input')
  a=get(x/'ready.json');b=get(y/'ready.json')
  assert a['archive']==sha(ROOT/'auction_evidence.json') and b['evidence']==sha(ROOT/'previous_audit.json')
  assert a['script']==sha(ROOT/'auction_source.py') and b['source']==sha(ROOT/'session_source.py')
  assert max(a['cut'],b['cutoff'])<start('2017-01') and a['market']==b['market']==sha(CACHE/'catalog.json')
  spec=[(x,a['files']),(y,b['files'])]
 p=[];hashes=[]
 for d,mapping in spec:
  f=d/(m+'.npz');assert sha(f)==mapping[m]
  with np.load(f) as a:
   np.testing.assert_array_equal(k,a['key']);p.append(a['p']);hashes.append(mapping[m])
   assert p[-1].shape==(len(k),4) and np.isfinite(p[-1]).all()
 return *p,hashes
def audit():
 torch.set_num_threads(1)
 ns,es=se.networks();na,ea=au.models()
 assert es==get(ROOT/'previous_audit.json')['models'] and ea==get(ROOT/'auction_evidence.json')['weights']
 stop=max([q['cut'] for q in es.values()]+[q['last'] for q in ea.values()])
 assert stop<start('2017-01')
 parts=[];t0=time.time()
 for sid,n in enumerate(get(CACHE/'catalog.json')['names']):
  d=se.SCACHE/n;t=np.load(d/'t.npy',mmap_mode='r');i,j=t.searchsorted([start('2017-01'),start('2018-01')])
  if i==j:continue
  x=np.load(d/'x.npy',mmap_mode='r')[i:j]
  a=[np.load(u/'features'/(n+'.npy'),mmap_mode='r')[i:j] for u in [se.FLOW]+au.LOG+[se.ORIGINAL]]
  k=t[i:j]*64+sid
  parts.append((k,au.predict(na,np.column_stack([x,*a[:-1]]))[:,[0,1,3,5]],se.forward(ns,np.column_stack([x,a[0],a[-1]]))))
 k,a,s=map(np.concatenate,zip(*parts));o=k.argsort();k=k[o];a=a[o];s=s[o];report={}
 for m in PRE[12:]:
  i,j=k.searchsorted([start(m)*64,start(str(np.datetime64(m)+1))*64])
  x,y,h=archived(m,k[i:j]);err=[float(abs(x-a[i:j]).max()),float(abs(y-s[i:j]).max())]
  assert max(err)<1e-7,err
  report[m]=err
 print(len(k),stop,report,round(time.time()-t0,1))
 print(once(R/'native.json',dict(rows=len(k),stop=stop,checks=report,auction=ea,session=es)))
if __name__=='__main__':audit()

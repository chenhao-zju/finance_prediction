"""Build archived market features from cumulative minute data, with independent historical comparisons."""
import auction_archive as aa
from previous_session import *
from span_live import BODY
from concurrent.futures import ProcessPoolExecutor
STAGE=Path('/tmp/dec15_auction_from_bars')
DEST=Path('/tmp/dec15_auction_signals')
def one(job):
    sid,name,raw,body,stage,expected,archived=job
    price=raw/(name+'.csv');assert sha(price)==expected
    with np.load(body/(name+'.npz')) as f:k=f['k']
    assert np.all(k%64==sid) and (np.diff(k)>0).all()
    frame=pd.read_csv(price);tools=aa.routines()
    t=frame.Time.str[:16].to_numpy('datetime64[m]').astype('i8')
    a,b=t.searchsorted([k[0]//64,k[-1]//64+1])
    np.testing.assert_array_equal(t[a:b]*64+sid,k)
    stamp,u=aa.raw_features(frame.iloc[:b],tools)
    np.testing.assert_array_equal(stamp,t[:b])
    # Compare against feature blocks generated before the project test period.
    i,j=t.searchsorted([start('2017-01'),start('2018-01')]);prior=None
    if archived and j:
        assert j==a and t[j-1]<start('2018-01')
        for path,left,right in zip([FLOW]+aa.LOG,[0,9,20,32],[9,20,32,43]):
            ref=np.load(path/'features'/(name+'.npy'),mmap_mode='r')
            np.testing.assert_allclose(u[:j,left:right],ref,atol=1.e-8,rtol=1.e-6,equal_nan=True)
        if i<j:prior=hashlib.sha256(u[i:j].tobytes()).hexdigest()
    n=(a+b)//2+1 if (not archived or sid%10==0) else 0
    if n:
        first=aa.raw_features(frame.iloc[:n],tools)[1]
        np.testing.assert_allclose(first[a:n],u[a:n],atol=1.e-8,rtol=1.e-6,equal_nan=True)
    digest=save(stage/(name+'.npz'),k=k,u=u[a:b])
    print(name,len(k),int(j),flush=True)
    return name,dict(checksum=digest,prior=prior,history=int(j),n=len(k),prefix=int(n-a) if n else 0)
def prepare(raw,body,market,stage,archived):
    cat=get(market/'catalog.json');base=get(body/'bars.json')
    jobs=[]
    for sid,name in enumerate(cat['names']):
        f=body/(name+'.npz')
        if not f.exists():continue
        assert base['files'][name]['sha']==cat['raw'][name]['sha']
        if base['files'][name]['rows']:jobs.append((sid,name,raw,body,stage,cat['raw'][name]['sha'],archived))
    stage.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=2) as pool:files=dict(pool.map(one,jobs))
    lock(stage/'stage.json',dict(files=files,script=sha(Path(__file__)),archive=sha(ROOT/'auction_archive.py'),
           market=sha(market/'catalog.json'),body=sha(body/'bars.json'),archived=archived))
def release(body,market,stage,place):
    spec=get(stage/'stage.json');audit=get(ROOT/'auction_evidence.json')
    assert spec['script']==sha(Path(__file__) ) and spec['archive']==audit['script']==sha(ROOT/'auction_archive.py')
    assert spec['market']==sha(market/'catalog.json') and spec['body']==sha(body/'bars.json')
    assert audit['history']==sha(ROOT/'previous_audit.json')
    nets,weights=aa.models();assert weights==audit['weights']
    stop=max(v['last'] for v in weights.values())
    if spec['archived']:assert {n:v['prior'] for n,v in spec['files'].items() if v['prior']}==audit['digest']
    parts=[]
    for name,item in spec['files'].items():
        q=retrieve(stage/(name+'.npz'),item['checksum']);key=q['k']
        with np.load(body/(name+'.npz')) as f:
            np.testing.assert_array_equal(key,f['k']);x=np.column_stack((f['x'],q['u']))
        p=aa.predict(nets,x)[:,[0,1,3,5]]
        n=min(len(x),1037)
        np.testing.assert_allclose(p[:n],aa.predict(nets,x[:n])[:,[0,1,3,5]],rtol=3.e-5,atol=1.e-8)
        parts.append((key,p))
    k,p=map(np.concatenate,zip(*parts));ix=k.argsort();k=k[ix];p=p[ix]
    assert (np.diff(k)>0).all() and k[0]//64>stop
    place.mkdir(parents=True);files={};count=0
    for m in get(market/'catalog.json')['files']:
        a,b=k.searchsorted([start(m)*64,start(str(np.datetime64(m)+1))*64])
        if a==b:continue
        np.testing.assert_array_equal(k[a:b],load_month(market,m)['k'][-(b-a):])
        files[m]=save(place/(m+'.npz'),key=k[a:b],p=p[a:b]);count+=int(b-a)
    assert count==len(k)
    lock(place/'ready.json',dict(archive=sha(ROOT/'auction_evidence.json'),script=sha(Path(__file__)),cut=stop,
      files=files,rows=count,market=spec['market'],body=spec['body'],stage=sha(stage/'stage.json')))
    print('released',count,flush=True)
if __name__=='__main__':prepare(RAW,BODY,CACHE,STAGE,True)

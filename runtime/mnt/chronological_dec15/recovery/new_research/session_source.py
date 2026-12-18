"""Original, cumulative project bars to frozen session forecasts. No label reads."""
from previous_session import *
from span_live import BODY
from concurrent.futures import ThreadPoolExecutor
DATA=Path('/tmp/dec15_session_input')
def make(raw,body,market,place):
    audit=get(ROOT/'previous_audit.json')
    assert audit['script']==sha(ROOT/'previous_session.py') and audit['source']==sources()
    models,evidence=networks();assert evidence==audit['models']
    cutoff=max(v['cut'] for v in evidence.values())
    funcs=functions();cat,_=verify_cache(market)
    base=get(body/'bars.json');place.mkdir(parents=True,exist_ok=False)
    def one(job):
        sid,name=job
        file=body/(name+'.npz')
        if not file.exists():return None
        price=raw/(name+'.csv')
        assert sha(price)==cat['raw'][name]['sha']==base['files'][name]['sha']
        with np.load(file) as f:
            k=f['k'];x=f['x']
        if not len(k):return None
        assert np.all(k%64==sid) and (np.diff(k)>0).all() and k[0]//64>cutoff
        frame=pd.read_csv(price)
        t=frame.Time.str[:16].to_numpy('datetime64[m]').astype('i8')
        a=t.searchsorted(k[0]//64);b=t.searchsorted(k[-1]//64,side='right')
        np.testing.assert_array_equal(t[a:b]*64+sid,k)
        stamp,u=build(frame.iloc[:b],funcs)
        np.testing.assert_array_equal(stamp,t[:b])
        n=(a+b)//2+1;assert n<=b
        sub=build(frame.iloc[:n],funcs)[1]
        np.testing.assert_allclose(sub[a:],u[a:n],equal_nan=True,atol=1.e-8,rtol=1.e-6)
        return name,k,np.column_stack([x,u[a:b]]),int(n-a)
    parts=[];prefix=0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for item in pool.map(one,enumerate(cat['names'])):
            if item is None:continue
            name,key,x,n=item;p=forward(models,x)
            np.testing.assert_allclose(p[:min(1771,n)],forward(models,x[:min(1771,n)]),rtol=3e-5,atol=1e-8)
            parts.append((key,p));prefix+=n
            print('source',name,len(key),flush=True)
    k,p=map(np.concatenate,zip(*parts));o=k.argsort();k=k[o];p=p[o]
    assert np.all(np.diff(k)>0)
    files={};count=0
    for m in cat['files']:
        i,j=k.searchsorted([start(m)*64,start(str(np.datetime64(m,'M')+1))*64])
        if i==j:continue
        assert cutoff<start(m)
        np.testing.assert_array_equal(k[i:j],load_month(market,m)['k'][-(j-i):])
        files[m]=save(place/(m+'.npz'),key=k[i:j],p=p[i:j])
        count+=int(j-i)
    assert count==len(k)
    lock(place/'ready.json',dict(source=sha(Path(__file__)),evidence=sha(ROOT/'previous_audit.json'),
        market=sha(market/'catalog.json'),body=sha(body/'bars.json'),files=files,rows=count,cutoff=cutoff,prefix=prefix))
    print('released',count,prefix,flush=True)
if __name__=='__main__':make(RAW,BODY,CACHE,DATA)

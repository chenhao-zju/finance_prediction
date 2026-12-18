"""Pre-test comparison. Score only 2016 and 2017 after their known predictions have been frozen."""
from horizons import *
from responses import FROZEN
def network(place,cache,m):
    log=get(place/'manifest.json')
    assert log['script']==sha(ROOT/'responses.py') and log['selection']==sha(ROOT/'selection_links.json')
    assert log['inputs']==sha(cache/'catalog.json')
    r=log['files'][m];source=place/(m+'.npz')
    assert sha(source)==r['sha']
    end=max(w['last'] for w in r['models']);assert end<start(m)
    with np.load(source) as f:return f['key'],f['signals'],end
def validation():
    meta=get(DEV/'ready.json')
    assert meta['script']==sha(ROOT/'horizons.py') and meta['cache']==sha(DEPOT/'manifest.json')
    assert list(meta['outputs'])==[str(m) for m in np.arange(np.datetime64('2016-01'),np.datetime64('2018-01'))]
    stats=[];log=[];book=[]
    for m,h in meta['outputs'].items():
        file=DEV/(m+'-signal.npz');assert sha(file)==h
        with np.load(file) as f:k=f['key'];p=f['p']
        key,net,cut=network(FROZEN,CACHE,m)
        np.testing.assert_array_equal(key,k)
        assert k[-1]//64<start('2018-01')
        pred=np.column_stack((net,p))
        fold=[];labels=[]
        if m>='2017-01':
            g=sum(book)
            for group,idx in [('frozen',[0]),('sensitivity',range(12)),('execution',range(12,60)),('relative',range(60,108)),
                           ('30',[j for j in range(12,108) if j%4==3]),('1',[j for j in range(12,108) if j%4==0]),
                           ('1_3_10',[j for j in range(12,108) if j%4!=3]),('all',range(12,108)),
                           ('joint',range(108))]:
                for r in [.03,.3,3.]:
                    ix=list(idx)+[108,109]
                    w=np.zeros(108);w[list(idx)]=fit(g[np.ix_(ix,ix)],r,0)
                    fold.append(w);labels.append([group,r])
        z=load_month(CACHE,m)
        y,ok,last=mature(k,z['c'],start(str(np.datetime64(m)+1)))
        g=products(pred,y,np.zeros(len(k),'f4'),ok);book.append(g)
        if m>='2017-01':
            w=np.stack(fold)
            stats.append(np.column_stack((w@g[:-2,-2],(w*(w@g[:-2,:-2])).sum(1),np.full(len(w),g[-2,-2]))))
        log.append(dict(m=m,n=int(ok.sum()),last=last,cut=cut))
    g=sum(stats);scores=g[:,0]/np.sqrt(g[:,1]*g[:,2])
    result=dict(training='2015 onward',start='2017-01',stop='2017-12',n=sum(v['n'] for v in log[12:]),
        months=log,models=[dict(name=n,penalty=r,ic=float(s)) for (n,r),s in zip(labels,scores)],
        program=sha(Path(__file__)),history=sha(DEV/'ready.json'),networks=sha(FROZEN/'manifest.json'))
    lock(ROOT/'horizon_dev.json',result)
    print(result['n'],scores.reshape(-1,3))
if __name__=='__main__':validation()


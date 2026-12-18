"""Raw prices, volumes and same-session histories only. No access to evaluation labels."""
from bridgegru_infer import *
import inspect
import prepare
def original_transform():
    assert Path(prepare.__file__)==PROJECT/'prepare.py' and sha(PROJECT/'prepare.py')==get(ROOT/'memory_archive.json')['transform']
    code=inspect.getsource(prepare.transform)
    # Stop the feature function before any forward-return calculation.
    code=code[:code.index('    future=c.groupby')]+"""    return t.to_numpy('datetime64[m]').astype('i8'),x,c.notna().to_numpy(),names
"""
    assert 'shift(-' not in code and 'future' not in code
    env=dict(np=np,pd=pd,session_keys=prepare.session_keys)
    exec(compile(code,'<historical features only>','exec'),env)
    return env['transform']
def build(raw,first,last,names,reference=False,verify=False):
    net,nets=restore();assert names==net['audit']['symbols']
    transform=original_transform();inputs={};proof={}
    for sid,name in enumerate(names):
        f=raw/(name+'.csv');digest=sha(f);root=archived.CACHE/name
        meta=get(root/'meta.json')
        assert sha(root/'meta.json')==net['audit']['cache_meta'][name]
        if reference:
            assert digest==meta['source_sha256']
            frame=pd.read_csv(f,usecols=None if verify else ['Time','Close','Volume'])
        else:frame=pd.read_csv(f)
        t=frame.Time.str[:16].to_numpy('datetime64[m]').astype('i8')
        assert np.all(np.diff(t)>0)
        l,r=t.searchsorted([first,last+1])
        if r==l:continue
        c=frame.Close.to_numpy(float);volume=frame.Volume.to_numpy(float)
        # Include preceding observations of the first session, even for incremental delivery.
        begin=max(l-31,0)
        delta=0.
        if reference:
            np.testing.assert_array_equal(t,np.load(root/'t.npy',mmap_mode='r'))
            x=np.load(root/'x.npy',mmap_mode='r')[begin:r]
            v=np.load(root/'close_valid.npy',mmap_mode='r')[begin:r]
            np.testing.assert_array_equal(v,np.isfinite(c[begin:r])&(c[begin:r]>0))
            np.testing.assert_array_equal(np.nan_to_num(x[:,18],nan=0.)>0,volume[begin:r]>0)
        if not reference or verify:
            tx,z,valid,fields=transform(frame.iloc[:r])
            np.testing.assert_array_equal(t[:r],tx);assert fields==meta['features']
            if not reference:x=z[begin:r];v=valid[begin:r]
            else:
                np.testing.assert_array_equal(v,valid[begin:r])
                delta=float(np.nanmax(abs(x-z[begin:r])))
                np.testing.assert_allclose(x,z[begin:r],rtol=3.e-6,atol=2.e-8,equal_nan=True)
        inputs[sid]=(t[begin:r],x,v,l-begin,c[l:r],volume[l:r]>0)
        proof[name]=dict(source=digest,start=int(l),stop=int(r),raw=hx(x),valid=hx(v),delta=delta)
        if sid%10==0:print('source',name,len(x),flush=True)
    blocks=[]
    for sid,(t,x,v,skip,c,tr) in inputs.items():
        left=segments(t,np.full(len(t),sid));F=encode(net,nets,x,left,v)
        # Check a shorter prefix at the product midpoint.
        j=max(1,len(x)//2)
        cut=encode(net,nets,x[:j],left[:j],v[:j])
        err=float(np.max(abs(F[:j]-cut)));assert err<2.e-8
        proof[names[sid]]['prefix']=err
        blocks.append((t[skip:]*64+sid,c,tr,F[skip:]))
        if sid%10==0:print('predict',sid,len(c),flush=True)
    k,c,tr,F=map(np.concatenate,zip(*blocks));o=k.argsort()
    k=k[o];assert (np.diff(k)>0).all()
    return k,c[o],tr[o],F[o],proof


"""Dated 32-row GRU inference. No target arrays or grading routines."""
from memory_source import models,segments,archived,PROJECT
from nnpatch_roster import ROOT,Path,sha,get
from parity_source import FLIP
from hashlib import sha256
import torch,numpy as np
def hx(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def start(m):return int(np.datetime64(m,'m').astype(int))
def features(year,model):
    year=str(year);assert year in ['2016','2017']
    limits=[start(year),start(str(int(year)+1))]
    parts=[];evidence={}
    for sid,name in enumerate(model['audit']['symbols']):
        p=archived.CACHE/name
        assert sha(p/'meta.json')==model['audit']['cache_meta'][name]
        fields=get(p/'meta.json')['features']
        assert FLIP==[i for i,n in enumerate(fields) if n.startswith(('ret_','price_deviation_','signed_volume_')) or n in ['bar_location','bar_oc']]
        t=np.load(p/'t.npy',mmap_mode='r');l,r=t.searchsorted(limits)
        if l==r:continue
        v=np.load(p/'close_valid.npy',mmap_mode='r')[l:r];x=np.load(p/'x.npy',mmap_mode='r')[l:r]
        parts.append((t[l:r],np.full(r-l,sid,'i8'),np.arange(l,r),v,x))
        evidence[name]=dict(t=hx(t[l:r]),close_valid=hx(v),x=hx(x))
    t,s,idx,v,x=map(np.concatenate,zip(*parts))
    a=model['audit'];assert len(t)==a['validation_rows']
    assert {n:hx(d) for n,d in zip(('sid','t','offset'),(s,t,idx))}==a['validation_order']
    assert limits[0]<=t.min() and t.max()<limits[1]
    return t,s,x,v,evidence
@torch.no_grad()
def encode(net,x,left,valid):
    model=net['net'][1];alter=x.copy();alter[:,FLIP]*=-1
    a,b=[torch.as_tensor(archived.normalize(z,net['mean'],net['std']),device='cuda') for z in (x,alter)]
    H=np.empty((len(x),4,64),'f4');out=np.empty(len(x),'f4')
    lag=torch.arange(31,-1,-1,device='cuda');err=0.
    for l in range(0,len(x),4096):
        r=min(l+4096,len(x))
        ix=torch.arange(l,r,device='cuda')[:,None]-lag
        pad=ix<torch.as_tensor(left[l:r],device='cuda')[:,None]
        a1,b1=a[ix.clamp(min=0)],b[ix.clamp(min=0)]
        a1[pad]=0.;b1[pad]=0.
        # First 31 rows and last observation can be reflected separately.
        def hidden(z):return model.gru(z)[1][-1]
        pp=hidden(a1);mm=hidden(b1)
        out[l:r]=model.head(pp)[:,0].cpu().numpy()/1000
        a1[:,-1],b1[:,-1]=b1[:,-1].clone(),a1[:,-1].clone()
        pm=hidden(a1);mp=hidden(b1)
        a1[:,:-1]=0.;b1[:,:-1]=0.
        local=.5*(hidden(b1)-hidden(a1))
        odd=.5*(pp-mm);cross=.5*(pm-mp)
        past=.5*(odd+cross);now=.5*(odd-cross)
        H[l:r]=torch.stack([odd,past,now,now-local],1).cpu().numpy()
    H[~valid]=0.;out[~valid]=0.
    assert np.isfinite(H).all() and np.isfinite(out).all()
    err=float(np.max(abs(H[:,0]-H[:,1]-H[:,2])));assert err<2.e-7
    return H,out,err
def run(year):
    year=int(year);base=get(ROOT/'memory_archive.json')
    assert base['train']==sha(PROJECT/'train.py') and base['transform']==sha(PROJECT/'prepare.py')
    primary=models(year);t,s,x,v,info=features(year,primary)
    keys=t*64+s;order=keys.argsort();k=keys[order];assert (np.diff(k)>0).all()
    L=segments(t,s);result={};proof={}
    for dated in sorted({2016,year}):
        net=primary if dated==year else models(dated)
        q=net['proof'];a=base['years'][str(dated)]
        assert all(a[n]==z for n,z in q.items()) and q['last']<start(str(year))
        H,p,err=encode(net,x,L,v)
        check=0.
        if dated==year:
            y=np.load(net['source']/'gru32_validation.npy')
            assert hx(y)==a['errors'][1]['digest'];check=float(abs(y-p).max());assert check<1.e-7
        # Prefix, exact same length with future disturbed, several different offsets.
        test=[]
        for mid in [len(t)//4,len(t)//2,3*len(t)//4]:
            l=mid-150;r=mid+80
            left=(L[l:r]-l).clip(0)
            raw=x[l:r].copy();raw[mid-l:]=raw[mid-l:][::-1]
            A=encode(net,raw,left,v[l:r])[0][40:mid-l]
            B=encode(net,x[l:mid],left[:mid-l],v[l:mid])[0][40:]
            delta=max(float(np.max(abs(A-B))),float(np.max(abs(A-H[l+40:mid]))));assert delta<2.e-6
            test.append(delta)
        result[dated]=H[order];proof[str(dated)]=dict(model=q,prefix=test,reference=check,additivity=err,digest=hx(result[dated]))
        print('encoder',year,dated,len(p),err,check,max(test),flush=True)
        del H,p
    return k,result,dict(year=year,inputs=info,keys=hx(k),evidence=proof)


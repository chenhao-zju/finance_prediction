"""Read-only reconstruction of matched price horizons with a training-cutoff audit."""
from memory_source import *
from parity_source import FLIP
import gc
MULTI=Path('/mnt/logs/futures_multihorizon_v1')
FLOW=Path('/mnt/logs/futures_microstructure_v1')
HC=Path('/mnt/codes/futures_microstructure_v1')
STORE=Path('/tmp/dec16_triple_history')
PLAN='369076c262226f6e56bb7cba73e28fd13030977ca5f463951ad264d36114094f'
CODE='3b28d7d4e9b93a03f4564b1d9e8d3c768a1ae7a47a4205927beb2f7b506ab371'
def validate():
    a=get(MULTI/'plan.json');b=get(MULTI/'labels/manifest.json');meta=get(FLOW/'feature_manifest.json')
    assert sha(MULTI/'plan.json')==PLAN and sha(HC/'multihorizon.py')==CODE==b['source_sha']
    assert a['horizons']==b['horizons']==[5,15,30] and a['folds']==[2016,2017] and a['auxiliary_coefficients']==[0.,.5]
    assert a['labels_sha']==sha(MULTI/'labels/manifest.json') and a['feature_manifest_sha']==sha(FLOW/'feature_manifest.json')
    assert meta['stopping_before']=='2018-01-01' and meta['source_sha256']==sha(HC/'market_inputs.py')
    known=get(ROOT/'memory_archive.json')
    assert known['train']==sha(PROJECT/'train.py') and known['transform']==sha(PROJECT/'prepare.py')
    cat=get(CACHE/'catalog.json')
    assert set(meta['symbols'])==set(b['symbols'])==set(cat['names']) and len(cat['names'])==51
    store={}
    for s in cat['names']:
        z=b['symbols'][s];n=z['rows']
        assert get(archived.CACHE/s/'meta.json')['source_sha256']==cat['raw'][s]['sha']
        files=[FLOW/'features'/(s+'.npy'),MULTI/'labels'/(s+'_y.npy'),MULTI/'labels'/(s+'_ends.npy')]
        assert [sha(f) for f in files]==[meta['symbols'][s]['sha256'],z['forecast_value_sha'],z['endpoint_sha']]
        x,y,e=[np.load(f,mmap_mode='r') for f in files]
        ts=np.load(archived.CACHE/s/'t.npy',mmap_mode='r')
        assert n==ts.searchsorted(start('2018-01')) and x.shape==(n,9) and y.shape==e.shape==(n,3)
        store[s]=(x,y,e,ts)
    return store
def inputs(d,store,training):
    ext=np.zeros((len(d['t']),9),'f4')
    if training:
        labels=np.empty((len(ext),3),'f4');ends=np.empty((len(ext),3),'i8')
    for sid,s in enumerate(d['symbols']):
        pos=np.flatnonzero(d['sid']==sid)
        if not len(pos):continue
        ix=d['offset'][pos];x,y,e,t=store[s]
        np.testing.assert_array_equal(t[ix],d['t'][pos]);ext[pos]=x[ix]
        if training:
            labels[pos]=y[ix];ends[pos]=e[ix]
            for j,h in enumerate((5,15,30)):
                np.testing.assert_array_equal(t[ix+h],e[ix,j])
                assert np.all((t[ix]-360)//720==(t[ix+h]-360)//720)
    z=np.column_stack([d['x'],ext])
    if not training:return z
    np.testing.assert_array_equal(ends[:,2],d['end']);np.testing.assert_array_equal(labels[:,2],d['y'])
    assert (ends[:,0]>d['t']).all() and (np.diff(ends,axis=1)>0).all()
    valid=np.isfinite(labels);v=np.where(valid,labels,0)*1000
    scale=(np.sum(v*v,axis=0,dtype=np.float64)/valid.sum(0))**.5
    return archived.scaler(z),scale,ends.max(0).tolist(),valid.sum(0).tolist()
def checkpoint(y,tag):
    assert y in [2016,2017] and tag in ['0.0','0.5']
    f=MULTI/('%d_%s.pt'%(y,tag))
    ck=torch.load(f,map_location='cpu')
    assert ck['plan']==get(MULTI/'plan.json')
    net=nn.Sequential(nn.Linear(46,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,3))
    net.load_state_dict(ck['model']);net.eval().requires_grad_(False)
    assert all(torch.isfinite(a).all() for a in net.parameters()) and (ck['std']>0).all()
    return net.cuda(),ck,sha(f)
@torch.no_grad()
def response(models,x,valid):
    out=np.empty((len(x),8),dtype='f4')
    for i in range(0,len(x),8192):
        j=min(i+8192,len(x));buf=x[i:j].copy()
        for offset in (0,4):
            if offset:buf[:,FLIP+[37,38,39,41,42,43,44]]*=-1
            for tag,(net,ck) in models.items():
                xx=archived.normalize(buf,ck['mean'],ck['std'])
                y=net(torch.as_tensor(xx,device='cuda')).cpu().numpy()
                for h in ([2] if tag=='0.0' else [0,1,2]):
                    y[:,h]*=ck['scale'][h]/1000
                    out[i:j,offset+(3 if tag=='0.0' else h)]=y[:,h]
    out[~valid]=0
    assert np.isfinite(out).all()
    return out
def run():
    assert __debug__
    store=validate();proof={};files={};rows=0
    print('verified inputs and endpoints',len(store),flush=True)
    for year in [2016,2017]:
        lo=str(year)+'-01-01';hi=str(year+1)+'-01-01'
        d=archived.load_partition('2013-01-01',lo,True,stride=1,max_rows=10**12)
        (mean,std),scale,ends,counts=inputs(d,store,True)
        keys=hashlib.sha256(d['t'].tobytes()+d['sid'].tobytes()).hexdigest()
        prior=get(ROOT/'trajectory_archive.json')['years'][str(year)]
        assert len(d['t'])==prior['rows']==counts[2] and ends[2]==prior['last']<start(lo) and max(ends)<start(lo)
        print('train audit',year,counts,ends,keys,flush=True)
        del d;gc.collect();models={};cards={}
        for tag in ['0.0','0.5']:
            net,ck,h=checkpoint(year,tag)
            for key,ref in [('mean',mean),('std',std),('scale',scale)]:np.testing.assert_array_equal(ck[key],ref)
            cards[tag]=dict(weight=h);models[tag]=(net,ck)
        d=archived.load_partition(lo,hi);x=inputs(d,store,False);ok=d['close_valid']
        p=response(models,x,ok);k=d['t']*64+d['sid'];rows+=len(k)
        for tag,col in [('0.0',3),('0.5',2)]:
            f=MULTI/('%d_%s.npz'%(year,tag))
            with np.load(f) as a:
                np.testing.assert_array_equal(a['timestamp_minute'],d['t']);np.testing.assert_array_equal(a['symbol_id'],d['sid'])
                assert a['symbols'].tolist()==d['symbols']
                err=float(np.max(abs(a['prediction']-p[:,col])))
                np.testing.assert_allclose(p[:,col],a['prediction'],rtol=1.e-4,atol=1.e-7)
            cards[tag].update(reference=sha(f),maximum=err)
        a=len(k)//2
        np.testing.assert_allclose(response(models,x[a:a+12345],ok[a:a+12345]),p[a:a+12345],rtol=1.e-4,atol=1.e-7)
        proof[str(year)]=dict(cutoff=lo,ends=ends,train=counts,keys=keys,scales=scale.tolist(),checks=cards,rows=len(k))
        order=k.argsort();k=k[order];p=p[order];assert np.all(np.diff(k)>0)
        STORE.mkdir(exist_ok=True)
        for mo in np.arange(np.datetime64(lo[:7]),np.datetime64(hi[:7])):
            m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64]);f=STORE/(m+'.npz')
            if not f.exists():save(f,k=k[i:j],signal=p[i:j])
            with np.load(f) as t:
                np.testing.assert_array_equal(t['k'],k[i:j]);np.testing.assert_array_equal(t['signal'],p[i:j])
            files[m]=sha(f)
        print('verified',year,len(k),cards,flush=True)
        del d,p,x,models;gc.collect()
    assert rows==6214577 and len(files)==24
    lock(ROOT/'triple_archive.json',dict(code=sha(Path(__file__)),plan=PLAN,original=CODE,input=sha(HC/'market_inputs.py'),
         prior=sha(ROOT/'trajectory_archive.json'),years=proof,files=files))
    print('done',rows)
if __name__=='__main__':run()


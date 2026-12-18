"""Reconstruct the original matched TabM networks and isolate the path contribution. Never call fit."""
from triple_source import *
import pandas as pd
VENDOR=Path('/mnt/codes/futures_tabm_official_v1/vendor')
GCODE=Path('/mnt/codes/futures_path_geometry_v1')
GMETA=Path('/mnt/logs/futures_path_geometry_v1/feature_manifest.json')
HOME=Path('/mnt/logs/futures_path_deep_v1')
STORE=Path('/tmp/dec16_geonet_history')
sys.path[:0]=[str(VENDOR),str(GCODE)]
import tabm,path_features
PINS={'plan.json':'95074197121455fe10cf8c11c33572dc10e24beba173f11aff9ace9c185ea516',
 'results.json':'0f56897f824292e057d01bf298cd4166a0ca8178033e2dae6871c72a570cc8c0',
 'independent_audit.json':'a572a8b4bfc43190b40d0197a814f6bc74c094165e72859bce45f6e28ebb4df9'}
TAGS={'zero_e04':'519b1645beb6c3bc37536bcb80d293ae47c53eb007ed01f1c52c0bb55e34f94a',
 'zero_e08':'da57ad001f4cf23153ca52e6e665c941dd22d5f4cc68c901d432edfdf3c474ce',
 'relative_e04':'6c6260f441e1f33e795d22f09bb49e28d4e43c0b2ebeb56c83f0076738ab5b1f',
 'relative_e08':'9e9d3c588d1bd3adfd98a3033f2fa87c0d2d9bc35fb1f85aed7340bf0803366d'}
def checks():
    for n,h in PINS.items():assert sha(HOME/n)==h
    assert sha(GMETA)=='d1c5ce80437e70a04d665b8ce6be4a53ce49badbf5cb1750ad738aafbacea8d4'
    assert sha(VENDOR/'tabm.py')=='53d3d62dd6648641fa98cf11e934b6bde42fe6a7013a73355208448d7ad4f024'
    assert sha(GCODE/'path_features.py')==get(GMETA)['plan']['transform_sha256']
    assert sha(GCODE/'build_features.py')==get(GMETA)['plan']['source_sha256']
    assert get(HOME/'plan.json')['source_sha256']==sha(Path('/mnt/codes/futures_path_deep_v1/historical_path.py'))
    assert get(HOME/'independent_audit.json')['passed'] and not get(HOME/'selection.json')['qualified']
    assert get(ROOT/'triple_archive.json')['code']==sha(ROOT/'triple_source.py')
def geometry(t,c):
    day=t//1440;m=t%1440
    block=np.where((m>=1080)|(m<480),((t-720)//1440)*2+1,day*2).astype('i8')
    return path_features.transform(np.asarray(c,dtype='f8'),block)
def features():
    spec=get(GMETA);assert spec['end']=='2018-01-01'
    source=validate();extra={};counts={}
    for sym,h in spec['symbols'].items():
        n=h['rows'];t=source[sym][3][:n]
        path=Path(spec['output'])/(sym+'.npy')
        assert h['source_csv_sha256']==get(archived.CACHE/sym/'meta.json')['source_sha256']
        assert sha(path)==h['sha256'] and n==len(source[sym][0])
        v=np.load(path,mmap_mode='r');extra[sym]=v
        if not n:counts[sym]=0;continue
        raw=pd.read_csv(Path('/mnt/datasets/minDataSum')/(sym+'.csv'),usecols=['Time','Close'],nrows=n)
        tm=raw.Time.str[:16].to_numpy('datetime64[m]').astype('i8')
        np.testing.assert_array_equal(t,tm)
        c=raw.Close.to_numpy('f8')
        block=np.load(archived.CACHE/sym/'block.npy',mmap_mode='r')[:n]
        assert hashlib.sha256(c.tobytes()+tm.tobytes()+block.tobytes()).hexdigest()==h['price_prefix_sha256']
        z=geometry(tm,c);np.testing.assert_array_equal(z,v)
        i=n//2;np.testing.assert_array_equal(geometry(tm[:i],c[:i]),v[:i])
        counts[sym]=int(n)
        print('path',sym,n,flush=True)
    assert len(counts)==51
    return source,extra,counts
def matrix(d,source,extra):
    x=inputs(d,source,False)
    a=np.empty((len(x),40),'f4')
    for j,s in enumerate(d['symbols']):
        r=np.flatnonzero(d['sid']==j);a[r]=extra[s][d['offset'][r]]
    return np.column_stack([x,a])
def checkpoint(tag):
    f=HOME/'2016'/(tag+'.pt')
    assert sha(f)==TAGS[tag]
    z=torch.load(f,map_location='cpu');r=get(HOME/'results.json')['2016'][tag]
    assert z['plan']==get(HOME/'plan.json') and z['audit']==r['audit']
    assert z['method']==r['method'] and z['epoch']==r['epoch']==len(z['history'])
    assert z['audit']['max_train_label_end']<start('2016-01')
    net=tabm.TabM.make(n_num_features=86,d_out=1,k=8,n_blocks=2,d_block=128,dropout=0.,arch_type='tabm',start_scaling_init='random-signs')
    net.load_state_dict(z['state']);net.requires_grad_(False).eval()
    assert all(torch.isfinite(v).all() for v in net.parameters()) and (z['std']>0).all()
    return net.cuda(),z
def reflected(x):
    y=x.copy()
    y[:,FLIP+[37,38,39,41,42,43,44]]*=-1
    for j,w in enumerate((5,10,20,30,60)):
        i=46+j*8;y[:,[i,i+2,i+6,i+7]]*=-1
        y[:,i+3]=1.+1./w-x[:,i+3]
        y[:,i+4]=-x[:,i+5];y[:,i+5]=-x[:,i+4]
    return y
@torch.no_grad()
def forward(nets,x,valid):
    result=np.empty((len(x),24),'f4')
    mean=nets[0][1]['mean'];sd=nets[0][1]['std']
    for i in range(0,len(x),16384):
        j=min(len(x),i+16384)
        for offset,u in [(0,x[i:j]),(12,reflected(x[i:j]))]:
            b=torch.from_numpy(archived.normalize(u,mean,sd)).cuda()
            zero=b.clone();zero[:,46:]=0
            moments=[]
            for col in range(6):
                net=nets[min(col,3) if col<4 else col-2][0]
                inp=b if 2<=col<4 else zero
                p=net(inp).squeeze(-1)
                moments.extend([p.mean(1),p.std(1,unbiased=False)])
            result[i:j,offset:offset+12]=torch.stack(moments,1).cpu().numpy()/1000.
    result[~valid]=0
    assert np.isfinite(result).all()
    return result
def run():
    assert __debug__
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    checks();src,extra,counts=features()
    d=archived.load_partition('2013-01-01','2016-01-01',True,stride=1,max_rows=10**12)
    keys=hashlib.sha256(d['t'].tobytes()+d['sid'].tobytes()).hexdigest();last=int(d['end'].max())
    prev=get(ROOT/'triple_archive.json')['years']['2016']
    assert keys==prev['keys'] and last==prev['ends'][2]<start('2016-01') and (d['t']<d['end']).all()
    x=matrix(d,src,extra);mu,sd=archived.scaler(x)
    proof=dict(train=len(x),last=last,keys=keys,mean=digest(mu),std=digest(sd))
    nets=[];cards={}
    for tag,h in TAGS.items():
        model,ck=checkpoint(tag);audit=ck['audit']
        assert audit==dict(train_rows=len(x),validation_rows=prev['rows'],max_train_label_end=last,training_keys_sha256=keys)
        np.testing.assert_array_equal(mu,ck['mean']);np.testing.assert_array_equal(sd,ck['std'])
        nets.append((model,ck));cards[tag]=dict(weight=h)
    assert len(set(z['initial_hash'] for _,z in nets))==1
    del d,x;gc.collect();print('verified cutoff',proof,flush=True)
    STORE.mkdir(exist_ok=True);files={};n=0
    for yr in [2016,2017]:
        lo=str(yr)+'-01-01';hi=str(yr+1)+'-01-01'
        d=archived.load_partition(lo,hi);k=d['t']*64+d['sid']
        assert start(lo)<=k.min()//64<=k.max()//64<start(hi)<=start('2018-01')
        x=matrix(d,src,extra);u=forward(nets,x,d['close_valid'])
        np.testing.assert_allclose(u[:3737],forward(nets,x[:3737],d['close_valid'][:3737]),atol=1.e-7,rtol=1.e-5)
        if yr==2016:
            for j,tag in enumerate(TAGS):
                f=HOME/'2016'/(tag+'.npz');assert sha(f)==get(HOME/'results.json')['2016'][tag]['sha256']
                with np.load(f) as a:
                    np.testing.assert_array_equal(a['timestamp_minute'],d['t']);np.testing.assert_array_equal(a['symbol_id'],d['sid'])
                    assert a['symbols'].tolist()==d['symbols']
                    err=float(abs(a['prediction']-u[:,2*j]).max());assert err<1.e-7,err
                cards[tag].update(reference=sha(f),maximum=err)
            print('matched',cards,flush=True)
        order=k.argsort();k=k[order];u=u[order];n+=len(k)
        for mo in np.arange(np.datetime64(lo[:7]),np.datetime64(hi[:7])):
            m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64]);f=STORE/(m+'.npz')
            if not f.exists():save(f,k=k[i:j],signal=u[i:j])
            with np.load(f) as a:
                np.testing.assert_array_equal(k[i:j],a['k']);np.testing.assert_array_equal(u[i:j],a['signal'])
            files[m]=sha(f)
        print('locked pretest',yr,n,flush=True)
        del d,x,k,u;gc.collect()
    assert n==6214577 and len(files)==24
    lock(ROOT/'geonet_archive.json',dict(code=sha(Path(__file__)),prior=sha(ROOT/'triple_archive.json'),pins=PINS,
        plan=sha(GMETA),transform=sha(GCODE/'path_features.py'),vendor=sha(VENDOR/'tabm.py'),counts=counts,proof=proof,models=cards,files=files,rows=n))
if __name__=='__main__':run()

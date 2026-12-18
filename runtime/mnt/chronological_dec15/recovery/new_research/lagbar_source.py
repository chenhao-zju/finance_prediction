"""Reconstruct the original matched TabM networks and isolate the lagged-bar contribution. Never call fit."""
from triple_source import *
import pandas as pd
VENDOR=Path('/mnt/codes/futures_tabm_official_v1/vendor')
GCODE=Path('/mnt/codes/futures_own_bar_lag_v1')
GMETA=Path('/mnt/logs/futures_own_bar_lag_v1/feature_manifest.json')
HOME=Path('/mnt/logs/futures_own_lag_deep_v1')
STORE=Path('/tmp/dec16_lagbar_history')
sys.path[:0]=[str(VENDOR),str(GCODE)]
import tabm,lag_features
PINS={'plan.json':'a46a1e36e11a726b0f01d4de93609fb9248411a14368dccdc0275c6516f1e9b0',
 'results.json':'232e779af9075a8b47b7b16606591a2243b1554514bb46193b9b35d48000bc81',
 'independent_audit.json':'ed26e21ccd8e50ba51da5c4466d5ab0e64016086913ebbc3b502aa0bea4cda06'}
TAGS={'zero_e04':'2eca0d86a12b1d05e227a46fea1ac2e429182eeaf24052f980e59b4b28a3d755',
 'zero_e08':'e5bd4be1b5685b0285beb63afadd1c4cb17b527fee06e1419410a337d139ad0c',
 'relative_e04':'6f099e104b37e624991eb2c809a5c3f0ee9fb6e3b94bb15db8b6d672c8476f01',
 'relative_e08':'3c040f5666ec1a5a6708ded4f428a40243d2e255c8059d8ebbbecb0cf866fa38'}
def checks():
    for n,h in PINS.items():assert sha(HOME/n)==h
    assert sha(GMETA)=='3154659d3b9daa6ae9247dc60ca5779e1fd087ea1c9e92767dfeb492fc2dde86'
    assert sha(VENDOR/'tabm.py')=='53d3d62dd6648641fa98cf11e934b6bde42fe6a7013a73355208448d7ad4f024'
    assert sha(GCODE/'lag_features.py')==get(GMETA)['plan']['transform_sha256']
    assert sha(GCODE/'build_features.py')==get(GMETA)['plan']['source_sha256']
    assert get(HOME/'plan.json')['source_sha256']==sha(Path('/mnt/codes/futures_own_lag_deep_v1/historical_own_lag.py'))
    assert get(HOME/'independent_audit.json')['passed'] and not get(HOME/'selection.json')['qualified']
    assert get(ROOT/'triple_archive.json')['code']==sha(ROOT/'triple_source.py')
FIELDS=['Close','Open','High','Low','Volume','Open Interest']
def lagdata(t,raw):
    assert len(t)==len(raw) and raw.shape[1]==6 and (np.diff(t)>0).all()
    day=t//1440;m=t%1440
    block=np.where((m>=1080)|(m<480),((t-720)//1440)*2+1,day*2).astype('i8')
    return dict(close=raw[:,0],open=raw[:,1],high=raw[:,2],low=raw[:,3],volume=raw[:,4],oi=raw[:,5],t=t,block=block)
import math
ELAPSED=np.array([math.log1p(j) for j in range(1441)],dtype='f4')
def geometry(t,raw):
    # Scalar log1p fixes rounding independently of array alignment and chunk length.
    d=lagdata(t,raw);out=lag_features.transform(d)
    logs=np.column_stack([np.fromiter((math.log1p(x) if x>=0 else math.nan for x in d[f]),dtype='f8',count=len(t)) for f in ('volume','oi')])
    for j,h in enumerate(lag_features.LAGS):
        if len(t)<=h:continue
        r=np.flatnonzero((d['block'][h:]==d['block'][:-h])&np.isfinite(d['close'][h:])&(d['close'][h:]>0))+h
        gap=t[r]-t[r-h]
        assert (gap>0).all() and (gap<len(ELAPSED)).all()
        out[r,j*7+4:j*7+6]=logs[r-h]-logs[r]
        out[r,j*7+6]=ELAPSED[gap]
    return out
def features():
    spec=get(GMETA);assert spec['end']=='2018-01-01'
    source=validate();extra={};counts={};rebuilt={};errors={}
    for sym,h in spec['symbols'].items():
        n=h['rows'];t=source[sym][3][:n]
        path=Path(spec['output'])/(sym+'.npy')
        assert h['source_csv_sha256']==get(archived.CACHE/sym/'meta.json')['source_sha256']
        assert sha(path)==h['sha256'] and n==len(source[sym][0])
        v=np.load(path,mmap_mode='r');extra[sym]=v
        if not n:counts[sym]=0;rebuilt[sym]=v;continue
        raw=pd.read_csv(Path('/mnt/datasets/minDataSum')/(sym+'.csv'),usecols=['Time']+FIELDS,nrows=n)
        tm=raw.Time.str[:16].to_numpy('datetime64[m]').astype('i8')
        np.testing.assert_array_equal(t,tm)
        bars=raw[FIELDS].to_numpy('f8')
        block=np.load(archived.CACHE/sym/'block.npy',mmap_mode='r')[:n]
        d=lagdata(tm,bars);d['block']=block
        assert hashlib.sha256(b''.join(d[f].tobytes() for f in sorted(d))).hexdigest()==h['prefix_sha256']
        z=geometry(tm,bars);rebuilt[sym]=z
        np.testing.assert_array_equal(np.isnan(z),np.isnan(v))
        r,c=np.nonzero((z!=v)&~np.isnan(v))
        assert np.isin(c%7,[4,5,6]).all()
        delta=np.abs(z[r,c].astype('f8')-v[r,c])
        assert (delta<=np.maximum(4*np.abs(np.spacing(v[r,c])),2.e-13)).all()
        errors[sym]=[len(r),float(delta.max()) if len(r) else 0.]
        i=n//2;np.testing.assert_array_equal(geometry(tm[:i],bars[:i]),z[:i])
        left=max(0,i-20)
        np.testing.assert_array_equal(geometry(tm[left:i+150],bars[left:i+150])[i-left:],z[i:i+150])
        counts[sym]=int(n)
        print('lag',sym,n,flush=True)
    assert len(counts)==51
    return source,extra,counts,rebuilt,errors
def matrix(d,source,extra):
    x=inputs(d,source,False)
    a=np.empty((len(x),42),'f4')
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
    net=tabm.TabM.make(n_num_features=88,d_out=1,k=8,n_blocks=2,d_block=128,dropout=0.,arch_type='tabm',start_scaling_init='random-signs')
    net.load_state_dict(z['state']);net.requires_grad_(False).eval()
    assert all(torch.isfinite(v).all() for v in net.parameters()) and (z['std']>0).all()
    return net.cuda(),z
def reflected(x):
    y=x.copy()
    y[:,FLIP+[37,38,39,41,42,43,44]]*=-1
    # Reflect the relative OHLC coordinates about the current close. Exchange high/low under reflection.
    for j in range(6):
        i=46+j*7;y[:,i:i+2]=-x[:,i:i+2]
        y[:,i+2]=-x[:,i+3];y[:,i+3]=-x[:,i+2]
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
    checks();src,extra,counts,rebuilt,errors=features()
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
        x=matrix(d,src,rebuilt);u=forward(nets,x,d['close_valid'])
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
    lock(ROOT/'lagbar_archive.json',dict(code=sha(Path(__file__)),prior=sha(ROOT/'triple_archive.json'),pins=PINS,
        plan=sha(GMETA),transform=sha(GCODE/'lag_features.py'),vendor=sha(VENDOR/'tabm.py'),counts=counts,log_rounding=errors,proof=proof,models=cards,files=files,rows=n))
if __name__=='__main__':run()


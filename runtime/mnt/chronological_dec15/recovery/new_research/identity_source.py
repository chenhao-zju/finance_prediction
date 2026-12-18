"""Reconstruct the saved numerical and product-conditioned networks. No parameter updates."""
import triple_source as tr
from memory_source import *
from parity_source import FLIP
import gc
VENDOR=Path('/mnt/codes/futures_tabm_official_v1')
sys.path.insert(0,str(VENDOR/'vendor'))
import tabm
ARC=Path('/mnt/logs/futures_tabm_identity_v1')
STORE=Path('/tmp/dec16_identity_history')
PLAN='d41919ea7f3f5dd858166aa1fb34456ea7240ce24f94443990b01dd9a9290bb9'
CODE='34c44414bd0605d1b65176840e7cbcc8210eaec5d7ddb44de0885e37f964eb93'
SIGNS=FLIP+[37,38,39,41,42,43,44]
TAGS=['shared','identity']
PINS={2016:['e8fb8aa4be44d967f32690cf6cc02230b0d479f7e0cb1eb78ffbe4dcf3191a16','91d16090e8dd50bd8667fd81a056294bfc91d63db063e2be66fdc2fd93bbb0e9'],
      2017:['7e77eecf4aae49a262cfc0a716ac9c6719bdf2ab742ba861324192e47b20bf1c','95f970beab091314ac699ef8fcc42341d46228a13c19bb0fda474b292dc9577f']}
def model(year,tag):
    assert year in PINS and tag in TAGS
    path=ARC/str(year)/(tag+'.pt')
    assert sha(path)==PINS[year][TAGS.index(tag)]
    assert sha(ARC/'results.json')=='6c881c80638486f30b00f562c00166f1b35cb32d82257e6dd3b85cd8e97fe8cb'
    assert sha(ARC/'checkpoint_audit.json')=='3852a4f59aa1e0039fee3d6ab50010dfa945e8e96635d20090d41f290711e38d'
    assert sha(ARC/'independent_audit.json')=='03809d00b54a826753a95b37d196927258d8bafbda967f71d553f2ed13c828c1'
    assert all(get(ARC/f)['passed'] for f in ('checkpoint_audit.json','independent_audit.json'))
    ck=torch.load(path,map_location='cpu');spec=get(ARC/'plan.json')
    assert sha(ARC/'plan.json')==PLAN and sha(VENDOR/'historical_identity.py')==CODE==spec['source_sha256']
    assert spec['compatibility_sha256']==sha(VENDOR/'compatibility_check.json')
    assert sha(Path(tabm.__file__))=='53d3d62dd6648641fa98cf11e934b6bde42fe6a7013a73355208448d7ad4f024'
    assert ck['plan']==spec and spec['input_sha256']==sha(tr.FLOW/'feature_manifest.json')
    assert spec['folds']==[2016,2017] and spec['epochs']==8 and spec['seed']==17
    assert ck['audit']==get(ARC/'results.json')[str(year)][tag]['audit']
    assert ck['audit']['max_train_label_end']<start(str(year)+'-01')
    net=tabm.TabM.make(n_num_features=46,cat_cardinalities=[52] if tag=='identity' else None,d_out=1,k=8,n_blocks=2,d_block=128,dropout=0.,arch_type='tabm',start_scaling_init='random-signs')
    net.load_state_dict(ck['state']);net.requires_grad_(False).eval()
    assert all(torch.isfinite(w).all() for w in net.parameters()) and (ck['std']>0).all()
    return net.cuda(),ck,sha(path)
@torch.no_grad()
def output(nets,x,ok,ids):
    y=np.empty((len(x),12),'f4');ck=nets[0][1]
    for i in range(0,len(x),8192):
        j=min(len(x),i+8192);buf=x[i:j].copy()
        cat=torch.as_tensor(ids[i:j,None],device='cuda',dtype=torch.long)
        for offset in (0,6):
            if offset:buf[:,SIGNS]*=-1
            b=torch.as_tensor(archived.normalize(buf,ck['mean'],ck['std']),device='cuda')
            shares=nets[0][0](b).squeeze(-1)
            raw=nets[1][0](b,cat).squeeze(-1)
            anon=nets[1][0](b,torch.full_like(cat,51)).squeeze(-1)
            features=[t.mean(1) for t in (shares,raw,anon)]+[t.std(1,unbiased=False) for t in (shares,raw,raw-anon)]
            y[i:j,offset:offset+6]=torch.stack(features,1).cpu().numpy()/1000.
    y[~ok]=0
    assert np.isfinite(y).all()
    return y
def run():
    assert __debug__
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    hist=get(ROOT/'triple_archive.json');assert hist['code']==sha(ROOT/'triple_source.py')
    store=tr.validate();print('verified',len(store),'feature files',flush=True)
    proof={};files={};n=0
    for year in (2016,2017):
        ref=hist['years'][str(year)]
        lo=str(year)+'-01-01';hi=str(year+1)+'-01-01'
        d=archived.load_partition('2013-01-01',lo,True,stride=1,max_rows=10**12)
        t=d['t'];key=hashlib.sha256(t.tobytes()+d['sid'].tobytes()).hexdigest()
        last=int(d['end'].max())
        assert key==ref['keys'] and len(t)==ref['train'][2] and last==ref['ends'][2]<start(lo)
        assert (t<d['end']).all() and np.isfinite(d['y']).all()
        x=tr.inputs(d,store,False);known=np.bincount(d['sid'],minlength=52)>0
        mask=np.random.RandomState(913).rand(len(t))<.05
        mu,sd=archived.scaler(x);nets=[];cards={}
        for tag in TAGS:
            net,ck,h=model(year,tag)
            a=ck['audit']
            assert a==dict(train_rows=len(t),validation_rows=ref['rows'],max_train_label_end=last,training_keys_sha256=key)
            np.testing.assert_array_equal(known,ck['known'])
            assert digest(mask)==ck['fallback_mask_sha256']
            np.testing.assert_array_equal(mu,ck['mean']);np.testing.assert_array_equal(sd,ck['std'])
            nets.append((net,ck,h));cards[tag]=dict(weight=h,mean=digest(mu),std=digest(sd))
            print('training match',year,tag,len(t),last,flush=True)
        del x,d,t,mask;gc.collect()
        v=archived.load_partition(lo,hi);k=v['t']*64+v['sid'];ok=v['close_valid']
        assert (k//64).min()>=start(lo) and (k//64).max()<start(hi)<=start('2018-01')
        x=tr.inputs(v,store,False)
        ids=np.where(known[v['sid']],v['sid'],51).astype('i8')
        p=output(nets,x,ok,ids)
        unknown=int((ids==51).sum())
        np.testing.assert_array_equal(p[ids==51,1],p[ids==51,2])
        np.testing.assert_array_equal(p[ids==51,7],p[ids==51,8])
        for g,tag in enumerate(TAGS):
            path=ARC/str(year)/(tag+'.npz');rec=get(ARC/'results.json')[str(year)][tag]
            assert sha(path)==rec['sha256'] and rec['validation_unknown_rows']==unknown
            with np.load(path) as a:
                assert a['symbols'].tolist()==v['symbols']
                np.testing.assert_array_equal(a['timestamp_minute'],v['t']);np.testing.assert_array_equal(a['symbol_id'],v['sid'])
                err=float(np.max(abs(a['prediction']-p[:,g])))
                assert err<1.e-7,err
            cards[tag].update(maximum=err,reference=sha(path))
        i=len(x)//3
        np.testing.assert_allclose(output(nets,x[i:i+12000],ok[i:i+12000],ids[i:i+12000]),p[i:i+12000],atol=1.e-7,rtol=1.e-5)
        proof[str(year)]=dict(train_keys=key,train=ref['train'][2],last=last,rows=len(k),checks=cards,unknown=unknown,known=np.flatnonzero(known).tolist())
        order=k.argsort();k=k[order];p=p[order];n+=len(k)
        assert (np.diff(k)>0).all()
        STORE.mkdir(exist_ok=True)
        for mo in np.arange(np.datetime64(lo[:7]),np.datetime64(hi[:7])):
            m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64])
            f=STORE/(m+'.npz')
            if not f.exists():save(f,k=k[i:j],signal=p[i:j])
            with np.load(f) as v1:
                np.testing.assert_array_equal(k[i:j],v1['k']);np.testing.assert_array_equal(p[i:j],v1['signal'])
            files[m]=sha(f)
        print('replayed',year,cards,flush=True)
        del v,x,p,nets;gc.collect()
    assert len(files)==24 and n==6214577
    lock(ROOT/'identity_archive.json',dict(code=sha(Path(__file__)),original=CODE,plan=PLAN,prior=sha(ROOT/'triple_archive.json'),files=files,rows=n,years=proof))
if __name__=='__main__':run()


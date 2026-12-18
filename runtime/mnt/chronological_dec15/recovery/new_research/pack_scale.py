"""Recover the pre-2018 input maps from the exact mature training features. No fitting of network weights."""
import triple_source as tr
from memory_source import *
from sklearn.preprocessing import QuantileTransformer
import gc,io,zipfile,struct
Q=Path('/mnt/logs/futures_tabpack_quantile_v1')
B=Path('/mnt/logs/futures_tabpack_supported_v1')
R=Path('/mnt/logs/futures_tabpack_quantile_replication_v1')
C=Path('/mnt/codes')
STORE=Path('/tmp/dec16_pack_maps')
def arrayhash(a):
    a=np.ascontiguousarray(a);buf=io.BytesIO()
    np.lib.format.write_array_header_1_0(buf,np.lib.format.header_data_from_array_1_0(a))
    h=hashlib.sha256(buf.getvalue());h.update(memoryview(a).cast('B'))
    return h.hexdigest()
def check_inputs():
    assert sha(Q/'data_manifest.json')=='a64b3649b276034fcce1cd411e86032f5088dc6cc16eb2d9562ce9617c59ebbc'
    assert sha(B/'data_manifest.json')=='d9a3541494a1c4e96dbd2eb6c5c8a109c515e318946ca8fccef822482110966f'
    a=get(B/'data_manifest.json');b=get(Q/'data_manifest.json')
    assert a['plan']['source_sha256']==sha(C/'futures_tabpack_v1/prepare_data.py')
    assert a['plan']['feature_manifest_sha256']==sha(tr.FLOW/'feature_manifest.json')
    assert b['plan']['source_sha256']==sha(C/'futures_tabpack_quantile_v1/prepare_quantile.py')
    assert b['plan']['source_data_manifest_sha256']==sha(B/'data_manifest.json')
    assert sha(Q/'data_audit.json')=='6af53e2d66a864b8a09772d3b45b22eca835df6288eba84156e43d959d2aedeb'
    assert get(Q/'data_audit.json')['passed'] and get(B/'data_audit.json')['passed']
    return a['years'],b['years']
def original_blob(q,h):
    buf=io.BytesIO();np.savez_compressed(buf,quantiles=q.quantiles_,references=q.references_)
    blob=buf.getvalue()
    if hashlib.sha256(blob).hexdigest()==h:return blob
    # Recreate the force_zip64 headers written by the original Python interpreter.
    a=bytearray(blob)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        pos=z.start_dir
        for item in z.infolist():
            off=item.header_offset
            assert item.file_size<2**31 and item.compress_size<2**31 and not item.flag_bits
            struct.pack_into('<H',a,off+4,45)
            struct.pack_into('<II',a,off+18,0xffffffff,0xffffffff)
            a[pos+4]=45;struct.pack_into('<H',a,pos+6,45)
            pos+=46+sum(struct.unpack_from('<HHH',a,pos+28))
    print('normalizer',h,hashlib.sha256(blob).hexdigest(),hashlib.sha256(a).hexdigest(),flush=True)
    assert hashlib.sha256(a).hexdigest()==h
    return bytes(a)
def run():
    assert __debug__
    raw,scaled=check_inputs();store=tr.validate()
    STORE.mkdir(exist_ok=True);cards={}
    for y in ('2016','2017'):
        a=raw[y];b=scaled[y];cut=y+'-01-01'
        d=archived.load_partition('2013-01-01',cut,True,stride=1,max_rows=10**12)
        h=hashlib.sha256(d['t'].tobytes()+d['sid'].tobytes()).hexdigest()
        assert h==a['training_keys_sha256']==b['training_keys_sha256']
        assert len(d['t'])==a['train_rows']==b['train_rows'] and d['symbols']==a['symbols']==b['symbols']
        assert int(d['end'].max())==a['max_train_label_end']==b['max_train_label_end']<start(cut)
        assert np.all(d['t']<d['end']) and np.isfinite(d['y']).all()
        x=tr.inputs(d,store,False);mu,sd=archived.scaler(x)
        x=archived.normalize(x,mu,sd)
        evidence={}
        for key,val in [('mean',mu),('std',sd),('train_x',x)]+[('train_'+n,d[n]) for n in ['y','t','sid','end','close_valid']]:
            evidence[key]=arrayhash(val)
            assert evidence[key]==a['files'][key]['sha256'],(key,evidence[key],a['files'][key])
            if key!='train_x':assert b['files'][key]==a['files'][key]
        print('exact training',y,x.shape,a['max_train_label_end'],flush=True)
        del d;gc.collect()
        desc=b['quantile_normalizer']
        assert desc['fit_rows']==len(x) and desc['query_rows_used_to_fit']==0
        x+=np.random.default_rng(0).normal(0.,1.e-5,x.shape).astype(x.dtype)
        transform=QuantileTransformer(n_quantiles=1000,output_distribution='normal',subsample=10**9,random_state=0)
        transform.fit(x);del x;gc.collect()
        blob=original_blob(transform,desc['sha256'])
        path=STORE/(y+'.npz')
        if not path.exists():
            with path.open('xb') as f:f.write(blob)
        assert sha(path)==desc['sha256']
        sc=STORE/(y+'_scale.npz')
        if not sc.exists():save(sc,mu=mu,sd=sd)
        with np.load(sc) as z:
            np.testing.assert_array_equal(mu,z['mu']);np.testing.assert_array_equal(sd,z['sd'])
        cards[y]=dict(keys=h,rows=a['train_rows'],last=a['max_train_label_end'],files=evidence,normalizer=sha(path),scale=sha(sc))
        print('verified scale',y,sha(path),flush=True)
    lock(ROOT/'pack_scale.json',dict(code=sha(Path(__file__)),prior=sha(ROOT/'triple_archive.json'),years=cards))
if __name__=='__main__':run()

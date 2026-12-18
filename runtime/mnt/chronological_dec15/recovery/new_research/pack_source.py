"""Recover two paired eight-member ensembles and verify each historical point from certified inputs."""
from pack_scale import *
DEST=Path('/tmp/dec16_pairedpack_history')
PINS={B:['5ef975fb80496a5e7700619009799c8f05ca727625efccea3bf438aa45639cdb','34a1da3841b51dc91edea2e637a37c2a3178e7ee5d225ac7c931e7e257bc2ead','f8b1b5b011ab510c34f4f04edc813730e8a75d59bc8ed74b1f7d4e80b5df6c80'],
 Q:['893851c23d1885410242b83cdda64e812adef1c0343fbd692a36976854052169','5a6af830e8573370c04121d3280716433d306e062b4235ee8f7cc33b64ebba02','f2a360a76f461ff32dc6c8afeefb099bc5c7ad86bd9b891005ce271687440eb5'],
 R:['7fbfebb303af71a5009f749e6638ebcf5e7714b524f55943b63c063ae1e35fee','b6ee0368115e53bfcf978ea3ed5f33b43f97659e86c4c21c66396ca4a288407b','fcd4c5603af8a8f3fb5d4254fc85f4bd6991f7def23b9debea156b5ffd86d070']}
def models(year):
    assert year in ('2016','2017')
    raw,quant=check_inputs()
    for d,source in zip([B,Q,R],['futures_tabpack_v1/historical_pack_supported.py','futures_tabpack_quantile_v1/historical_quantile.py','futures_tabpack_quantile_replication_v1/replicate.py']):
        assert [sha(d/f) for f in ('plan.json','results.json','independent_audit.json')]==PINS[d]
        assert get(d/'independent_audit.json')['passed'] and get(d/'plan.json')['source_sha256']==sha(C/source)
    assert get(R/'plan.json')['parent_selection_sha256']==sha(Q/'selection.json')
    assert get(R/'plan.json')['parent_plan_sha256']==sha(Q/'plan.json')
    nets=[];proof={};init=[]
    for seed in [17,29]:
        for kind in ['original','quantile']:
            if seed==29:
                folder=R;name=kind+'_plain';tag=kind+'_seed29'
            elif kind=='original' and year=='2016':
                folder=B;name=tag='plain_e04'
            else:
                folder=Q;name=tag=('original_' if kind=='original' else '')+'plain_e04'
            rec=get(folder/'results.json')[year][tag]
            path=folder/year/(name+'.pt');archive=path.with_suffix('.npz')
            assert sha(path)==rec['checkpoint_sha256'] and rec['epoch']==4
            ck=torch.load(path,map_location='cpu')
            assert ck['plan']==get(folder/'plan.json') and ck['plan']['seed']==seed and ck['epoch']==4
            assert ck.get('kind',ck.get('input_kind','original'))==kind
            assert ck['data_entry']==(raw if folder==B else quant)[year]
            last=ck['data_entry']['max_train_label_end']
            assert last<start(year+'-01') and ck['data_entry']['symbols']==raw[year]['symbols']
            assert len(ck['history'])==4 and all(q['visited_rows_per_member']==raw[year]['train_rows'] and len(q['member_loss'])==8 for q in ck['history'])
            state=ck['state'];layers=[]
            for prefix,rows,cols in [('backbone.blocks.0.linear',128,46),('backbone.blocks.1.linear',128,128),('output',1,128)]:
                w,b=[state[prefix+'.'+k] for k in ('weight','bias')]
                assert w.shape==(8,rows,cols) and b.shape==(8,rows) and torch.isfinite(w).all() and torch.isfinite(b).all()
                layers.append((w.cuda().transpose(1,2),b.cuda().unsqueeze(1)))
            assert len(state)==6
            nets.append((kind,layers,archive));init.append(ck['initial_sha256'])
            proof[str(seed)+'_'+kind]=dict(weight=sha(path),ref=rec['sha256'],last=last,initial=init[-1],path=str(path))
    assert init[0]==init[1] and init[2]==init[3] and init[0]!=init[2]
    return nets,proof
def maps(year):
    rec=get(ROOT/'pack_scale.json')
    assert rec['code']==sha(ROOT/'pack_scale.py') and rec['prior']==sha(ROOT/'triple_archive.json')
    a=rec['years'][year];q=QuantileTransformer(n_quantiles=1000,output_distribution='normal',subsample=10**9,random_state=0)
    z=STORE/(year+'.npz');sc=STORE/(year+'_scale.npz')
    assert sha(z)==a['normalizer'] and sha(sc)==a['scale'] and a['last']<start(year+'-01')
    with np.load(z) as f:q.quantiles_=f['quantiles'];q.references_=f['references']
    q.n_quantiles_=1000;q.n_features_in_=46
    with np.load(sc) as f:return f['mu'],f['sd'],q
def convert(x,params):
    mu,sd,q=params
    raw=archived.normalize(x,mu,sd);transformed=np.empty_like(raw)
    for i in range(0,len(x),65536):transformed[i:i+65536]=q.transform(raw[i:i+65536])
    assert np.isfinite(transformed).all()
    return raw,transformed
@torch.no_grad()
def infer(nets,raw,z,valid):
    a=np.empty((len(z),4,8),'f4')
    for i in range(0,len(z),4096):
        for j,(kind,layers,_) in enumerate(nets):
            x=torch.from_numpy((z if kind=='quantile' else raw)[i:i+4096]).cuda().expand(8,-1,-1)
            for l,(w,b) in enumerate(layers):
                x=torch.baddbmm(b,x,w)
                if l<2:x=x.relu()
            a[i:i+4096,j]=x[:,:,0].T.cpu().numpy()/1000.
    a[~valid]=0.
    assert np.isfinite(a).all()
    return a
def compact(a):
    avg=a.mean(axis=2,dtype=np.float64)
    lo=a[:,:,::2].mean(axis=2,dtype=np.float64);hi=a[:,:,1::2].mean(axis=2,dtype=np.float64)
    delta=a[:,1::2]-a[:,::2]
    return np.column_stack((avg,hi-lo,a.std(axis=2),delta.std(axis=2))).astype('f4')
def run():
    assert __debug__
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
    files={};years={};n=0;DEST.mkdir(exist_ok=True)
    base,quant=check_inputs()
    store=tr.validate()
    for y in ['2016','2017']:
        nets,proof=models(y);params=maps(y)
        print('verified checkpoint histories',y,flush=True)
        lo=y+'-01-01';hi=str(int(y)+1)+'-01-01'
        v=archived.load_partition(lo,hi);k=v['t']*64+v['sid'];ok=v['close_valid']
        assert k.min()//64>=start(lo) and k.max()//64<start(hi)<=start('2018-01')
        x=tr.inputs(v,store,False);raw,z=convert(x,params)
        assert arrayhash(raw)==base[y]['files']['query_x']['sha256']
        print('query map',y,arrayhash(z),quant[y]['files']['query_x']['sha256'],flush=True)
        assert arrayhash(z)==quant[y]['files']['query_x']['sha256']
        a=infer(nets,raw,z,ok);n+=len(k)
        for j,(_,_,archive) in enumerate(nets):
            card=list(proof.values())[j]
            assert sha(archive)==card['ref']
            with np.load(archive) as h:
                assert h['symbols'].tolist()==v['symbols']
                np.testing.assert_array_equal(h['timestamp_minute'],v['t']);np.testing.assert_array_equal(h['symbol_id'],v['sid'])
                pred=h['prediction'];mem=h['member_prediction']
                np.testing.assert_array_equal(pred,mem.mean(0,dtype=float).astype('f4'))
                err=float(np.max(abs(mem.T-a[:,j])))
                assert err<1.e-7,err
                card.update(maximum=err,mean_error=float(np.max(abs(pred-a[:,j].mean(1,dtype=float)))))
        print('all members matched',y,len(k),[z0['maximum'] for z0 in proof.values()],flush=True)
        o=k.argsort();p=compact(a)[o];k=k[o];assert np.all(np.diff(k)>0)
        for mo in np.arange(np.datetime64(y+'-01'),np.datetime64(str(int(y)+1)+'-01')):
            m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64]);f=DEST/(m+'.npz')
            if not f.exists():save(f,k=k[i:j],signal=p[i:j])
            with np.load(f) as tt:
                np.testing.assert_array_equal(tt['k'],k[i:j]);np.testing.assert_array_equal(tt['signal'],p[i:j])
            files[m]=sha(f)
        years[y]=dict(checks=proof,rows=len(k),raw=arrayhash(raw),quantile=arrayhash(z))
        del a,p,v,x,raw,z,nets;gc.collect()
    assert n==6214577 and len(files)==24
    lock(ROOT/'pack_archive.json',dict(code=sha(Path(__file__)),scale=sha(ROOT/'pack_scale.json'),rows=n,years=years,files=files))
if __name__=='__main__':run()

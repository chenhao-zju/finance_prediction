"""Reconstruct both width-matched frozen MLPs, remove and perturb the grid block without updating the models."""
import os
os.environ['NPY_DISABLE_CPU_FEATURES']='AVX512F,AVX512_SKX,AVX512_CLX'
from identity_source import tr,SIGNS
from memory_source import *
import pandas as pd,gc
from concurrent.futures import ThreadPoolExecutor
from prepare import session_keys
sys.path.insert(0,str(tr.HC))
import clock_activity
ARC=Path('/mnt/logs/futures_clock_activity_v1')
MODELS=Path('/mnt/models/futures_clock_activity_v1')
HIST=Path('/tmp/dec16_sameactivity_history')
PINS={2016:["665cc74b16795036e9cb7acdfe7d18114598a6622eaa871bcb08a3117458277a","b605bad3dcbb481eae4b3acc7c391c5a2937339f04b8f260938e0a16d5aca630"],2017:["51a9648a5bb61680c6fa96feb8080e624f380770b6ca9a43c2c23755eef1b525","25cea8cdf211d4e18a3169afe2ae6d80f6422acfa5980b6f037c1d0f41c7f017"]}
def specs():
    assert __debug__ and sha(ARC/'gpu_plan.json')=='a6ad560800e51d7667aa9ccd8c89cb38ce867b8c2f377ffd601b59467c1b3f3a'
    assert sha(ARC/'independent_gpu_audit.json')=='8e5fed21d278e9ea3b90cee98c84cf928a88f5626d4f9e31d548655d6fd8d158'
    assert sha(tr.HC/'historical_clock_activity.py')=='456f79351eea6ce0269433cac358d2260396bbae4f2ea155770466451526a24e'
    plan=get(ARC/'gpu_plan.json');manifest=get(ARC/'features/manifest.json')
    assert plan['feature_manifest_sha']==sha(ARC/'features/manifest.json')
    assert get(ARC/'independent_gpu_audit.json')['passed'] and manifest['features']==plan['columns']==clock_activity.NAMES
    assert sha(Path(clock_activity.__file__))==manifest['code_sha256']=='8421e064a8b65ed9ff204c5b5296ec4512d3240b2f8cadaf4c14533d16902889'
    return plan,manifest
def models(yr):
    plan,_=specs();out=[]
    for i,kind in enumerate(['open_flow','open_flow_clock_activity']):
        root='y'+str(yr);tag=kind+'_s17_e8'
        f=MODELS/root/(tag+'.pt');log=ARC/'gpu_logs'/root
        assert sha(f)==get(log/(tag+'.json'))['checkpoint_sha256']==PINS[yr][i]
        ck=torch.load(f,map_location='cpu')
        assert ck['plan']==plan and ck['audit']==get(log/'data_audit.json')
        assert ck['seed']==17 and ck['kind']==kind and ck['year']==yr and len(ck['history'])==8
        assert ck['audit']['max_train_label_end']<start(str(yr)+'-01')
        n=[46,57][i];np.testing.assert_array_equal(ck['feature_indices'],np.arange(n))
        net=archived.Net(n,128,2,False);net.load_state_dict(ck['state']);net.eval().requires_grad_(False)
        assert all(torch.isfinite(t).all() for t in net.parameters())
        out.append((net.cuda(),ck,MODELS/root/(tag+'_validation.npy')))
    return out
def reconstruct(store):
    spec,manifest=specs();raw=get(ROOT.parents[1]/'raw_manifest.json')
    def check(s):
        a=manifest['entries'][s];path=ARC/'features'/(s+'.npy');n=a['rows']
        assert sha(path)==a['sha256'] and n==len(store[s][0])
        csv=Path('/mnt/datasets/minDataSum')/(s+'.csv');assert sha(csv)==raw[s]['sha256']
        d=pd.read_csv(csv,nrows=n,usecols=['Time','Open','High','Low','Close','Volume','Open Interest'])
        np.testing.assert_array_equal(pd.to_datetime(d.Time).dt.floor('min').astype('int64').to_numpy()//60000000000,store[s][3][:n])
        x=clock_activity.transform(d,session_keys);z=np.load(path,mmap_mode='r')
        np.testing.assert_array_equal(x,z)
        j=n//2
        np.testing.assert_array_equal(clock_activity.transform(d.iloc[:j].copy(),session_keys),x[:j])
        print('verified',s,n)
        return s,z
    with ThreadPoolExecutor(max_workers=4) as pool:return dict(pool.map(check,sorted(store)))
def features(d,store,aux):
    x=tr.inputs(d,store,False);z=np.empty((len(x),11),'f4')
    for j,s in enumerate(d['symbols']):
        ix=np.flatnonzero(d['sid']==j);z[ix]=aux[s][d['offset'][ix]]
    return np.column_stack([x,z])
@torch.no_grad()
def predict(items,x,ok):
    sc=items[0][1]['scaler'];a,b=items[0][0],items[1][0]
    out=np.empty((len(x),12),'f4')
    for j in range(0,len(x),8192):
        raw=x[j:j+8192].copy()
        for off in [0,6]:
            if off:raw[:,SIGNS+[49,52,53,54,55,56]]*=-1.
            z=torch.from_numpy(archived.normalize(raw,sc['mean'],sc['std'])).cuda()
            base=a(z[:,:46],None);full=b(z,None)
            neutral=z.clone();neutral[:,46:]=0.
            odd=z.clone();odd[:,[49,52,53,54,55,56]]=0.
            rows=[base,full,b(neutral,None),b(odd,None)]
            for ratio in [.5,1.5]:
                g=z.clone();g[:,46:]*=ratio
                rows.append(b(g,None))
            out[j:j+len(z),off:off+6]=torch.stack(rows,1).cpu().numpy()/1000.
    out[~ok]=0.;assert np.isfinite(out).all()
    return out
def main():
    specs();store=tr.validate();aux=reconstruct(store);assert len(aux)==51
    proofs={};files={};total=0;HIST.mkdir(exist_ok=True)
    for yr in (2016,2017):
        items=models(yr);lo=str(yr)+'-01-01';hi=str(yr+1)+'-01-01'
        d=archived.load_partition('2013-01-01',lo,True,stride=1,max_rows=10**12)
        mu,sd=archived.scaler(features(d,store,aux))
        key=hashlib.sha256(d['t'].tobytes()+d['sid'].tobytes()).hexdigest()
        last=int(d['end'].max());assert key==get(ARC/'independent_gpu_audit.json')['folds'][str(yr)]['train_key_sha256'];assert (d['t']<d['end']).all() and np.isfinite(d['y']).all()
        for _,ck,_ in items:
            r=ck['audit'];assert key==r['train_key_sha256'] and r['train_rows']==len(d['t'])
            assert last==r['max_train_label_end']<start(lo) and r['cutoff']==lo
            np.testing.assert_array_equal(mu,ck['scaler']['mean']);np.testing.assert_array_equal(sd,ck['scaler']['std'])
        proof=dict(rows=len(d['t']),keys=key,last=last,weights=PINS[yr],error=[],refs=[]);del d;gc.collect()
        v=archived.load_partition(lo,hi);k=v['t']*64+v['sid']
        assert hashlib.sha256(v['t'].tobytes()+v['sid'].tobytes()).hexdigest()==get(ARC/'independent_gpu_audit.json')['folds'][str(yr)]['validation_key_sha256'];assert len(k)==r['validation_rows'] and k.min()//64>=start(lo) and k.max()//64<start(hi)
        x=features(v,store,aux);a=predict(items,x,v['close_valid'])
        for j,(_,ck,f) in enumerate(items):
            err=float(np.max(abs(a[:,j]-np.load(f))));assert err<1.e-7,err
            proof['error'].append(err);proof['refs'].append(sha(f))
        np.testing.assert_allclose(a[:5507],predict(items,x[:5507],v['close_valid'][:5507]),atol=1.e-7,rtol=1.e-5)
        o=k.argsort();a=a[o];k=k[o];assert (np.diff(k)>0).all()
        for mo in np.arange(np.datetime64(lo[:7]),np.datetime64(hi[:7])):
            m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64]);f=HIST/(m+'.npz')
            if not f.exists():save(f,k=k[i:j],signal=a[i:j])
            with np.load(f) as data:
                np.testing.assert_array_equal(data['k'],k[i:j]);np.testing.assert_array_equal(data['signal'],a[i:j])
            files[m]=sha(f)
        print('reconstructed',yr,len(k),proof['error']);proofs[str(yr)]=proof;total+=len(k)
        del x,v,a;gc.collect()
    assert total==6214577 and len(files)==24
    lock(ROOT/'sameactivity_archive.json',dict(code=sha(Path(__file__)),prior=sha(ROOT/'triple_archive.json'),years=proofs,files=files,rows=total))
if __name__=='__main__':main()


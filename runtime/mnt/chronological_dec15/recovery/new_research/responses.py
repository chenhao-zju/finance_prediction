"""Read-only predictions and grouped feature occlusions of historical 37-input networks."""
from signals import *
import torch.nn as nn
FROZEN=Path('/tmp/value_networks')
GROUPS=[list(range(a,b)) for a,b in [(0,8),(8,15),(15,18),(18,30),(30,37)]]
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(37,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1))
def restore_net(m,seed):
    if m<'2018-01':
        tag='futures_context_ablation_v1/y'+m[:4]
        fn='base_s%d_e12'%seed
        f=Path('/mnt/models')/tag/(fn+'.pt')
        rec=get(Path('/mnt/logs')/tag/(fn+'.json'))
        assert sha(f)==rec['checkpoint_sha256']
        v=torch.load(f,map_location='cpu');last=v['audit']['max_train_label_end']
        assert v['audit']==get(Path('/mnt/logs')/tag/'data_audit.json')
        assert last<start(m[:4]+'-01')
        np.testing.assert_array_equal(v['feature_indices'],np.arange(37))
    else:
        tag=min(m,'2021-02')
        f=Path('/mnt/models/futures_monthly_selected_v1')/tag/('base_s%d_e12.pt'%seed)
        rec=get(ROOT/'selection_links.json')['weights'][str(f)]
        assert sha(f)==rec['model'] and rec['month']==tag
        v=torch.load(f,map_location='cpu');last=rec['end']
        assert last<start(tag) and v['plan']['train_end']==tag+'-01' and v['epoch']==12
    assert last<start(m) and v['kind']=='base' and v['seed']==seed
    net=Net();net.load_state_dict(v['state']);net.cuda().eval()
    return net,v['scaler'],dict(file=str(f),sha=sha(f),last=int(last))
@torch.no_grad()
def emit(m,x):
    signals=[];evidence=[]
    for seed in [17,29]:
        net,sc,info=restore_net(m,seed)
        evidence.append(info)
        v=np.nan_to_num((x-sc['mean'][:37])/sc['std'][:37],nan=0,posinf=8,neginf=-8).clip(-8,8).astype('f4')
        parts=[]
        for j in range(0,len(v),32768):
            h=torch.as_tensor(v[j:j+32768],device='cuda')
            p=net.layers(h);cols=[p]
            for g in GROUPS:
                mask=h.clone();mask[:,g]=0.
                cols.append(p-net.layers(mask))
            parts.append((torch.cat(cols,dim=1)/1000).cpu().numpy())
        signals.append(np.concatenate(parts))
    res=np.column_stack(((signals[0]+signals[1])/2,(signals[0]-signals[1])/2))
    assert np.isfinite(res).all()
    return res,evidence
def create(cache,out,rawbody=None):
    cat=get(cache/'catalog.json')
    blocks=[]
    for i,name in enumerate(cat['names']):
        if rawbody is None:
            src=Path('/mnt/datasets/futures_cache')/name
            meta=get(src/'meta.json');assert meta['source_sha256']==cat['raw'][name]['sha']
            t=np.load(src/'t.npy');lo,hi=t.searchsorted([start('2016-01'),start('2021-02-03')])
            k=t[lo:hi]*64+i;x=np.load(src/'x.npy',mmap_mode='r')[lo:hi].copy()
            f=Path('/tmp/dec15_raw_only')/(name+'.npz')
            if f.exists():
                with np.load(f) as z:
                    mask=k>=start('2018-01')*64
                    np.testing.assert_array_equal(k[mask],z['k'])
                    rebuilt=z['x']
                    np.testing.assert_allclose(x[mask],rebuilt,rtol=2.e-6,atol=1.e-8,equal_nan=True)
                    # Issue from the raw-bar rebuild, identical to the deployment pipeline.
                    x[mask]=rebuilt
        else:
            f=rawbody/(name+'.npz')
            if not f.exists():continue
            with np.load(f) as z:k=z['k'];x=z['x']
            assert get(rawbody/'bars.json')['files'][name]['sha']==cat['raw'][name]['sha']
        blocks.append((k,x))
        print('input',name,len(k),flush=True)
    k,x=map(np.concatenate,zip(*blocks));del blocks
    order=k.argsort();k=k[order];x=x[order]
    assert np.all(np.diff(k)>0) and x.shape==(len(k),37)
    out.mkdir(exist_ok=False);manifest={}
    for m,info in cat['files'].items():
        a,b=k.searchsorted([start(m)*64,start(str(np.datetime64(m,'M')+1))*64])
        if a==b:continue
        with np.load(cache/(m+'.npz')) as z:np.testing.assert_array_equal(k[a:b],z['k'][-(b-a):])
        p,evidence=emit(m,x[a:b])
        digest=save(out/(m+'.npz'),key=k[a:b],signals=p)
        manifest[m]=dict(sha=digest,models=evidence,rows=int(b-a))
        print('frozen',m,b-a,flush=True)
    lock(out/'manifest.json',dict(script=sha(Path(__file__)),inputs=sha(cache/'catalog.json'),
            selection=sha(ROOT/'selection_links.json'),files=manifest))
if __name__=='__main__':create(CACHE,FROZEN)


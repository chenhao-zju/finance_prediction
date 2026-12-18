"""Read-only matched GRU/MLP. Replay the actual pre-2018 validation arrays before any use."""
from tape import *
import torch,torch.nn as nn
from signals import save,restore
from horizons import CACHE
PROJECT=Path('/mnt/codes/futures_project')
sys.path.insert(0,str(PROJECT))
import train as archived
DEPTHS=(1,4,12,32)
DEST=Path('/tmp/dec15_memory_pretest')
def digest(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(37,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,x):
        return self.head(self.gru(x)[1][-1]).squeeze(-1)
def models(year):
    assert year in (2016,2017)
    folder='futures_sequence_'+('2016' if year==2016 else 'v4')
    src=Path('/mnt/models')/folder;log=Path('/mnt/logs')/folder
    a=get(log/'input_provenance.json');spec=get(log/'predeclared_plan.json')
    assert spec['train_end_exclusive']==str(year)+'-01-01' and spec['validation_end_exclusive']==str(year+1)+'-01-01'
    assert spec['sequence_length']==32 and spec['train_max_rows']==2000000 and spec['epochs']==8
    assert a['max_train_label_end']<a['train_cutoff']==start(str(year)+'-01')
    assert a['train_rows']==2000000 and a['symbols']==get(CACHE/'catalog.json')['names']
    fingerprint=sha(log/'input_provenance.json')
    objects=[];files={}
    for name,net in [('matched_mlp',archived.Net(37,128,2,False)),('gru32',History())]:
        f=src/(name+'.pt');q=torch.load(f,map_location='cpu')
        assert q['provenance_sha256']==fingerprint and q['plan']==spec
        assert q['experiment']['name']==name and q['experiment'] in get(log/'results.json')
        assert all(digest(q[n])==a['scaler'][n] for n in ('mean','std'))
        net.load_state_dict(q['state']);net.eval().requires_grad_(False)
        assert all(torch.isfinite(v).all() for v in net.parameters())
        objects.append(net.cuda());files[str(f)]=sha(f)
    return dict(net=objects,mean=q['mean'],std=q['std'],source=src,audit=a,
                proof=dict(weights=files,train=a['training_arrays'],last=a['max_train_label_end'],rows=a['train_rows'],provenance=fingerprint))
def segments(t,sid):
    night=(t%1440>=1080)|(t%1440<480)
    phase=np.where(night,((t-720)//1440)*2+1,(t//1440)*2)
    return np.maximum.accumulate(np.where(np.r_[True,(np.diff(phase)!=0)|(np.diff(sid)!=0)],np.arange(len(t)),0))
@torch.no_grad()
def forward(net,x,left,close_valid):
    mlp,gru=net['net'];out=[]
    assert x.shape==(len(left),37) and len(left)==len(close_valid)
    v=torch.as_tensor(archived.normalize(x,net['mean'],net['std']),device='cuda')
    offsets=torch.arange(31,-1,-1,device='cuda')
    for i in range(0,len(x),4096):
        j=min(i+4096,len(x))
        ix=torch.arange(i,j,device='cuda')[:,None]-offsets
        pad=ix<torch.as_tensor(left[i:j],device='cuda')[:,None]
        w=v[ix.clamp(min=0)];w[pad]=0.
        y=[mlp.layers(v[i:j]).flatten()]
        for length in DEPTHS:
            if length==32:z=w
            else:z=w.clone();z[:,:32-length]=0.
            y.append(gru(z))
        out.append(torch.stack(y,1).cpu().numpy()/1000)
    pred=np.concatenate(out);pred[~close_valid]=0
    assert np.isfinite(pred).all()
    return pred
def execute():
    catalog=get(CACHE/'catalog.json')
    proof={};files={}
    DEST.mkdir(exist_ok=True)
    for year in [2016,2017]:
        net=models(year);a=net['audit'];lo=str(year)+'-01-01';hi=str(year+1)+'-01-01'
        for name in a['symbols']:
            folder=archived.CACHE/name
            assert sha(folder/'meta.json')==a['cache_meta'][name]
            assert get(folder/'meta.json')['source_sha256']==catalog['raw'][name]['sha']
        tr=archived.load_partition('2013-01-01',lo,True,stride=1,max_rows=2000000)
        assert all(digest(tr[n])==h for n,h in a['training_arrays'].items())
        assert tr['end'].max()==a['max_train_label_end'] and (tr['t']<tr['end']).all()
        assert all(digest(v)==a['scaler'][key] for key,v in zip(('mean','std'),archived.scaler(tr['x'])))
        del tr
        print('verified training',year,a['train_rows'],a['max_train_label_end'],flush=True)
        va=archived.load_partition(lo,hi);t=va['t'];sid=va['sid'];k=t*64+sid
        assert len(t)==a['validation_rows'] and all(digest(va[n])==h for n,h in a['validation_order'].items())
        assert t.max()<start(hi) and t.min()>=start(lo)
        left=segments(t,sid)
        for j,name in enumerate(a['symbols']):
            ix=np.flatnonzero(sid==j)
            if not len(ix):continue
            old=np.load(archived.CACHE/name/'block.npy',mmap_mode='r')
            ids=va['offset'][ix]
            assert ids[0]==0 or old[ids[0]-1]!=old[ids[0]]
            np.testing.assert_array_equal(np.flatnonzero(left[ix]==ix),np.flatnonzero(np.r_[True,np.diff(old[ids])!=0]))
        p=forward(net,va['x'],left,va['close_valid']);errors=[]
        for col,family in [(0,'matched_mlp'),(-1,'gru32')]:
            ref=np.load(net['source']/(family+'_validation.npy'))
            assert len(ref)==len(t)
            err=float(np.max(np.abs(ref-p[:,col])))
            print('prediction',year,family,len(t),err,flush=True)
            assert err<1.e-7
            errors.append(dict(digest=digest(ref),maximum=err))
        order=np.argsort(k);k=k[order];p=p[order]
        assert (np.diff(k)>0).all()
        for mo in np.arange(np.datetime64(lo,'M'),np.datetime64(hi,'M')):
            m=str(mo);i,j=k.searchsorted([start(m)*64,start(str(mo+1))*64])
            dest=DEST/(m+'.npz')
            if dest.exists():
                q=restore(dest);np.testing.assert_array_equal(q['k'],k[i:j]);np.testing.assert_array_equal(q['x'],p[i:j]);files[m]=sha(dest)
            else:files[m]=save(dest,k=k[i:j],x=p[i:j])
        proof[str(year)]=dict(**net['proof'],errors=errors,all_rows=len(t))
    lock(ROOT/'memory_archive.json',dict(code=sha(Path(__file__)),train=sha(PROJECT/'train.py'),transform=sha(PROJECT/'prepare.py'),years=proof,files=files))
if __name__=='__main__':execute()


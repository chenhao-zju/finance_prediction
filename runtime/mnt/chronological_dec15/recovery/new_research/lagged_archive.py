"""Verify market-wide delayed responses against all archived pre-test input and prediction rows."""
from previous_session import *
LAG=Path('/tmp/dec15_lagged_archive')
ORIG=Path('/mnt/datasets/futures_peer_context_full_v1')
FAMILIES=['24','36','expanding','no_count']
def models():
    evidence={};nets=[]
    for name,seed in product(FAMILIES,[17,29]):
        root=('futures_recent_windows_v1/window'+name if name in ('24','36') else 'futures_context_ablation_v1')+'/y2017'
        kind='peer_no_count' if name=='no_count' else 'peer_delay1'
        tag=kind+'_s%d_e12'%seed
        src=Path('/mnt/logs')/root;f=Path('/mnt/models')/root/(tag+'.pt')
        assert sha(f)==get(src/(tag+'.json'))['checkpoint_sha256']
        q=torch.load(f,map_location='cpu');r=get(src/'data_audit.json')
        assert q['audit']==r and q['kind']==kind and q['seed']==seed and q['year']==2017
        assert r['cutoff']=='2017-01-01' and r['max_train_label_end']<start('2017-01')
        eligible=get(ROOT/'span/weight_audit.json')['training']
        if name in ('24','36'):
            z=next(t for t in eligible if t['span']==int(name) and t['year']==2017)
            assert z['latest']==r['max_train_label_end'] and z['keys']==r['train_key_sha256'] and z['rows']==r['train_rows']
        else:
            existing=get(ROOT/'previous_audit.json')['models']
            assert all(t['train']==r['train_key_sha256'] and t['cut']==r['max_train_label_end'] for t in existing.values())
        ci=[i for i in range(46) if name!='no_count' or i not in (39,42,45)]
        np.testing.assert_array_equal(ci,q['feature_indices'])
        net=Net();net.layers[0]=nn.Linear(len(ci),128);net.load_state_dict(q['state'])
        nets.append((net.eval().requires_grad_(False).cuda(),ci,q['scaler']))
        evidence[str(f)]=dict(sha=sha(f),training=r['train_key_sha256'],last=r['max_train_label_end'],columns=ci)
    return nets,evidence
def context(k,x):
    assert (np.diff(k)>0).all()
    stamps,idx=np.unique(k//64,return_inverse=True)
    a=np.empty((len(k),9),'f4')
    for j in range(3):
        z=x[:,j].astype(float);ok=np.isfinite(z);z[~ok]=0.
        n=np.bincount(idx,weights=ok)[idx]-ok
        u=np.bincount(idx,weights=z)[idx]-z
        v=np.maximum(np.bincount(idx,weights=z*z)[idx]-z*z,0.)
        a[:,3*j]=np.where(n>0,u/n.clip(1),np.nan)
        a[:,3*j+1]=np.where(n>0,np.sqrt(v/n.clip(1)),np.nan)
        a[:,3*j+2]=np.log1p(n)
    return a
def lag(k,ctx):
    p=k.searchsorted(k-64);ok=k[p]==k-64
    a=ctx[p].copy();a[~ok]=np.nan
    assert (k[p[ok]]//64<k[ok]//64).all()
    return a
@torch.no_grad()
def apply(nets,x):
    vals=[]
    for net,ix,sc in nets:
        z=np.nan_to_num((x-sc['mean'])/sc['std'],nan=0.,posinf=8,neginf=-8).clip(-8,8).astype('f4')[:,ix]
        vals.append(np.concatenate([(net.layers(torch.as_tensor(z[i:i+16384].copy(),device='cuda'))[:,0]/1000).cpu().numpy() for i in range(0,len(z),16384)]))
    y=np.column_stack(vals);assert np.isfinite(y).all()
    return y
def run():
    nets,weights=models();cat,_=verify_cache(CACHE);names=cat['names']
    blocks=[];history=[];mask=[];sub=[];expected=[]
    for name in sorted(names):
        s=SCACHE/name;meta=get(s/'meta.json');assert meta['source_sha256']==cat['raw'][name]['sha']
        cols=[meta['features'].index('ret_'+str(n)) for n in [1,5,30]];assert cols==[0,2,5]
        t=np.load(s/'t.npy',mmap_mode='r');l,r=t.searchsorted([start('2017-01'),start('2018-01')])
        x=np.load(s/'x.npy',mmap_mode='r')
        blocks.append((t[:r]*64+names.index(name),x[:r,cols]))
        expected.append(np.load(ORIG/name/'context.npy',mmap_mode='r')[:r])
        history.append(x[l:r]);mask.append(np.load(s/'close_valid.npy',mmap_mode='r')[l:r])
    k,x=map(np.concatenate,zip(*blocks));ix=k.argsort();k=k[ix];x=x[ix]
    assert k[-1]//64<start('2018-01')
    ctx=context(k,x);ref=np.concatenate(expected)[ix]
    np.testing.assert_allclose(ctx,ref,equal_nan=True,atol=1.e-9,rtol=2.e-6)
    prev=lag(k,ctx);n=int((k//64).searchsorted(k[len(k)//2]//64,side='right'))
    np.testing.assert_array_equal(prev[:n],lag(k[:n],context(k[:n],x[:n])))
    use=k>=start('2017-01')*64;keys=k[use];order=(keys%64).argsort(kind='stable')
    assert names==sorted(names) and len(keys)==3133153
    feats=np.column_stack([np.concatenate(history),prev[use][order]])
    y=apply(nets,feats);valid=np.concatenate(mask);diff=[]
    for j,f in enumerate(weights):
        base=np.load(f.replace('.pt','_validation.npy'));err=np.max(abs(base-np.where(valid,y[:,j],0.)))
        assert err<2.e-8,err
        diff.append(float(err))
    p=np.empty_like(y);p[order]=y
    LAG.mkdir();files={}
    for mo in np.arange(np.datetime64('2017-01'),np.datetime64('2018-01')):
        m=str(mo);i,j=keys.searchsorted([start(m)*64,start(str(mo+1))*64])
        np.testing.assert_array_equal(keys[i:j],load_month(CACHE,m)['k'])
        files[m]=save(LAG/(m+'.npz'),key=keys[i:j],p=p[i:j])
    lock(ROOT/'lagged_evidence.json',dict(script=sha(Path(__file__)),weights=weights,errors=diff,rows=len(keys),history=len(k),
        prefix=n,files=files,span=sha(ROOT/'span/weight_audit.json'),session=sha(ROOT/'previous_audit.json')))
    print('verified',len(k),len(keys),max(diff),flush=True)
if __name__=='__main__':run()

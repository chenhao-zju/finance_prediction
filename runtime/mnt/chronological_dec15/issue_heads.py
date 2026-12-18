"""Deploy verified quarterly networks and monthly trees. No target is accepted by predict()."""
from bars import ROOT,sha,Path,np,json,argparse
from frozen_infer import torch,full,clock_head,path_head,load,receipt,metadata,device
from catboost import CatBoostRegressor
TREE=Path('/mnt/models/futures_monthly_tree_blend_v1')
def verify():
    known=json.loads((ROOT/'weights.json').read_text())['checkpoints']
    known.update(json.loads((ROOT/'peer_weights.json').read_text()))
    manifest={}
    for file,item in known.items():
        tag=Path(file).name[:7]
        assert item['last']<item['cutoff']<int(np.datetime64(tag,'m').astype(int))
        assert sha(file)==item['sha256']
        manifest[file]=item
    assert len(manifest)==143
    for m in np.arange(np.datetime64('2018-01'),np.datetime64('2021-03')):
        folder=TREE/str(m)
        info=json.loads((folder/'fit.json').read_text())
        last=info['training']['max_label_end']
        assert last<int(m.astype('datetime64[m]').astype(int))
        file=folder/'tree.cbm'
        assert sha(file)==info['sha256']
        manifest[str(file)]=dict(last=last,sha256=info['sha256'])
    return manifest
@torch.no_grad()
def neural(month,keys,design,scale,boards):
    left,right=0,len(keys)
    width=(design.shape[1]-2)*2
    out=np.empty((len(keys),26),'f4')
    nets = []
    for num, passes in [(525,1),(525,2),(527,3),(527,4),(532,1),(532,2),(534,3),(534,4)]:
        state = load(num,month,passes)
        if not nets:
            mean,std,center = [state[key] for key in ('standard_mean','standard_width','center')]
        for key,value in zip(('standard_mean','standard_width','center'),(mean,std,center)):
            np.testing.assert_array_equal(state[key],value)
        if num < 532:
            net = full.patch.PatchNet(width)
            net.readout[-1] = torch.nn.Linear(net.readout[-1].in_features,clock_head.BINS+1)
        else:
            net = clock_head.FrozenMixer(width)
        net.load_state_dict(state['model'])
        nets.append(net.eval().to(device))
    hidden_size = nets[-1].readout[-1].in_features
    adapters = []
    for num in (539,548):
        checkpoint = load(num,month,'adapters')
        assert checkpoint['base_sha256'] == metadata[534]['checkpoints'][month+'_4.pt']
        np.testing.assert_array_equal(checkpoint['center'],center)
        for params in checkpoint['arms']:
            adapter = clock_head.ResidualExperts(hidden_size) if num==539 else path_head.PathAdapter(hidden_size,boards.shape[1])
            adapter.load_state_dict(params)
            adapters.append(adapter.eval().to(device))
    centers = torch.as_tensor(center,device=device,dtype=torch.float32)
    for offset in range(left,right,16384):
        row = slice(offset,min(right,offset+16384))
        batch = clock_head.inputs(design[row],boards[row].copy(),keys[row]%64,mean,std,device)
        token = clock_head.torch_clock(clock_head.clock_group(keys[row]),device)
        logits = [net(*batch).reshape(-1,clock_head.BINS+1) for net in nets[:-1]]
        hidden,base = nets[-1].hidden(*batch)
        logits.append(base)
        for adapter,context in zip(adapters,[torch.zeros_like(token),token,*([batch[-1]]*3)]):
            logits.append(base+adapter(hidden,context)[:,:clock_head.BINS+1])
        out[row] = scale[row,None]*np.column_stack([clock_head.decode(value,centers)[:,:2] for value in logits])

    assert np.isfinite(out).all()
    return out
def make(work):
    config=json.loads((work/'bars.json').read_text())
    manifest=verify()
    names=config['symbols']
    stamps=[]
    for name in names:
        if name in config['files']:
            with np.load(work/(name+'.npz')) as f:stamps.append(f['k'])
    keys=np.concatenate(stamps)
    order=np.argsort(keys,kind='stable')
    reverse=np.empty_like(order);reverse[order]=np.arange(len(keys))
    keys=keys[order]
    assert (np.diff(keys)>0).all()
    arrays={}
    for name,loc in zip([x for x in names if x in config['files']],np.split(reverse,np.cumsum(list(map(len,stamps)))[:-1])):
        with np.load(work/(name+'.npz')) as f:
            for k in ['close','x','design','scale','boards']:
                v=f[k]
                if k not in arrays:arrays[k]=np.empty((len(keys),*v.shape[1:]),v.dtype)
                arrays[k][loc]=v
    t=keys//64
    dates=t.astype('datetime64[m]').astype('datetime64[M]')
    results={}
    for m in np.unique(dates):
        tag=str(m)
        lo,hi=dates.searchsorted([m,m+1])
        rows=slice(lo,hi)
        assert tag>='2018-01'
        q=max(v for v in metadata[534]['folds'] if v<=tag and v<='2021-01')
        tree_tag=min('2021-02',tag)
        treefile=TREE/tree_tag/'tree.cbm'
        cutoff=int(m.astype('datetime64[m]').astype(int))
        receipt.clear()
        nets=neural(q,keys[rows],arrays['design'][rows],arrays['scale'][rows],arrays['boards'][rows])
        assert len(receipt)==10
        for path,record in receipt.items():
            assert record==manifest[path] and record['last']<cutoff
        tree=CatBoostRegressor()
        tree.load_model(str(treefile))
        features=arrays['x'][rows]
        tree_pred=(tree.predict(np.where(np.isfinite(features),features,np.nan),thread_count=3)/1000).astype('f4')
        assert np.isfinite(tree_pred).all()
        live=[*receipt,str(treefile)]
        last=max(manifest[path]['last'] for path in live)
        assert last<cutoff
        file=work/(tag+'.npz')
        # Keep the frozen distribution, multiscale, clock and path heads, exclude the scrambled control.
        np.savez(file,key=keys[rows],close=arrays['close'][rows],pred=np.column_stack((nets[:,:24],tree_pred)))
        results[tag]=dict(latest=last,quarter=q,tree=tree_tag,sha=sha(file),rows=int(hi-lo),models=live)
        print('issued',tag,hi-lo,flush=True)
    (work/'heads.json').write_text(json.dumps(dict(files=results,weights=manifest,symbols=names),sort_keys=True))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--work',type=Path,required=True)
    make(a.parse_args().work)

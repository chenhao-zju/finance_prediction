import json
import numpy as np
import torch
from prepare_clock import work, logs, full, digest
import train_path_adapter as path_head
import train_clock_heads as clock_head

device = 'cuda'
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
folders = {num:next(logs.glob('futures_p%d_*' % num)) for num in (525,527,532,534,539,548)}
metadata = {num:json.loads((folder/'results.json').read_text()) for num,folder in folders.items()}
names = ['distribution1','distribution2','distribution3','distribution4','mixed1','mixed2','mixed3','mixed4',
         'control','clock','direct','shape','scrambled']
columns = [name+'_'+variant for name in names for variant in ['point','mean']]
receipt = {}


def load(num, month, suffix):
    path = folders[num]/'pass_checkpoints'/(month+'_'+str(suffix)+'.pt')
    record = metadata[num]
    fold = record['folds'][month]
    assert fold['last'] < fold['cutoff'] < int(np.datetime64(month,'m').astype(int))
    checksum = digest(path)
    assert checksum == record['checkpoints'][path.name]
    receipt[str(path)] = dict(sha256=checksum,last=fold['last'],cutoff=fold['cutoff'])
    check = torch.load(path,map_location='cpu',weights_only=False)
    assert check['month'] == month
    return check


@torch.no_grad()
def run():
    assert (work/'inputs.json').exists()
    keys, design, scale, boards = [np.load(work/(name+'.npy'),mmap_mode='r') for name in ('key','design','scale','boards')]
    out = np.lib.format.open_memmap(work/'frozen.npy',mode='w+',dtype='f4',shape=(len(keys),len(columns)))
    width = (design.shape[1]-2)*2
    for month in sorted(metadata[534]['folds']):
        start = np.datetime64(month,'M')
        left,right = keys.searchsorted(np.asarray([start,start+3]).astype('datetime64[m]').astype('i8')*64)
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
        assert np.isfinite(out[left:right]).all()
        print(month,left,right,flush=True)
    out.flush()
    assert len(receipt)==130 and right==len(keys)
    (work/'weights.json').write_text(json.dumps(dict(columns=columns,checkpoints=receipt),indent=2))


if __name__=='__main__':
    run()

"""Compare concurrent and projected multi-horizon auxiliary gradients."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

import export_library_union as bank
from replay_daily_peers import incumbent
from replay_joint import module_at, read
from replay_joint_position import P304
from replay_joint_recent import save
from replay_latent_price import sha
from replay_overlap_projection import COLUMNS, overlap_weights
from replay_projection_loss import anchor_data, projection

SEEDS = (409,5409)
EPOCHS = 5
AUXILIARY_WEIGHT = .35
ARMS = ('primary','ordinary_path','projected_shuffled_path','projected_path')
HEADS = 5


class PathModel(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.instrument = nn.Embedding(64,8)
        self.stem = nn.Sequential(nn.Linear(width+8,96),nn.LayerNorm(96),nn.GELU(),
                                  nn.Linear(96,64),nn.LayerNorm(64),nn.GELU())
        self.primary = nn.Linear(64,1)
        self.auxiliary = nn.Linear(64,HEADS)
        nn.init.zeros_(self.primary.weight)
        nn.init.zeros_(self.primary.bias)
        nn.init.zeros_(self.auxiliary.weight)
        nn.init.zeros_(self.auxiliary.bias)

    def encode(self,x,product):
        return self.stem(torch.cat((x,self.instrument(product)),dim=1))


def auxiliary_targets(segments,main,scale,weight,project,permutation):
    # Shape contrasts with no dependence on the final label in inference.
    normalized = (segments/scale[:,None]).clip(-3.,3.)
    contrasts = normalized[:,:HEADS]-normalized[:,[HEADS]]
    raw = contrasts[permutation]
    raw = raw-np.column_stack([project(col) for col in raw.T])
    energy = (weight*main)@main
    assert energy>0.
    residual = raw-np.outer(main,((weight*main)@raw)/energy)
    cov = residual.T@(weight[:,None]*residual)
    eig,vec = np.linalg.eigh(cov)
    assert eig.min()>1.e-10
    white = (vec*np.sqrt(energy/eig))@vec.T
    result = residual@white
    np.testing.assert_allclose((weight*main)@result,0.,atol=2.e-11*energy)
    np.testing.assert_allclose(result.T@(weight[:,None]*result),np.eye(HEADS)*energy,atol=2.e-11*energy)
    return result.astype(np.float32)


def reorder(tags):
    order = np.argsort(tags,kind='stable')
    splits = np.flatnonzero(np.diff(tags[order]))+1
    rng = np.random.default_rng(SEEDS[0])
    result = np.arange(len(tags))
    for rows in np.split(order,splits):
        result[rows] = rng.permutation(rows)
    np.testing.assert_array_equal(tags,tags[result])
    return result


def projection_coefficient(dot,primary_norm):
    return dot.clamp_max(0.)/primary_norm.clamp_min(1.e-15)


def verify():
    first = torch.tensor([1.,2.])
    for extra in (torch.tensor([-3.,1.]),torch.tensor([1.,1.]),torch.zeros(2)):
        dot = first@extra
        adjusted = extra-projection_coefficient(dot,first@first)*first
        assert first@adjusted >= -1.e-6
        if dot>=0.:
            torch.testing.assert_close(adjusted,extra)
    sample = np.random.default_rng(409).normal(size=(155,6))
    tag = np.arange(len(sample))%6
    y = sample.sum(axis=1)
    values = auxiliary_targets(sample,y,np.ones(len(y)),np.ones(len(y)),
                               lambda c:np.zeros_like(c),reorder(tag))
    assert values.shape==(len(y),HEADS)


def collect(raw,keys,y,end,symbols,recipe):
    ids = keys%64
    own = np.empty((len(keys),len(COLUMNS)),np.float32)
    risk = np.empty(len(keys),np.float32)
    indices = np.empty(len(keys),np.int32)
    segments = np.empty((len(keys),6),np.float32)
    inputs = []
    for i,symbol in enumerate(symbols):
        path = raw/(symbol+'.csv')
        f = pd.read_csv(path,usecols=['Time',*recipe.FIELDS])
        opts = {'format':'mixed'} if int(pd.__version__.split('.')[0])>=2 else {}
        clock = pd.to_datetime(f.Time,**opts).to_numpy(dtype='datetime64[m]').view(np.int64)
        bars = [f[k].to_numpy(np.float64) for k in recipe.FIELDS]
        use = np.flatnonzero(ids==i)
        at = clock.searchsorted(keys[use]//64)
        np.testing.assert_array_equal(clock[at],keys[use]//64)
        np.testing.assert_array_equal(clock[at+30],end[use])
        p = bars[3]
        returns = p[at[:,None]+np.arange(0,31,5)]/p[at,None]-1.
        np.testing.assert_array_equal(returns[:,-1].astype(y.dtype),y[use])
        segment = np.diff(returns,axis=1)
        np.testing.assert_allclose(segment.sum(axis=1),returns[:,-1],atol=2.e-16,rtol=0.)
        x,s = recipe.features(clock,bars,at)
        own[use],risk[use],indices[use],segments[use] = x[:,COLUMNS],s,at,segment
        if i<2:
            cut = clock.searchsorted(int(np.datetime64('2019-01','m').astype(np.int64)))
            keep = at<cut
            check,sig = recipe.features(clock[:cut],[b[:cut] for b in bars],at[keep])
            np.testing.assert_array_equal(check[:,COLUMNS],own[use[keep]])
            np.testing.assert_array_equal(sig.astype(risk.dtype),risk[use[keep]])
        inputs.append(str(path))
        print('PATH GRADIENT INPUT',symbol,len(use),flush=True)
    return own,risk,indices,segments,sorted(inputs)


def features(own,context,rows,center,scale):
    part = (own[rows]-center)/scale
    present = np.isfinite(part)
    return np.column_stack((np.where(present,part,0.).clip(-8.,8.),present,context[rows])).astype(np.float32)


def train_one(x,product,target,auxiliary,weight,arm,seed,device):
    torch.manual_seed(seed)
    model = PathModel(x.shape[1]).to(device)
    tensors = tuple(torch.as_tensor(t,device=device) for t in (x,product,target,auxiliary,weight))
    shared = tuple(model.instrument.parameters())+tuple(model.stem.parameters())
    main_head = tuple(model.primary.parameters())
    aux_head = tuple(model.auxiliary.parameters())
    optimizer = torch.optim.SGD(model.parameters(),lr=.035,weight_decay=1.e-4)
    rng = np.random.default_rng(seed)
    summary = torch.zeros(3,device=device)
    for epoch in range(EPOCHS):
        partition = rng.permutation(len(x))
        for begin in range(0,len(x),1024):
            row = torch.as_tensor(partition[begin:begin+1024],device=device)
            f,product_id,y,forced,w = (v[row] for v in tensors)
            hidden = model.encode(f,product_id)
            a = ((model.primary(hidden).squeeze(1)-y).square()*w).sum()/w.sum()
            optimizer.zero_grad(set_to_none=True)
            if arm==0:
                a.backward()
            else:
                b = AUXILIARY_WEIGHT*((model.auxiliary(hidden)-forced).square().mean(dim=1)*w).sum()/w.sum()
                ga = torch.autograd.grad(a,shared+main_head,retain_graph=True)
                gb = torch.autograd.grad(b,shared+aux_head)
                dot = sum((l*r).sum() for l,r in zip(ga[:len(shared)],gb[:len(shared)]))
                norm = sum(l.square().sum() for l in ga[:len(shared)])
                coef = projection_coefficient(dot,norm) if arm>=2 else torch.zeros_like(dot)
                for parameter,g1,g2 in zip(shared,ga,gb):
                    parameter.grad = g1+g2-coef*g1
                for parameter,value in zip(main_head,ga[len(shared):]):
                    parameter.grad = value
                for parameter,value in zip(aux_head,gb[len(shared):]):
                    parameter.grad = value
                summary += torch.stack(((dot<0.).float(),(coef<0.).float(),torch.ones_like(dot)))
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.5)
            optimizer.step()
    return model.eval(),summary.cpu().tolist()


def walk(keys,y,end,state,base,own,risk,index,segments,recipe):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    clock = keys//64
    months = clock.astype('datetime64[m]').astype('datetime64[M]')
    product = keys%64
    season = 2.*np.pi*(clock%1440)/1440.
    group = product*4+state%4
    anchor = base/risk
    context = np.column_stack((np.eye(4)[state%4],np.sin(season),np.cos(season),anchor.clip(-12.,12.))).astype(np.float32)
    sample = (((keys.astype(np.uint64)*np.uint64(0xd6e8feb86659fd93))>>32)%32)==0
    result = np.zeros((len(keys),len(ARMS)))
    folds = {}
    for month in np.unique(months)[6::3]:
        cut = int((month-1).astype('datetime64[m]').astype(np.int64))
        full = np.flatnonzero((months>=month-16)&(months<month-1)&(end<cut))
        rows = full[sample[full]]
        score = np.flatnonzero((months>=month)&(months<month+3))
        slope = (base[rows]@y[rows])/(base[rows]@base[rows])
        assert slope>.05 and len(rows)>15000
        weight = (risk[rows]/np.median(risk[rows])).clip(.5,3.).astype(np.float64)
        weight,_ = overlap_weights(index,product,full,rows,weight,recipe.uniqueness)
        p,_,_ = projection(anchor[rows],group[rows],weight,120)
        raw = ((y[rows]/slope-base[rows])/risk[rows]).clip(-3.,3.)
        target = raw-p(raw)
        bucket = months[rows].astype(np.int64)*256+group[rows]
        shuffled = reorder(bucket)
        actual = auxiliary_targets(segments[rows],target,slope*risk[rows],weight,p,np.arange(len(rows)))
        placebo = auxiliary_targets(segments[rows],target,slope*risk[rows],weight,p,shuffled)
        c = np.nanmedian(own[rows],axis=0)
        s = np.nanstd(own[rows],axis=0)
        c = np.nan_to_num(c,nan=0.)
        s = np.maximum(np.nan_to_num(s,nan=1.),.15)
        prepared = features(own,context,rows,c,s)
        models,counts = [],[]
        for j,aux in enumerate((actual,actual,placebo,actual)):
            variant = [train_one(prepared,product[rows],target.astype(np.float32),aux,
                                 weight.astype(np.float32),j,seed,device) for seed in SEEDS]
            models.append([entry[0] for entry in variant])
            counts.append([entry[1] for entry in variant])
        with torch.no_grad():
            for i in range(0,len(score),65536):
                take = score[i:i+65536]
                current = torch.as_tensor(features(own,context,take,c,s),device=device)
                symbol = torch.as_tensor(product[take],device=device)
                for j,arm in enumerate(models):
                    prediction = sum(model.primary(model.encode(current,symbol)).squeeze(1) for model in arm)/len(arm)
                    result[take,j] = .2*risk[take]*prediction.cpu().numpy()
        folds[str(month)] = dict(cutoff=cut,rows=len(rows),latest=int(end[full].max()),scored=len(score),
             permuted=int((shuffled!=np.arange(len(rows))).sum()),gradient_counts=counts)
        print('PATH GRADIENT FIT',month,len(rows),counts[-1],device.type,flush=True)
    return months,result,folds,device.type


def join(raw,logs,out,dates,pred,path):
    old = read(path)
    binary = path.with_name('library.npz')
    assert sha(binary)==old['library_sha256']
    with np.load(binary,allow_pickle=False) as handle:
        expected = handle['grams']
    schedule = iter(enumerate(old['months']))
    original = bank.summarize
    prior_cols = np.r_[np.arange(25),29]
    output = {}

    def augment(x,group,size):
        i,month = next(schedule)
        d = pred[dates==np.datetime64(month)]
        assert len(x)==len(d) and size==10
        g,count = original(np.column_stack((x[:,:-1],d,x[:,-1])),group,size)
        already = g[:,prior_cols[:,None],prior_cols]
        np.testing.assert_allclose(already,expected[i],atol=3.e-12,rtol=4.e-11)
        output[month] = dict(labels=int(count.sum()),gram=g.sum(axis=0).tolist())
        return already,count

    directory = out/'union_replay'
    directory.mkdir(exist_ok=True)
    bank.summarize = augment
    try:
        bank.main(raw,logs,directory)
    finally:
        bank.summarize = original
    assert next(schedule,None) is None
    return output,old['names']


def main(raw,logs,out):
    verify()
    keys,y,end,state,symbols,_ = anchor_data(logs)
    base,identity,upstream,archive = incumbent(logs,keys,y)
    recipe = module_at('p304_projected_path_gradients',P304)
    own,risk,index,parts,files = collect(raw,keys,y,end,symbols,recipe)
    assert files==archive['inputs']
    months,pred,folds,device = walk(keys,y,end,state,base,own,risk,index,parts,recipe)
    del own,risk,index,parts
    parent = logs/'futures_p407_native_library_transfer_v1'/'results.json'
    proof = read(parent)
    assert proof['key_sha256']==identity and proof['inputs']==files
    result,names = join(raw,logs,out,months,pred,parent)
    save(out/'results.json',dict(monthly=result,names=names[:-1]+list(ARMS)+['target'],inputs=files,
         key_sha256=identity,p386_sha256=upstream,p407_sha256=sha(parent),source_sha256=sha(Path(__file__)),
         seeds=SEEDS,epochs=EPOCHS,device=device,folds=folds))
    print('COMPLETE NATIVE PROJECTED PATH GRADIENTS',len(result),len(keys),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

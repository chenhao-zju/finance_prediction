"""Official low-level TabPack modules: fixed equal ensembles, all-row raw-return MSE."""
import fcntl,hashlib,json,random,time,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/mnt/codes/futures_tabpack_v1')
import smoke_model as lib
ROOT=Path('/mnt/logs/futures_tabpack_quantile_v1')
SOURCE=Path('/mnt/logs/futures_tabpack_supported_v1')
ORIGINAL_DATA=Path('/tmp/futures_tabpack_development_v1')
BASE_CODE=Path('/mnt/codes/futures_tabpack_v1')
DATA=Path('/tmp/futures_tabpack_quantile_v1')
COMPAT=Path('/mnt/logs/futures_tabpack_environment_v1')
METHODS=['plain','cosine']
RATES=[.0003,.001]*4

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def dump(p,value):
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(p)

def metrics(p,y):
    good=np.isfinite(y);a=p[good].astype(np.float64);b=y[good].astype(np.float64);assert np.isfinite(a).all();aa=float(a@a);ay=float(a@b);yy=float(b@b);error=float(np.square(a-b).sum());n=len(b)
    return dict(n=n,ic=ay/(aa*yy)**.5,mse=error/n,r2=1-error/(yy-b.sum()**2/n),aa=aa,ay=ay,yy=yy)

def inputs(year,entry,folder=DATA):
    result={}
    for name,e in entry['files'].items():
        path=folder/str(year)/(name+'.npy');assert sha(path)==e['sha256'];a=np.load(path,mmap_mode='r');assert list(a.shape)==e['shape'] and str(a.dtype)==e['dtype'];result[name]=a
    return result

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def forward(net,x,valid):
    net.eval()
    with torch.no_grad():members=np.concatenate([net(b,None).squeeze(-1).cpu().numpy() for b in x.split(4096)],axis=1)/1000
    members[:,~valid]=0;assert np.isfinite(members).all();return members.mean(0,dtype=np.float64).astype(np.float32),members

def main():
    ROOT.mkdir(exist_ok=True);assert torch.__version__=='2.7.1+cu126'
    manifest=json.loads((ROOT/'data_manifest.json').read_text());audit=json.loads((ROOT/'data_audit.json').read_text());assert audit['passed'] and audit['manifest_sha256']==sha(ROOT/'data_manifest.json')
    for name in ['model_smoke.json','gpu_smoke.json']:assert json.loads((COMPAT/name).read_text())['passed']
    assert json.loads((COMPAT/'model_smoke.json').read_text())['source_sha256']==sha(Path(lib.__file__))
    source_audit=json.loads((SOURCE/'independent_audit.json').read_text());assert source_audit['passed']
    original_manifest=json.loads((SOURCE/'data_manifest.json').read_text());original_result=json.loads((SOURCE/'results.json').read_text())
    upstream=json.loads((BASE_CODE/'upstream.json').read_text())
    for name,digest in upstream['files'].items():assert sha(BASE_CODE/'vendor'/name)==digest
    plan=dict(folds=[2016,2017],methods=METHODS,seed=17,pack_size=8,epochs=[4,8],batch=2048,learning_rates=RATES,weight_decay=.001,per_member_gradient_clip=5,
        model='unmodified official lowlevel TabPack,8independent MLPs,128x2,dropout0,ReLU; plain vs8dimcosine embeddings with scales.01/.1/1/10 eachpairedwithtwo rates',
        loss='sum of per-member mean raw-return*1000 MSE, independent full-row permutation per member; every mature row exactlyonce/member/epoch',
        prediction='fixed equal mean8member raw-return forecasts,float64 arithmetic thenfloat32; currentinvalidClose0; all original observations retained',
        batching='privateCUDA generators913+year+10000*member; same reset for both configurations; different architecture parameter draws, not pure embedding-only attribution',
        control='exactsame original-input TabPackfamily/init/privatebatches/optimizer, plus strongtwo-seedTabM; original2016audited checkpoints reused, original2017frozen-epochcontrol fit underthisnewstudy ifneeded',
        selection='best4/8 per candidate on2016, freeze candidatefamily and both candidate epochs before2017; never per-year winner switching',
        gate='2016 chosenQcandidate gains>=.003 over bothmatched-originalfamily andstrongtwo-seedTabM,and>=nativeglobal8;2017bothgainspositive,meangain>=.003each,nativecheckbothfolds; secondseed beforetargetyears',
        normalization='officialQuantileTransformer1000/normal,train-onlyGaussian1e-5fitnoise; all noninputfiles byteidentical, original-label scoring',
        runtime=torch.__version__,declared_minimum_torch_satisfied=True,runtime_scope='supported2.7.1CUDA12.6; onlyinputnormalization changes withinfamily; train-onlyQnormalfitstatistics independentlyaudited; rawlabels unchanged',
        original_plan_sha256=sha(SOURCE/'plan.json'),original_audit_sha256=sha(SOURCE/'independent_audit.json'),original_data_manifest_sha256=sha(SOURCE/'data_manifest.json'),
        paper_scope='fixedsmall pack task adaptation; not canonical64configuration/on-the-flygreedy ensemble or fullpaperHPO reproduction',
        source_sha256=sha(Path(__file__)),model_library_sha256=sha(Path(lib.__file__)),data_manifest_sha256=sha(ROOT/'data_manifest.json'),data_audit_sha256=sha(ROOT/'data_audit.json'),upstream_manifest_sha256=sha(BASE_CODE/'upstream.json'),cpu_smoke_sha256=sha(COMPAT/'model_smoke.json'),gpu_smoke_sha256=sha(COMPAT/'gpu_smoke.json'))
    if (ROOT/'plan.json').exists():assert json.loads((ROOT/'plan.json').read_text())==plan
    else:dump(ROOT/'plan.json',plan)
    if (ROOT/'completion.json').exists():print('ALREADY_COMPLETED',flush=True);return
    results=json.loads((ROOT/'results.json').read_text()) if (ROOT/'results.json').exists() else {};selection=json.loads((ROOT/'selection.json').read_text()) if (ROOT/'selection.json').exists() else None
    with (ROOT/'run.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with open('/tmp/futures_research_gpu_20261202.lock','a') as gpu:
            print('WAITING_GPU_LOCK',flush=True);fcntl.flock(gpu,fcntl.LOCK_EX);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
            for year in [2016,2017]:
                if year==2017 and not selection['qualified']:break
                entry=manifest['years'][str(year)];a=inputs(year,entry);folder=ROOT/str(year);folder.mkdir(exist_ok=True);results.setdefault(str(year),{})
                raw_info=original_manifest['years'][str(year)]
                for name,e in entry['files'].items():
                    if name not in ['train_x','query_x']:assert e==raw_info['files'][name]
                raw=inputs(year,raw_info,ORIGINAL_DATA);y=torch.tensor(a['train_y']*1000,device='cuda');query_y=a['query_y'];assert torch.isfinite(y).all()
                if year==2016:
                    for tag,e in original_result['2016'].items():
                        ref=dict(e,prediction_path=str(SOURCE/'2016'/(tag+'.npz')),checkpoint_path=str(SOURCE/'2016'/(tag+'.pt')),input_kind='original',reference=True)
                        assert sha(Path(ref['prediction_path']))==ref['sha256'] and sha(Path(ref['checkpoint_path']))==ref['checkpoint_sha256']
                        results['2016']['original_'+tag]=ref
                methods=METHODS if year==2016 else ['original_'+selection['method']]+METHODS
                for method in methods:
                    family=method.removeprefix('original_');kind='original' if method.startswith('original_') else 'quantile';data=raw if kind=='original' else a
                    x=torch.tensor(data['train_x'],device='cuda');vx=torch.tensor(data['query_x'],device='cuda')
                    last=8 if year==2016 else (selection['original_best'][family]['epoch'] if kind=='original' else selection['best'][family]['epoch']);tag=f'{method}_e{last:02d}'
                    if tag in results[str(year)]:
                        assert sha(folder/(tag+'.npz'))==results[str(year)][tag]['sha256'];print('RESUME_FINISHED',year,method,flush=True);del x,vx;continue
                    seed_all(17);net=lib.make_model(family=='cosine').cuda();opt=lib.AdamWPack(net.parameters(),lr=RATES,weight_decay=.001,pack_size=8);generators=[torch.Generator(device='cuda').manual_seed(913+year+10000*i) for i in range(8)];initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in net.state_dict().values())).hexdigest();history=[];first=1;latest=folder/(method+'_latest.pt')
                    if latest.exists():
                        ck=torch.load(latest,map_location='cuda',weights_only=False);assert ck['plan']==plan and ck['initial_sha256']==initial;net.load_state_dict(ck['state']);opt.load_state_dict(ck['optimizer'])
                        for generator,state in zip(generators,ck['generators']):generator.set_state(state.cpu())
                        history=ck['history'];first=ck['epoch']+1;print('RESUME_EPOCH',year,method,first,flush=True)
                    for epoch in range(first,last+1):
                        began=time.monotonic();net.train();total=torch.zeros(8,device='cuda',dtype=torch.float64);visited=0;order=torch.stack([torch.randperm(len(y),generator=g,device='cuda') for g in generators])
                        for left in range(0,len(y),2048):
                            b=order[:,left:left+2048];opt.zero_grad(set_to_none=True);p=net(x[b],None).squeeze(-1);per=(p-y[b]).square().mean(1);assert torch.isfinite(per).all();per.sum().backward();norm=lib.clip_members(net,5.);assert torch.isfinite(norm).all()
                            if epoch==1 and left==0:trace=dict(before={n:p.detach().cpu().clone() for n,p in net.state_dict().items()},grad={n:p.grad.detach().cpu().clone() for n,p in net.named_parameters()},indices=b.cpu(),member_loss=per.detach().cpu(),unclipped_member_norm=norm.cpu())
                            opt.step();total+=per.detach()*b.shape[1];visited+=b.shape[1]
                            if epoch==1 and left==0:
                                trace['after']={n:p.detach().cpu().clone() for n,p in net.state_dict().items()};torch.save(trace,folder/(method+'_first_step.pt'))
                        assert visited==len(y)
                        history.append(dict(epoch=epoch,member_loss=(total/len(y)).cpu().tolist(),visited_rows_per_member=visited,seconds=time.monotonic()-began));print('EPOCH',year,method,history[-1],flush=True);del order
                        ck=dict(state={n:p.detach().cpu() for n,p in net.state_dict().items()},optimizer=opt.state_dict(),generators=[g.get_state() for g in generators],history=list(history),epoch=epoch,initial_sha256=initial,plan=plan,data_entry=entry,input_kind=kind);temp=latest.with_suffix('.pt.tmp');torch.save(ck,temp);temp.replace(latest)
                        if (year==2016 and epoch not in [4,8]) or (year==2017 and epoch!=last):continue
                        if year==2016:
                            counterpart=SOURCE/'2016'/f'{family}_e{epoch:02d}.pt';control_ck=torch.load(counterpart,map_location='cpu',weights_only=False);assert control_ck['initial_sha256']==initial
                            for g,state in zip(generators,control_ck['generators']):assert torch.equal(g.get_state().cpu(),state.cpu())
                        p,members=forward(net,vx,a['query_close_valid']);tag=f'{method}_e{epoch:02d}';path=folder/(tag+'.npz');np.savez_compressed(path,prediction=p,member_prediction=members,timestamp_minute=a['query_t'],symbol_id=a['query_sid'],symbols=np.array(entry['symbols']));cp=folder/(tag+'.pt');torch.save(ck,cp);results[str(year)][tag]=dict(epoch=epoch,method=method,input_kind=kind,metrics=metrics(p,query_y),sha256=sha(path),checkpoint_sha256=sha(cp),first_step_sha256=sha(folder/(method+'_first_step.pt')));dump(ROOT/'results.json',results);print('RESULT',year,tag,results[str(year)][tag]['metrics']['ic'],flush=True)
                    del net,opt,generators,x,vx;torch.cuda.empty_cache()
                if year==2016:
                    r=results['2016'];best={}
                    for method in METHODS:
                        tag=min([t for t in r if t.startswith(method)],key=lambda t:(-r[t]['metrics']['ic'],r[t]['epoch']));best[method]=dict(tag=tag,epoch=r[tag]['epoch'],ic=r[tag]['metrics']['ic'])
                    original_best={}
                    for family in METHODS:
                        tag=min([t for t in r if t.startswith('original_'+family)],key=lambda t:(-r[t]['metrics']['ic'],r[t]['epoch']));original_best[family]=dict(tag=tag,epoch=r[tag]['epoch'],ic=r[tag]['metrics']['ic'])
                    controls=entry['controls'];control=min([n for n in controls if n.startswith('tabm_two')],key=lambda n:(-controls[n]['metrics']['ic'],controls[n]['epoch']));method=max(METHODS,key=lambda m:(best[m]['ic'],m));gain=best[method]['ic']-controls[control]['metrics']['ic'];matched_gain=best[method]['ic']-original_best[method]['ic'];native=controls['native_global8']['metrics']['ic'];selection=dict(best=best,original_best=original_best,method=method,control=control,gain=gain,matched_gain=matched_gain,native_ic=native,qualified=bool(min(gain,matched_gain)>=.003 and best[method]['ic']>=native));dump(ROOT/'selection.json',selection);print('SELECTION',selection,flush=True)
                del a,raw,y;torch.cuda.empty_cache()
            dump(ROOT/'completion.json',dict(completed=True,years=list(results),goal_met=False,requires_independent_audit=True,requires_supported_runtime_replay=False));print('TABPACK_STUDY_COMPLETE',flush=True)
if __name__=='__main__':main()

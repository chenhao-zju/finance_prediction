"""Second training draw for the frozen quantile-input scheme and matched raw controls."""
import fcntl,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,'/mnt/codes/futures_tabpack_quantile_v1')
import historical_quantile as parent
import numpy as np
import torch
ROOT=Path('/mnt/logs/futures_tabpack_quantile_replication_v1')
SEED=29
sha,dump,metrics=parent.sha,parent.dump,parent.metrics

def first_forecast(year,tag,t,sid):
    e=json.loads((parent.ROOT/'results.json').read_text())[str(year)][tag];path=Path(e['prediction_path']) if e.get('reference') else parent.ROOT/str(year)/(tag+'.npz');assert sha(path)==e['sha256']
    with np.load(path) as z:np.testing.assert_array_equal(z['timestamp_minute'],t);np.testing.assert_array_equal(z['symbol_id'],sid);return z['prediction'],dict(path=str(path),sha256=e['sha256'])

def fit(year,kind,family,epochs,data,entry,plan,folder):
    tag=kind+'_'+family;path=folder/(tag+'.npz');checkpoint=folder/(tag+'.pt')
    if path.exists() and checkpoint.exists():
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False);assert ck['plan']==plan and ck['epoch']==epochs
        with np.load(path) as z:np.testing.assert_array_equal(z['timestamp_minute'],data['query_t']);np.testing.assert_array_equal(z['symbol_id'],data['query_sid']);return z['prediction'],dict(metrics=metrics(z['prediction'],data['query_y']),epoch=epochs,sha256=sha(path),checkpoint_sha256=sha(checkpoint),first_step_sha256=sha(folder/(tag+'_first_step.pt')))
    parent.seed_all(SEED);net=parent.lib.make_model(family=='cosine').cuda();opt=parent.lib.AdamWPack(net.parameters(),lr=parent.RATES,weight_decay=.001,pack_size=8);generators=[torch.Generator(device='cuda').manual_seed(942+year+10000*i) for i in range(8)];initial=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest();history=[];start=1;latest=folder/(tag+'_latest.pt')
    x=torch.tensor(data['train_x'],device='cuda');vx=torch.tensor(data['query_x'],device='cuda');y=torch.tensor(data['train_y']*1000,device='cuda');assert torch.isfinite(y).all()
    if latest.exists():
        ck=torch.load(latest,map_location='cuda',weights_only=False);assert ck['plan']==plan and ck['initial_sha256']==initial;net.load_state_dict(ck['state']);opt.load_state_dict(ck['optimizer']);history=ck['history'];start=ck['epoch']+1
        for g,state in zip(generators,ck['generators']):g.set_state(state.cpu())
    for epoch in range(start,epochs+1):
        began=time.monotonic();net.train();order=torch.stack([torch.randperm(len(y),generator=g,device='cuda') for g in generators]);total=torch.zeros(8,device='cuda',dtype=torch.float64);visited=0
        for left in range(0,len(y),2048):
            b=order[:,left:left+2048];opt.zero_grad(set_to_none=True);p=net(x[b],None).squeeze(-1);loss=(p-y[b]).square().mean(1);assert torch.isfinite(loss).all();loss.sum().backward();norm=parent.lib.clip_members(net,5.);assert torch.isfinite(norm).all()
            if epoch==1 and left==0:trace=dict(before={n:v.detach().cpu().clone() for n,v in net.state_dict().items()},grad={n:v.grad.detach().cpu().clone() for n,v in net.named_parameters()},indices=b.cpu(),member_loss=loss.detach().cpu(),unclipped_member_norm=norm.cpu())
            opt.step();total+=loss.detach()*b.shape[1];visited+=b.shape[1]
            if epoch==1 and left==0:trace['after']={n:v.detach().cpu().clone() for n,v in net.state_dict().items()};torch.save(trace,folder/(tag+'_first_step.pt'))
        assert visited==len(y);history.append(dict(epoch=epoch,member_loss=(total/len(y)).cpu().tolist(),visited_rows_per_member=visited,seconds=time.monotonic()-began));print('EPOCH',year,kind,history[-1],flush=True);del order
        ck=dict(state={n:v.detach().cpu() for n,v in net.state_dict().items()},optimizer=opt.state_dict(),generators=[g.get_state() for g in generators],initial_sha256=initial,history=list(history),epoch=epoch,seed=SEED,kind=kind,family=family,plan=plan,data_entry=entry);temp=latest.with_suffix('.pt.tmp');torch.save(ck,temp);temp.replace(latest)
    p,members=parent.forward(net,vx,data['query_close_valid']);np.savez_compressed(path,prediction=p,member_prediction=members,timestamp_minute=data['query_t'],symbol_id=data['query_sid'],symbols=np.array(entry['symbols']));torch.save(ck,checkpoint);e=dict(metrics=metrics(p,data['query_y']),epoch=epochs,sha256=sha(path),checkpoint_sha256=sha(checkpoint),first_step_sha256=sha(folder/(tag+'_first_step.pt')));del net,opt,generators,x,vx,y;torch.cuda.empty_cache();print('MODEL_COMPLETE',year,kind,e['metrics']['ic'],flush=True);return p,e

def main():
    ROOT.mkdir(exist_ok=True);selection=json.loads((parent.ROOT/'selection.json').read_text());family=selection['method'];qepoch=selection['best'][family]['epoch'];raw_epoch=selection['original_best'][family]['epoch']
    plan=dict(folds=[2016,2017],family=family,seed=SEED,batch_seed='942+year+10000*member',original_epochs=raw_epoch,quantile_epochs=qepoch,pack_size=8,learning_rates=parent.RATES,batch=2048,weight_decay=.001,member_gradient_clip=5,
        training='all mature original labels,rawreturn*1000 memberMSEsum; sameinitialstate andprivatefullpermutations between raw/Q variants; fixed frozenfamily andepochs, no newselection',
        scheme='equal mean of seed17/29 forecasts for each inputkind,float64 thenfloat32,all original queries',
        gate='seed29Q-v-raw gainspositivebothfolds; two-seedQ-v-two-seedraw andQ-v-strongTabM gainspositiveboth,mean>=.003each,also>=nativeglobal8both; no targetyears beforefullaudit',
        first_fold_futility='stop ifseed29matchedgain<=0 orfinalensemblegainagainstmatched/strong<=0 orbelow nativeglobal8',
        scope='historicalpre2018 only; original targetdata not touched',source_sha256=sha(Path(__file__)),parent_plan_sha256=sha(parent.ROOT/'plan.json'),parent_selection_sha256=sha(parent.ROOT/'selection.json'),parent_source_sha256=sha(Path(parent.__file__)),model_library_sha256=sha(Path(parent.lib.__file__)))
    if (ROOT/'plan.json').exists():assert json.loads((ROOT/'plan.json').read_text())==plan
    else:dump(ROOT/'plan.json',plan)
    if (ROOT/'completion.json').exists() or (ROOT/'decision.json').exists():print('ALREADY_FINISHED',flush=True);return
    for _ in range(1440):
        if (parent.ROOT/'independent_audit.json').exists():break
        log=parent.ROOT/'audit.log'
        if log.exists() and 'Traceback (most recent call last)' in log.read_text():raise RuntimeError('Parent audit failed')
        time.sleep(10)
    else:raise TimeoutError('Parent audit incomplete')
    audited=json.loads((parent.ROOT/'independent_audit.json').read_text());assert audited['passed']
    if not audited['first_seed_gate_passed']:dump(ROOT/'decision.json',dict(qualified=False,training_started=False,reason='firstseedgatefailed'));print('NOT_LAUNCHED',flush=True);return
    dump(ROOT/'lineage.json',dict(parent_audit_sha256=sha(parent.ROOT/'independent_audit.json')));manifest=json.loads((parent.ROOT/'data_manifest.json').read_text());original_manifest=json.loads((parent.SOURCE/'data_manifest.json').read_text());results={}
    with (ROOT/'run.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with open('/tmp/futures_research_gpu_20261202.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
            for year in [2016,2017]:
                entry=manifest['years'][str(year)];q=parent.inputs(year,entry);raw=parent.inputs(year,original_manifest['years'][str(year)],parent.ORIGINAL_DATA)
                for name,e in entry['files'].items():
                    if name not in ['train_x','query_x']:assert e==original_manifest['years'][str(year)]['files'][name]
                folder=ROOT/str(year);folder.mkdir(exist_ok=True);rp,re=fit(year,'original',family,raw_epoch,raw,entry,plan,folder);qp,qe=fit(year,'quantile',family,qepoch,q,entry,plan,folder)
                qc=torch.load(folder/('quantile_'+family+'.pt'),map_location='cpu',weights_only=False);rc=torch.load(folder/('original_'+family+'.pt'),map_location='cpu',weights_only=False);assert qc['initial_sha256']==rc['initial_sha256']
                if qepoch==raw_epoch:
                    for a,b in zip(qc['generators'],rc['generators']):assert torch.equal(a,b)
                q17,qref=first_forecast(year,selection['best'][family]['tag'],q['query_t'],q['query_sid']);r17,rref=first_forecast(year,selection['original_best'][family]['tag'],q['query_t'],q['query_sid']);combined_q=((q17.astype(np.float64)+qp.astype(np.float64))*.5).astype(np.float32);combined_r=((r17.astype(np.float64)+rp.astype(np.float64))*.5).astype(np.float32);strong=q[selection['control']];scores=dict(quantile=metrics(combined_q,q['query_y']),original=metrics(combined_r,q['query_y']),strong=metrics(strong,q['query_y']));seed29_gain=qe['metrics']['ic']-re['metrics']['ic'];gain=scores['quantile']['ic']-scores['original']['ic'];strong_gain=scores['quantile']['ic']-scores['strong']['ic'];path=folder/'ensemble.npz';np.savez_compressed(path,prediction=combined_q,original_control=combined_r,seed17=q17,seed29=qp,original_seed17=r17,original_seed29=rp,timestamp_minute=q['query_t'],symbol_id=q['query_sid'],symbols=np.array(entry['symbols']));results[str(year)]=dict(original_seed29=re,quantile_seed29=qe,ensemble_metrics=scores,seed29_matched_gain=seed29_gain,ensemble_matched_gain=gain,ensemble_strong_gain=strong_gain,native_ic=entry['controls']['native_global8']['metrics']['ic'],seed17_quantile=qref,seed17_original=rref,sha256=sha(path));dump(ROOT/'results.json',results);print('YEAR_RESULT',year,dict(seed29gain=seed29_gain,ensemblegain=gain,stronggain=strong_gain,ic=scores['quantile']['ic']),flush=True);del q,raw,qc,rc
                if year==2016 and (min(seed29_gain,gain,strong_gain)<=0 or scores['quantile']['ic']<entry['controls']['native_global8']['metrics']['ic']):print('FUTILITY_STOP_2016',flush=True);break
            dump(ROOT/'completion.json',dict(completed=True,years=list(results),goal_met=False,requires_independent_audit=True));print('SECOND_SEED_COMPLETE',flush=True)
if __name__=='__main__':main()

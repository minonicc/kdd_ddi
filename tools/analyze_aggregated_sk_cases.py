"""Frozen CPU case interventions for S1 events 25/27/182; no training edits."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,Subset
from tools.analyze_brics_kg_attention import build_model_and_data

ROOT=Path(__file__).resolve().parents[1]
TARGETS=[25,27,182]


def load_model(name,device):
    ck=ROOT/'work_dirs'/name/'model_parameter/model_best_epoch100_seen42.pkl'
    cfg,train,test,_,model=build_model_and_data(str(ROOT/'configs'/(name+'.py')),str(ck),device)
    assert not model.include_global_pair
    # The event encoder depends only on fixed test prototypes in eval mode.
    # Cache it for inference only; model weights/checkpoints are never changed.
    original=model.Rightmodel.forward;cache={}
    def text_once(pair,emb):
        key=(emb[0].data_ptr(),emb[1].data_ptr())
        if key not in cache:
            tokens,_,third=original(pair,emb);cache[key]=(tokens,third)
        tokens,third=cache[key]
        return tokens,pair[2],third
    model.Rightmodel.forward=text_once
    return cfg,test,model


def margin(logits,labels,rival=None):
    row=np.arange(len(labels));masked=logits.copy();masked[row,labels]=-np.inf
    other=masked.argmax(1) if rival is None else rival
    return logits[row,labels]-logits[row,other],other


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--batch-size',type=int,default=16);ap.add_argument('--threads',type=int,default=8);ap.add_argument('--donors',type=int,default=256);ap.add_argument('--max-per-event',type=int)
    args=ap.parse_args();torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.manual_seed(42)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(ROOT/'data/KnowDDI/drugbank_true_s1/test.csv')
    target_idx=[]
    for eid in TARGETS:
        ids=df.index[df.event_id==eid].to_numpy()
        target_idx.extend(ids[:args.max_per_event] if args.max_per_event else ids)
    target_idx=np.array(target_idx,dtype=int)
    rng=np.random.RandomState(42);pool=df.index[~df.event_id.isin(TARGETS)].to_numpy()
    donor_idx=rng.choice(pool,size=min(args.donors,len(pool)),replace=False)
    selected=np.concatenate([target_idx,donor_idx]);nt=len(target_idx)
    records=df.iloc[selected][['drug1','drug2','event_id']].copy().reset_index(drop=True);records['test_row']=selected
    start=time.monotonic();_,test,baseline=load_model('brics_s1_hybrid_experts_c_no_global','cpu')
    event_ids=np.array(test.current_dataset_eventid_uni,dtype=np.int64)
    labels=np.array([test.eventid2embid[int(e)] for e in records.event_id],dtype=np.int64)
    def collect(model,dataset,capture=None):
        logs=[];ss=[];ks=[];fs=[];q=None;handles=[];saved={}
        if capture:
            def raw_hook(module,inputs):saved['raw']=inputs
            def scorer_hook(module,inputs):saved['features']=inputs[0]
            handles=[model.aggregated_sk_expert.register_forward_pre_hook(raw_hook),model.scorer.register_forward_pre_hook(scorer_hook)]
        loader=DataLoader(Subset(dataset,selected.tolist()),batch_size=args.batch_size,shuffle=False)
        with torch.no_grad():
            for step,batch in enumerate(loader):
                saved.clear();result=model(batch);logit=result[1]
                logs.append(logit.detach().cpu())
                if capture:
                    s,k,current_q=saved['raw'];features=saved['features']
                    assert features.size(-1)==640 and features.size(1)==len(event_ids)
                    torch.testing.assert_close(model.scorer(features).squeeze(-1),logit)
                    if q is None:q=current_q.detach().clone()
                    else:torch.testing.assert_close(q,current_q)
                    ss.append(s.detach().clone());ks.append(k.detach().clone());fs.append(features.detach().clone())
                if step%10==0:print('ENCODE',capture or 'baseline',step,'elapsed',round(time.monotonic()-start,1),flush=True)
        for h in handles:h.remove()
        logits=torch.cat(logs).numpy()
        return logits,(torch.cat(ss),torch.cat(ks),torch.cat(fs),q) if capture else None
    base_logits,_=collect(baseline,test)
    del baseline
    _,agg_test,model=load_model('brics_s1_aggregated_sk_expert','cpu')
    assert np.array_equal(event_ids,np.array(agg_test.current_dataset_eventid_uni))
    full,cache=collect(model,agg_test,'aggregated');s,k,features,q=cache
    variants={'full':full};specs=[('no_joint','no_joint',None),('joint_S0','joint_S0',None),('joint_K0','joint_K0',None),('joint_SK0','joint_SK0',None),('all_S0','all_S0',None),('all_K0','all_K0',None),('all_SK0','all_SK0',None),('joint_no_product_difference','no_cross',None)]
    donor_map={};same_map={}
    for seed in [42,43,44]:
        gen=np.random.RandomState(seed)
        donor_map[seed]=gen.choice(np.arange(nt,len(selected)),size=len(selected),replace=True)
        order=np.arange(len(selected))
        for eid in TARGETS:
            pos=np.flatnonzero(records.event_id.to_numpy()==eid)
            if len(pos)<2:raise ValueError('At least 2 cases per event required for same-event shuffling')
            shuffled=gen.permutation(pos)
            # Cyclic shift of a random order guarantees no fixed points.
            order[shuffled]=np.roll(shuffled,1)
        same_map[seed]=order
        for source in ['S','K']:
            specs.append((f'joint_same_event_shuffle_{source}_{seed}',f'same_{source}',seed))
            specs.append((f'joint_random_shuffle_{source}_{seed}',f'random_{source}',seed))
    strength=[]
    rid=torch.arange(nt);candidate=torch.from_numpy(labels[:nt])
    for scheme,mappings in [('same_event',same_map),('random',donor_map)]:
        for seed,order in mappings.items():
            donors=order[:nt]
            shared_drug=[bool(set(records.loc[i,['drug1','drug2']]) & set(records.loc[int(j),['drug1','drug2']])) for i,j in enumerate(donors)]
            for source,evidence in [('S',s),('K',k)]:
                original=evidence[:nt][rid,candidate]
                replacement=evidence[donors][rid,candidate]
                cosine=torch.nn.functional.cosine_similarity(original,replacement,dim=-1).numpy()
                relative=((original-replacement).norm(dim=-1)/original.norm(dim=-1).clamp_min(1e-8)).numpy()
                for i in range(nt):
                    strength.append(dict(test_row=int(selected[i]),event_id=int(records.event_id.iloc[i]),scheme=scheme,seed=seed,source=source,donor_test_row=int(selected[donors[i]]),donor_event=int(records.event_id.iloc[donors[i]]),shared_drug=shared_drug[i],cosine=float(cosine[i]),relative_l2=float(relative[i])))
    pd.DataFrame(strength).to_csv(out/'perturbation_strength.csv',index=False)
    for name,operation,seed in specs:
        chunks=[]
        with torch.no_grad():
            for begin in range(0,len(selected),args.batch_size):
                end=min(begin+args.batch_size,len(selected));es=s[begin:end];ek=k[begin:end];f=features[begin:end].clone()
                if operation=='no_joint':f[...,512:640]=0
                else:
                    ss,kk=es,ek
                    if operation in ['joint_S0','joint_SK0','all_S0','all_SK0']:ss=torch.zeros_like(es)
                    if operation in ['joint_K0','joint_SK0','all_K0','all_SK0']:kk=torch.zeros_like(ek)
                    if operation.startswith('same_') or operation.startswith('random_'):
                        order=(same_map if operation.startswith('same_') else donor_map)[seed][begin:end]
                        if operation.endswith('_S'):ss=s[order]
                        else:kk=k[order]
                    if operation=='no_cross':
                        z=torch.zeros_like(es);u=model.aggregated_sk_expert.fusion(torch.cat([es,ek,z,z],-1));h=model.aggregated_sk_expert.event_expert(q,u)
                    else:h=model.aggregated_sk_expert(ss,kk,q)
                    f[...,512:640]=h
                    if operation in ['all_S0','all_SK0']:f[...,256:384]=model.modality_evidence_experts['fragment'](q,ss)
                    if operation in ['all_K0','all_SK0']:f[...,384:512]=model.modality_evidence_experts['kg'](q,kk)
                chunks.append(model.scorer(f).squeeze(-1).numpy())
        variants[name]=np.concatenate(chunks);print('INTERVENTION',name,'elapsed',round(time.monotonic()-start,1),flush=True)
    # Target-only recalls: donor samples are controls, not a precision/F1 population.
    result=records.iloc[:nt].copy();truth=labels[:nt];base_pred=base_logits[:nt].argmax(1);full_pred=full[:nt].argmax(1)
    result['baseline_prediction']=event_ids[base_pred];result['full_prediction']=event_ids[full_pred]
    result['baseline_correct']=base_pred==truth;result['full_correct']=full_pred==truth
    result['newly_correct']=(base_pred!=truth)&(full_pred==truth)
    _,fixed_rival=margin(full[:nt],truth)
    result['full_rival_event']=event_ids[fixed_rival]
    metrics=[]
    for name,logits in [('old_baseline',base_logits)]+list(variants.items()):
        logits=logits[:nt];prediction=logits.argmax(1);dynamic,_=margin(logits,truth);fixed,_=margin(logits,truth,fixed_rival)
        if name!='old_baseline':
            result[name+'_prediction']=event_ids[prediction];result[name+'_margin']=dynamic;result[name+'_fixed_margin']=fixed
        for eid in TARGETS:
            mask=result.event_id.to_numpy()==eid
            metrics.append(dict(variant=name,event_id=eid,n=int(mask.sum()),correct=int((prediction[mask]==truth[mask]).sum()),recall=float((prediction[mask]==truth[mask]).mean()),mean_true_margin=float(dynamic[mask].mean()),median_true_margin=float(np.median(dynamic[mask])),mean_fixed_margin=float(fixed[mask].mean())))
    result['joint_required']=result.full_correct & (result.no_joint_prediction!=result.event_id)
    result['both_inputs_required_in_joint']=result.full_correct & (result.joint_S0_prediction!=result.event_id)&(result.joint_K0_prediction!=result.event_id)
    result['factorial_margin_interaction']=result.full_fixed_margin-result.joint_S0_fixed_margin-result.joint_K0_fixed_margin+result.joint_SK0_fixed_margin
    result['same_shuffle_both_sensitive']=result.full_correct.copy()
    for source in ['S','K']:
        counts=np.zeros(nt,dtype=int)
        for seed in [42,43,44]:counts+=(result[f'joint_same_event_shuffle_{source}_{seed}_prediction']!=result.event_id).to_numpy()
        result[f'same_shuffle_{source}_fails']=counts
        result['same_shuffle_both_sensitive'] &= counts>=2
    result.to_csv(out/'per_case.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'target_recall_interventions.csv',index=False)
    np.savez_compressed(out/'logits.npz',event_ids=event_ids,test_rows=selected,labels=labels,old_baseline=base_logits,**variants)
    summary=dict(device='cpu',checkpoint_budget=100,target_events=TARGETS,n_target=nt,n_random_donors=len(donor_idx),seconds=time.monotonic()-start,events={})
    for eid in TARGETS:
        z=result[result.event_id==eid]
        summary['events'][str(eid)]={key:int(z[key].sum()) for key in ['baseline_correct','full_correct','newly_correct','joint_required','both_inputs_required_in_joint','same_shuffle_both_sensitive']}
        summary['events'][str(eid)]['n']=len(z)
        summary['events'][str(eid)]['positive_factorial_interaction']=int((z.factorial_margin_interaction>0).sum())
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()

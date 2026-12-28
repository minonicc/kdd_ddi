"""Paired raw-logit gap audit for all event pairs; inference only."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from analyze_brics_kg_attention import build_model_and_data

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def direction(base, cam, true, other):
    g0 = base[:, true] - base[:, other]
    g1 = cam[:, true] - cam[:, other]
    delta = g1 - g0
    # Also compare gaps after per-sample logit-std normalization.
    z0 = g0 / np.maximum(base.std(1), 1e-8)
    z1 = g1 / np.maximum(cam.std(1), 1e-8)
    r = dict(samples=len(g0), baseline_mean=float(g0.mean()), cam_mean=float(g1.mean()),
             mean_delta=float(delta.mean()), paired_delta_median=float(np.median(delta)),
             gap_increased=int((delta > 0).sum()), gap_decreased=int((delta < 0).sum()),
             baseline_negative=int((g0 < 0).sum()), cam_negative=int((g1 < 0).sum()),
             negative_to_positive=int(((g0 < 0) & (g1 > 0)).sum()),
             positive_to_negative=int(((g0 > 0) & (g1 < 0)).sum()),
             normalized_mean_delta=float((z1-z0).mean()))
    for label, g in [('baseline', g0), ('cam', g1)]:
        for q, v in zip(['q10', 'median', 'q90'], np.quantile(g, [.1,.5,.9])):
            r[label+'_'+q] = float(v)
    return r


def analyze(output, ids, labels, baseline, cam, base_dir, cam_dir, full):
    c=len(ids)
    cm0=np.bincount(labels*c+baseline.argmax(1),minlength=c*c).reshape(c,c)
    cm1=np.bincount(labels*c+cam.argmax(1),minlength=c*c).reshape(c,c)
    matches={}
    for label,d,cm in [('baseline',base_dir,cm0),('cam',cam_dir,cm1)]:
        oldids=[int(r['event_id']) for r in csv.DictReader((d/'test_class_metrics_seed42.csv').open())]
        order=[oldids.index(int(e)) for e in ids]
        old=np.load(d/'test_confusion_matrix_seed42.npy')[np.ix_(order,order)]
        matches[label]=dict(exact=bool(np.array_equal(old,cm)),absolute_cell_difference=int(np.abs(old-cm).sum()))
        if full and not matches[label]['exact']:
            print('WARNING archived confusion matrix differs:',label,matches[label],flush=True)
    wrong=cm0.copy();np.fill_diagonal(wrong,0)
    focus={(i,int(wrong[i].argmax())) for i in range(c) if wrong[i].sum()>=10}
    stats={}
    for i in range(c):
        a=baseline[labels==i];b=cam[labels==i]
        if not len(a): continue
        for j in range(c):
            if i!=j: stats[i,j]=direction(a,b,i,j)
    rows=[];focused=[]
    for i in range(c):
        for j in range(i+1,c):
            if (i,j) not in stats or (j,i) not in stats: continue
            x,y=stats[i,j],stats[j,i]
            dx=x['paired_delta_median'];dy=y['paired_delta_median']
            eps=1e-6
            kind=('both_improved' if dx>eps and dy>eps else
                  'both_worsened' if dx < -eps and dy < -eps else
                  'opposite_directions' if dx*dy < 0 and abs(dx)>eps and abs(dy)>eps else 'mixed_or_near_zero')
            r=dict(A=int(ids[i]),B=int(ids[j]),pattern_by_paired_median=kind,
                   baseline_has_cross_error=bool(cm0[i,j]+cm0[j,i]>0),
                   baseline_A_to_B=int(cm0[i,j]),cam_A_to_B=int(cm1[i,j]),
                   baseline_B_to_A=int(cm0[j,i]),cam_B_to_A=int(cm1[j,i]),
                   baseline_pair_errors=int(cm0[i,j]+cm0[j,i]),cam_pair_errors=int(cm1[i,j]+cm1[j,i]),
                   A_baseline_top_competitor_is_B=(i,j) in focus,
                   B_baseline_top_competitor_is_A=(j,i) in focus)
            r.update({'A_'+k:v for k,v in x.items()});r.update({'B_'+k:v for k,v in y.items()})
            rows.append(r)
            if (i,j) in focus or (j,i) in focus: focused.append(r)
    write_csv(output/'all_pairs.csv',rows)
    if focused: write_csv(output/'baseline_top_competitor_pairs.csv',focused)
    from collections import Counter
    correct0=baseline.argmax(1)==labels;correct1=cam.argmax(1)==labels
    summary=dict(samples=len(labels),classes=c,full_test=full,archived_matrix_check=matches,
                 baseline_correct=int(correct0.sum()),cam_correct=int(correct1.sum()),
                 wrong_to_right=int((~correct0 & correct1).sum()),right_to_wrong=int((correct0 & ~correct1).sum()),
                 baseline_top_competitor_directions=len(focus),
                 pattern_definition='Sign of median paired per-sample gap change; descriptive only, no significance claim',
                 all_pair_patterns=dict(Counter(r['pattern_by_paired_median'] for r in rows)),
                 baseline_cross_error_pair_patterns=dict(Counter(r['pattern_by_paired_median'] for r in rows if r['baseline_has_cross_error'])),
                 top_competitor_pair_patterns=dict(Counter(r['pattern_by_paired_median'] for r in focused)))
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['s0','s1'],required=True)
    p.add_argument('--output',required=True);p.add_argument('--max-samples',type=int)
    p.add_argument('--batch-size',type=int,default=64);args=p.parse_args()
    torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    name=f'brics_{args.split}_g_kg_r_global_hybrid_all_hybrid_experts'
    bd=ROOT/'work_dirs'/name;cd=Path(str(bd)+'_confusion_margin')
    ckpts=[d/'model_parameter/model_best_epoch100_seen42.pkl' for d in [bd,cd]]
    _,_,test,dataset,model=build_model_and_data(str(ROOT/'configs'/(name+'.py')),str(ckpts[0]),'cuda:0',args.max_samples)
    ids=np.array(test.current_dataset_eventid_uni,dtype=np.int64);expected=np.array([r[2] for r in test.new_current_dataset[:len(dataset)]])
    test_csv=ROOT/f'data/KnowDDI/drugbank_true_{args.split}/test.csv'
    raw=list(csv.DictReader(test_csv.open()))[:len(dataset)]
    assert np.array_equal(ids[expected],[int(r['event_id']) for r in raw])
    write_csv(output/'sample_index.csv',[dict(sample_index=i,drug1=r['drug1'],drug2=r['drug2'],event_id=r['event_id']) for i,r in enumerate(raw)])
    arrays=[];started=time.monotonic()
    for label,checkpoint in zip(['baseline','cam'],ckpts):
        if label=='cam': model.load_state_dict(torch.load(checkpoint,map_location='cuda:0'))
        model.eval();chunks=[];ys=[]
        for step,batch in enumerate(DataLoader(dataset,batch_size=args.batch_size,shuffle=False)):
            with torch.no_grad(): result=model(batch)
            chunks.append(result[1].cpu().numpy());ys.append(result[2].cpu().numpy())
            if step%100==0: print(args.split,label,'batch',step,'elapsed',round(time.monotonic()-started,1),flush=True)
        logits=np.concatenate(chunks);labels=np.concatenate(ys)
        assert np.array_equal(labels,expected);assert np.isfinite(logits).all()
        np.save(output/(label+'_logits.npy'),logits);arrays.append(logits)
        del chunks,ys
    np.savez(output/'labels.npz',labels=expected,event_ids=ids)
    (output/'metadata.json').write_text(json.dumps(dict(split=args.split,checkpoints=[str(p) for p in ckpts],test_csv_sha256=hashlib.sha256(test_csv.read_bytes()).hexdigest(),batch_size=args.batch_size,inference_seconds=time.monotonic()-started,raw_logits=True),indent=2))
    analyze(output,ids,expected,*arrays,bd,cd,args.max_samples is None)


if __name__=='__main__': main()

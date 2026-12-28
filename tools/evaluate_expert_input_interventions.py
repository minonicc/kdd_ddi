"""Inference-only interventions immediately before the two modality experts.

Graph encoding and attention run once per batch; all counterfactuals reuse the
same evidence, event and global tensors. Sample shuffles are within sequential
64-sample batches, with no fixed points; candidate identity remains unchanged.
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from analyze_brics_kg_attention import build_model_and_data


def derangement(n, generator):
    if n < 2:
        raise ValueError('Shuffle requires at least two items')
    original = torch.arange(n)
    while True:
        order = torch.randperm(n, generator=generator)
        if not (order == original).any():
            return order


def change_scorer_features(features, raw_evidence, operation, stream,
                           event_order=None, sample_order=None):
    """Replace only selected scorer blocks; never mutate the baseline tensor."""
    if features.shape[-1] != 768:
        raise ValueError('Expected [event256, S128, K128, global256]')
    blocks = {'event': slice(0, 256), 'S': slice(256, 384),
              'K': slice(384, 512), 'global': slice(512, 768)}
    changed = features.clone()
    for key in (['S', 'K'] if stream == 'both' else [stream]):
        block = blocks[key]
        if operation == 'bypass':
            changed[..., block] = raw_evidence[key]
        elif operation == 'zero':
            changed[..., block] = 0
        elif operation == 'shuffle':
            changed[..., block] = (features[:, event_order, block] if key == 'event'
                                    else features[sample_order, :, block])
        else:
            raise ValueError(operation)
    return changed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--output', required=True)
    parser.add_argument('--stage', choices=['expert', 'scorer'], default='expert')
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(42)
    root = Path(__file__).resolve().parents[1]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    name = 'brics_s0_g_kg_r_global_hybrid_all_hybrid_experts'
    checkpoint = root / 'work_dirs' / name / 'model_parameter/model_best_epoch100_seen42.pkl'
    _, _, test, dataset, model = build_model_and_data(
        str(root / 'configs' / (name + '.py')), str(checkpoint), 'cuda:0'
    )
    if args.max_samples:
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
    ids = np.array(test.current_dataset_eventid_uni, dtype=np.int64)
    with (root / 'data/KnowDDI/drugbank_true_s0/train.csv').open() as f:
        frequency = Counter(int(r['event_id']) for r in csv.DictReader(f))
    rank = sorted(frequency, key=lambda e: (-frequency[e], e))
    groups = {'All': set(rank), 'rank_Head': set(rank[:39]),
              'rank_Medium': set(rank[39:138]), 'rank_Tail': set(rank[138:]),
              'fixed_Head': {e for e in rank if frequency[e] > 50},
              'fixed_Medium': {e for e in rank if 20 <= frequency[e] <= 50},
              'fixed_Tail': {e for e in rank if frequency[e] < 20}}
    seeds = [42, 43, 44]
    generators = {s: torch.Generator().manual_seed(s) for s in seeds}
    event_orders = {s: derangement(len(ids), generators[s]).cuda() for s in seeds}
    variants = [('baseline', 'none', 'none', None)]
    if args.stage == 'expert':
        for intervention in ['zero_event', 'zero_evidence', 'shuffle_event', 'shuffle_evidence']:
            for stream in ['S', 'K', 'both']:
                for seed in (seeds if intervention.startswith('shuffle') else [None]):
                    label = intervention + '_' + stream + (('_seed' + str(seed)) if seed is not None else '')
                    variants.append((label, intervention, stream, seed))
    else:
        for intervention in ['zero', 'shuffle']:
            for stream in ['event', 'S', 'K', 'both', 'global']:
                for seed in (seeds if intervention == 'shuffle' else [None]):
                    label = intervention + '_' + stream + (('_seed' + str(seed)) if seed is not None else '')
                    variants.append((label, intervention, stream, seed))
        variants.extend(('bypass_' + stream, 'bypass', stream, None) for stream in ['S', 'K', 'both'])
    captured = {}
    def capture(key):
        def hook(module, inputs):
            captured[key] = tuple(x.detach() if torch.is_tensor(x) else x for x in inputs)
        return hook
    handles = [model.modality_evidence_experts['fragment'].register_forward_pre_hook(capture('S')),
               model.modality_evidence_experts['kg'].register_forward_pre_hook(capture('K')),
               model.scorer.register_forward_pre_hook(capture('scorer'))]
    predictions = {v[0]: [] for v in variants}
    labels_all = []
    started = time.monotonic()
    for step, batch in enumerate(DataLoader(dataset, batch_size=64, shuffle=False)):
        captured.clear()
        with torch.no_grad():
            result = model(batch)
            base_logits, labels = result[1], result[2]
            features = captured['scorer'][0]
            evidence = {k: captured[k][1] for k in ['S', 'K']}
            events = {k: captured[k][0] for k in ['S', 'K']}
            if step == 0:
                torch.testing.assert_close(model.scorer(features).squeeze(-1), base_logits)
            sample_orders = {s: derangement(len(labels), generators[s]).cuda() for s in seeds}
            labels_all.append(labels.cpu().numpy())
            for label, operation, stream, seed in variants:
                if operation == 'none':
                    logits = base_logits
                elif args.stage == 'scorer':
                    features_changed = change_scorer_features(
                        features, evidence, operation, stream,
                        event_orders.get(seed), sample_orders.get(seed))
                    logits = model.scorer(features_changed).squeeze(-1)
                else:
                    features_changed = features.clone()
                    for k in (['S', 'K'] if stream == 'both' else [stream]):
                        q, e = events[k], evidence[k]
                        if operation == 'zero_event':
                            q = torch.zeros_like(q)
                        elif operation == 'zero_evidence':
                            e = torch.zeros_like(e)
                        elif operation == 'shuffle_event':
                            q = q[event_orders[seed]]
                        elif operation == 'shuffle_evidence':
                            e = e[sample_orders[seed]]
                        z = model.modality_evidence_experts['fragment' if k == 'S' else 'kg'](q, e)
                        start = 256 if k == 'S' else 384
                        features_changed[..., start:start + 128] = z
                    logits = model.scorer(features_changed).squeeze(-1)
                predictions[label].append(logits.argmax(-1).cpu().numpy())
        if step % 100 == 0:
            count = sum(len(x) for x in labels_all)
            elapsed = time.monotonic() - started
            print('batch', step, 'samples', count, 'elapsed_s', round(elapsed, 1),
                  'remaining_s', round(elapsed * (len(dataset) - count) / count, 1), flush=True)
    for handle in handles:
        handle.remove()
    labels = np.concatenate(labels_all)
    predictions = {k: np.concatenate(v) for k, v in predictions.items()}
    np.savez_compressed(output / 'predictions.npz', labels=labels, event_ids=ids, **predictions)
    rows = []
    reference = predictions['baseline'] == labels
    for variant, predicted in predictions.items():
        cm = np.bincount(labels * len(ids) + predicted, minlength=len(ids)**2).reshape(len(ids), len(ids))
        tp = cm.diagonal(); support = cm.sum(1); predicted_count = cm.sum(0)
        precision = np.divide(tp, predicted_count, out=np.zeros(len(ids)), where=predicted_count != 0)
        recall = tp / np.maximum(support, 1)
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(ids)), where=precision + recall != 0)
        for group, event_set in groups.items():
            selected = np.isin(ids, list(event_set)); mask = selected[labels]
            correct = predicted == labels
            rows.append(dict(variant=variant, group=group, samples=int(mask.sum()),
                             ACC=float(correct[mask].mean()), Macro_P=float(precision[selected].mean()),
                             Macro_R=float(recall[selected].mean()), Macro_F1=float(f1[selected].mean()),
                             wrong_to_right=int((mask & ~reference & correct).sum()),
                             right_to_wrong=int((mask & reference & ~correct).sum())))
    with (output / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    metadata = dict(checkpoint=str(checkpoint), samples=len(labels), batch_size=64, seeds=seeds,
                    event_orders={str(s): ids[event_orders[s].cpu().numpy()].tolist() for s in seeds},
                    evidence_shuffle='within sequential batch, no fixed points, same permutation for S/K',
                    stage=args.stage,
                    intervention_location=('expert input only; original attention, scorer event and global unchanged'
                                           if args.stage == 'expert' else
                                           'scorer input only; original upstream modules unchanged; bypass inserts raw evidence without LN'),
                    inference_seconds=time.monotonic() - started)
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    baseline = next(r for r in rows if r['variant'] == 'baseline' and r['group'] == 'All')
    print('BASELINE', baseline, flush=True)
    if not args.max_samples:
        previous_file = root / 'work_dirs/expert_input_interventions_seed42/predictions.npz'
        if args.stage == 'scorer' and previous_file.exists():
            with np.load(previous_file) as previous:
                assert np.array_equal(labels, previous['labels']), 'Sample labels changed'
                changed = int((predictions['baseline'] != previous['baseline']).sum())
                print('BASELINE vs previous batch64 inference: prediction differences', changed, flush=True)
                assert changed <= 2, 'Baseline changed beyond allowed tiny numerical tolerance'
        difference = int((predictions['baseline'] == labels).sum()) - 115208
        print('BASELINE correct-count delta vs archived batch128:', difference, flush=True)
        assert abs(difference) <= 2, 'Baseline differs substantially from archived evaluation'
    print('COMPLETE', output, flush=True)


if __name__ == '__main__':
    main()

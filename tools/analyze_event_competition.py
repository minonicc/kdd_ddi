"""Audit directed event confusion from archived 100-epoch test matrices."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def analyze(root, split, out):
    folder = root / 'work_dirs' / ('brics_' + split + '_g_kg_r_global_hybrid_all_hybrid_experts')
    data = root / 'data/KnowDDI' / ('drugbank_true_' + split)
    frequency = Counter()
    descriptions = {}
    with (data / 'train.csv').open() as f:
        for row in csv.DictReader(f):
            e = int(row['event_id']); frequency[e] += 1; descriptions[e] = row['description']
    with (data / 'test.csv').open() as f:
        test_frequency = Counter()
        for row in csv.DictReader(f):
            e = int(row['event_id']); test_frequency[e] += 1; descriptions[e] = row['description']
    with (folder / 'test_class_metrics_seed42.csv').open() as f:
        classes = list(csv.DictReader(f))
    ids = np.array([int(r['event_id']) for r in classes])
    cm = np.load(folder / 'test_confusion_matrix_seed42.npy')
    support = cm.sum(1); correct = cm.diagonal(); errors = support - correct
    assert all(support[i] == test_frequency[e] for i, e in enumerate(ids))
    assert all(abs(correct[i] / max(support[i], 1) - float(r['recall'])) < 1e-9
               for i, r in enumerate(classes))
    wrong = cm.copy(); np.fill_diagonal(wrong, 0)
    predicted_errors = wrong.sum(0)
    train = np.array([frequency[e] for e in ids])
    groups = {'unseen': train == 0, 'Tail_1_19': (train > 0) & (train < 20),
              'Medium_20_50': (train >= 20) & (train <= 50), 'Head_gt50': train > 50}
    summary = {'samples': int(cm.sum()), 'errors': int(wrong.sum()),
               'ACC': float(correct.sum() / cm.sum()), 'groups': {}}
    for name, mask in groups.items():
        counts = wrong[mask].sum(0)
        summary['groups'][name] = dict(classes=int(mask.sum()), samples=int(support[mask].sum()),
            correct=int(correct[mask].sum()), errors=int(counts.sum()),
            predicted_higher_frequency_errors=int(sum(wrong[i, train > train[i]].sum() for i in np.flatnonzero(mask))),
            predicted_head_errors=int(counts[train > 50].sum()),
            top_wrong_targets=[dict(event_id=int(ids[j]), count=int(counts[j]), train_frequency=int(train[j]))
                               for j in np.argsort(-counts)[:5] if counts[j]])
    summary['test_head_share'] = float(support[train > 50].sum() / cm.sum())
    summary['prediction_head_share'] = float(cm[:, train > 50].sum() / cm.sum())
    summary['errors_to_higher_frequency'] = int(sum(wrong[i, train > train[i]].sum() for i in range(len(ids))))
    summary['errors_to_lower_frequency'] = int(sum(wrong[i, train < train[i]].sum() for i in range(len(ids))))
    pairs = []
    per_event = []
    for i, e in enumerate(ids):
        j = int(wrong[i].argmax())
        per_event.append(dict(event_id=int(e), train_frequency=int(train[i]), test_samples=int(support[i]),
                              correct=int(correct[i]), errors=int(errors[i]),
                              top_wrong_event=int(ids[j]), top_wrong_count=int(wrong[i, j]),
                              top_wrong_share_errors=float(wrong[i, j] / max(errors[i], 1))))
        for j in np.flatnonzero(wrong[i]):
            n = int(wrong[i, j])
            share = n / max(int(errors[i]), 1)
            baseline_share = predicted_errors[j] / max(int(wrong.sum()), 1)
            pairs.append(dict(true_event=int(e), wrong_event=int(ids[j]),
                true_train_frequency=int(train[i]), wrong_train_frequency=int(train[j]),
                true_test_samples=int(support[i]), true_errors=int(errors[i]), count=n,
                fraction_of_true_samples=n / max(int(support[i]), 1), share_of_true_errors=share,
                share_of_all_error_predictions_for_target=float(baseline_share),
                error_target_enrichment=float(share / baseline_share),
                reverse_count=int(wrong[j, i]),
                true_description=descriptions[e], wrong_description=descriptions[ids[j]]))
    pairs.sort(key=lambda r: -r['count'])
    write_csv(out / (split + '_directed_confusions.csv'), pairs)
    write_csv(out / (split + '_per_event.csv'), per_event)
    (out / (split + '_summary.json')).write_text(json.dumps(summary, indent=2))
    print(split, json.dumps(summary), flush=True)
    print('TOP COUNT', flush=True)
    for r in pairs[:8]: print(json.dumps(r), flush=True)
    low = [r for r in pairs if 0 < r['true_train_frequency'] <= 50
           and r['wrong_train_frequency'] >= max(51, 5 * r['true_train_frequency'])
           and r['true_test_samples'] >= 10 and r['count'] >= 3]
    low.sort(key=lambda r: (-r['fraction_of_true_samples'], -r['count']))
    print('LOW TO HIGH', flush=True)
    for r in low[:10]: print(json.dumps(r), flush=True)
    concentrated = [r for r in per_event if r['test_samples'] >= 20 and r['errors'] >= 10]
    print('CONCENTRATION', dict(eligible=len(concentrated),
        events_with_half_errors_one_target=sum(r['top_wrong_share_errors'] >= .5 for r in concentrated)), flush=True)
    return pairs


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / 'work_dirs/event_competition_s0_s1'; out.mkdir(exist_ok=True)
    results = {s: analyze(root, s, out) for s in ['s0', 's1']}
    lookup = {(r['true_event'], r['wrong_event']): r for r in results['s1']}
    shared = []
    for r in results['s0']:
        other = lookup.get((r['true_event'], r['wrong_event']))
        if r['count'] >= 3 and other and other['count'] >= 3:
            shared.append(dict(true_event=r['true_event'], wrong_event=r['wrong_event'],
                s0_count=r['count'], s1_count=other['count'],
                s0_fraction=r['fraction_of_true_samples'], s1_fraction=other['fraction_of_true_samples'],
                s0_train_true=r['true_train_frequency'], s1_train_true=other['true_train_frequency'],
                s0_train_wrong=r['wrong_train_frequency'], s1_train_wrong=other['wrong_train_frequency'],
                true_description=r['true_description'], wrong_description=r['wrong_description']))
    write_csv(out / 'shared_confusion_pairs.csv', shared)


if __name__ == '__main__':
    main()

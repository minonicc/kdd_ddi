#!/usr/bin/env python
"""Analyze ranking recovery when top-1 is an incorrect low-frequency event."""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, SequentialSampler

from datasets.builder import build_dataset
from models.builder import build_classifier
from tools.config import Config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    for dataset_cfg in cfg.data.values():
        dataset_cfg.device = args.device
    cfg.model.device = args.device
    cfg.model.leftmodel.device = args.device
    cfg.model.rightmodel.device = args.device

    train_dataset = build_dataset(cfg.data.train)
    test_dataset = build_dataset(cfg.data.zsl_test)
    cfg.model.rightmodel.input_dim = train_dataset.input_dim
    cfg.model.rightmodel.output_dim = test_dataset.dim
    cfg.model.seen_labels = train_dataset.current_dataset_eventid_uni
    cfg.model.zsl_labels = test_dataset.current_dataset_eventid_uni
    cfg.model.gzsl_labels = test_dataset.current_dataset_eventid_uni
    cfg.model.train_rightinput = train_dataset.rightinput
    cfg.model.val_zsl_rightinput = test_dataset.rightinput
    cfg.model.val_gzsl_rightinput = test_dataset.rightinput

    model = build_classifier(cfg.model).to(args.device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device))
    model.eval()
    loader = DataLoader(
        test_dataset,
        sampler=SequentialSampler(test_dataset),
        batch_size=args.batch_size,
        drop_last=False,
    )
    logits, labels = [], []
    for batch in loader:
        with torch.no_grad():
            output = model(batch)
        logits.append(output[1].detach().cpu().numpy())
        labels.append(output[2].detach().cpu().numpy())
    logits = np.concatenate(logits)
    labels = np.concatenate(labels).astype(np.int64)

    order = np.argsort(-logits, axis=1)
    predictions = order[:, 0]
    event_ids = np.asarray(
        [test_dataset.embid2eventid[index] for index in range(logits.shape[1])],
        dtype=np.int64,
    )
    train_file = os.path.join(cfg.data.train.file_dir, cfg.data.train.file_name)
    train_frequency = pd.read_csv(train_file)["event_id"].value_counts()
    class_frequency = np.asarray(
        [train_frequency.get(event_id, 0) for event_id in event_ids], dtype=np.int64
    )
    frequency_rank = pd.Series(class_frequency).rank(method="first")
    frequency_bin = pd.qcut(frequency_rank, 5, labels=False).to_numpy()

    selected = (predictions != labels) & (frequency_bin[predictions] <= 1)
    selected_order = order[selected]
    selected_labels = labels[selected]
    true_bins = frequency_bin[selected_labels]
    true_ranks = np.argmax(selected_order == selected_labels[:, None], axis=1) + 1

    rows = []
    names = ["Q1-low", "Q2", "Q3", "Q4", "Q5-high"]
    for bin_index, name in enumerate(names):
        mask = true_bins == bin_index
        count = int(mask.sum())
        rows.append(
            {
                "true_frequency_bin": name,
                "count": count,
                "share": count / max(1, selected.sum()),
                "true_in_top2": float((true_ranks[mask] <= 2).mean()) if count else np.nan,
                "true_in_top3": float((true_ranks[mask] <= 3).mean()) if count else np.nan,
                "true_in_top5": float((true_ranks[mask] <= 5).mean()) if count else np.nan,
                "mean_true_rank": float(true_ranks[mask].mean()) if count else np.nan,
            }
        )
    result = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez_compressed(
        args.output,
        logits=logits,
        labels=labels,
        event_ids=event_ids,
        class_frequency=class_frequency,
        frequency_bin=frequency_bin,
    )
    print("test_samples={}".format(len(labels)))
    print("wrong_top1_to_bottom40_count={}".format(int(selected.sum())))
    print("wrong_top1_to_bottom40_rate={:.6f}".format(selected.mean()))
    print("overall_true_in_top2={:.6f}".format((true_ranks <= 2).mean()))
    print("overall_true_in_top3={:.6f}".format((true_ranks <= 3).mean()))
    print("overall_true_in_top5={:.6f}".format((true_ranks <= 5).mean()))
    print(result.to_string(index=False, float_format=lambda value: "{:.6f}".format(value)))
    print("saved={}".format(args.output))


if __name__ == "__main__":
    main()

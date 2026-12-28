#!/usr/bin/env python
"""Measure how much DDIE readout attention is assigned to the two drug roots."""

import argparse
import json
import math
import os
import sys
import types
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler
from torch_geometric.utils import softmax as graph_softmax
from torch_scatter import scatter_add

from datasets.builder import build_dataset
from models.builder import build_classifier
from tools.config import Config


class AttentionCapture:
    def __init__(self, readout):
        self.readout = readout
        self.real = None
        self.null = None
        self.node_pair = None

    def __call__(self, nodes, event, node_pair, batch_size):
        query = self.readout.query(event)
        keys = self.readout.key(nodes)
        logits = torch.einsum("nd,cd->nc", keys, query) / math.sqrt(query.size(-1))
        null_logits = torch.einsum("cd,d->c", query, self.readout.null_key)
        null_logits = null_logits.unsqueeze(0).expand(batch_size, -1)
        all_logits = torch.cat([logits, null_logits], dim=0)
        groups = torch.cat(
            [node_pair, torch.arange(batch_size, device=node_pair.device)], dim=0
        )
        attention = graph_softmax(all_logits, groups, num_nodes=batch_size)
        self.real = attention[: node_pair.numel()].detach()
        self.null = attention[node_pair.numel() :].detach()
        self.node_pair = node_pair.detach()
        values = self.readout.value(nodes).unsqueeze(1).expand(-1, event.size(0), -1)
        return scatter_add(
            self.real.unsqueeze(-1) * values,
            node_pair,
            dim=0,
            dim_size=batch_size,
        )


def build(config_path, checkpoint, device):
    cfg = Config.fromfile(config_path)
    for dataset_cfg in cfg.data.values():
        dataset_cfg.device = device
    cfg.model.device = device
    cfg.model.leftmodel.device = device
    cfg.model.rightmodel.device = device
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
    model = build_classifier(cfg.model).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return test_dataset, model


def metric_store():
    return defaultdict(list)


def append_selected(store, name, candidates, capture, graph, correct):
    real = capture.real
    null = capture.null
    node_pair = capture.node_pair
    batch_size = candidates.numel()
    selected = real[
        torch.arange(real.size(0), device=real.device), candidates[node_pair]
    ]
    for batch_index in range(batch_size):
        mask = node_pair == batch_index
        values = selected[mask]
        root_a = real[graph.root_a_index[batch_index], candidates[batch_index]]
        root_b = real[graph.root_b_index[batch_index], candidates[batch_index]]
        root_sum = root_a + root_b
        nonroot = values[2:]
        real_sum = values.sum()
        nonroot_mean = nonroot.mean() if nonroot.numel() else values.new_zeros(())
        root_mean = root_sum / 2.0
        store[name + "_root_a"].append(float(root_a.cpu()))
        store[name + "_root_b"].append(float(root_b.cpu()))
        store[name + "_root_sum"].append(float(root_sum.cpu()))
        store[name + "_null"].append(float(null[batch_index, candidates[batch_index]].cpu()))
        store[name + "_root_share_real"].append(float((root_sum / real_sum.clamp_min(1e-12)).cpu()))
        store[name + "_root_per_node"].append(float(root_mean.cpu()))
        store[name + "_nonroot_per_node"].append(float(nonroot_mean.cpu()))
        store[name + "_root_to_nonroot_ratio"].append(
            float((root_mean / nonroot_mean.clamp_min(1e-12)).cpu())
        )
        store[name + "_top_is_root"].append(
            float(values.argmax() < min(2, values.numel()))
        )
        store[name + "_node_count"].append(float(values.numel()))
        store[name + "_correct"].append(float(correct[batch_index].cpu()))


def append_all_candidates(accumulator, capture, graph):
    real = capture.real
    null = capture.null
    node_pair = capture.node_pair
    for batch_index in range(null.size(0)):
        values = real[node_pair == batch_index]
        root = values[:2]
        nonroot = values[2:]
        root_sum = root.sum(0)
        real_sum = values.sum(0)
        root_mean = root.mean(0)
        nonroot_mean = nonroot.mean(0) if nonroot.numel() else torch.zeros_like(root_mean)
        metrics = {
            "all_root_sum": root_sum,
            "all_null": null[batch_index],
            "all_root_share_real": root_sum / real_sum.clamp_min(1e-12),
            "all_root_per_node": root_mean,
            "all_nonroot_per_node": nonroot_mean,
            "all_root_to_nonroot_ratio": root_mean / nonroot_mean.clamp_min(1e-12),
            "all_top_is_root": (values.argmax(0) < 2).float(),
        }
        for key, value in metrics.items():
            accumulator[key + "_sum"] += float(value.sum().cpu())
            accumulator[key + "_count"] += int(value.numel())


def summarize(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p25": float(np.quantile(array, 0.25)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    dataset, model = build(args.config, args.checkpoint, args.device)
    capture = AttentionCapture(model.kg_readout)
    model.kg_readout.attentive = capture
    original_pack = model.kg_store.pack

    def saving_pack(store, pair_inputs, device):
        graph = original_pack(pair_inputs, device)
        model._root_analysis_graph = graph
        return graph

    model.kg_store.pack = types.MethodType(saving_pack, model.kg_store)
    loader = DataLoader(
        dataset,
        sampler=SequentialSampler(dataset),
        batch_size=args.batch_size,
        drop_last=False,
    )
    store = metric_store()
    all_accumulator = defaultdict(float)
    total = correct_total = 0
    for step, batch in enumerate(loader):
        with torch.no_grad():
            outputs = model(batch)
        logits = outputs[1]
        labels = outputs[2].long()
        predictions = logits.argmax(1)
        correct = predictions == labels
        graph = model._root_analysis_graph
        append_selected(store, "true", labels, capture, graph, correct)
        append_selected(store, "predicted", predictions, capture, graph, correct)
        append_all_candidates(all_accumulator, capture, graph)
        total += labels.numel()
        correct_total += int(correct.sum())
        if (step + 1) % 200 == 0:
            print("processed", total, flush=True)

    result = {
        "samples": total,
        "accuracy": correct_total / total,
        "metrics": {key: summarize(value) for key, value in store.items() if not key.endswith("_correct")},
    }
    result["all_candidates_mean"] = {
        key[:-4]: value / all_accumulator[key[:-4] + "_count"]
        for key, value in all_accumulator.items()
        if key.endswith("_sum")
    }
    true_correct = np.asarray(store["true_correct"], dtype=bool)
    for group_name, mask in (("correct", true_correct), ("wrong", ~true_correct)):
        result[group_name] = {}
        for key, values in store.items():
            if not key.startswith("true_") or key.endswith("_correct"):
                continue
            array = np.asarray(values)
            result[group_name][key] = summarize(array[mask])
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

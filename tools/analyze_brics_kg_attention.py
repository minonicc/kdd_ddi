#!/usr/bin/env python
"""Diagnose fragment/KG DDIE readout attention and paired prediction flips."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import DataLoader, SequentialSampler, Subset
from torch_geometric.utils import softmax as graph_softmax
from torch_scatter import scatter_add

from datasets.builder import build_dataset
from models.builder import build_classifier
from tools.config import Config


def build_model_and_data(config_path, checkpoint, device, max_samples=None):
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
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()
    evaluation_dataset = test_dataset
    if max_samples is not None:
        evaluation_dataset = Subset(test_dataset, range(min(max_samples, len(test_dataset))))
    return cfg, train_dataset, test_dataset, evaluation_dataset, model


class AttentionCapture:
    """Drop-in implementation of PackedDDIEReadout.attentive with saved weights."""

    def __init__(self, readout):
        self.readout = readout
        self.real_attention = None
        self.null_attention = None
        self.node_pair = None

    def __call__(self, nodes, event, node_pair, batch_size):
        candidate_count = event.size(0)
        query = self.readout.query(event)
        if nodes.dim() == 2:
            keys = self.readout.key(nodes)
            real_logits = torch.einsum("nd,cd->nc", keys, query)
            values = self.readout.value(nodes).unsqueeze(1).expand(
                -1, candidate_count, -1
            )
        else:
            keys = self.readout.key(nodes).transpose(0, 1)
            real_logits = torch.einsum("ncd,cd->nc", keys, query)
            values = self.readout.value(nodes).transpose(0, 1)
        real_logits = real_logits / math.sqrt(query.size(-1))
        null_logits = torch.einsum("cd,d->c", query, self.readout.null_key)
        null_logits = null_logits.unsqueeze(0).expand(batch_size, -1)
        all_logits = torch.cat([real_logits, null_logits], dim=0)
        all_groups = torch.cat(
            [node_pair, torch.arange(batch_size, device=node_pair.device)], dim=0
        )
        attention = graph_softmax(all_logits, all_groups, num_nodes=batch_size)
        self.real_attention = attention[: node_pair.numel()].detach()
        self.null_attention = attention[node_pair.numel() :].detach()
        self.node_pair = node_pair.detach()
        return scatter_add(
            self.real_attention.unsqueeze(-1) * values,
            node_pair,
            dim=0,
            dim_size=batch_size,
        )


def fragment_smiles_by_drug(left_model):
    result = {}
    for drug_name, smiles in left_model.drugname_smiles.items():
        mol = Chem.MolFromSmiles(smiles)
        graph = left_model._graph_cache[drug_name]
        labels = []
        for fragment_index in range(graph.num_fragments):
            atom_ids = torch.nonzero(
                graph.atom_to_fragment == fragment_index, as_tuple=False
            ).flatten().tolist()
            label = Chem.MolFragmentToSmiles(
                mol, atomsToUse=atom_ids, canonical=True, isomericSmiles=True
            )
            labels.append(label)
        result[str(drug_name)] = labels
    return result


def inverse_vocab(mapping):
    return {int(value): str(key) for key, value in mapping.items()}


def batch_distribution_stats(capture, labels, comparison):
    """Vectorized true/strongest-other summaries for a packed attention batch."""
    batch_size = labels.numel()
    candidate_count = capture.real_attention.size(1)
    counts = torch.bincount(capture.node_pair, minlength=batch_size)
    max_nodes = int(counts.max())
    padded = capture.real_attention.new_zeros(batch_size, max_nodes, candidate_count)
    mask = torch.zeros(
        batch_size, max_nodes, dtype=torch.bool, device=capture.real_attention.device
    )
    starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    positions = torch.arange(
        capture.node_pair.numel(), device=capture.node_pair.device
    ) - starts[capture.node_pair]
    padded[capture.node_pair, positions] = capture.real_attention
    mask[capture.node_pair, positions] = True

    true_index = labels.view(-1, 1, 1).expand(-1, max_nodes, 1)
    other_index = comparison.view(-1, 1, 1).expand(-1, max_nodes, 1)
    true_real = padded.gather(2, true_index).squeeze(2)
    other_real = padded.gather(2, other_index).squeeze(2)
    true_null = capture.null_attention.gather(1, labels.unsqueeze(1))
    other_null = capture.null_attention.gather(1, comparison.unsqueeze(1))
    # Some legacy text tensors are float64 while graph tensors are float32.
    # Analyze probabilities in one stable dtype without changing model outputs.
    true_probs = torch.cat([true_real, true_null], dim=1).float()
    other_probs = torch.cat([other_real, other_null], dim=1).float()
    full_mask = torch.cat(
        [mask, torch.ones(batch_size, 1, dtype=torch.bool, device=mask.device)], dim=1
    )
    true_np = true_probs.detach().cpu().numpy().astype(np.float64, copy=False)
    other_np = other_probs.detach().cpu().numpy().astype(np.float64, copy=False)
    mask_np = full_mask.detach().cpu().numpy()
    counts_np = counts.detach().cpu().numpy()
    starts_np = starts.detach().cpu().numpy()
    eps = np.finfo(np.float64).eps

    def summarize(probs):
        safe = np.clip(probs, eps, None)
        entropy = -np.where(mask_np, probs * np.log(safe), 0.0).sum(1)
        entropy = entropy / np.log(np.maximum(2, counts_np + 1))
        real_masked = np.where(mask_np[:, :-1], probs[:, :-1], -1.0)
        return {
            "entropy": entropy,
            "max_real": real_masked.max(1),
            "null": probs[:, -1],
            "effective_nodes": 1.0 / np.clip(np.square(probs).sum(1), eps, None),
            "top_local": real_masked.argmax(1),
        }

    midpoint = 0.5 * (true_np + other_np)
    js = 0.5 * (
        np.where(mask_np, true_np * (np.log(np.clip(true_np, eps, None)) - np.log(np.clip(midpoint, eps, None))), 0.0).sum(1)
        + np.where(mask_np, other_np * (np.log(np.clip(other_np, eps, None)) - np.log(np.clip(midpoint, eps, None))), 0.0).sum(1)
    )
    result = summarize(true_np)
    result["js_to_top_other"] = js
    for key, value in summarize(other_np).items():
        result["other_" + key] = value
    result["node_count"] = counts_np
    result["top_global"] = starts_np + result["top_local"]
    return result


def attach_captures(model):
    fragment_capture = AttentionCapture(model.readout)
    kg_capture = AttentionCapture(model.kg_readout)
    model.readout.attentive = fragment_capture
    model.kg_readout.attentive = kg_capture
    original_pack = model.kg_store.pack

    def saving_pack(store_self, pair_inputs, device):
        graph = original_pack(pair_inputs, device)
        model._attention_analysis_kg_graph = graph
        return graph

    model.kg_store.pack = types.MethodType(saving_pack, model.kg_store)
    return fragment_capture, kg_capture


def batch_pair_names(batch):
    return [str(value) for value in batch[0][0]], [str(value) for value in batch[0][1]]


def evaluate_model(
    model,
    dataset,
    batch_size,
    device,
    capture_attention=False,
    fragment_labels=None,
):
    loader = DataLoader(
        dataset,
        sampler=SequentialSampler(dataset),
        batch_size=batch_size,
        drop_last=False,
    )
    fragment_capture = kg_capture = None
    entity_vocab = type_vocab = None
    if capture_attention:
        fragment_capture, kg_capture = attach_captures(model)
        entity_vocab = inverse_vocab(model.kg_store.feature_vocabs["entity"])
        type_vocab = inverse_vocab(model.kg_store.feature_vocabs["type"])

    all_labels, all_predictions, all_true_ranks, all_margins = [], [], [], []
    attention_rows = []
    sample_offset = 0
    for batch in loader:
        with torch.no_grad():
            outputs = model(batch)
        logits = outputs[1]
        labels = outputs[2].long()
        order = logits.argsort(dim=1, descending=True)
        predictions = order[:, 0]
        true_ranks = (order == labels.unsqueeze(1)).nonzero(as_tuple=False)[:, 1] + 1
        top_other_logits = logits.clone()
        top_other_logits.scatter_(1, labels.unsqueeze(1), -torch.inf)
        top_other = top_other_logits.argmax(dim=1)
        margins = logits.gather(1, labels.unsqueeze(1)).squeeze(1) - top_other_logits.max(1).values

        all_labels.append(labels.cpu().numpy())
        all_predictions.append(predictions.cpu().numpy())
        all_true_ranks.append(true_ranks.cpu().numpy())
        all_margins.append(margins.cpu().numpy())

        if capture_attention:
            drug_a, drug_b = batch_pair_names(batch)
            kg_graph = model._attention_analysis_kg_graph
            fragment_stats = batch_distribution_stats(
                fragment_capture, labels, top_other
            )
            kg_stats = batch_distribution_stats(kg_capture, labels, top_other)
            kg_node_ids = kg_graph.node_ids.detach().cpu().numpy()
            kg_node_types = kg_graph.node_types.detach().cpu().numpy()
            kg_distance_a = kg_graph.distance_to_a.detach().cpu().numpy()
            kg_distance_b = kg_graph.distance_to_b.detach().cpu().numpy()
            for row_index in range(labels.numel()):
                true_id = int(labels[row_index])
                other_id = int(top_other[row_index])
                row = {
                    "sample_index": sample_offset + row_index,
                    "label": true_id,
                    "prediction": int(predictions[row_index]),
                    "top_other": other_id,
                    "correct": bool(predictions[row_index] == labels[row_index]),
                    "drug_a": drug_a[row_index],
                    "drug_b": drug_b[row_index],
                }
                for prefix, stats_batch in (
                    ("fragment", fragment_stats),
                    ("kg", kg_stats),
                ):
                    stats = {
                        key: values[row_index] for key, values in stats_batch.items()
                    }
                    row.update({prefix + "_" + key: value for key, value in stats.items()})
                    top_global = int(stats["top_global"])
                    if prefix == "fragment":
                        count_a = len(fragment_labels[drug_a[row_index]])
                        if stats["top_local"] < count_a:
                            side = "A"
                            local = stats["top_local"]
                            evidence = fragment_labels[drug_a[row_index]][local]
                        else:
                            side = "B"
                            local = stats["top_local"] - count_a
                            evidence = fragment_labels[drug_b[row_index]][local]
                        row["fragment_top_side"] = side
                        row["fragment_top_evidence"] = evidence
                    else:
                        node_id = int(kg_node_ids[top_global])
                        node_type = int(kg_node_types[top_global])
                        row["kg_top_entity"] = entity_vocab.get(node_id, str(node_id))
                        row["kg_top_type"] = type_vocab.get(node_type, str(node_type))
                        row["kg_top_distance_a"] = int(kg_distance_a[top_global])
                        row["kg_top_distance_b"] = int(kg_distance_b[top_global])
                attention_rows.append(row)
            sample_offset += labels.numel()

    return {
        "labels": np.concatenate(all_labels),
        "predictions": np.concatenate(all_predictions),
        "true_ranks": np.concatenate(all_true_ranks),
        "margins": np.concatenate(all_margins),
        "attention": pd.DataFrame(attention_rows) if attention_rows else None,
    }


def flip_summary(reference, ablation, frequency_bin):
    labels = reference["labels"]
    ref_correct = reference["predictions"] == labels
    abl_correct = ablation["predictions"] == labels
    groups = {
        "both_correct": ref_correct & abl_correct,
        "reference_only_correct": ref_correct & ~abl_correct,
        "ablation_only_correct": ~ref_correct & abl_correct,
        "both_wrong": ~ref_correct & ~abl_correct,
    }
    rows = []
    for name, mask in groups.items():
        rows.append({"frequency_bin": "all", "group": name, "count": int(mask.sum()), "rate": float(mask.mean())})
        for bin_id in range(5):
            selected = frequency_bin == bin_id
            rows.append(
                {
                    "frequency_bin": f"Q{bin_id + 1}",
                    "group": name,
                    "count": int((mask & selected).sum()),
                    "rate": float(mask[selected].mean()) if selected.any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def attention_group_summary(frame, prefix):
    columns = [
        f"{prefix}_entropy",
        f"{prefix}_max_real",
        f"{prefix}_null",
        f"{prefix}_effective_nodes",
        f"{prefix}_js_to_top_other",
        f"{prefix}_other_entropy",
        f"{prefix}_other_max_real",
        f"{prefix}_other_null",
    ]
    return frame.groupby("correct")[columns].agg(["mean", "median", "std"])


def event_consistency(frame, prefix, min_samples=20):
    evidence_column = f"{prefix}_top_evidence" if prefix == "fragment" else "kg_top_entity"
    rows = []
    for label, group in frame.groupby("label"):
        if len(group) < min_samples:
            continue
        counts = Counter(group[evidence_column])
        top_value, top_count = counts.most_common(1)[0]
        rows.append(
            {
                "label": int(label),
                "samples": len(group),
                "unique_top_evidence": len(counts),
                "mode_evidence": top_value,
                "mode_share": top_count / len(group),
                "mean_entropy": group[f"{prefix}_entropy"].mean(),
                "mean_null": group[f"{prefix}_null"].mean(),
                "mean_js_to_top_other": group[f"{prefix}_js_to_top_other"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["mode_share", "samples"], ascending=[False, False])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-config", required=True)
    parser.add_argument("--full-checkpoint", required=True)
    parser.add_argument("--no-fragment-config", required=True)
    parser.add_argument("--no-fragment-checkpoint", required=True)
    parser.add_argument("--no-kg-config", required=True)
    parser.add_argument("--no-kg-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    cfg, train_dataset, test_dataset, eval_dataset, full_model = build_model_and_data(
        args.full_config, args.full_checkpoint, args.device, args.max_samples
    )
    fragment_labels = fragment_smiles_by_drug(full_model.Leftmodel)
    full = evaluate_model(
        full_model,
        eval_dataset,
        args.batch_size,
        args.device,
        capture_attention=True,
        fragment_labels=fragment_labels,
    )
    attention = full.pop("attention")
    attention.to_csv(os.path.join(args.output_dir, "attention_samples.csv"), index=False)
    del full_model
    torch.cuda.empty_cache()

    _, _, _, no_fragment_dataset, no_fragment_model = build_model_and_data(
        args.no_fragment_config,
        args.no_fragment_checkpoint,
        args.device,
        args.max_samples,
    )
    no_fragment = evaluate_model(
        no_fragment_model, no_fragment_dataset, args.batch_size, args.device
    )
    no_fragment.pop("attention")
    del no_fragment_model
    torch.cuda.empty_cache()

    _, _, _, no_kg_dataset, no_kg_model = build_model_and_data(
        args.no_kg_config, args.no_kg_checkpoint, args.device, args.max_samples
    )
    no_kg = evaluate_model(no_kg_model, no_kg_dataset, args.batch_size, args.device)
    no_kg.pop("attention")

    if not (
        np.array_equal(full["labels"], no_fragment["labels"])
        and np.array_equal(full["labels"], no_kg["labels"])
    ):
        raise RuntimeError("Model evaluations did not produce aligned labels")

    train_file = os.path.join(cfg.data.train.file_dir, cfg.data.train.file_name)
    train_frequency = pd.read_csv(train_file)["event_id"].value_counts()
    event_ids = np.asarray(
        [test_dataset.embid2eventid[index] for index in range(197)], dtype=np.int64
    )
    class_frequency = np.asarray(
        [train_frequency.get(event_id, 0) for event_id in event_ids], dtype=np.int64
    )
    frequency_rank = pd.Series(class_frequency).rank(method="first")
    class_bin = pd.qcut(frequency_rank, 5, labels=False).to_numpy()
    sample_bin = class_bin[full["labels"]]

    fragment_flips = flip_summary(full, no_fragment, sample_bin)
    kg_flips = flip_summary(full, no_kg, sample_bin)
    fragment_flips.to_csv(os.path.join(args.output_dir, "fragment_attention_flips.csv"), index=False)
    kg_flips.to_csv(os.path.join(args.output_dir, "kg_attention_flips.csv"), index=False)
    attention_group_summary(attention, "fragment").to_csv(
        os.path.join(args.output_dir, "fragment_attention_correct_wrong.csv")
    )
    attention_group_summary(attention, "kg").to_csv(
        os.path.join(args.output_dir, "kg_attention_correct_wrong.csv")
    )
    event_consistency(attention, "fragment").to_csv(
        os.path.join(args.output_dir, "fragment_event_consistency.csv"), index=False
    )
    event_consistency(attention, "kg").to_csv(
        os.path.join(args.output_dir, "kg_event_consistency.csv"), index=False
    )

    prediction_frame = pd.DataFrame(
        {
            "label": full["labels"],
            "frequency_bin": sample_bin + 1,
            "full_prediction": full["predictions"],
            "no_fragment_prediction": no_fragment["predictions"],
            "no_kg_prediction": no_kg["predictions"],
            "full_true_rank": full["true_ranks"],
            "no_fragment_true_rank": no_fragment["true_ranks"],
            "no_kg_true_rank": no_kg["true_ranks"],
            "full_margin": full["margins"],
            "no_fragment_margin": no_fragment["margins"],
            "no_kg_margin": no_kg["margins"],
        }
    )
    prediction_frame.to_csv(os.path.join(args.output_dir, "predictions.csv"), index=False)

    summary = {
        "samples": int(len(full["labels"])),
        "full_accuracy": float((full["predictions"] == full["labels"]).mean()),
        "no_fragment_accuracy": float(
            (no_fragment["predictions"] == no_fragment["labels"]).mean()
        ),
        "no_kg_accuracy": float((no_kg["predictions"] == no_kg["labels"]).mean()),
        "mean_fragment_count": float(attention["fragment_node_count"].mean()),
        "median_fragment_count": float(attention["fragment_node_count"].median()),
        "mean_kg_count": float(attention["kg_node_count"].mean()),
        "median_kg_count": float(attention["kg_node_count"].median()),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

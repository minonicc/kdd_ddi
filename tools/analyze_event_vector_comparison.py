#!/usr/bin/env python
"""Paired prediction flips and learned-vs-text event scale diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    precision_recall_fscore_support,
    recall_score,
)

from datasets.builder import build_dataset
from models.builder import build_right
from tools.config import Config


MODEL_FILES = {
    "semantic": "semantic.npz",
    "hybrid_both": "hybrid_both.npz",
    "learned_query_text": "learned_query_text.npz",
    "hybrid_query_text": "hybrid_query_text.npz",
    "learned_only": "learned_only.npz",
}


def json_value(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def model_metrics(logits, labels):
    prediction = logits.argmax(axis=1)
    return {
        "ACC": accuracy_score(labels, prediction),
        "Macro-F1": f1_score(labels, prediction, average="macro", zero_division=0),
        "Macro-Precision": precision_score(
            labels, prediction, average="macro", zero_division=0
        ),
        "Macro-Recall": recall_score(
            labels, prediction, average="macro", zero_division=0
        ),
    }


def true_margin(logits, labels):
    true = logits[np.arange(len(labels)), labels]
    other = logits.copy()
    other[np.arange(len(labels)), labels] = -np.inf
    return true - other.max(axis=1)


def true_rank(logits, labels):
    order = np.argsort(-logits, axis=1)
    return np.argmax(order == labels[:, None], axis=1) + 1


def summarize_group(mask, labels, class_frequency, margin_before, margin_after):
    count = int(mask.sum())
    if not count:
        return {"count": 0}
    frequencies = class_frequency[labels[mask]]
    return {
        "count": count,
        "share": float(mask.mean()),
        "mean_true_class_frequency": float(frequencies.mean()),
        "median_true_class_frequency": float(np.median(frequencies)),
        "mean_margin_before": float(margin_before[mask].mean()),
        "mean_margin_after": float(margin_after[mask].mean()),
        "mean_margin_change": float((margin_after[mask] - margin_before[mask]).mean()),
    }


def compare_models(name, reference, target, descriptions):
    labels = reference["labels"]
    class_frequency = reference["class_frequency"]
    frequency_bin = reference["frequency_bin"]
    ref_logits = reference["logits"]
    target_logits = target["logits"]
    ref_prediction = ref_logits.argmax(axis=1)
    target_prediction = target_logits.argmax(axis=1)
    ref_correct = ref_prediction == labels
    target_correct = target_prediction == labels
    changed = ref_prediction != target_prediction
    wrong_to_right = ~ref_correct & target_correct
    right_to_wrong = ref_correct & ~target_correct
    both_correct = ref_correct & target_correct
    both_wrong = ~ref_correct & ~target_correct
    margin_before = true_margin(ref_logits, labels)
    margin_after = true_margin(target_logits, labels)
    rank_before = true_rank(ref_logits, labels)
    rank_after = true_rank(target_logits, labels)
    class_ids = np.arange(len(class_frequency))
    ref_precision, ref_recall, ref_f1, _ = precision_recall_fscore_support(
        labels, ref_prediction, labels=class_ids, zero_division=0
    )
    target_precision, target_recall, target_f1, _ = precision_recall_fscore_support(
        labels, target_prediction, labels=class_ids, zero_division=0
    )
    f1_delta = target_f1 - ref_f1
    frequency_f1_rho, frequency_f1_p = spearmanr(class_frequency, f1_delta)

    summary = {
        "comparison": name,
        "reference_metrics": model_metrics(ref_logits, labels),
        "target_metrics": model_metrics(target_logits, labels),
        "changed_prediction": summarize_group(
            changed, labels, class_frequency, margin_before, margin_after
        ),
        "wrong_to_right": summarize_group(
            wrong_to_right, labels, class_frequency, margin_before, margin_after
        ),
        "right_to_wrong": summarize_group(
            right_to_wrong, labels, class_frequency, margin_before, margin_after
        ),
        "both_correct": summarize_group(
            both_correct, labels, class_frequency, margin_before, margin_after
        ),
        "both_wrong": summarize_group(
            both_wrong, labels, class_frequency, margin_before, margin_after
        ),
        "net_correct": int(wrong_to_right.sum() - right_to_wrong.sum()),
        "class_level": {
            "f1_improved_classes": int((f1_delta > 1e-12).sum()),
            "f1_worsened_classes": int((f1_delta < -1e-12).sum()),
            "f1_unchanged_classes": int((np.abs(f1_delta) <= 1e-12).sum()),
            "frequency_spearman_f1_delta": float(frequency_f1_rho),
            "frequency_spearman_p": float(frequency_f1_p),
        },
    }

    if changed.any():
        old_frequency = class_frequency[ref_prediction[changed]]
        new_frequency = class_frequency[target_prediction[changed]]
        summary["changed_prediction_frequency_direction"] = {
            "toward_lower_frequency": float((new_frequency < old_frequency).mean()),
            "same_frequency": float((new_frequency == old_frequency).mean()),
            "toward_higher_frequency": float((new_frequency > old_frequency).mean()),
            "median_new_over_old_frequency": float(
                np.median(new_frequency / np.maximum(old_frequency, 1))
            ),
        }

    rows = []
    bin_names = ["Q1-low", "Q2", "Q3", "Q4", "Q5-high"]
    true_bins = frequency_bin[labels]
    for bin_id, bin_name in enumerate(bin_names):
        selected = true_bins == bin_id
        rows.append(
            {
                "comparison": name,
                "frequency_bin": bin_name,
                "samples": int(selected.sum()),
                "reference_acc": float(ref_correct[selected].mean()),
                "target_acc": float(target_correct[selected].mean()),
                "acc_delta": float(
                    target_correct[selected].mean() - ref_correct[selected].mean()
                ),
                "wrong_to_right": int((wrong_to_right & selected).sum()),
                "right_to_wrong": int((right_to_wrong & selected).sum()),
                "net_correct": int(
                    (wrong_to_right & selected).sum()
                    - (right_to_wrong & selected).sum()
                ),
                "prediction_changed": int((changed & selected).sum()),
                "mean_rank_change": float(
                    (rank_after[selected] - rank_before[selected]).mean()
                ),
                "reference_macro_f1": float(ref_f1[frequency_bin == bin_id].mean()),
                "target_macro_f1": float(target_f1[frequency_bin == bin_id].mean()),
                "macro_f1_delta": float(
                    target_f1[frequency_bin == bin_id].mean()
                    - ref_f1[frequency_bin == bin_id].mean()
                ),
                "macro_precision_delta": float(
                    target_precision[frequency_bin == bin_id].mean()
                    - ref_precision[frequency_bin == bin_id].mean()
                ),
                "macro_recall_delta": float(
                    target_recall[frequency_bin == bin_id].mean()
                    - ref_recall[frequency_bin == bin_id].mean()
                ),
            }
        )

    event_rows = []
    for local_id, event_id in enumerate(reference["event_ids"]):
        selected = labels == local_id
        if not selected.any():
            continue
        event_rows.append(
            {
                "comparison": name,
                "local_id": local_id,
                "event_id": int(event_id),
                "train_frequency": int(class_frequency[local_id]),
                "frequency_bin": bin_names[int(frequency_bin[local_id])],
                "samples": int(selected.sum()),
                "reference_correct": int((ref_correct & selected).sum()),
                "target_correct": int((target_correct & selected).sum()),
                "net_correct": int(
                    (target_correct & selected).sum()
                    - (ref_correct & selected).sum()
                ),
                "wrong_to_right": int((wrong_to_right & selected).sum()),
                "right_to_wrong": int((right_to_wrong & selected).sum()),
                "reference_precision": float(ref_precision[local_id]),
                "target_precision": float(target_precision[local_id]),
                "precision_delta": float(
                    target_precision[local_id] - ref_precision[local_id]
                ),
                "reference_recall": float(ref_recall[local_id]),
                "target_recall": float(target_recall[local_id]),
                "recall_delta": float(target_recall[local_id] - ref_recall[local_id]),
                "reference_f1": float(ref_f1[local_id]),
                "target_f1": float(target_f1[local_id]),
                "f1_delta": float(f1_delta[local_id]),
                "description": descriptions.get(int(event_id), ""),
            }
        )
    return summary, pd.DataFrame(rows), pd.DataFrame(event_rows)


def cosine(first, second):
    denominator = first.norm(dim=-1) * second.norm(dim=-1)
    return (first * second).sum(dim=-1) / denominator.clamp_min(1e-12)


def scale_stats(text, residual, frequency, projection=None):
    if projection is not None:
        text = text @ projection.T
        residual = residual @ projection.T
    hybrid = text + residual
    text_norm = text.norm(dim=-1)
    residual_norm = residual.norm(dim=-1)
    ratio = residual_norm / text_norm.clamp_min(1e-12)
    hybrid_cos_text = cosine(hybrid, text)
    hybrid_cos_residual = cosine(hybrid, residual)
    rho_ratio, p_ratio = spearmanr(frequency, ratio.detach().cpu().numpy())
    return {
        "text_norm_mean": float(text_norm.mean()),
        "text_norm_median": float(text_norm.median()),
        "residual_norm_mean": float(residual_norm.mean()),
        "residual_norm_median": float(residual_norm.median()),
        "residual_over_text_mean": float(ratio.mean()),
        "residual_over_text_median": float(ratio.median()),
        "residual_larger_than_text_fraction": float((ratio > 1).float().mean()),
        "hybrid_cosine_to_text_mean": float(hybrid_cos_text.mean()),
        "hybrid_cosine_to_text_median": float(hybrid_cos_text.median()),
        "hybrid_cosine_to_residual_mean": float(hybrid_cos_residual.mean()),
        "hybrid_cosine_to_residual_median": float(hybrid_cos_residual.median()),
        "frequency_spearman_residual_over_text": float(rho_ratio),
        "frequency_spearman_p": float(p_ratio),
    }


def event_scale_diagnostics(config_path, checkpoint, event_ids, frequency):
    cfg = Config.fromfile(config_path)
    for dataset_cfg in cfg.data.values():
        dataset_cfg.device = "cpu"
    train_dataset = build_dataset(cfg.data.train)
    test_dataset = build_dataset(cfg.data.zsl_test)
    cfg.model.rightmodel.input_dim = train_dataset.input_dim
    cfg.model.rightmodel.output_dim = test_dataset.dim
    cfg.model.rightmodel.device = "cpu"
    right = build_right(cfg.model.rightmodel)
    state = torch.load(checkpoint, map_location="cpu")
    right_state = {
        key[len("Rightmodel.") :]: value
        for key, value in state.items()
        if key.startswith("Rightmodel.")
    }
    right.load_state_dict(right_state)
    right.eval()
    with torch.no_grad():
        event_tokens, _, _ = right([None, None, None], test_dataset.rightinput)
        text = event_tokens.mean(dim=1)
    residual_table = state["event_residual_fusion.residual.weight"]
    residual = residual_table[torch.as_tensor(event_ids, dtype=torch.long)]
    fragment_query = state["readout.query.weight"]
    scorer_event_projection = state["scorer.0.weight"][:, : text.size(1)]
    return {
        "raw_event_space": scale_stats(text, residual, frequency),
        "fragment_query_projection": scale_stats(
            text, residual, frequency, fragment_query
        ),
        "final_scorer_event_projection": scale_stats(
            text, residual, frequency, scorer_event_projection
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hybrid-config", required=True)
    parser.add_argument("--hybrid-checkpoint", required=True)
    parser.add_argument(
        "--all-events",
        default="data/KnowDDI/drugbank_true_s0/DDI_final1.5.csv",
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    models = {
        name: dict(np.load(os.path.join(args.input_dir, filename)))
        for name, filename in MODEL_FILES.items()
    }
    reference = models["semantic"]
    for name, data in models.items():
        for key in ("labels", "event_ids", "class_frequency", "frequency_bin"):
            if not np.array_equal(reference[key], data[key]):
                raise ValueError(f"{name} has mismatched {key}")

    all_events = pd.read_csv(args.all_events)
    descriptions = (
        all_events.drop_duplicates("event_id")
        .set_index("event_id")["description"]
        .to_dict()
    )
    metrics = {
        name: model_metrics(data["logits"], data["labels"])
        for name, data in models.items()
    }

    comparisons = [
        ("semantic_to_hybrid_both", "semantic", "hybrid_both"),
        ("learned_only_to_hybrid_both", "learned_only", "hybrid_both"),
        (
            "semantic_to_hybrid_query_text",
            "semantic",
            "hybrid_query_text",
        ),
        (
            "semantic_to_learned_query_text",
            "semantic",
            "learned_query_text",
        ),
        (
            "learned_query_text_to_hybrid_query_text",
            "learned_query_text",
            "hybrid_query_text",
        ),
        (
            "learned_query_text_to_hybrid_both",
            "learned_query_text",
            "hybrid_both",
        ),
        (
            "hybrid_query_text_to_hybrid_both",
            "hybrid_query_text",
            "hybrid_both",
        ),
    ]
    summaries = {}
    bin_frames = []
    event_frames = []
    for comparison_name, reference_name, target_name in comparisons:
        summary, bins, events = compare_models(
            comparison_name,
            models[reference_name],
            models[target_name],
            descriptions,
        )
        summaries[comparison_name] = summary
        bin_frames.append(bins)
        event_frames.append(events)

    scale = event_scale_diagnostics(
        args.hybrid_config,
        args.hybrid_checkpoint,
        reference["event_ids"],
        reference["class_frequency"],
    )
    report = {
        "sample_count": int(len(reference["labels"])),
        "metrics": metrics,
        "comparisons": summaries,
        "hybrid_scale_diagnostics": scale,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump(report, handle, indent=2, default=json_value)
    pd.concat(bin_frames, ignore_index=True).to_csv(
        os.path.join(args.output_dir, "frequency_bin_flips.csv"), index=False
    )
    pd.concat(event_frames, ignore_index=True).to_csv(
        os.path.join(args.output_dir, "event_flips.csv"), index=False
    )
    print(json.dumps(report, indent=2, default=json_value))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Compare fragment/KG query branches at sample and event levels."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, precision_score, recall_score


def load_npz(path):
    values = np.load(path)
    return {
        "labels": values["labels"].astype(np.int64),
        "predictions": values["logits"].argmax(axis=1).astype(np.int64),
        "event_ids": values["event_ids"].astype(np.int64),
        "class_frequency": values["class_frequency"].astype(np.int64),
        "frequency_bin": values["frequency_bin"].astype(np.int64),
    }


def metrics(labels, predictions):
    return {
        "ACC": float((labels == predictions).mean()),
        "Macro-F1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "Macro-Precision": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "Macro-Recall": float(
            recall_score(labels, predictions, average="macro", zero_division=0)
        ),
    }


def pairwise(reference_name, target_name, models):
    labels = models[reference_name]["labels"]
    reference = models[reference_name]["predictions"]
    target = models[target_name]["predictions"]
    reference_correct = reference == labels
    target_correct = target == labels
    result = {
        "comparison": f"{reference_name}_to_{target_name}",
        "reference": reference_name,
        "target": target_name,
        "same_prediction": int((reference == target).sum()),
        "changed_prediction": int((reference != target).sum()),
        "both_correct": int((reference_correct & target_correct).sum()),
        "both_wrong": int((~reference_correct & ~target_correct).sum()),
        "wrong_to_right": int((~reference_correct & target_correct).sum()),
        "right_to_wrong": int((reference_correct & ~target_correct).sum()),
    }
    result["net_correct"] = result["wrong_to_right"] - result["right_to_wrong"]
    return result


def event_rows(models, descriptions):
    labels = models["no_query"]["labels"]
    event_ids = models["no_query"]["event_ids"]
    frequency = models["no_query"]["class_frequency"]
    frequency_bin = models["no_query"]["frequency_bin"]
    names = list(models)
    rows = []
    for local_id, event_id in enumerate(event_ids):
        selected = labels == local_id
        row = {
            "local_id": local_id,
            "event_id": int(event_id),
            "train_frequency": int(frequency[local_id]),
            "frequency_bin": int(frequency_bin[local_id]) + 1,
            "test_samples": int(selected.sum()),
            "description": descriptions.get(int(event_id), ""),
        }
        for name in names:
            correct = models[name]["predictions"][selected] == local_id
            row[f"{name}_correct"] = int(correct.sum())
            row[f"{name}_recall"] = float(correct.mean()) if selected.any() else 0.0
            row[f"{name}_net_vs_no_query"] = (
                row[f"{name}_correct"]
                - int((models["no_query"]["predictions"][selected] == local_id).sum())
            )
        rows.append(row)
    return pd.DataFrame(rows)


def complementarity(regime, fragment_name, kg_name, models, events):
    labels = models["no_query"]["labels"]
    baseline_correct = models["no_query"]["predictions"] == labels
    fragment_correct = models[fragment_name]["predictions"] == labels
    kg_correct = models[kg_name]["predictions"] == labels
    fragment_fixes = ~baseline_correct & fragment_correct
    kg_fixes = ~baseline_correct & kg_correct
    intersection = fragment_fixes & kg_fixes
    union = fragment_fixes | kg_fixes

    fragment_delta = events[f"{fragment_name}_net_vs_no_query"].to_numpy()
    kg_delta = events[f"{kg_name}_net_vs_no_query"].to_numpy()
    fragment_help = fragment_delta > 0
    kg_help = kg_delta > 0
    class_union = fragment_help | kg_help
    rho, p_value = spearmanr(fragment_delta, kg_delta)
    return {
        "regime": regime,
        "sample_fixes_vs_no_query": {
            "fragment": int(fragment_fixes.sum()),
            "kg": int(kg_fixes.sum()),
            "both": int(intersection.sum()),
            "fragment_only": int((fragment_fixes & ~kg_fixes).sum()),
            "kg_only": int((kg_fixes & ~fragment_fixes).sum()),
            "union": int(union.sum()),
            "jaccard": float(intersection.sum() / max(1, union.sum())),
        },
        "positive_net_event_sets_vs_no_query": {
            "fragment": int(fragment_help.sum()),
            "kg": int(kg_help.sum()),
            "both": int((fragment_help & kg_help).sum()),
            "fragment_only": int((fragment_help & ~kg_help).sum()),
            "kg_only": int((kg_help & ~fragment_help).sum()),
            "union": int(class_union.sum()),
            "jaccard": float(
                (fragment_help & kg_help).sum() / max(1, class_union.sum())
            ),
            "spearman_net_correct_delta": float(rho),
            "spearman_p": float(p_value),
        },
        "direct_fragment_vs_kg": {
            "fragment_only_correct": int((fragment_correct & ~kg_correct).sum()),
            "kg_only_correct": int((kg_correct & ~fragment_correct).sum()),
            "both_correct": int((fragment_correct & kg_correct).sum()),
            "both_wrong": int((~fragment_correct & ~kg_correct).sum()),
            "events_fragment_more_correct": int((fragment_delta > kg_delta).sum()),
            "events_kg_more_correct": int((kg_delta > fragment_delta).sum()),
            "events_equal": int((fragment_delta == kg_delta).sum()),
        },
    }


def joint_fusion_diagnostic(fragment_name, kg_name, joint_name, models):
    labels = models[joint_name]["labels"]
    fragment = models[fragment_name]["predictions"] == labels
    kg = models[kg_name]["predictions"] == labels
    joint = models[joint_name]["predictions"] == labels
    single_union = fragment | kg
    lost = ~joint & single_union
    gained = joint & ~single_union
    return {
        "joint": joint_name,
        "single_oracle_union_correct": int(single_union.sum()),
        "single_oracle_union_accuracy": float(single_union.mean()),
        "joint_correct": int(joint.sum()),
        "joint_accuracy": float(joint.mean()),
        "joint_wrong_but_any_single_correct": int(lost.sum()),
        "joint_wrong_but_both_singles_correct": int((~joint & fragment & kg).sum()),
        "joint_wrong_fragment_only_correct": int((~joint & fragment & ~kg).sum()),
        "joint_wrong_kg_only_correct": int((~joint & ~fragment & kg).sum()),
        "joint_correct_but_both_singles_wrong": int(gained.sum()),
        "net_joint_gain_over_fragment": int(joint.sum() - fragment.sum()),
        "net_joint_gain_over_kg": int(joint.sum() - kg.sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-query", required=True)
    parser.add_argument("--fragment-hybrid", required=True)
    parser.add_argument("--kg-hybrid", required=True)
    parser.add_argument("--both-hybrid", required=True)
    parser.add_argument("--semantic-predictions", required=True)
    parser.add_argument("--reference-npz", required=True)
    parser.add_argument("--all-events", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    no_query = load_npz(args.no_query)
    fragment_hybrid = load_npz(args.fragment_hybrid)
    kg_hybrid = load_npz(args.kg_hybrid)
    both_hybrid = load_npz(args.both_hybrid)
    reference = load_npz(args.reference_npz)
    semantic_frame = pd.read_csv(args.semantic_predictions)
    models = {
        "no_query": no_query,
        "fragment_semantic": {
            **reference,
            "predictions": semantic_frame["no_kg_prediction"].to_numpy(np.int64),
        },
        "kg_semantic": {
            **reference,
            "predictions": semantic_frame["no_fragment_prediction"].to_numpy(np.int64),
        },
        "both_semantic": {
            **reference,
            "predictions": semantic_frame["full_prediction"].to_numpy(np.int64),
        },
        "fragment_hybrid": fragment_hybrid,
        "kg_hybrid": kg_hybrid,
        "both_hybrid": both_hybrid,
    }
    for name, model in models.items():
        if not np.array_equal(no_query["labels"], model["labels"]):
            raise ValueError(f"{name} has mismatched labels")
        if not np.array_equal(no_query["event_ids"], model["event_ids"]):
            raise ValueError(f"{name} has mismatched event IDs")

    event_table = pd.read_csv(args.all_events)
    descriptions = (
        event_table.drop_duplicates("event_id")
        .set_index("event_id")["description"]
        .to_dict()
    )
    events = event_rows(models, descriptions)
    comparisons = [
        ("fragment_hybrid", "both_hybrid"),
        ("kg_hybrid", "both_hybrid"),
        ("fragment_hybrid", "kg_hybrid"),
        ("fragment_semantic", "both_semantic"),
        ("kg_semantic", "both_semantic"),
        ("fragment_semantic", "kg_semantic"),
        ("no_query", "fragment_semantic"),
        ("no_query", "kg_semantic"),
        ("no_query", "both_semantic"),
        ("no_query", "fragment_hybrid"),
        ("no_query", "kg_hybrid"),
        ("no_query", "both_hybrid"),
        ("fragment_semantic", "fragment_hybrid"),
        ("kg_semantic", "kg_hybrid"),
        ("both_semantic", "both_hybrid"),
    ]
    flip_rows = [pairwise(first, second, models) for first, second in comparisons]
    report = {
        "sample_count": int(len(no_query["labels"])),
        "metrics": {
            name: metrics(model["labels"], model["predictions"])
            for name, model in models.items()
        },
        "pairwise_flips": flip_rows,
        "complementarity": {
            "semantic": complementarity(
                "semantic", "fragment_semantic", "kg_semantic", models, events
            ),
            "hybrid": complementarity(
                "hybrid", "fragment_hybrid", "kg_hybrid", models, events
            ),
        },
        "joint_fusion": {
            "semantic": joint_fusion_diagnostic(
                "fragment_semantic", "kg_semantic", "both_semantic", models
            ),
            "hybrid": joint_fusion_diagnostic(
                "fragment_hybrid", "kg_hybrid", "both_hybrid", models
            ),
        },
        "hybrid_vs_no_query_caveat": (
            "Hybrid query models also use a hybrid event vector in the final scorer; "
            "their deltas versus no_query are not query-only causal effects."
        ),
    }
    os.makedirs(args.output_dir, exist_ok=True)
    events.to_csv(os.path.join(args.output_dir, "per_event.csv"), index=False)
    pd.DataFrame(flip_rows).to_csv(
        os.path.join(args.output_dir, "pairwise_flips.csv"), index=False
    )
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

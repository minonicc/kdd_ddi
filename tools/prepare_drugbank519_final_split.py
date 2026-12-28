"""Build the 5.1.9 shared-novel-pool revision beside the original splits."""
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from tempfile import TemporaryDirectory
from pathlib import Path

from audit_drugbank519_wang import DATA, KEY, read_archive
from prepare_drugbank519_splits import SEED, drugs, export_baseline, pair, write_csv


OUTPUT = DATA / "final_split"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def partition(rows, old, novel, mode):
    by_event = defaultdict(list)
    for row in rows:
        a, b = row["drug1"], row["drug2"]
        eligible = ((a in old and b in novel) or (b in old and a in novel)) if mode == 1 else a in novel and b in novel
        if eligible:
            by_event[int(row["event_id"])].append(row)

    val, test = [], []
    for event, group in sorted(by_event.items()):
        random.Random(SEED + event).shuffle(group)
        cutoff = (len(group) + 1) // 3
        val.extend(group[:cutoff])
        test.extend(group[cutoff:])
    return val, test


def verify_and_write(root, mode, rows, train, old, novel, source_hash, descriptions, fields):
    name = f"S{mode}"
    original = DATA / name
    val, test = partition(rows, old, novel, mode)
    train_events = {r["event_id"] for r in train}
    train_keys, val_keys, test_keys = ({pair(row) for row in part} for part in (train, val, test))
    assert not (train_keys & val_keys or train_keys & test_keys or val_keys & test_keys)
    for row in val + test:
        assert sum(drug not in old for drug in pair(row)) == mode

    destination = root / name
    destination.mkdir()
    shutil.copy2(original / "train.csv", destination / "train.csv")
    write_csv(destination / "val.csv", val, fields)
    write_csv(destination / "test.csv", test, fields)
    old_val = {tuple(row[key] for key in KEY) for row in read_csv(original / "val.csv")}
    old_test = {tuple(row[key] for key in KEY) for row in read_csv(original / "test.csv")}
    new_val = {tuple(row[key] for key in KEY) for row in val}
    new_test = {tuple(row[key] for key in KEY) for row in test}
    report = {
        "version": "final_split",
        "seed": SEED,
        "source_archive_sha256": source_hash,
        "training_matches_original": sha(destination / "train.csv") == sha(original / "train.csv"),
        "policy": {
            "novel_drugs_per_evaluation_row": mode,
            "old_drugs_in_train": len(old),
            "shared_candidate_novel_drug_ids": sorted(novel),
            "val_test_target_ratio": "1:2 per event, floor((n+1)/3) for validation",
            "per_event_shuffle_seed": "42 + event_id",
        },
        "val_test_shared_novel_drugs": len((drugs(val) & drugs(test)) - old),
        "original_validation_rows_now_in_test": len(old_val & new_test),
        "original_test_rows_now_in_validation": len(old_test & new_val),
        "excluded_rows": len(rows) - len(train) - len(val) - len(test),
        "splits": {},
    }
    assert report["training_matches_original"]
    for part, subset in (("train", train), ("val", val), ("test", test)):
        events = Counter(row["event_id"] for row in subset)
        report["splits"][part] = {
            "rows": len(subset), "drugs": len(drugs(subset)), "novel_drugs": len(drugs(subset) - old),
            "events": len(events),
            "unseen_event_counts": {e: events[e] for e in sorted(events.keys() - train_events, key=int)},
            "csv_sha256": sha(destination / f"{part}.csv"),
        }
        for model in ("Molormer", "DESC-MOL-DDIE"):
            export_baseline(name, part, subset, descriptions, root=root, model=model)
    (destination / "split_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(name, [p["rows"] for p in report["splits"].values()],
          "old validation now in test", report["original_validation_rows_now_in_test"], flush=True)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Revision already exists: {OUTPUT}")
    source = DATA / "DDI_final.zip"
    rows = list(read_archive(source))
    assert len(rows) == len({pair(row) for row in rows})
    fields = [key for key in rows[0] if key]
    source_hash = sha(source)
    previous = json.loads((DATA / "S1/split_manifest.json").read_text())
    assert previous["seed"] == SEED and previous["source_archive_sha256"] == source_hash
    assert previous["splits"]["train"]["csv_sha256"] == sha(DATA / "S1/train.csv") == sha(DATA / "S2/train.csv")
    train = read_csv(DATA / "S1/train.csv")
    old = drugs(train)
    policy = previous["policy"]
    novel = set(policy["validation_novel_pool"]) | set(policy["test_novel_pool"])
    assert len(novel) == 501 and novel.isdisjoint(old)
    with (DATA / "audit/wang_drug_descriptions.csv").open(newline="") as stream:
        descriptions = {row["drug_id"]: " ".join(row["description"].split()) for row in csv.DictReader(stream)}

    with TemporaryDirectory(prefix=".final_split.", dir=DATA) as temporary:
        staged = Path(temporary) / "revision"
        staged.mkdir()
        (staged / "S0").symlink_to("../S0", target_is_directory=True)
        for mode in (1, 2):
            verify_and_write(staged, mode, rows, train, old, novel, source_hash, descriptions, fields)
        staged.rename(OUTPUT)


if __name__ == "__main__":
    main()

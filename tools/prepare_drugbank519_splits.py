"""Build strict warm/cold splits and baseline input tables from DrugBank 5.1.9."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict

from audit_drugbank519_wang import DATA, KEY, read_archive

SEED = 42
PARTS = ("train", "val", "test")


def pair(row):
    return tuple(sorted((row["drug1"], row["drug2"])))


def drugs(rows):
    return {row[k] for row in rows for k in KEY[:2]}


def warm_split(rows):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for row in rows:
        groups[pair(row)].append(row)
    strata = defaultdict(list)
    for group in groups.values():
        strata[tuple(sorted(row["event_id"] for row in group))].append(group)
    result = {part: [] for part in PARTS}
    for groups in strata.values():
        rng.shuffle(groups)
        val = len(groups) // 10
        test = len(groups) // 5
        for part, subset in zip(PARTS, (groups[val + test:], groups[:val], groups[val:val + test])):
            result[part].extend(row for group in subset for row in group)
    # Keep warm-start even for drugs with a single incident pair.
    old = drugs(result["train"])
    promote = set()
    for part in ("val", "test"):
        for row in result[part]:
            key = pair(row)
            if not set(key) <= old:
                promote.add(key)
                old.update(key)
    for part in ("val", "test"):
        result["train"].extend(row for row in result[part] if pair(row) in promote)
        result[part] = [row for row in result[part] if pair(row) not in promote]
    return result, {"requested_ratios": [0.7, 0.1, 0.2], "promoted_pairs": len(promote)}


def cold_splits(rows):
    pool = sorted(drugs(rows))
    random.Random(SEED).shuffle(pool)
    old_end, val_end = len(pool) * 75 // 100, len(pool) * 85 // 100
    old_pool = set(pool[:old_end])
    train = [row for row in rows if set(pair(row)) <= old_pool]
    old = drugs(train)
    held_out = {"val": set(pool[old_end:val_end]), "test": set(pool[val_end:])}
    s1, s2 = ({part: [] for part in held_out} for _ in range(2))
    for row in rows:
        a, b = pair(row)
        for part, novel in held_out.items():
            if (a in old and b in novel) or (b in old and a in novel):
                s1[part].append(row)
            if a in novel and b in novel:
                s2[part].append(row)
    details = {
        "requested_drug_ratios": [0.75, 0.10, 0.15],
        "old_pool": sorted(old_pool), "old_pool_absent_from_train": sorted(old_pool - old),
        "validation_novel_pool": sorted(held_out["val"]), "test_novel_pool": sorted(held_out["test"]),
    }
    return [dict(train=train, **s1), dict(train=train, **s2)], details


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export_baseline(mode, part, rows, descriptions, root=DATA, model=None):
    model = model or ("Molormer" if mode == "S0" else "DESC-MOL-DDIE")
    directory = root / "baseline" / model / mode
    directory.mkdir(parents=True, exist_ok=True)
    name = "valid" if part == "val" else part
    if model == "Molormer":
        write_csv(directory / f"{name}_{mode.lower()}.csv", (dict(row, type=row["event_id"]) for row in rows),
                  ["drug1", "drug2", "type", "smiles1", "smiles2"])
        return
    with (directory / f"{name}_ddi.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        for row in rows:
            a, b = row["drug1"], row["drug2"]
            sa, sb = row["smiles1"], row["smiles2"]
            writer.writerow((f"DRUG1's smiles: {sa} DRUG2's smiles: {sb}", row["event_id"], a, b,
                             descriptions[a], descriptions[b], sa, sb))


def main():
    source = DATA / "DDI_final.zip"
    rows = list(read_archive(source))
    fields = [k for k in rows[0] if k]
    assert len({tuple(row[k] for k in KEY) for row in rows}) == len(rows)
    assert {int(row["event_id"]) for row in rows} == set(range(175))
    audit = json.loads((DATA / "audit/wang_alignment.json").read_text())
    assert not (audit["local_only_triples"] or audit["wang_only_triples"] or audit["event_differences"])
    assert not any(audit["shared_triple_field_mismatches"].values())
    with (DATA / "audit/wang_drug_descriptions.csv").open() as stream:
        descriptions = {row["drug_id"]: " ".join(row["description"].split()) for row in csv.DictReader(stream)}
    assert drugs(rows) == descriptions.keys()
    warm, warm_details = warm_split(rows)
    cold, cold_details = cold_splits(rows)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    for index, (split, details) in enumerate(zip([warm, *cold], [warm_details, cold_details, cold_details])):
        mode = f"S{index}"
        directory = DATA / mode
        directory.mkdir(exist_ok=True)
        old = drugs(split["train"])
        train_events = {row["event_id"] for row in split["train"]}
        seen_pairs = set()
        report = {"seed": SEED, "source_archive_sha256": source_hash, "policy": details, "splits": {}}
        for part in PARTS:
            subset = split[part]
            assert subset
            pairs = {pair(row) for row in subset}
            assert not seen_pairs & pairs
            seen_pairs.update(pairs)
            novel = drugs(subset) - old
            assert all(sum(d not in old for d in pair(row)) == (0 if part == "train" else index)
                       for row in subset)
            events = Counter(row["event_id"] for row in subset)
            path = directory / f"{part}.csv"
            write_csv(path, subset, fields)
            export_baseline(mode, part, subset, descriptions)
            report["splits"][part] = {
                "rows": len(subset), "drugs": len(drugs(subset)), "novel_drugs": len(novel),
                "events": len(events),
                "unseen_event_counts": {e: events[e] for e in sorted(events.keys() - train_events, key=int)},
                "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        assert not ((drugs(split["val"]) & drugs(split["test"])) - old)
        report["excluded_rows"] = len(rows) - sum(len(split[p]) for p in PARTS)
        assert index != 0 or report["excluded_rows"] == 0
        (directory / "split_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        print(mode, report["splits"], "excluded", report["excluded_rows"], flush=True)


if __name__ == "__main__":
    main()

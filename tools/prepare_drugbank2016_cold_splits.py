"""Materialize model CSVs using the original DrugBank2016 S1_1/S2_1 memberships."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data/DrugBank2016"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("S1_1", "S2_1"), required=True)
    split = parser.parse_args().split
    raw = ROOT / "raw"
    node_to_drug = {int(v): k for k, v in json.loads((raw / "node2id.json").read_text()).items()}
    with (ROOT / "DDI_final1.5.csv").open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    lookup = {(r["drug1"], r["drug2"], int(r["event_id"])): r for r in rows}
    assert len(lookup) == len(rows)
    output = ROOT / split
    output.mkdir(exist_ok=True)
    memberships = {}
    report = {"method": "original raw/" + split + " membership and order; no random split", "splits": {}}
    for source, target in (("train_ddi.txt", "train.csv"), ("valid_ddi.txt", "val.csv"), ("test_ddi.txt", "test.csv")):
        path = raw / split / source
        triples = [tuple(map(int, line.split())) for line in path.read_text().splitlines() if line.strip()]
        keys = [(node_to_drug[a], node_to_drug[b], e) for a, b, e in triples]
        assert len(keys) == len(set(keys))
        selected = [lookup[k] for k in keys]
        memberships[target] = set(keys)
        destination = output / target
        if destination.exists():
            with destination.open() as stream:
                assert list(csv.DictReader(stream)) == selected, str(destination)
        else:
            with destination.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(selected)
        report["splits"][target] = {
            "rows": len(selected), "events": len({k[2] for k in keys}),
            "drugs": len({d for k in keys for d in k[:2]}),
            "source": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "csv_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        }
    a, b, c = memberships.values()
    assert not (a & b or a & c or b & c)
    assert a | b | c <= set(lookup)
    train_events = {k[2] for k in a}
    seen_events = {k[2] for k in b | c} <= train_events
    report["triple_disjoint"] = True
    report["union_equals_total_table"] = (a | b | c == set(lookup))
    report["total_table_rows_not_in_split"] = len(set(lookup) - (a | b | c))
    report["validation_test_events_seen_in_train"] = seen_events
    # Multiple event labels can belong to the same pair: preserve raw membership.
    pairs = [{k[:2] for k in s} for s in (a, b, c)]
    report["ordered_pair_overlap"] = {
        "train_val": len(pairs[0] & pairs[1]),
        "train_test": len(pairs[0] & pairs[2]),
        "val_test": len(pairs[1] & pairs[2]),
    }
    (output / "split_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

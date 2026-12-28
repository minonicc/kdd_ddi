"""Compare DrugBank 5.1.9 and the enriched Wang-DDI archive."""
import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data/DrugBank5.1.9"
WANG = Path("data/external/Wang-DDI/DDI_final2.zip")
KEY = ("drug1", "drug2", "event_id")
EVENT = ("MeSH_ID", "Sign", "Pattern", "description")
STRUCTURE = ("smiles1", "smiles2")


def read_archive(path):
    with zipfile.ZipFile(path) as archive:
        member, = archive.namelist()
        with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def main():
    local = {}
    local_events = defaultdict(set)
    fields = EVENT + STRUCTURE
    for row in read_archive(DATA / "DDI_final.zip"):
        key = tuple(row[k] for k in KEY)
        assert key not in local
        local[key] = tuple(row[k] for k in fields)
        local_events[key[2]].add(local[key][:len(EVENT)])
    wang_events = defaultdict(set)
    descriptions = defaultdict(set)
    wang_keys = set()
    duplicates = 0
    mismatches = Counter()
    for row in read_archive(WANG):
        key = tuple(row[k] for k in KEY)
        duplicates += key in wang_keys
        wang_keys.add(key)
        wang_events[key[2]].add(tuple(row[k] for k in EVENT))
        if key in local:
            mismatches.update(k for k, v in zip(fields, local[key]) if row[k] != v)
        for side in (1, 2):
            text = row[f"drug{side}_description"].strip()
            if text and text.lower() not in {"nan", "none", "null"}:
                descriptions[row[f"drug{side}"]].add(text)
    drugs = {drug for key in local for drug in key[:2]}
    event_differences = {
        e: {"local": sorted(local_events[e]), "wang": sorted(wang_events[e])}
        for e in sorted(local_events.keys() | wang_events.keys(), key=int)
        if local_events[e] != wang_events[e] or len(local_events[e]) != 1
    }
    report = {
        "event_fields": EVENT,
        "local_rows": len(local), "wang_rows": len(wang_keys) + duplicates,
        "wang_duplicate_triples": duplicates,
        "local_only_triples": len(local.keys() - wang_keys),
        "wang_only_triples": len(wang_keys - local.keys()),
        "shared_triple_field_mismatches": {k: mismatches[k] for k in fields},
        "local_events": len(local_events), "wang_events": len(wang_events),
        "event_differences": event_differences,
        "mesh_ids": sorted({m for values in local_events.values() for v in values for m in v[0].split("&")}),
        "local_drugs": len(drugs),
        "drugs_without_wang_description": sorted(d for d in drugs if not descriptions[d]),
        "drugs_with_conflicting_wang_descriptions": sorted(d for d in drugs if len(descriptions[d]) > 1),
    }
    audit = DATA / "audit"
    audit.mkdir(exist_ok=True)
    (audit / "wang_alignment.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (audit / "wang_drug_descriptions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("drug_id", "description"))
        for drug in sorted(drugs):
            if len(descriptions[drug]) == 1:
                writer.writerow((drug, next(iter(descriptions[drug]))))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()

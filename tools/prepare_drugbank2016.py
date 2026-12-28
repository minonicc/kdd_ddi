"""Restore the unsplit DrugBank-2016 table and audit its source mappings."""
import csv
import hashlib
import json
import pickle
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
ROOT = Path('.')
SOURCE = Path('data/external/drugbank-2016')
OLD = ROOT / 'data/KnowDDI/drugbank_true_s0'
OUT = ROOT / 'data/DrugBank2016'
KG = Path('data/external/MolecBioNet/DrugBank')


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def norm(s):
    return re.sub(r'\s+', ' ', s.lower()).strip()


def swap(s):
    return s.replace('#drug1', '#tmp').replace('#drug2', '#drug1').replace('#tmp', '#drug2')


def main():
    (OUT / 'audit').mkdir(parents=True, exist_ok=True)
    source_features = pickle.load((SOURCE / 'DB_molecular_feats.pkl').open('rb'))
    source_drugs = dict(zip(source_features['DrugBank ID'], source_features['SMILES']))
    original_drugs = dict(source_drugs)
    structure_sources = {d:str(SOURCE/'DB_molecular_feats.pkl') for d in source_drugs}
    override_file = OUT/'audit/structure_overrides.json'
    if override_file.exists():
        for d, record in json.loads(override_file.read_text()).items():
            source_drugs[d] = record['smiles']
            structure_sources[d] = record['source_url']
    id_map = json.loads((SOURCE / 'node2id.json').read_text())
    assert dict(zip(source_features['DrugBank ID'], map(int, source_features['Node ID']))) == id_map
    inverse_ids = {v: k for k, v in id_map.items()}
    triples = []
    provenance = {}
    for filename in ['train_ddi.txt', 'valid_ddi.txt', 'test_ddi.txt']:
        for line in (SOURCE / 'S0' / filename).read_text().splitlines():
            a, b, event = map(int, line.split())
            triple = (a, b, event)
            assert triple not in provenance
            provenance[triple] = filename
            triples.append(triple)
    full = set(triples)
    split_counts = {}
    for directory in sorted(SOURCE.glob('S*')):
        values = {tuple(map(int, line.split())) for f in directory.glob('*_ddi.txt') for line in f.read_text().splitlines() if line.strip()}
        assert values <= full
        split_counts[directory.name] = len(values)
    with (OLD / 'DDI_final1.5.csv').open() as old_file:
        old_events = {r['event_id']: r for r in csv.DictReader(old_file)}
    by_description = {norm(r['description']): r for r in old_events.values()}
    relations = json.loads((SOURCE / 'relation2id.json').read_text())
    # Explicit semantic mappings for the 20 events absent as exact templates.
    # MeSH IDs from old attributes where possible; broad concepts are marked.
    extra = {
        4: ('D014661', '45', 'opposite_sign', ''),
        14: ('D066126', '52', 'same_effect_activity_template', ''),
        21: ('D009468', '', 'broad_concept', 'Adverse neuromuscular activity; broad Neuromuscular Diseases concept.'),
        22: ('D013268', '34', 'opposite_sign', 'Legacy mapping retained: Stimulation; not a drug-class descriptor.'),
        23: ('D006996', '86', 'same_effect_activity_template', ''),
        25: ('D010975', '165', 'opposite_sign', ''),
        27: ('D012871', '', 'broad_concept', 'Dermatologic adverse activity; broad Skin Diseases concept.'),
        28: ('D004232', '87', 'opposite_sign', ''),
        38: ('D003248', '62', 'same_effect_activity_template', ''),
        39: ('D012131', '29', 'same_effect_activity_template', ''),
        43: ('D020258', '139', 'broader_legacy_concept', 'Central neurotoxicity mapped to legacy Neurotoxicity Syndromes concept.'),
        49: ('D006333', '42', 'single_effect_from_composite', 'Heart failure only; omit hypotension from old composite event.'),
        50: ('D006934', '167', 'same_effect_activity_template', ''),
        51: ('D000700', '31', 'opposite_sign', ''),
        54: ('D007010', '108', 'same_effect_activity_template', ''),
        58: ('D014456', '21', 'broader_legacy_concept', 'Ulcerogenic activity mapped to Ulcer; location unspecified.'),
        62: ('D000095542', '146', 'same_effect_activity_template', ''),
        73: ('D004487', '25', 'same_effect_activity_template', 'Legacy fluid-retention mapping retained.'),
        77: ('D006943', '19', 'same_effect_activity_template', ''),
        78: ('D002492&D006973', '170&126', 'composite_effect', 'CNS depressant activity and hypertensive activity; both increase.'),
    }
    event_rows = []
    for event in sorted({t[2] for t in triples}):
        description = relations[str(event)]
        n = norm(description)
        matched = by_description.get(n)
        method = 'exact_template'
        if matched is None:
            matched = by_description.get(swap(n))
            method = 'swapped_placeholders'
        if matched is not None:
            mesh, sign, pattern = [matched[k] for k in ('MeSH_ID', 'Sign', 'Pattern')]
            old_id, note = matched['event_id'], ''
        else:
            mesh, old_id, method, note = extra[event]
            sign = 'decrease' if ('decrease' in n or 'reduced' in n) else 'increase'
            sign = '&'.join([sign] * len(mesh.split('&')))
            pattern = '1' if n.startswith('the risk or severity') else '0'
        legacy_mesh = mesh
        legacy_sign = sign
        # Official NLM names expose two unrelated legacy IDs. Correct them
        # explicitly rather than silently propagating the old annotation.
        if 'D015060' in mesh.split('&'):
            mesh = '&'.join('D044967' if m=='D015060' else m for m in mesh.split('&'))
            method += '+corrected_legacy_mesh'
            note += ' Legacy D015060 is dipalmitoylphosphatidylcholine, unrelated to serum concentration; replaced with D044967 (Serum).'
        if event==1:
            mesh='D018680'
            method += '+corrected_legacy_mesh'
            note += ' Legacy D002800 denotes Cholinesterase Inhibitors; use Cholinergic Antagonists for anticholinergic activity.'
        if event==64:
            sign='increase'
            method += '+corrected_legacy_sign'
            note += ' Sign follows the primary MeSH effect: excretion rate increases. Legacy decrease described the secondary lower serum level.'
        event_rows.append(dict(event_id=event, MeSH_ID=mesh, Sign=sign, Pattern=pattern,
                               description=description, source_event_id=old_id, mapping_method=method,
                               legacy_MeSH_ID=legacy_mesh, legacy_Sign=legacy_sign, mapping_note=note, source_url='&'.join('https://meshb.nlm.nih.gov/record/ui?ui='+x for x in mesh.split('&'))))
    write_csv(OUT / 'event_mapping.csv', event_rows)
    event_map = {r['event_id']: r for r in event_rows}
    if '--annotations-only' in sys.argv:
        # Refresh event metadata without recomputing drug chemistry or KG.
        target=OUT/'DDI_final1.5.csv'
        temporary=target.with_suffix('.csv.tmp')
        with target.open() as f, temporary.open('w',newline='') as out:
            reader=csv.DictReader(f);writer=csv.DictWriter(out,fieldnames=reader.fieldnames);writer.writeheader()
            for row in reader:
                event=event_map[int(row['event_id'])]
                row.update({k:event[k] for k in ['MeSH_ID','Sign','Pattern','description']})
                writer.writerow(row)
        temporary.replace(target)
        summary_path=OUT/'audit/preparation_summary.json'
        summary=json.loads(summary_path.read_text())
        summary['event_mapping_methods']=dict(Counter(r['mapping_method'] for r in event_rows))
        summary_path.write_text(json.dumps(summary,indent=2)+'\n')
        print('Event annotations refreshed',flush=True)
        return
    sys.path.insert(0, 'data/external/ZeroDDI-kg-pharm/tools')
    from build_molecbionet_kg_evidence import read_molecbionet_drugs, map_drugs_by_smiles
    molec = read_molecbionet_drugs(KG / 'DrugBank_Node_Information.txt')
    connection = sqlite3.connect('file:'+str(OLD / 'kg/molecbionet_pair_graph_s0.sqlite')+'?mode=ro', uri=True)
    old_mapping = json.loads(connection.execute("SELECT value FROM metadata WHERE key='drug_mapping'").fetchone()[0])
    connection.close()
    mapping, methods = map_drugs_by_smiles(source_drugs, molec)
    all_nodes={r['ID']:r for r in csv.DictReader((KG/'DrugBank_Node_Information.txt').open(),delimiter='\t')}
    # Some KG Drug rows have an InChIKey but no SMILES and are excluded by
    # the legacy reader. PubChem can establish these identities directly.
    if override_file.exists():
        for d,record in json.loads(override_file.read_text()).items():
            node=record.get('exact_kg_node_id')
            if node:
                key=inchi.MolToInchiKey(Chem.MolFromSmiles(source_drugs[d]))
                assert all_nodes[node]['Type']=='Drug' and all_nodes[node]['Node']==key
                mapping[d]=node
                methods[d]='pubchem_drugbank_id_exact_kg_inchikey'
    # The legacy mapper can match two invalid literal SMILES; reject these.
    for d,s in source_drugs.items():
        if Chem.MolFromSmiles(str(s)) is None:
            mapping.pop(d,None)
            methods.pop(d,None)
    key_nodes={}
    for node,record in all_nodes.items():
        if record['Type']=='Drug':key_nodes.setdefault(record['Node'],set()).add(node)
    for d,s in source_drugs.items():
        if d not in mapping:
            mol=Chem.MolFromSmiles(str(s))
            key=inchi.MolToInchiKey(mol) if mol is not None else ''
            candidates=key_nodes.get(key,set())
            if len(candidates)==1:
                mapping[d]=next(iter(candidates))
                methods[d]='kg_node_inchikey_exact_unique'
    # Resolve neutralization / tautomer differences only for unique candidates.
    def standardized_key(smiles):
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        if mol.GetNumHeavyAtoms()>100:
            return None
        mol = rdMolStandardize.FragmentParent(mol,skipStandardize=True)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        enumerator = rdMolStandardize.TautomerEnumerator()
        enumerator.SetMaxTautomers(100)
        enumerator.SetMaxTransforms(200)
        result = enumerator.Enumerate(mol)
        if result.status != rdMolStandardize.TautomerEnumeratorStatus.Completed:
            return None
        mol = enumerator.PickCanonical(result)
        return inchi.MolToInchiKey(mol)
    standardized = {}
    for node,info in molec.items():
        key = standardized_key(info['smiles'])
        if key:
            standardized.setdefault(key,set()).add(node)
    print('Standardized KG structure index ready',flush=True)
    for d,s in source_drugs.items():
        if d not in mapping:
            candidates = standardized.get(standardized_key(s),set())
            if len(candidates)==1:
                mapping[d]=next(iter(candidates))
                methods[d]='standardized_parent_tautomer_inchikey_unique'
    names = {r['DrugBank_ID']: r['Drug_Name'] for r in csv.DictReader((SOURCE / 'drugbank_id_name.csv').open())}
    drug_rows = []
    for drug in sorted(source_drugs):
        smiles = str(source_drugs[drug])
        mol = Chem.MolFromSmiles(smiles)
        valid = mol is not None
        key = inchi.MolToInchiKey(mol) if valid else ''
        node = mapping.get(drug, '')
        method = methods.get(drug, 'unmapped')
        old_node = old_mapping.get(drug, '')
        # Reuse the old node only when supported by the newly restored structure.
        reuse = bool(node and old_node == node)
        drug_rows.append(dict(drug_id=drug, source_node_id=id_map[drug], name=names.get(drug,''), smiles=smiles,
                              smiles_valid=valid, inchikey=key, smiles_source=structure_sources[drug],
                              kg_node_id=node, kg_mapping_method=method, old_kg_node_id=old_node,
                              old_mapping_agrees=reuse))
    write_csv(OUT / 'drug_mapping.csv', drug_rows)
    corrections=[dict(drug_id=d,original_smiles=original_drugs[d],final_smiles=source_drugs[d],
                      source_url=structure_sources[d]) for d in source_drugs if source_drugs[d]!=original_drugs[d]]
    write_csv(OUT/'audit/structure_corrections.csv',corrections,
              fields=['drug_id','original_smiles','final_smiles','source_url'])
    write_csv(OUT/'audit/legacy_mapping_conflicts.csv',
              [r for r in drug_rows if r['old_kg_node_id'] and r['kg_node_id']!=r['old_kg_node_id']],fields=list(drug_rows[0]))
    write_csv(OUT / 'audit/unmapped_drugs.csv', [r for r in drug_rows if not r['kg_node_id']], fields=list(drug_rows[0]))
    fields = ['id','drug1','drug2','smiles1','smiles2','event_id','MeSH_ID','Sign','Pattern','description']
    table = []
    for i,(a,b,event) in enumerate(triples):
        d1,d2 = inverse_ids[a],inverse_ids[b]
        r = dict(id=i,drug1=d1,drug2=d2,smiles1=source_drugs[d1],smiles2=source_drugs[d2])
        r.update({k:event_map[event][k] for k in fields[5:]})
        table.append(r)
    write_csv(OUT / 'DDI_final1.5.csv', table, fields)
    write_csv(OUT / 'audit/source_rows.csv', [dict(id=i,source_file=provenance[t],source_drug1=t[0],source_drug2=t[1],event_id=t[2]) for i,t in enumerate(triples)])
    mapped = {r['drug_id'] for r in drug_rows if r['kg_node_id']}
    summary = dict(ddi_rows=len(table),drugs=len(drug_rows),events=len(event_rows),
                   corrected_structures=len(corrections),
                   valid_smiles=sum(r['smiles_valid'] for r in drug_rows),mapped_drugs=len(mapped),
                   mapped_ddi_rows=sum(r['drug1'] in mapped and r['drug2'] in mapped for r in table),
                   unique_ordered_pairs=len({(r['drug1'],r['drug2']) for r in table}),
                   event_mapping_methods=dict(Counter(r['mapping_method'] for r in event_rows)),
                   drug_mapping_methods=dict(Counter(r['kg_mapping_method'] for r in drug_rows)),
                   old_mapping_agrees=sum(r['old_mapping_agrees'] for r in drug_rows),source_subset_counts=split_counts)
    source_files = [SOURCE/'DB_molecular_feats.pkl',SOURCE/'node2id.json',SOURCE/'relation2id.json'] + list((SOURCE/'S0').glob('*_ddi.txt'))
    summary['source_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files}
    (OUT/'audit/preparation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()

"""Build the unsplit 2022 dataset: MolecBioNet first, XML fallback only.

Run stages prepare, mesh, encode, kg, then validate_drugbank2022.py. Never
changes the source DDI table or imports interaction records as KG evidence.
"""
import argparse
import collections
import csv
import hashlib
import json
import sqlite3
import sys
import time
import zlib
from pathlib import Path

ROOT = Path('.')
DATA = ROOT / 'data/DrugBank2022'
TABLE = DATA / 'DDI_final2.csv'
KG = Path('data/external/MolecBioNet/DrugBank')
XML = Path('data/external/full_database.xml')
SOURCE = DATA / 'kg/augmented_kg_source.sqlite'
PAIR = DATA / 'kg/molecbionet_pair_graph_augmented.sqlite'
AUDIT = DATA / 'audit'


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_csv(path, rows, fields=None):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def table():
    with TABLE.open() as f:
        return list(csv.DictReader(f))


def prepare():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import inchi
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from lxml import etree
    RDLogger.DisableLog('rdApp.*')
    for directory in [DATA / 'kg', DATA / 'output', AUDIT]:
        directory.mkdir(exist_ok=True)
    if SOURCE.exists():
        raise RuntimeError('Source database already exists')
    rows = table()
    drugs = {}; events = {}
    for r in rows:
        for i in (1, 2):
            d, s = r['drug' + str(i)], r['smiles' + str(i)]
            assert d not in drugs or drugs[d] == s
            drugs[d] = s
        event = {k: r[k] for k in ['event_id', 'MeSH_ID', 'Sign', 'Pattern', 'description']}
        assert r['event_id'] not in events or events[r['event_id']] == event
        events[r['event_id']] = event
    assert len(rows) == len({(r['drug1'], r['drug2'], r['event_id']) for r in rows})
    write_csv(DATA / 'event_mapping.csv', list(events.values()))
    keys = {}
    for d, s in drugs.items():
        mol = Chem.MolFromSmiles(s)
        assert mol is not None, d
        keys[d] = inchi.MolToInchiKey(mol)
    nodes = {}; bykey = collections.defaultdict(list); byexternal = collections.defaultdict(list)
    for r in csv.DictReader((KG / 'Node_Type.txt').open(), delimiter='\t'):
        nodes[r['ID']] = (r['Type'], r['Node'], 'molecbionet')
        byexternal[(r['Type'], r['Node'])].append(r['ID'])
        if r['Type'] == 'Drug':
            bykey[r['Node']].append(r['ID'])
    edges = []; degree = collections.Counter(); seen = set(); source_counts = collections.Counter()

    def edge(a, b, relation, source):
        assert a in nodes and b in nodes
        assert relation != 'DDI' and not relation.startswith('inverse::')
        key = (a, b, relation)
        if key in seen:
            return
        seen.add(key); edges.append((*key, source)); degree[a] += 1; degree[b] += 1
        source_counts[source] += 1

    for r in csv.DictReader((KG / 'BioKG_DrugBank.txt').open(), delimiter='\t'):
        if r['Relation'] != 'DDI':
            edge(r['Node 1'], r['Node 2'], r['Relation'], 'molecbionet')
    legacy_path = ROOT / 'data/KnowDDI/drugbank_true_s0/kg/molecbionet_pair_graph_s0.sqlite'
    old = sqlite3.connect('file:' + str(legacy_path) + '?mode=ro', uri=True)
    legacy = json.loads(old.execute("select value from metadata where key='drug_mapping'").fetchone()[0])
    old.close()
    mapping = {}; methods = {}; conflicts = []
    for d, key in keys.items():
        candidates = bykey[key]
        previous = legacy.get(d)
        if len(candidates) == 1:
            mapping[d] = candidates[0]; methods[d] = 'source_full_inchikey_unique'
        elif previous in candidates:
            mapping[d] = previous; methods[d] = 'legacy_full_inchikey_verified'
        elif previous and nodes[previous][1].split('-')[0] == key.split('-')[0]:
            # Legacy drug identity supports this choice, but retain the weaker
            # structure match explicitly; do not label it an exact match.
            mapping[d] = previous; methods[d] = 'legacy_connectivity_verified'
        elif previous:
            mol = Chem.MolFromSmiles(drugs[d])
            try:
                parent = inchi.MolToInchiKey(rdMolStandardize.ChargeParent(mol))
            except Exception:
                # Organometallic structures may parse but cannot be normalized.
                # Keep the input intact and fall back to the explicit drug ID.
                parent = ''
            if nodes[previous][1].split('-')[0] == parent.split('-')[0]:
                mapping[d] = previous; methods[d] = 'legacy_charge_parent_connectivity_verified'
            else:
                conflicts.append(dict(drug_id=d, source_inchikey=key, legacy_node=previous,
                                      legacy_inchikey=nodes[previous][1]))
        if d not in mapping:
            mapping[d] = 'drugbank:' + d; methods[d] = 'drugbank_id_root'
            nodes[mapping[d]] = ('Drug', d, 'drugbank')
    need = {d for d, n in mapping.items() if not degree[n]}
    baseline_degree = {d: degree[n] for d, n in mapping.items()}
    print('MolecBioNet mapping', dict(collections.Counter(methods.values())), 'XML fallback drugs', len(need), flush=True)
    ns = {'d': 'http://www.drugbank.ca'}; tag = '{http://www.drugbank.ca}'
    xml_records = {}; xml_edges = []; root_attributes = {}

    def txt(e, path):
        return e.findtext(path, default='', namespaces=ns).strip()

    def target(kind, identifier, prefix):
        candidates = byexternal.get((kind, identifier), [])
        if len(candidates) == 1:
            return candidates[0]
        node = 'xml:' + prefix + ':' + identifier
        nodes.setdefault(node, (kind, identifier, 'drugbank_xml'))
        return node

    # Parse only missing-evidence drugs; an XML structure never replaces the
    # source SMILES. XML relations attach to their explicit DrugBank identity.
    total = 0
    for ev, elem in etree.iterparse(str(XML), events=('start', 'end'), huge_tree=True):
        if ev == 'start':
            if elem.tag == tag + 'drugbank':
                root_attributes = dict(elem.attrib)
            continue
        if elem.tag != tag + 'drug' or elem.getparent() is None or elem.getparent().tag != tag + 'drugbank':
            continue
        total += 1
        relevant = {x.text.strip() for x in elem.findall('d:drugbank-id', ns) if x.text} & need
        if relevant:
            props = {txt(p, 'd:kind'): txt(p, 'd:value') for p in elem.findall('d:calculated-properties/d:property', ns)}
            records = []
            for role in ['targets', 'enzymes', 'carriers', 'transporters']:
                for poly in elem.findall('d:' + role + '/*/d:polypeptide', ns):
                    identifier = (poly.get('id') or '').strip()
                    if identifier and poly.get('source') in ('Swiss-Prot', 'UniProtKB', 'UniProt'):
                        records.append((role, 'Protein', identifier, 'UniProt'))
            for c in elem.findall('d:categories/d:category', ns):
                identifier = txt(c, 'd:mesh-id')
                if identifier.startswith('D') and identifier[1:].isdigit():
                    records.append(('category', 'Drug_Category', identifier, 'MeSHCategory'))
            for atc in elem.findall('d:atc-codes/d:atc-code', ns):
                code = (atc.get('code') or '').strip()
                if code:
                    records.append(('atc_code', 'ATC_Class', code, 'ATC'))
                for level in atc.findall('d:level', ns):
                    code = (level.get('code') or '').strip()
                    if code:
                        records.append(('atc_class', 'ATC_Class', code, 'ATC'))
            for pathway in elem.findall('d:pathways/d:pathway', ns):
                code = txt(pathway, 'd:smpdb-id')
                if code.startswith('SMP') and code[3:].isdigit():
                    records.append(('pathway', 'Pathway', code, 'SMPDB'))
            for d in relevant:
                key = props.get('InChIKey', '')
                xml_records[d] = dict(drug_id=d, primary_id=txt(elem, "d:drugbank-id[@primary='true']"),
                                      name=txt(elem, 'd:name'), xml_inchikey=key,
                                      source_inchikey=keys[d], structure_agrees=key == keys[d],
                                      valid_relation_records=len(records))
                for role, kind, identifier, prefix in records:
                    node = target(kind, identifier, prefix)
                    edge(mapping[d], node, 'xml::' + role, 'drugbank_xml')
                    xml_edges.append(dict(drug_id=d, source=mapping[d], target=node, relation='xml::' + role,
                                          identifier=identifier, namespace=prefix))
        elem.clear()
        while elem.getprevious() is not None:
            del elem.getparent()[0]
        if total % 4000 == 0:
            print('XML scanned', total, 'matched', len(xml_records), flush=True)
    drug_rows = [dict(drug_id=d, smiles=drugs[d], inchikey=keys[d], kg_node_id=mapping[d],
                      kg_mapping_method=methods[d], baseline_degree=baseline_degree[d],
                      background_degree=degree[mapping[d]], xml_fallback=d in need,
                      source_smiles_preserved=True) for d in drugs]
    write_csv(DATA / 'drug_mapping.csv', drug_rows)
    write_csv(AUDIT / 'legacy_mapping_conflicts.csv', conflicts, ['drug_id', 'source_inchikey', 'legacy_node', 'legacy_inchikey'])
    write_csv(AUDIT / 'xml_drug_coverage.csv', list(xml_records.values()))
    write_csv(AUDIT / 'xml_edges.csv', xml_edges, ['drug_id', 'source', 'target', 'relation', 'identifier', 'namespace'])
    isolated = [d for d in drugs if not degree[mapping[d]]]
    summary = dict(format='drugbank2022_augmented_background_v1', rows=len(rows), drugs=len(drugs),
                   events=len(events), mesh_ids=len({m for e in events.values() for m in e['MeSH_ID'].split('&')}),
                   nodes=len(nodes), edges=len(edges), source_edge_counts=dict(source_counts),
                   mapping_methods=dict(collections.Counter(methods.values())), xml_fallback_drugs=len(need),
                   xml_found=len(xml_records), isolated_drugs=isolated,
                   xml_export=root_attributes, no_ddi_labels=True,
                   policy='MolecBioNet first; XML only for roots without non-DDI background evidence; no 2016 original KG imported',
                   source_sha256={str(p): digest(p) for p in [TABLE, KG/'Node_Type.txt', KG/'BioKG_DrugBank.txt', XML]})
    temporary = SOURCE.with_suffix('.sqlite.tmp')
    assert not temporary.exists()
    db = sqlite3.connect(str(temporary))
    db.executescript('CREATE TABLE nodes(node TEXT PRIMARY KEY,type TEXT,external_id TEXT,namespace TEXT); CREATE TABLE edges(id INTEGER PRIMARY KEY,source TEXT,target TEXT,relation TEXT,provenance TEXT); CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);')
    db.executemany('insert into nodes values(?,?,?,?)', ((n, *v) for n, v in nodes.items()))
    db.executemany('insert into edges values(?,?,?,?,?)', ((i, *e) for i, e in enumerate(edges)))
    for k, v in dict(summary, drug_mapping=mapping).items():
        db.execute('insert into metadata values(?,?)', (k, json.dumps(v)))
    db.commit(); assert db.execute('pragma integrity_check').fetchone()[0] == 'ok'
    db.close(); temporary.replace(SOURCE)
    dump(AUDIT/'source_summary.json', summary)
    print('Prepared', summary, flush=True)


def mesh():
    import concurrent.futures
    import fetch_drugbank2016_metadata as fetch
    fetch.OUT = DATA; fetch.CACHE = AUDIT / 'official_metadata'; fetch.CACHE.mkdir(exist_ok=True)
    known = {r['mesh_id']: r for r in json.loads((ROOT/'data/DrugBank2016/audit/mesh_definitions.json').read_text())}
    ids = {m for r in csv.DictReader((DATA/'event_mapping.csv').open()) for m in r['MeSH_ID'].split('&')}
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch.mesh_record, m): m for m in ids-known.keys()}
        for future in concurrent.futures.as_completed(futures):
            m = futures[future]
            try:
                known[m] = future.result(); print('MeSH', m, flush=True)
            except Exception as exc:
                errors.append(dict(mesh_id=m, error=str(exc)))
    dump(AUDIT/'mesh_definitions.json', [known[m] for m in sorted(ids & known.keys())])
    dump(AUDIT/'mesh_fetch_errors.json', errors)
    assert not errors, errors


def encode():
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4); torch.manual_seed(42)
    events = list(csv.DictReader((DATA/'event_mapping.csv').open()))
    ids = list(dict.fromkeys(m for r in events for m in r['MeSH_ID'].split('&')))
    definitions = {r['mesh_id']: r for r in json.loads((AUDIT/'mesh_definitions.json').read_text())}
    model_path = Path('data/external/biobert-base-cased-v1.2')
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_path), local_files_only=True).eval()
    shapes = {}
    for kind, texts, filename in [
        ('description', [r['description'] for r in events], 'biobert-base-cased-v1.22.pt'),
        ('mesh', [definitions[m]['scope_note'] for m in ids], 'biobert-base-cased-v1.2_mesh_text_embedding.pt')]:
        tokens = tokenizer(texts, return_tensors='pt', padding=True, truncation=False)
        assert tokens['input_ids'].shape[1] <= model.config.max_position_embeddings
        values = []
        with torch.inference_mode():
            for offset in range(0, len(texts), 8):
                values.append(model(**{k:v[offset:offset+8] for k,v in tokens.items()}).last_hidden_state.cpu())
        value = torch.cat(values)
        assert torch.isfinite(value).all() and value.shape[2] == 768
        torch.save(value, DATA/'output'/filename)
        torch.save(tokens['attention_mask'], DATA/'output'/filename.replace('.pt','_attention_mask.pt'))
        shapes[kind] = list(value.shape); print('Encoded', kind, shapes[kind], flush=True)
    dump(DATA/'output/embedding_manifest.json', dict(model_path=str(model_path), mode='eval', device='cpu', seed=42,
         pooling='none; token-level last_hidden_state', padding='global per collection', shapes=shapes,
         ddi_table_sha256=digest(TABLE), events=[dict(row=i, **r) for i,r in enumerate(events)],
         mesh=[dict(row=i, **definitions[m]) for i,m in enumerate(ids)]))


def pair_payload(pair):
    a,b = pair
    mapping = _BACKGROUND.meta['drug_mapping']
    if not _BACKGROUND.root_neighbors[mapping[a]] or not _BACKGROUND.root_neighbors[mapping[b]]:
        return a,b,None,0,0,0,False
    g,_ = _BACKGROUND.graph(mapping[a],mapping[b])
    alias = mapping[a] == mapping[b]
    if alias:
        g = _REFERENCE.alias_graph(g,_INVERSE)
    assert g['node_ids'][:2] == [_BACKGROUND.vocabs['entity'][mapping[d]] for d in (a,b)]
    n = len(g['node_ids']); e = len(g['edge_relations'])
    assert 2 <= n <= 256 and e <= 1024
    touched = set(g['edge_index'][0]) | set(g['edge_index'][1])
    payload = zlib.compress(json.dumps(g,separators=(',',':')).encode(),3)
    return a,b,payload,n,e//2,int(0 not in touched or 1 not in touched),alias


def kg():
    import multiprocessing
    global _BACKGROUND, _REFERENCE, _INVERSE
    import build_drugbank2016_augmented_kg as ref
    ref.SOURCE_DB = SOURCE
    bg = ref.SparseBackground()
    mapping = bg.meta['drug_mapping']
    pairs = list(dict.fromkeys((r['drug1'],r['drug2']) for r in table()))
    tests = pairs[:3] + pairs[::50000]
    bg.check_reference(tests)
    assert not PAIR.exists()
    temporary = PAIR.with_suffix('.sqlite.tmp'); assert not temporary.exists()
    db = sqlite3.connect(str(temporary))
    db.execute('pragma journal_mode=OFF'); db.execute('pragma synchronous=OFF')
    db.executescript('CREATE TABLE pairs(pair_key TEXT PRIMARY KEY,graph BLOB NOT NULL); CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);')
    rels = bg.vocabs['relation']; inverse = {i:rels['inverse::'+r] for r,i in rels.items() if not r.startswith('inverse::')}
    nodes = collections.Counter(); edges = collections.Counter(); counts = collections.Counter(); missing = []
    start = time.time()
    _BACKGROUND, _REFERENCE, _INVERSE = bg, ref, inverse
    # CPU workers share the read-only sparse background through fork; SQLite
    # writes remain in the parent and imap preserves the source pair order.
    with multiprocessing.get_context('fork').Pool(8) as pool:
        for i,(a,b,payload,n,e,untouched,alias) in enumerate(pool.imap(pair_payload,pairs,chunksize=32),1):
            if payload is None:
                missing.append(dict(drug1=a,drug2=b)); continue
            counts['alias_root_pairs'] += int(alias)
            counts['one_root_without_retained_edges'] += untouched
            db.execute('insert into pairs values(?,?)',(a+'||'+b,payload))
            counts['stored_pairs'] += 1; nodes[n] += 1; edges[e] += 1
            if i % 5000 == 0:
                db.commit(); print('KG',i,'/',len(pairs),'seconds',round(time.time()-start,1),flush=True)
    report = dict(counts, requested_pairs=len(pairs), missing_evidence_pairs=len(missing),
                  max_nodes=256, max_edges_before_inverse=512, node_count_histogram=dict(nodes),
                  original_edge_count_histogram=dict(edges), elapsed_seconds=time.time()-start,
                  source_edge_counts=bg.meta['source_edge_counts'], source_database_sha256=digest(SOURCE),
                  all_subgraphs_rebuilt=True, missing_graph_policy='Omit isolated-root pairs; existing KGPairGraphStore fallback; retain all DDI rows')
    for k,v in dict(format='molecbionet_pair_graph_v2', metadata=report, distance_vocab_size=6,
                    feature_vocab_sizes={k:len(v)+1 for k,v in bg.vocabs.items()}, feature_vocabs=bg.vocabs,
                    drug_mapping=mapping).items():
        db.execute('insert into metadata values(?,?)',(k,json.dumps(v)))
    db.commit(); assert db.execute('pragma integrity_check').fetchone()[0] == 'ok'
    db.close(); temporary.replace(PAIR)
    write_csv(AUDIT/'missing_pairs.csv',missing,['drug1','drug2'])
    dump(DATA/'kg/molecbionet_pair_graph_stats.json',report)
    print('KG complete', report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','mesh','encode','kg'])
    args = parser.parse_args()
    globals()[args.stage]()

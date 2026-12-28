"""Validate all 2022 KG payloads and exercise both actual training readers."""
import collections
import csv
import json
import sqlite3
import sys
import zlib
import torch
from build_drugbank2022 import ROOT, DATA, TABLE, SOURCE, PAIR, AUDIT, table, digest, dump


def main():
    torch.set_num_threads(4)
    rows = table(); first = {}; pairs = set(); drug_rows = {}
    for r in csv.DictReader((DATA/'drug_mapping.csv').open()):
        drug_rows[r['drug_id']] = r
    for r in rows:
        for i in (1,2):
            assert r['smiles'+str(i)] == drug_rows[r['drug'+str(i)]]['smiles']
        first.setdefault(r['event_id'],r)
        assert all(first[r['event_id']][k] == r[k] for k in ['description','MeSH_ID','Sign','Pattern'])
        pairs.add((r['drug1'],r['drug2']))
    assert len(rows)==394118 and len(drug_rows)==2004 and len(first)==175
    manifest = json.loads((DATA/'output/embedding_manifest.json').read_text())
    assert manifest['ddi_table_sha256'] == digest(TABLE)
    assert [r['event_id'] for r in manifest['events']] == list(first)
    assert [r['description'] for r in manifest['events']] == [r['description'] for r in first.values()]
    mesh_ids = list(dict.fromkeys(m for r in first.values() for m in r['MeSH_ID'].split('&')))
    assert mesh_ids == [r['mesh_id'] for r in manifest['mesh']]
    shapes = {}
    for name,count in [('biobert-base-cased-v1.22.pt',175),('biobert-base-cased-v1.2_mesh_text_embedding.pt',114)]:
        emb = torch.load(DATA/'output'/name,map_location='cpu')
        mask = torch.load(DATA/'output'/name.replace('.pt','_attention_mask.pt'),map_location='cpu')
        assert emb.shape[0]==count and emb.shape[2]==768 and torch.isfinite(emb).all()
        assert tuple(mask.shape)==tuple(emb.shape[:2]) and set(mask.unique().tolist())<={0,1}
        shapes[name]=list(emb.shape)
    source = sqlite3.connect('file:'+str(SOURCE)+'?mode=ro',uri=True)
    assert source.execute('pragma integrity_check').fetchone()[0]=='ok'
    sm={k:json.loads(v) for k,v in source.execute('select key,value from metadata')}
    assert sm['source_sha256'][str(TABLE)]==digest(TABLE)
    assert source.execute("select count(*) from edges where relation='DDI' or relation='inverse::DDI'").fetchone()[0]==0
    degree=collections.Counter()
    for a,b in source.execute('select source,target from edges'):
        degree[a]+=1;degree[b]+=1
    mapping=sm['drug_mapping']
    assert mapping=={d:r['kg_node_id'] for d,r in drug_rows.items()}
    # Every XML source must have lacked MolecBioNet background evidence.
    xml_drugs={r['drug_id'] for r in drug_rows.values() if r['xml_fallback']=='True'}
    allowed_roots={mapping[d] for d in xml_drugs}
    assert all(a in allowed_roots for a, in source.execute("select distinct source from edges where provenance='drugbank_xml'"))
    source.close()
    db=sqlite3.connect('file:'+str(PAIR)+'?mode=ro',uri=True)
    assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
    meta={k:json.loads(v) for k,v in db.execute('select key,value from metadata')}
    assert meta['format']=='molecbionet_pair_graph_v2' and meta['drug_mapping']==mapping
    assert meta['metadata']['source_database_sha256']==digest(SOURCE)
    vocabs=meta['feature_vocabs']; names={v:k for k,v in vocabs['relation'].items()}
    assert 'DDI' not in vocabs['relation'] and 'inverse::DDI' not in vocabs['relation']
    stored=set(); max_nodes=0;max_edges=0
    for key,payload in db.execute('select pair_key,graph from pairs'):
        a,b=key.split('||');assert (a,b) in pairs
        g=json.loads(zlib.decompress(payload));n=len(g['node_ids']);e=len(g['edge_relations'])
        assert 2<=n<=256 and e<=1024 and e%2==0
        assert g['node_ids'][:2]==[vocabs['entity'][mapping[d]] for d in (a,b)]
        assert g['node_types'][:2]==[vocabs['type']['Drug']]*2
        assert g['distance_to_a'][0]==g['distance_to_b'][1]==1
        for field in ['node_types','distance_to_a','distance_to_b']:
            assert len(g[field])==n
        for field,vocab in [('node_ids','entity'),('node_types','type')]:
            assert min(g[field])>0 and max(g[field])<meta['feature_vocab_sizes'][vocab]
        for field in ['distance_to_a','distance_to_b']:
            assert all(1<=v<6 for v in g[field])
        assert len(g['edge_index'])==2 and all(len(row)==e for row in g['edge_index'])
        assert all(0<=v<n for row in g['edge_index'] for v in row)
        for j in range(0,e,2):
            assert g['edge_index'][0][j]==g['edge_index'][1][j+1]
            assert g['edge_index'][1][j]==g['edge_index'][0][j+1]
            assert names[g['edge_relations'][j+1]]=='inverse::'+names[g['edge_relations'][j]]
        if mapping[a]==mapping[b]:
            assert g['distance_to_a']==g['distance_to_b']
        stored.add((a,b));max_nodes=max(max_nodes,n);max_edges=max(max_edges,e//2)
        if len(stored)%50000==0:print('Validated',len(stored),'graphs',flush=True)
    expected={p for p in pairs if all(degree[mapping[d]] for d in p)}
    assert stored==expected
    assert len(stored)==meta['metadata']['stored_pairs']
    db.close()
    sys.path.insert(0,str(ROOT))
    from models.classifier.packed_brics_kg_classifier import KGPairGraphStore
    store=KGPairGraphStore(str(PAIR))
    a,b=next(iter(stored))
    packed=store.pack(([a,b,'__missing_drug__'],[b,a,a]),torch.device('cpu'))
    assert packed.graph_present.tolist()==[True,True,False]
    from datasets.AttriTextBioBERTDatasets import AttriTextBioBERTDataset
    ds=AttriTextBioBERTDataset(Allfilename=str(TABLE),mode='train',file_dir=str(DATA),file_name=TABLE.name,
                             zsl_mode='train',output_file=str(DATA/'output'),output_dim=256,device='cpu')
    assert len(ds)==len(rows) and ds.current_dataset_eventid_uni==list(map(int,first))
    assert list(ds.rightinput[0].shape)==shapes['biobert-base-cased-v1.22.pt']
    assert list(ds.rightinput[1].shape)==[175,shapes['biobert-base-cased-v1.2_mesh_text_embedding.pt'][1],768]
    report=dict(status='passed',ddi_rows=len(rows),drugs=len(drug_rows),events=len(first),mesh_ids=len(mesh_ids),
                stored_pairs=len(stored),missing_pairs=len(pairs-stored),isolated_drugs=sm['isolated_drugs'],
                max_nodes=max_nodes,max_original_edges=max_edges,embedding_shapes=shapes,
                checks=['source structures preserved','event and MeSH cache order','finite token embeddings and masks',
                        'both SQLite integrity checks','all KG payloads and inverse edges','KG coverage completeness',
                        'XML limited to missing-evidence roots','no DDI relation','actual KG and text training readers'])
    dump(AUDIT/'validation_report.json',report)
    artifacts=[TABLE,DATA/'drug_mapping.csv',DATA/'event_mapping.csv',SOURCE,PAIR]+sorted((DATA/'output').glob('*'))
    dump(DATA/'dataset_manifest.json',dict(dataset='DrugBank2022',split='unsplit',validation=report,
         background_policy=sm['policy'],xml_export=sm['xml_export'],source_sha256=sm['source_sha256'],
         artifact_sha256={str(p.relative_to(DATA)):digest(p) for p in artifacts}))
    (DATA/'README.md').write_text(
        '# DrugBank2022 — unsplit dataset\n\n'
        'Original DDI_final2.csv is preserved. No train/validation/test split has been generated.\n\n'
        'KG: kg/molecbionet_pair_graph_augmented.sqlite (molecbionet_pair_graph_v2). '
        'Background: MolecBioNet without DDI, with XML fallback only for drugs lacking background evidence. '
        'No 2016 original KG or XML drug-interaction labels are imported. '
        'XML export date: 2025-01-02; the folder name does not impose a historical KG cutoff.\n\n'
        'drug_mapping.csv records exact versus weaker legacy connectivity matches. '
        'Original SMILES are never replaced. XML fallback relations use explicit DrugBank identity. '
        'The source graph and audit/xml_edges.csv preserve relation provenance.\n\n'
        'output/ contains 768-dimensional token-level BioBERT states, attention masks and '
        'embedding_manifest.json in the first-occurrence order expected by the text reader. '
        'These are not pooled 256-dimensional model representations.\n\n'
        'See audit/validation_report.json and kg/molecbionet_pair_graph_stats.json for coverage. '
        'Unrepresented pairs, if any, remain in the DDI table and use the existing reader fallback.\n\n'
        'Reproduction: tools/build_drugbank2022.py prepare|mesh|encode|kg, then '
        'tools/validate_drugbank2022.py (zeroddi environment). Stages refuse to overwrite final KG databases.\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()

"""Build compatible unsplit KG and deterministic BioBERT caches."""
import argparse
import csv
import hashlib
import json
import sqlite3
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

ROOT=Path('.')
OUT=ROOT/'data/DrugBank2016'
OLD=ROOT/'data/KnowDDI/drugbank_true_s0'
KG=Path('data/external/MolecBioNet/DrugBank')


def reversed_graph(g):
    order=[1,0]+list(range(2,len(g['node_ids'])))
    remap={old:new for new,old in enumerate(order)}
    return dict(node_ids=[g['node_ids'][i] for i in order],
                node_types=[g['node_types'][i] for i in order],
                distance_to_a=[g['distance_to_b'][i] for i in order],
                distance_to_b=[g['distance_to_a'][i] for i in order],
                edge_index=[[remap[x] for x in row] for row in g['edge_index']],
                edge_relations=g['edge_relations'])


def build_kg():
    sys.path.insert(0,'data/external/ZeroDDI-kg-pharm/tools')
    from build_molecbionet_pair_graphs import build_pair_graph, read_directed_kg, read_node_types
    start=time.time()
    drugs=list(csv.DictReader((OUT/'drug_mapping.csv').open()))
    mapping={r['drug_id']:r['kg_node_id'] for r in drugs if r['kg_node_id']}
    with (OUT/'DDI_final1.5.csv').open() as f:
        pairs=list(dict.fromkeys((r['drug1'],r['drug2']) for r in csv.DictReader(f)))
    target=OUT/'kg/molecbionet_pair_graph.sqlite'
    reuse_source=target if target.exists() else OLD/'kg/molecbionet_pair_graph_s0.sqlite'
    old=sqlite3.connect('file:'+str(reuse_source)+'?mode=ro',uri=True)
    old_meta={k:json.loads(v) for k,v in old.execute('select key,value from metadata')}
    assert old_meta['format']=='molecbionet_pair_graph_v2'
    assert old_meta['metadata']['max_nodes']==256 and old_meta['metadata']['max_edges_before_inverse']==512
    # Preserve every old vocabulary index to allow byte-for-byte graph reuse.
    vocabs=old_meta['feature_vocabs']
    node_types=read_node_types(KG/'Node_Type.txt')
    edges,adjacency=read_directed_kg(KG/'BioKG_DrugBank.txt',{'DDI'})
    for vocab,values in [('entity',node_types),('type',set(node_types.values())),('relation',{r for _,_,r in edges}|{'inverse::'+r for _,_,r in edges})]:
        for value in sorted(values):
            if value not in vocabs[vocab]:vocabs[vocab][value]=len(vocabs[vocab])+1
    target.parent.mkdir(exist_ok=True)
    temporary=target.with_suffix('.sqlite.tmp')
    if temporary.exists():
        raise RuntimeError('Temporary graph DB exists; inspect before retrying: '+str(temporary))
    db=sqlite3.connect(str(temporary))
    db.execute('pragma journal_mode=OFF');db.execute('pragma synchronous=OFF')
    db.execute('create table pairs(pair_key TEXT PRIMARY KEY, graph BLOB NOT NULL)')
    db.execute('create table metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
    counts=Counter();missing=[];node_hist=Counter();edge_hist=Counter()
    for i,(a,b) in enumerate(pairs,1):
        key=a+'||'+b
        if a not in mapping or b not in mapping:
            missing.append(dict(drug1=a,drug2=b,missing_drugs='&'.join(d for d in [a,b] if d not in mapping)))
            counts['unmapped_pairs']+=1
            continue
        payload=None;g=None
        if all(mapping[d]==old_meta['drug_mapping'].get(d) for d in (a,b)):
            result=old.execute('select graph from pairs where pair_key=?',(key,)).fetchone()
            if result:
                payload=result[0];counts['reused_direct']+=1
            else:
                result=old.execute('select graph from pairs where pair_key=?',(b+'||'+a,)).fetchone()
                if result:
                    g=reversed_graph(json.loads(zlib.decompress(result[0])))
                    counts['reused_reversed']+=1
        if payload is None and g is None:
            # Different DrugBank IDs can share one KG node; preserve two roots
            # using the existing builder's root convention.
            g,_=build_pair_graph(mapping[a],mapping[b],edges,adjacency,node_types,vocabs,max_nodes=256,max_edges=512)
            counts['built_new']+=1
        if payload is None:payload=zlib.compress(json.dumps(g,separators=(',',':')).encode(),3)
        if g is None:g=json.loads(zlib.decompress(payload))
        assert 2<=len(g['node_ids'])<=256 and len(g['edge_relations'])<=1024
        assert g['node_ids'][:2]==[vocabs['entity'][mapping[a]],vocabs['entity'][mapping[b]]]
        assert len(g['edge_relations'])%2==0
        node_hist[len(g['node_ids'])]+=1;edge_hist[len(g['edge_relations'])//2]+=1
        db.execute('insert into pairs values(?,?)',(key,payload))
        if i%5000==0:
            db.commit()
            print('KG',i,'/',len(pairs),dict(counts),'seconds',round(time.time()-start,1),flush=True)
    counts['stored_pairs']=sum(node_hist.values())
    summary=dict(counts,requested_pairs=len(pairs),mapped_drugs=len(mapping),kg_edges_excluding_ddi=len(edges),
                 max_nodes=256,max_edges_before_inverse=512,elapsed_seconds=time.time()-start,
                 node_count_histogram=dict(node_hist),original_edge_count_histogram=dict(edge_hist),
                 reuse_source=str(reuse_source),
                 missing_graph_policy='Keep all DDI rows. Omit unmapped pairs from SQLite; existing KGPairGraphStore supplies its missing-graph fallback.')
    metadata=dict(format='molecbionet_pair_graph_v2',metadata=summary,distance_vocab_size=6,
                  feature_vocab_sizes={k:len(v)+1 for k,v in vocabs.items()},feature_vocabs=vocabs,drug_mapping=mapping)
    for k,v in metadata.items():db.execute('insert into metadata values(?,?)',(k,json.dumps(v,separators=(',',':'))))
    db.commit();assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
    db.close();old.close();temporary.replace(target)
    with (OUT/'audit/unmapped_pairs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['drug1','drug2','missing_drugs']);writer.writeheader();writer.writerows(missing)
    (OUT/'kg/molecbionet_pair_graph_stats.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('KG complete',dict(counts),flush=True)


def encode():
    import torch
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(4);torch.manual_seed(42)
    first={}
    with (OUT/'DDI_final1.5.csv').open() as f:
        for r in csv.DictReader(f):first.setdefault(r['event_id'],r)
    events=list(first)
    descriptions=[first[e]['description'] for e in events]
    assert len(events)==len(set(descriptions))==86
    mesh_ids=list(dict.fromkeys(m for event in events for m in first[event]['MeSH_ID'].split('&')))
    definitions={r['mesh_id']:r for r in json.loads((OUT/'audit/mesh_definitions.json').read_text())}
    assert set(mesh_ids)<=definitions.keys()
    model_dir=Path('data/external/biobert-base-cased-v1.2')
    tokenizer=AutoTokenizer.from_pretrained(str(model_dir),local_files_only=True)
    model=AutoModel.from_pretrained(str(model_dir),local_files_only=True).eval()
    output=OUT/'output';output.mkdir(exist_ok=True)
    def run(texts,filename):
        tokens=tokenizer(texts,return_tensors='pt',padding=True,truncation=False)
        assert tokens['input_ids'].shape[1]<=model.config.max_position_embeddings
        values=[]
        with torch.inference_mode():
            for offset in range(0,len(texts),8):
                values.append(model(**{k:v[offset:offset+8] for k,v in tokens.items()}).last_hidden_state.cpu())
                print('BioBERT',filename,min(offset+8,len(texts)),'/',len(texts),flush=True)
        value=torch.cat(values)
        assert value.shape[0]==len(texts) and value.shape[2]==768 and torch.isfinite(value).all()
        torch.save(value,output/filename)
        torch.save(tokens['attention_mask'],output/filename.replace('.pt','_attention_mask.pt'))
        return list(value.shape)
    shapes={}
    shapes['description']=run(descriptions,'biobert-base-cased-v1.22.pt')
    texts=[definitions[m]['scope_note'] for m in mesh_ids]
    shapes['mesh']=run(texts,'biobert-base-cased-v1.2_mesh_text_embedding.pt')
    manifest=dict(model_path=str(model_dir),mode='eval',seed=42,device='cpu',pooling='none; token-level last_hidden_state',
                  padding='global padding within event / MeSH collection',shapes=shapes,
                  ddi_table_sha256=hashlib.sha256((OUT/'DDI_final1.5.csv').read_bytes()).hexdigest(),
                  events=[dict(row=i,event_id=int(e),description=descriptions[i]) for i,e in enumerate(events)],
                  mesh=[dict(row=i,**definitions[m]) for i,m in enumerate(mesh_ids)])
    (output/'embedding_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print('BioBERT complete',shapes,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['kg','encode'])
    args=parser.parse_args()
    build_kg() if args.stage=='kg' else encode()

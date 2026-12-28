"""Prepare, rebuild, and validate an augmented unsplit DrugBank-2016 KG.

Preserves the baseline artifacts. Does not import DDI labels or XML interaction
records into the KG. Sparse extraction preserves parallel original edges.
"""
import argparse
import csv
import hashlib
import json
import sqlite3
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

ROOT=Path('.')
DATA=ROOT/'data/DrugBank2016'
AUDIT=DATA/'audit/kg_augmented'
PREVIOUS=DATA/'audit/kg_supplementation'
MOLEC=Path('data/external/MolecBioNet/DrugBank')
SOURCE=Path('data/external/drugbank-2016')
SOURCE_DB=DATA/'kg/augmented_kg_source.sqlite'
PAIR_DB=DATA/'kg/molecbionet_pair_graph_augmented.sqlite'
sys.path.insert(0,'data/external/ZeroDDI-kg-pharm/tools')
import build_molecbionet_pair_graphs as reference


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def csv_write(path,rows,fields=None):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def baseline_hashes():
    return {str(p.relative_to(DATA)):digest(p) for p in [DATA/'DDI_final1.5.csv',DATA/'drug_mapping.csv',DATA/'event_mapping.csv',DATA/'kg/molecbionet_pair_graph.sqlite']+sorted((DATA/'output').glob('*'))}


def prepare():
    AUDIT.mkdir(parents=True,exist_ok=True)
    if SOURCE_DB.exists():raise RuntimeError('Prepared source exists; do not overwrite: '+str(SOURCE_DB))
    before=baseline_hashes()
    drugs={r['drug_id']:r for r in csv.DictReader((DATA/'drug_mapping.csv').open())}
    candidates={r['drug_id']:r for r in csv.DictReader((PREVIOUS/'expanded_node_mapping_candidates.csv').open())}
    summary=json.loads((PREVIOUS/'summary.json').read_text())
    conflicts=set(summary['expanded_molecbionet']['source_xml_disagreements'])
    node_types={};node_external={};node_namespace={};by_external=defaultdict(list)
    for r in csv.DictReader((MOLEC/'Node_Type.txt').open(),delimiter='\t'):
        node=r['ID'];node_types[node]=r['Type'];node_external[node]=r['Node'];node_namespace[node]='molecbionet'
        by_external[(r['Type'],r['Node'])].append(node)
    def add_node(key,kind,external,namespace):
        key=sys.intern(key)
        if key in node_types:
            assert node_types[key]==kind
        else:
            node_types[key]=kind;node_external[key]=external;node_namespace[key]=namespace
        return key
    mapping={};methods={};mapping_keys={}
    for d,r in drugs.items():
        node=r['kg_node_id'];method='baseline_'+r['kg_mapping_method'];key=r['inchikey']
        if not node:
            c=candidates[d]
            if c['source_structure_node']:
                node=c['source_structure_node'];method='expanded_source_full_inchikey_unique'
                assert by_external[('Drug',r['inchikey'])]==[node]
            elif c['xml_structure_node']:
                node=c['xml_structure_node'];method='expanded_xml_full_inchikey_unique'
                key=node_external[node]
            else:
                node=add_node('drugbank:'+d,'Drug',d,'drugbank');method='drugbank_id_root'
        mapping[d]=sys.intern(node);methods[d]=method
        mapping_keys[d]=node_external[node] if node_namespace[node]=='molecbionet' else ''
    # Each edge has a single explicit source; relations from different sources
    # retain their identity rather than silently collapsing unlike semantics.
    edges=[];provenance=[];seen=set();source_counts=Counter();duplicates=Counter()
    def add_edge(a,b,relation,source):
        a=sys.intern(a);b=sys.intern(b);relation=sys.intern(relation)
        assert a in node_types and b in node_types
        key=(a,b,relation)
        if key in seen:duplicates[source]+=1;return
        seen.add(key);edges.append(key);provenance.append(source);source_counts[source]+=1
    for r in csv.DictReader((MOLEC/'BioKG_DrugBank.txt').open(),delimiter='\t'):
        if r['Relation']!='DDI':add_edge(r['Node 1'],r['Node 2'],r['Relation'],'molecbionet')
    print('Loaded base edges',dict(source_counts),flush=True)
    raw_entity=json.loads((SOURCE/'entity_drug.json').read_text())
    raw_drugs=json.loads((SOURCE/'node2id.json').read_text())
    raw_nodes={i:mapping[d] for d,i in raw_drugs.items()}
    alignments=[]
    for external,i in raw_entity.items():
        kind,identifier=external.split('::',1)
        base_type={'Side Effect':'Side_Effect','Symptom':'Disease'}.get(kind)
        matched=by_external.get((base_type,identifier),[]) if base_type else []
        if len(matched)==1:
            raw_nodes[i]=matched[0];alignments.append(dict(source_entity=external,node=matched[0],method='same_external_identifier'))
        else:
            kind=kind.replace(' ','_')
            if kind=='Compound':kind='Drug'
            raw_nodes[i]=add_node('raw:'+external,kind,identifier,'original_kg')
    rels=json.loads((SOURCE/'relation2id.json').read_text())
    raw_count=0
    for f in sorted((SOURCE/'S0').glob('*_KG.txt')):
        for line in f.open():
            a,b,r=map(int,line.split())
            if r<86:raise AssertionError('DDI label found in background KG')
            assert 86<=r<=108
            add_edge(raw_nodes[a],raw_nodes[b],'raw::'+rels[str(r)],'original_kg');raw_count+=1
    assert raw_count==summary['raw_kg']['rows']
    print('Added source KG',dict(source_counts),flush=True)
    excluded_xml=Counter();xml_added=Counter();xml_rows=0
    for r in csv.DictReader((PREVIOUS/'xml_protein_edges.csv').open()):
        d=r['drug_id'];xml_rows+=1
        if d in conflicts:
            excluded_xml[d]+=1;continue
        assert r['role'] in ['targets','enzymes','carriers','transporters']
        matches=by_external.get(('Protein',r['uniprot_id']),[])
        assert len(matches)<=1
        protein=matches[0] if matches else add_node('xml:UniProt:'+r['uniprot_id'],'Protein',r['uniprot_id'],'xml_uniprot')
        before_count=len(edges)
        add_edge(mapping[d],protein,'xml::'+r['role'],'drugbank_xml')
        if len(edges)>before_count:xml_added[d]+=1
    del seen
    degrees=Counter()
    for a,b,r in edges:degrees[a]+=1;degrees[b]+=1
    drug_rows=[]
    xml_records={r['drug_id']:r for r in csv.DictReader((PREVIOUS/'xml_drug_coverage.csv').open())}
    for d,r in sorted(drugs.items()):
        drug_rows.append(dict(drug_id=d,name=r['name'],kg_node_id=mapping[d],mapping_method=methods[d],
                              source_inchikey=r['inchikey'],mapping_inchikey=mapping_keys[d],
                              original_smiles_preserved=True,source_xml_node_conflict=d in conflicts,
                              xml_protein_rows_excluded=excluded_xml[d],xml_unique_edges_added=xml_added[d],
                              background_incident_edges=degrees[mapping[d]],has_background_evidence=degrees[mapping[d]]>0,
                              xml_structure_key_differs=bool(d in xml_records and xml_records[d]['xml_inchikey']!=r['inchikey'])))
    csv_write(DATA/'kg/drug_mapping_augmented.csv',drug_rows)
    csv_write(AUDIT/'structure_conflicts.csv',[r for r in drug_rows if r['source_xml_node_conflict']])
    csv_write(AUDIT/'isolated_drugs.csv',[r for r in drug_rows if not r['has_background_evidence']],list(drug_rows[0]))
    csv_write(AUDIT/'entity_alignments.csv',alignments,['source_entity','node','method'])
    temporary=SOURCE_DB.with_suffix('.sqlite.tmp')
    if temporary.exists():raise RuntimeError('Temporary source exists: '+str(temporary))
    db=sqlite3.connect(str(temporary));db.execute('pragma journal_mode=OFF');db.execute('pragma synchronous=OFF')
    db.executescript('CREATE TABLE nodes(node TEXT PRIMARY KEY,type TEXT NOT NULL,external_id TEXT,namespace TEXT); CREATE TABLE edges(id INTEGER PRIMARY KEY,source TEXT NOT NULL,target TEXT NOT NULL,relation TEXT NOT NULL,provenance TEXT NOT NULL); CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);')
    db.executemany('insert into nodes values(?,?,?,?)',((n,node_types[n],node_external[n],node_namespace[n]) for n in sorted(node_types)))
    db.executemany('insert into edges values(?,?,?,?,?)',((i,a,b,r,provenance[i]) for i,(a,b,r) in enumerate(edges)))
    original_paths=[MOLEC/'Node_Type.txt',MOLEC/'BioKG_DrugBank.txt',SOURCE/'node2id.json',SOURCE/'entity_drug.json',SOURCE/'relation2id.json',SOURCE/'S0/train_KG.txt',PREVIOUS/'xml_protein_edges.csv',Path('data/external/full_database.xml')]
    report=dict(format='drugbank2016_augmented_background_v1',source_edge_counts=dict(source_counts),
                duplicate_rows_removed=dict(duplicates),nodes=len(node_types),edges=len(edges),
                drug_mapping=mapping,mapping_methods=dict(Counter(methods.values())),
                drugs_with_background_evidence=sum(r['has_background_evidence'] for r in drug_rows),
                isolated_drugs=[r['drug_id'] for r in drug_rows if not r['has_background_evidence']],
                xml_conflicts_excluded=sorted(conflicts),xml_conflict_rows_excluded=sum(excluded_xml.values()),
                xml_export=summary['xml']['root_attributes'],raw_entity_alignments=len(alignments),
                no_ddi_labels=True,source_sha256={str(p):digest(p) for p in original_paths},baseline_sha256=before)
    for k,v in report.items():db.execute('insert into metadata values(?,?)',(k,json.dumps(v,separators=(',',':'))))
    db.commit();assert db.execute('pragma integrity_check').fetchone()[0]=='ok';db.close();temporary.replace(SOURCE_DB)
    dump(AUDIT/'source_summary.json',{k:v for k,v in report.items() if k!='drug_mapping'})
    print('Source prepared',len(edges),'edges;',report['drugs_with_background_evidence'],'drugs with evidence',flush=True)


def enrich():
    """Add explicit XML classifications and pathways, never interaction text."""
    from lxml import etree
    ns={'d':'http://www.drugbank.ca'}
    db=sqlite3.connect('file:'+str(SOURCE_DB)+'?mode=ro',uri=True)
    meta={k:json.loads(v) for k,v in db.execute('select key,value from metadata')}
    if meta.get('xml_classification_enriched'):raise RuntimeError('Already enriched')
    mapping=meta['drug_mapping'];conflicts=set(meta['xml_conflicts_excluded'])
    existing={n:(t,e,s) for n,t,e,s in db.execute('select * from nodes')}
    matches=defaultdict(list)
    for n,(t,e,s) in existing.items():matches[(t,e)].append(n)
    new_nodes={};extra=set();extracted=[];excluded=Counter();total=0
    def target(kind,identifier,prefix):
        values=matches.get((kind,identifier),[])
        assert len(values)<=1
        if values:return values[0]
        node='xml:'+prefix+':'+identifier
        new_nodes[node]=(kind,identifier,'drugbank_xml')
        return node
    def txt(elem,path):return elem.findtext(path,default='',namespaces=ns).strip()
    for _,elem in etree.iterparse('data/external/full_database.xml',events=('end',),tag='{http://www.drugbank.ca}drug',huge_tree=True):
        parent=elem.getparent()
        if parent is None or parent.tag!='{http://www.drugbank.ca}drugbank':continue
        total+=1
        ids={x.text.strip() for x in elem.findall('d:drugbank-id',ns) if x.text}&mapping.keys()
        for d in ids:
            if d in conflicts:excluded[d]+=1;continue
            records=[]
            for atc in elem.findall('d:atc-codes/d:atc-code',ns):
                code=atc.get('code','')
                if code:records.append(('atc_code','ATC_Class',code,'ATC',code))
                for level in atc.findall('d:level',ns):
                    code=level.get('code','')
                    if code:records.append(('atc_class','ATC_Class',code,'ATC',(level.text or '').strip()))
            for category in elem.findall('d:categories/d:category',ns):
                code=txt(category,'d:mesh-id')
                if code:records.append(('category','Drug_Category',code,'MeSHCategory',txt(category,'d:category')))
            for pathway in elem.findall('d:pathways/d:pathway',ns):
                code=txt(pathway,'d:smpdb-id')
                if code:records.append(('pathway','Pathway',code,'SMPDB',txt(pathway,'d:name')))
            for role,kind,identifier,prefix,label in records:
                node=target(kind,identifier,prefix);edge=(mapping[d],node,'xml::'+role)
                if edge not in extra:
                    extra.add(edge)
                    extracted.append(dict(drug_id=d,role=role,identifier=identifier,label=label,source=mapping[d],target=node,relation='xml::'+role))
        elem.clear()
        while elem.getprevious() is not None:del parent[0]
        if total%4000==0:print('XML classifications scanned',total,'extra edges',len(extra),flush=True)
    csv_write(AUDIT/'xml_classification_pathway_edges.csv',extracted)
    temp=SOURCE_DB.with_suffix('.enrich.sqlite.tmp')
    if temp.exists():raise RuntimeError('Enrichment temp exists')
    destination=sqlite3.connect(str(temp));db.backup(destination);db.close()
    destination.execute('pragma journal_mode=OFF');destination.execute('pragma synchronous=OFF')
    destination.executemany('insert into nodes values(?,?,?,?)',((n,*v) for n,v in sorted(new_nodes.items())))
    offset=destination.execute('select coalesce(max(id),-1)+1 from edges').fetchone()[0]
    destination.executemany('insert into edges values(?,?,?,?,?)',((offset+i,a,b,r,'drugbank_xml') for i,(a,b,r) in enumerate(sorted(extra))))
    meta['xml_classification_enriched']=True
    meta['xml_classification_edge_counts']=dict(Counter(r['role'] for r in extracted))
    meta['xml_classification_pathway_sha256']=digest(AUDIT/'xml_classification_pathway_edges.csv')
    meta['source_edge_counts']['drugbank_xml']+=len(extra);meta['edges']+=len(extra);meta['nodes']+=len(new_nodes)
    degrees=Counter()
    for a,b in destination.execute('select source,target from edges'):degrees[a]+=1;degrees[b]+=1
    drug_rows=list(csv.DictReader((DATA/'kg/drug_mapping_augmented.csv').open()))
    extra_by_drug=Counter(r['drug_id'] for r in extracted)
    for r in drug_rows:
        r['background_incident_edges']=degrees[r['kg_node_id']]
        r['has_background_evidence']=degrees[r['kg_node_id']]>0
        r['xml_classification_pathway_edges']=extra_by_drug[r['drug_id']]
    meta['drugs_with_background_evidence']=sum(r['has_background_evidence'] for r in drug_rows)
    meta['isolated_drugs']=[r['drug_id'] for r in drug_rows if not r['has_background_evidence']]
    for k,v in meta.items():destination.execute('insert or replace into metadata values(?,?)',(k,json.dumps(v,separators=(',',':'))))
    destination.commit();assert destination.execute('pragma integrity_check').fetchone()[0]=='ok'
    destination.close();temp.replace(SOURCE_DB)
    csv_write(DATA/'kg/drug_mapping_augmented.csv',drug_rows)
    csv_write(AUDIT/'isolated_drugs.csv',[r for r in drug_rows if not r['has_background_evidence']],list(drug_rows[0]))
    dump(AUDIT/'source_summary.json',{k:v for k,v in meta.items() if k!='drug_mapping'})
    print('XML classifications added',len(extra),'edges;',meta['drugs_with_background_evidence'],'drugs with evidence; isolated',meta['isolated_drugs'],flush=True)


def components():
    """Link still-isolated mixtures to exact non-water molecular components."""
    from rdkit import Chem
    from rdkit.Chem import inchi
    source=sqlite3.connect('file:'+str(SOURCE_DB)+'?mode=ro',uri=True)
    meta={k:json.loads(v) for k,v in source.execute('select key,value from metadata')}
    if meta.get('component_enriched'):raise RuntimeError('Components already enriched')
    key_nodes=defaultdict(set)
    for node,key in source.execute("select node,external_id from nodes where type='Drug' and namespace='molecbionet'"):
        key_nodes[key].add(node)
    original={r['drug_id']:r for r in csv.DictReader((DATA/'drug_mapping.csv').open())}
    links=[]
    for d in meta['isolated_drugs']:
        mol=Chem.MolFromSmiles(original[d]['smiles']);assert mol is not None
        fragments=Chem.GetMolFrags(mol,asMols=True,sanitizeFrags=True)
        if len(fragments)<2:continue
        keys=Counter(inchi.MolToInchiKey(f) for f in fragments if f.GetNumHeavyAtoms()>1)
        for key,count in sorted(keys.items()):
            candidates=key_nodes.get(key,set())
            if len(candidates)!=1:continue
            target=next(iter(candidates));root=meta['drug_mapping'][d]
            if target==root:continue
            links.append(dict(drug_id=d,source=root,target=target,relation='structure::has_component',
                              fragment_inchikey=key,fragment_multiplicity=count,
                              evidence='Exact full InChIKey of a disconnected non-water fragment in the original source SMILES; not an equivalence mapping.'))
    csv_write(AUDIT/'derived_component_edges.csv',links,['drug_id','source','target','relation','fragment_inchikey','fragment_multiplicity','evidence'])
    temp=SOURCE_DB.with_suffix('.components.sqlite.tmp')
    if temp.exists():raise RuntimeError('Component temp exists')
    db=sqlite3.connect(str(temp));source.backup(db);source.close()
    offset=db.execute('select coalesce(max(id),-1)+1 from edges').fetchone()[0]
    db.executemany('insert into edges values(?,?,?,?,?)',((offset+i,r['source'],r['target'],r['relation'],'derived_source_smiles') for i,r in enumerate(links)))
    degrees=Counter()
    for a,b in db.execute('select source,target from edges'):degrees[a]+=1;degrees[b]+=1
    rows=list(csv.DictReader((DATA/'kg/drug_mapping_augmented.csv').open()))
    counts=Counter(r['drug_id'] for r in links)
    for r in rows:
        r['background_incident_edges']=degrees[r['kg_node_id']];r['has_background_evidence']=degrees[r['kg_node_id']]>0
        r['derived_component_edges']=counts[r['drug_id']]
    meta['component_enriched']=True;meta['edges']+=len(links)
    meta['source_edge_counts']['derived_source_smiles']=len(links)
    meta['component_edges_sha256']=digest(AUDIT/'derived_component_edges.csv')
    meta['isolated_drugs']=[r['drug_id'] for r in rows if not r['has_background_evidence']]
    meta['drugs_with_background_evidence']=sum(r['has_background_evidence'] for r in rows)
    for k,v in meta.items():db.execute('insert or replace into metadata values(?,?)',(k,json.dumps(v,separators=(',',':'))))
    db.commit();assert db.execute('pragma integrity_check').fetchone()[0]=='ok';db.close();temp.replace(SOURCE_DB)
    csv_write(DATA/'kg/drug_mapping_augmented.csv',rows)
    csv_write(AUDIT/'isolated_drugs.csv',[r for r in rows if not r['has_background_evidence']],list(rows[0]))
    dump(AUDIT/'source_summary.json',{k:v for k,v in meta.items() if k!='drug_mapping'})
    print('Exact component links',len(links),'drugs with evidence',meta['drugs_with_background_evidence'],'isolated',meta['isolated_drugs'],flush=True)


class SparseBackground:
    def __init__(self):
        db=sqlite3.connect('file:'+str(SOURCE_DB)+'?mode=ro',uri=True)
        self.meta={k:json.loads(v) for k,v in db.execute('select key,value from metadata')}
        self.types={sys.intern(n):sys.intern(t) for n,t in db.execute('select node,type from nodes')}
        self.nodes=sorted(self.types);self.index={n:i for i,n in enumerate(self.nodes)}
        self.edges=[(sys.intern(a),sys.intern(b),sys.intern(r)) for a,b,r in db.execute('select source,target,relation from edges order by id')]
        db.close()
        n=len(self.nodes);m=len(self.edges)
        a=np.fromiter((self.index[e[0]] for e in self.edges),dtype=np.int32,count=m)
        b=np.fromiter((self.index[e[1]] for e in self.edges),dtype=np.int32,count=m)
        row=np.concatenate([a,b]);col=np.concatenate([b,a]);data=np.tile(np.arange(1,m+1,dtype=np.int32),2)
        order=np.argsort(row,kind='stable');row=row[order]
        ptr=np.zeros(n+1,dtype=np.int64);ptr[1:]=np.cumsum(np.bincount(row,minlength=n))
        self.matrix=csr_matrix((data[order],col[order],ptr),shape=(n,n))
        self.root_neighbors={}
        for root in set(self.meta['drug_mapping'].values()):
            i=self.index[root];self.root_neighbors[root]={self.nodes[j] for j in self.matrix.indices[self.matrix.indptr[i]:self.matrix.indptr[i+1]]}
        self.mask=np.zeros(n,dtype=bool)
        self.vocabs={'entity':{node:i+1 for i,node in enumerate(self.nodes)},
                     'type':{t:i+1 for i,t in enumerate(sorted(set(self.types.values())))},
                     'relation':{r:i+1 for i,r in enumerate(sorted({e[2] for e in self.edges}|{'inverse::'+e[2] for e in self.edges}))}}
        print('Sparse background ready',n,'nodes',m,'original edges',flush=True)

    def extract(self,rows,columns):
        if not rows or not columns:return set()
        ri=np.fromiter((self.index[x] for x in rows),dtype=np.int32,count=len(rows))
        ci=np.fromiter((self.index[x] for x in columns),dtype=np.int32,count=len(columns))
        selected=self.matrix[ri]
        self.mask[ci]=True
        edgeids=selected.data[self.mask[selected.indices]]
        self.mask[ci]=False
        return set((np.unique(edgeids)-1).tolist())

    def pair_nodes(self,a,b,_):
        na=self.root_neighbors[a]-{b};nb=self.root_neighbors[b]-{a}
        return na,nb,{a,b}|na|nb

    def bridges(self,na,nb,_):
        a=na-nb;b=nb-na
        if sum(self.matrix.indptr[self.index[x]+1]-self.matrix.indptr[self.index[x]] for x in a)>sum(self.matrix.indptr[self.index[x]+1]-self.matrix.indptr[self.index[x]] for x in b):a,b=b,a
        return self.extract(a,b)

    def induced(self,nodes,_):return self.extract(nodes,nodes)

    def graph(self,a,b):
        original=(reference.pair_candidate_nodes,reference.find_bridge_edge_ids,reference.induced_edge_ids)
        reference.pair_candidate_nodes=self.pair_nodes;reference.find_bridge_edge_ids=self.bridges;reference.induced_edge_ids=self.induced
        try:return reference.build_pair_graph(a,b,self.edges,None,self.types,self.vocabs,max_nodes=256,max_edges=512)
        finally:reference.pair_candidate_nodes,reference.find_bridge_edge_ids,reference.induced_edge_ids=original

    def check_reference(self,pairs):
        # Compare with the original graph builder on varied real pairs, including
        # newly mapped roots. Only materialize adjacency needed by those pairs.
        roots={self.meta['drug_mapping'][d] for p in pairs for d in p}
        needed=roots|set().union(*(self.root_neighbors[n] for n in roots))
        adjacency=defaultdict(list)
        for i,(a,b,r) in enumerate(self.edges):
            if a in needed:adjacency[a].append((i,b))
            if b in needed:adjacency[b].append((i,a))
        for a,b in pairs:
            a=self.meta['drug_mapping'][a];b=self.meta['drug_mapping'][b]
            expected,stats=reference.build_pair_graph(a,b,self.edges,adjacency,self.types,self.vocabs,max_nodes=256,max_edges=512)
            actual,actual_stats=self.graph(a,b)
            assert actual==expected and actual_stats==stats,(a,b)
        print('Reference equivalence passed',len(pairs),'real pairs',flush=True)


def get_pairs():
    with (DATA/'DDI_final1.5.csv').open() as f:return list(dict.fromkeys((r['drug1'],r['drug2']) for r in csv.DictReader(f)))


def alias_graph(g,inverse_relations):
    """Represent one physical entity at both query roots symmetrically."""
    assert g['node_ids'][0]==g['node_ids'][1]
    incident=[];internal=[];seen=set()
    for j in range(0,len(g['edge_relations']),2):
        a=g['edge_index'][0][j];b=g['edge_index'][1][j];r=g['edge_relations'][j]
        a=1 if a<2 else a;b=1 if b<2 else b
        edge=(a,b,r)
        if edge in seen:continue
        seen.add(edge)
        if a==1 or b==1:
            for root in [0,1]:incident.append((root if a==1 else a,root if b==1 else b,r))
        else:internal.append(edge)
    edges=(incident+internal)[:512]
    result={k:list(v) for k,v in g.items() if k not in ['edge_index','edge_relations','distance_to_a','distance_to_b']}
    result['edge_index']=[[],[]];result['edge_relations']=[];adj=defaultdict(set)
    for a,b,r in edges:
        result['edge_index'][0].extend([a,b]);result['edge_index'][1].extend([b,a])
        result['edge_relations'].extend([r,inverse_relations[r]])
        # Distances refer to the physical KG entity, not a fictitious distinction
        # between its two query copies.
        pa=0 if a<2 else a;pb=0 if b<2 else b
        adj[pa].add(pb);adj[pb].add(pa)
    distances=reference.capped_distance(0,adj)
    values=[reference.distance_id(distances.get(0 if i<2 else i)) for i in range(len(g['node_ids']))]
    result['distance_to_a']=values;result['distance_to_b']=list(values)
    return result


def repair_aliases():
    source=sqlite3.connect('file:'+str(SOURCE_DB)+'?mode=ro',uri=True)
    mapping=json.loads(source.execute("select value from metadata where key='drug_mapping'").fetchone()[0]);source.close()
    aliases=[(a,b) for a,b in get_pairs() if mapping[a]==mapping[b]]
    db=sqlite3.connect('file:'+str(PAIR_DB)+'?mode=ro',uri=True)
    metadata={k:json.loads(v) for k,v in db.execute('select key,value from metadata')}
    rels=metadata['feature_vocabs']['relation'];inverse={i:rels['inverse::'+r] for r,i in rels.items() if not r.startswith('inverse::')}
    changes=[];repairs=[]
    for a,b in aliases:
        row=db.execute('select graph from pairs where pair_key=?',(a+'||'+b,)).fetchone()
        if not row:continue
        g=json.loads(zlib.decompress(row[0]));new=alias_graph(g,inverse)
        assert {0,1}<=(set(new['edge_index'][0])|set(new['edge_index'][1]))
        if new==g:continue
        key=a+'||'+b;payload=zlib.compress(json.dumps(new,separators=(',',':')).encode(),3)
        touched=set(g['edge_index'][0])|set(g['edge_index'][1])
        repairs.append(dict(drug1=a,drug2=b,shared_kg_node=mapping[a],
                            original_edges_before=len(g['edge_relations'])//2,original_edges_after=len(new['edge_relations'])//2,
                            root_without_edges_before=0 not in touched or 1 not in touched))
        changes.append((payload,key))
    if not changes:
        db.close()
        if not (AUDIT/'alias_root_repairs.csv').exists():csv_write(AUDIT/'alias_root_repairs.csv',[],['drug1','drug2','shared_kg_node','original_edges_before','original_edges_after','root_without_edges_before'])
        print('No alias-root repair required',flush=True);return
    temporary=PAIR_DB.with_suffix('.aliasfix.sqlite.tmp')
    if temporary.exists():raise RuntimeError('Alias repair temp exists')
    out=sqlite3.connect(str(temporary));db.backup(out);db.close()
    out.executemany('update pairs set graph=? where pair_key=?',changes)
    stats=metadata['metadata'];stats['alias_root_graphs_repaired']=len(changes)
    stats['graphs_with_one_root_without_retained_edges']=stats.get('graphs_with_one_root_without_retained_edges',0)-sum(r['root_without_edges_before'] for r in repairs)
    hist=Counter({str(k):v for k,v in stats['original_edge_count_histogram'].items()})
    for r in repairs:hist[str(r['original_edges_before'])]-=1;hist[str(r['original_edges_after'])]+=1
    stats['original_edge_count_histogram']={k:v for k,v in hist.items() if v}
    stats['alias_root_policy']='Copy incident source edges to both query instances of the same KG entity, prioritize these instances within 512 edges, and compute distances on the physical entity.'
    out.execute("update metadata set value=? where key='metadata'",(json.dumps(stats,separators=(',',':')),))
    out.commit();assert out.execute('pragma integrity_check').fetchone()[0]=='ok';out.close();temporary.replace(PAIR_DB)
    csv_write(AUDIT/'alias_root_repairs.csv',repairs);dump(AUDIT/'build_summary.json',stats)
    print('Alias-root graphs repaired',len(changes),flush=True)


def build(limit=None):
    start=time.time();bg=SparseBackground();mapping=bg.meta['drug_mapping'];pairs=get_pairs()
    candidates=list(csv.DictReader((DATA/'kg/drug_mapping_augmented.csv').open()))
    new={r['drug_id'] for r in candidates if not r['mapping_method'].startswith('baseline_')}
    tests=list(dict.fromkeys(pairs[:3]+[p for p in pairs if p[0] in new or p[1] in new][:4]+pairs[50000:50003]))
    for d in ['DB09323','DB06219','DB00837','DB00798']:
        test=next(p for p in pairs if d in p)
        if test not in tests:tests.append(test)
    bg.check_reference(tests)
    if limit:
        chosen=[p for p in pairs if all(bg.root_neighbors[mapping[d]] for d in p)][:limit]
        t=time.time()
        for a,b in chosen:bg.graph(mapping[a],mapping[b])
        report=dict(pairs=len(chosen),elapsed_seconds=time.time()-t,reference_equivalence_pairs=len(tests))
        dump(AUDIT/'benchmark.json',report);print(report,flush=True);return
    if PAIR_DB.exists():raise RuntimeError('Final augmented pair DB already exists')
    temporary=PAIR_DB.with_suffix('.sqlite.tmp')
    if temporary.exists():raise RuntimeError('Incomplete build exists; inspect before restarting')
    db=sqlite3.connect(str(temporary));db.execute('pragma journal_mode=OFF');db.execute('pragma synchronous=OFF')
    db.executescript('CREATE TABLE pairs(pair_key TEXT PRIMARY KEY,graph BLOB NOT NULL); CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);')
    counts=Counter();node_hist=Counter();edge_hist=Counter();missing=[]
    for i,(a,b) in enumerate(pairs,1):
        if not bg.root_neighbors[mapping[a]] or not bg.root_neighbors[mapping[b]]:
            counts['missing_evidence_pairs']+=1
            missing.append(dict(drug1=a,drug2=b,isolated_drugs='&'.join(d for d in [a,b] if not bg.root_neighbors[mapping[d]])))
            continue
        g,stats=bg.graph(mapping[a],mapping[b])
        assert 2<=len(g['node_ids'])<=256 and len(g['edge_relations'])<=1024
        assert g['node_ids'][:2]==[bg.vocabs['entity'][mapping[a]],bg.vocabs['entity'][mapping[b]]]
        touched=set(g['edge_index'][0])|set(g['edge_index'][1])
        if 0 not in touched or 1 not in touched:counts['graphs_with_one_root_without_retained_edges']+=1
        db.execute('insert into pairs values(?,?)',(a+'||'+b,zlib.compress(json.dumps(g,separators=(',',':')).encode(),3)))
        counts['built_pairs']+=1;node_hist[len(g['node_ids'])]+=1;edge_hist[len(g['edge_relations'])//2]+=1
        if i%1000==0:
            db.commit();print('Augmented KG',i,'/',len(pairs),dict(counts),'seconds',round(time.time()-start,1),flush=True)
    report=dict(counts,requested_pairs=len(pairs),max_nodes=256,max_edges_before_inverse=512,
                node_count_histogram=dict(node_hist),original_edge_count_histogram=dict(edge_hist),
                elapsed_seconds=time.time()-start,drug_count=len(mapping),
                drugs_with_background_evidence=sum(bool(bg.root_neighbors[n]) for n in mapping.values()),
                source_edge_counts=bg.meta['source_edge_counts'],xml_export=bg.meta['xml_export'],
                source_database_sha256=digest(SOURCE_DB),all_subgraphs_rebuilt=True,
                missing_graph_policy='Omit pairs with either drug having no background neighbors; KGPairGraphStore supplies its missing-graph fallback.')
    metadata=dict(format='molecbionet_pair_graph_v2',metadata=report,distance_vocab_size=6,
                  feature_vocab_sizes={k:len(v)+1 for k,v in bg.vocabs.items()},feature_vocabs=bg.vocabs,drug_mapping=mapping)
    for k,v in metadata.items():db.execute('insert into metadata values(?,?)',(k,json.dumps(v,separators=(',',':'))))
    db.commit();assert db.execute('pragma integrity_check').fetchone()[0]=='ok';db.close();temporary.replace(PAIR_DB)
    csv_write(AUDIT/'missing_pairs.csv',missing,['drug1','drug2','isolated_drugs'])
    dump(AUDIT/'build_summary.json',report);print('Augmented build complete',dict(counts),flush=True)


def validate():
    import torch
    torch.set_num_threads(4)
    source=sqlite3.connect('file:'+str(SOURCE_DB)+'?mode=ro',uri=True)
    sm={k:json.loads(v) for k,v in source.execute('select key,value from metadata')}
    assert source.execute('pragma integrity_check').fetchone()[0]=='ok'
    assert source.execute("select count(*) from edges where relation='DDI'").fetchone()[0]==0
    assert baseline_hashes()==sm['baseline_sha256'],'Baseline changed'
    rows=list(csv.DictReader((DATA/'kg/drug_mapping_augmented.csv').open()));bydrug={r['drug_id']:r for r in rows}
    assert {r['drug_id']:r['kg_node_id'] for r in rows}==sm['drug_mapping']
    for r in rows:
        key,namespace=source.execute('select external_id,namespace from nodes where node=?',(r['kg_node_id'],)).fetchone()
        assert r['mapping_inchikey']==(key if namespace=='molecbionet' else '')
    isolated={r['drug_id'] for r in rows if r['has_background_evidence']=='False'}
    assert isolated==set(sm['isolated_drugs'])
    for d in sm['xml_conflicts_excluded']:
        assert source.execute("select count(*) from edges where source=? and provenance='drugbank_xml'",(sm['drug_mapping'][d],)).fetchone()[0]==0
    # Independently reconstruct each derived component from the source SMILES.
    from rdkit import Chem
    from rdkit.Chem import inchi
    original={r['drug_id']:r for r in csv.DictReader((DATA/'drug_mapping.csv').open())}
    for r in csv.DictReader((AUDIT/'derived_component_edges.csv').open()):
        mol=Chem.MolFromSmiles(original[r['drug_id']]['smiles'])
        counts=Counter(inchi.MolToInchiKey(f) for f in Chem.GetMolFrags(mol,asMols=True,sanitizeFrags=True) if f.GetNumHeavyAtoms()>1)
        assert counts[r['fragment_inchikey']]==int(r['fragment_multiplicity'])
        assert source.execute('select external_id from nodes where node=?',(r['target'],)).fetchone()[0]==r['fragment_inchikey']
    pairset=set(get_pairs());expected={p for p in pairset if not set(p)&isolated}
    db=sqlite3.connect('file:'+str(PAIR_DB)+'?mode=ro',uri=True)
    assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
    meta={k:json.loads(v) for k,v in db.execute('select key,value from metadata')}
    assert meta['format']=='molecbionet_pair_graph_v2'
    assert meta['metadata']['source_database_sha256']==digest(SOURCE_DB)
    iv={k:{v:n for n,v in voc.items()} for k,voc in meta['feature_vocabs'].items()}
    node_types=dict(source.execute('select node,type from nodes'))
    stored=set();maxn=0;maxe=0;root_retention=Counter();observed_relations=Counter();samples=[]
    for key,payload in db.execute('select pair_key,graph from pairs'):
        a,b=key.split('||');p=(a,b);assert p in expected
        g=json.loads(zlib.decompress(payload));n=len(g['node_ids']);e=len(g['edge_relations'])
        assert 2<=n<=256 and e<=1024 and e%2==0
        assert all(len(g[k])==n for k in ['node_types','distance_to_a','distance_to_b'])
        assert all(len(row)==e for row in g['edge_index']) and len(g['edge_index'])==2
        assert all(0<=v<n for row in g['edge_index'] for v in row)
        nodes=[iv['entity'][v] for v in g['node_ids']]
        assert nodes[:2]==[sm['drug_mapping'][a],sm['drug_mapping'][b]]
        assert [iv['type'][v] for v in g['node_types']]==[node_types[v] for v in nodes]
        assert g['distance_to_a'][0]==g['distance_to_b'][1]==1
        assert all(1<=v<=5 for k in ['distance_to_a','distance_to_b'] for v in g[k])
        touched=set(g['edge_index'][0])|set(g['edge_index'][1])
        root_retention['both_roots_with_retained_edges' if 0 in touched and 1 in touched else 'one_root_without_retained_edges']+=1
        for j in range(0,e,2):
            s,t=g['edge_index'][0][j],g['edge_index'][1][j]
            assert g['edge_index'][0][j+1]==t and g['edge_index'][1][j+1]==s
            r=iv['relation'][g['edge_relations'][j]]
            assert iv['relation'][g['edge_relations'][j+1]]=='inverse::'+r
            assert r!='DDI' and not r.startswith('raw::#')
            observed_relations[r]+=1
        if len(samples)<100 or len(stored)%10000==0:samples.append((g,nodes))
        stored.add(p);maxn=max(maxn,n);maxe=max(maxe,e//2)
        if len(stored)%25000==0:print('Validated augmented graphs',len(stored),flush=True)
    assert stored==expected
    assert root_retention['one_root_without_retained_edges']==0
    assert observed_relations['structure::has_component']>0
    assert all(observed_relations['xml::'+role]>0 for role in ['targets','enzymes','carriers','transporters','category','atc_class','atc_code','pathway'])
    assert any(r.startswith('raw::') for r in observed_relations)
    # Validate retained original edges against independent persisted source data.
    wanted=set()
    for g,nodes in samples:
        for j in range(0,len(g['edge_relations']),2):wanted.add((nodes[g['edge_index'][0][j]],nodes[g['edge_index'][1][j]],iv['relation'][g['edge_relations'][j]]))
    remaining=set(wanted)
    for triple in source.execute('select source,target,relation from edges'):
        remaining.discard(triple)
    assert not remaining,'Retained edge not present in persisted source'
    sys.path.insert(0,str(ROOT))
    from models.classifier.packed_brics_kg_classifier import KGPairGraphStore
    store=KGPairGraphStore(str(PAIR_DB));good=next(iter(stored));bad=next(iter(pairset-stored),('UNKNOWN_DRUG_A','UNKNOWN_DRUG_B'))
    pack=store.pack(([good[0],good[1],bad[0]],[good[1],good[0],bad[1]]),torch.device('cpu'))
    assert pack.graph_present.tolist()==[True,True,False]
    event_counts=Counter();covered=Counter();total=0
    with (DATA/'DDI_final1.5.csv').open() as f:
        for r in csv.DictReader(f):
            total+=1;event_counts[r['event_id']]+=1
            if (r['drug1'],r['drug2']) in stored:covered[r['event_id']]+=1
    csv_write(AUDIT/'event_coverage.csv',[dict(event_id=e,ddi_rows=event_counts[e],with_augmented_kg=covered[e],without_augmented_kg=event_counts[e]-covered[e]) for e in sorted(event_counts,key=int)])
    report=dict(status='passed',ddi_rows=total,drug_count=len(rows),drugs_with_background_evidence=len(rows)-len(isolated),isolated_drugs=sorted(isolated),
                alias_root_graphs_repaired=meta['metadata'].get('alias_root_graphs_repaired',0),
                unique_ordered_pairs=len(pairset),stored_graphs=len(stored),missing_pairs=len(pairset-stored),
                ddi_rows_with_augmented_kg=sum(covered.values()),ddi_rows_without_augmented_kg=total-sum(covered.values()),
                max_nodes=maxn,max_original_edges=maxe,root_edge_retention=dict(root_retention),
                retained_original_edge_source_samples=len(wanted),source_edge_counts=sm['source_edge_counts'],
                observed_relations=dict(observed_relations),baseline_artifacts_unchanged=True,actual_reader_compatible=True,
                graph_sha256=digest(PAIR_DB),source_database_sha256=digest(SOURCE_DB))
    dump(AUDIT/'validation_report.json',report)
    write_documentation(report,sm)
    print(json.dumps(report,indent=2),flush=True)


def write_documentation(report,source):
    manifest=dict(format='drugbank2016_unsplit_v1',splits=None,ddi_table='DDI_final1.5.csv',
                  preferred_kg='kg/molecbionet_pair_graph_augmented.sqlite',
                  preferred_drug_mapping='kg/drug_mapping_augmented.csv',
                  background_source='kg/augmented_kg_source.sqlite',
                  baseline_kg='kg/molecbionet_pair_graph.sqlite',baseline_drug_mapping='drug_mapping.csv',
                  event_mapping='event_mapping.csv',event_embeddings='output',
                  kg_format='molecbionet_pair_graph_v2',max_nodes=256,max_original_edges=512,
                  xml_exported_on=source['xml_export']['exported-on'],
                  derived_component_edges=source['source_edge_counts'].get('derived_source_smiles',0),
                  validation_report='audit/kg_augmented/validation_report.json',
                  coverage={k:report[k] for k in ['drug_count','drugs_with_background_evidence','stored_graphs','missing_pairs','ddi_rows_with_augmented_kg','ddi_rows_without_augmented_kg']})
    dump(DATA/'dataset_manifest.json',manifest)
    text=f'''# DrugBank2016 增强版 KG

增强版不划分数据集，继续使用原总表、原始药物顺序、事件编号和 `output/` 事件缓存。
旧 KG 和基线映射表保留；推荐文件由 `../dataset_manifest.json` 明确指定。

## 结果

- 总表 {report['ddi_rows']:,} 条 DDI，{report['drug_count']:,} 个药物。
- 具备背景邻居的药物：{report['drugs_with_background_evidence']:,} 个。
- 完整重建 {report['stored_graphs']:,} 个唯一有序药物对子图；缺图 {report['missing_pairs']:,} 对。
- 有图 DDI {report['ddi_rows_with_augmented_kg']:,} 条；缺图 {report['ddi_rows_without_augmented_kg']:,} 条。
- 每图最多 256 节点、512 条原始有向边；补反向边后最多 1024 条。
- 背景图 {source['nodes']:,} 个节点、{source['edges']:,} 条去重原始边。

## 文件

- `molecbionet_pair_graph_augmented.sqlite`：训练读取器使用的增强版子图。
- `augmented_kg_source.sqlite`：规范化背景节点和边；edges.provenance 标明来源，metadata 包含源文件校验值。
- `drug_mapping_augmented.csv`：增强版药物映射、匹配方式、结构差异、背景邻居数和派生组分边数。
- `../audit/kg_augmented/`：来源汇总、4 个冲突药物、分类/通路边、组分边、覆盖率、全量验证报告和校验值。

## 处理规则

首先保留旧版已核实的映射，再对整个 Node_Type.txt 的 Drug 节点做完整 InChIKey 精确匹配，原始结构优先。
找不到原始结构匹配时，使用 XML 的精确结构候选；仍无候选的药物保留独立 DrugBank ID 根节点，只有具备真实邻居时才视为有背景证据。
原始 SMILES 没有被增强流程覆盖。旧流程的 first-block 和标准化匹配方式继续逐项标记，不声称它们都是立体化学完全相同的匹配。

各来源去重后边数：

'''+''.join('- '+k+': '+format(v,',')+'\n' for k,v in source['source_edge_counts'].items())+'''
原始 KG 只读取背景关系 86–108；不读取 DDI 标签 0–85。XML 只抽取靶点、酶、载体、转运体、ATC、带 MeSH ID 的药物类别和 SMPDB 通路，未引入 drug-interactions 或事件描述作为 KG 边。
按稳定外部标识连接实体：药物通过 DrugBank ID 和结构映射，蛋白通过 UniProt；副作用及临床概念只在外部标识明确一致时合并。Gene 与 Protein 保持不同类型，不猜测身份相同。
XML 的 targets、enzymes、carriers、transporters 保留不同关系标签；ATC 类别、MeSH 类别和通路也有独立标签。

DB00251、DB00614、DB00735、DB00798 的原始结构与 XML 指向不同节点：保留原始结构及其背景映射，暂不引入这些药物的 XML 边，详见 structure_conflicts.csv。
DB09323 是原始 SMILES 明确表示的多组分水合物。只将其中两个非水组分按完整 InChIKey 精确链接现有节点，关系为 structure::has_component。保留混合物独立节点，不把它等同于任一组分；组分重复次数仅保存在审计表中。

新增拓扑后，所有子图均重新生成，没有直接复用旧子图内容。节点预算和桥接优先策略延续原脚本；稀疏提取在真实药物对上与原脚本逐项验证，包括并行关系边、XML 新根节点和组分药物。
两个药物 ID 对应同一 KG 实体时，保留两个查询根并为两者复制真实根边，避免旧脚本只连接第二个根的问题；复制后的边实例仍受 512 条预算限制，距离按物理实体计算。详见 alias_root_repairs.csv。
MeSH 类别和 ATC 只是分类证据，不等同于蛋白结合证据。XML 导出于 2025-01-02；这是一份“2016 DDI + 多来源背景知识”的增强版本，不是冻结的 2016 年图谱。

## 使用

在已有 PackedBricsKGClassifier 配置中设置：

```python
model = dict(
    kg_pair_file="./data/DrugBank2016/kg/molecbionet_pair_graph_augmented.sqlite",
)
```

Allfilename 继续指向 `./data/DrugBank2016/DDI_final1.5.csv`，文本缓存继续用 `./data/DrugBank2016/output/`。
增强 KG 的实体、类型及关系词表有变化，应使用它自己的 metadata；不要混用旧 KG 的索引或检查点。
本次没有修改现有训练配置，也没有生成 train/val/test。

## 复现

在项目根目录使用 zeroddi 环境，按以下顺序运行；目标存在时脚本会停止，不会自动覆盖完成的结果。

```bash
python tools/audit_drugbank2016_supplementation.py
python tools/build_drugbank2016_augmented_kg.py prepare
python tools/build_drugbank2016_augmented_kg.py enrich
python tools/build_drugbank2016_augmented_kg.py components
python tools/build_drugbank2016_augmented_kg.py build
python tools/build_drugbank2016_augmented_kg.py repair-aliases
python tools/build_drugbank2016_augmented_kg.py validate
```

上述步骤使用本地数据，不需要下载模型或联网。
'''
    (DATA/'kg/README_augmented.md').write_text(text)
    readme=DATA/'README.md';start='<!-- AUGMENTED_KG_START -->';end='<!-- AUGMENTED_KG_END -->'
    base=readme.read_text()
    if start in base:base=base.split(start)[0]+base.split(end,1)[1]
    base=base.rstrip()+f'''\n\n{start}
## 增强版 KG（推荐）

新增背景图融合完整 MolecBioNet 节点映射、原数据 KG 和 DrugBank XML；详见 [增强版说明](kg/README_augmented.md)。
当前推荐 `kg/molecbionet_pair_graph_augmented.sqlite` 和 `kg/drug_mapping_augmented.csv`，覆盖 {report['drugs_with_background_evidence']} 个药物、{report['ddi_rows_with_augmented_kg']:,} 条 DDI。
上文统计仍是保留的旧基线结果。总表、事件向量和基线 KG 没有变化，`dataset_manifest.json` 指定当前推荐文件。
{end}\n'''
    readme.write_text(base)
    files=[PAIR_DB,SOURCE_DB,DATA/'kg/drug_mapping_augmented.csv',DATA/'kg/README_augmented.md',DATA/'dataset_manifest.json',AUDIT/'validation_report.json',AUDIT/'source_summary.json',AUDIT/'derived_component_edges.csv',AUDIT/'xml_classification_pathway_edges.csv',AUDIT/'alias_root_repairs.csv']
    (AUDIT/'artifact_checksums.sha256').write_text(''.join(digest(p)+'  '+str(p.relative_to(DATA))+'\n' for p in files))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','enrich','components','benchmark','build','repair-aliases','validate']);parser.add_argument('--limit',type=int,default=100)
    args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='enrich':enrich()
    elif args.stage=='components':components()
    elif args.stage=='repair-aliases':repair_aliases()
    elif args.stage=='benchmark':build(args.limit)
    elif args.stage=='build':build()
    else:validate()

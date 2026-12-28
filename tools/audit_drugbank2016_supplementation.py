"""Read-only audit of original KG and DrugBank XML supplementation options."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from lxml import etree
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog('rdApp.*')
ROOT=Path('.')
DATA=ROOT/'data/DrugBank2016'
SOURCE=Path('data/external/drugbank-2016')
XML=Path('data/external/full_database.xml')
KG=Path('data/external/MolecBioNet/DrugBank')
OUT=DATA/'audit/kg_supplementation'
NS={'d':'http://www.drugbank.ca'}


def write_csv(path,rows,fields):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def text(element,path):
    return element.findtext(path,default='',namespaces=NS).strip()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    drugs={r['drug_id']:r for r in csv.DictReader((DATA/'drug_mapping.csv').open())}
    missing={d for d,r in drugs.items() if not r['kg_node_id']}
    drug_ids=json.loads((SOURCE/'node2id.json').read_text())
    entity=json.loads((SOURCE/'entity_drug.json').read_text())
    relations=json.loads((SOURCE/'relation2id.json').read_text())
    names={v:k for k,v in entity.items()}
    names.update({v:'Drug::'+k for k,v in drug_ids.items()})
    counts=Counter();degrees=Counter();neighbors=defaultdict(set);drug_relation_counts=defaultdict(Counter)
    invalid=0;ddi=0;drugdrug=Counter();s0_edges=set()
    for f in sorted((SOURCE/'S0').glob('*_KG.txt')):
        for line in f.open():
            a,b,r=map(int,line.split());s0_edges.add((a,b,r));counts[r]+=1
            if a not in names or b not in names:invalid+=1;continue
            if r<86:ddi+=1
            if a<1710 and b<1710:drugdrug[r]+=1
            for node,other in [(a,b),(b,a)]:
                if node<1710:
                    d=names[node].split('::',1)[1];degrees[d]+=1
                    neighbors[d].add(other);drug_relation_counts[d][relations[str(r)]]+=1
    subset={}
    for directory in sorted(SOURCE.glob('S*')):
        if directory.name=='S0':continue
        extra=0;n=0
        for f in directory.glob('*_KG.txt'):
            for line in f.open():
                triple=tuple(map(int,line.split()));n+=1;extra+=triple not in s0_edges
        subset[directory.name]=dict(rows=n,edges_not_in_s0=extra)
    raw_degree_rows=[dict(drug_id=d,name=drugs[d]['name'],currently_mapped=bool(drugs[d]['kg_node_id']),
                          raw_kg_incident_edges=degrees[d],raw_kg_neighbors=len(neighbors[d]),
                          raw_kg_relations=json.dumps(drug_relation_counts[d],sort_keys=True)) for d in sorted(drugs)]
    write_csv(OUT/'original_kg_drug_coverage.csv',raw_degree_rows,list(raw_degree_rows[0]))
    # Stable cross-dataset namespaces; numeric IDs themselves cannot be merged.
    node_rows=list(csv.DictReader((KG/'Node_Type.txt').open(),delimiter='\t'))
    protein_nodes={r['Node']:r['ID'] for r in node_rows if r['Type']=='Protein'}
    drug_key_nodes=defaultdict(set)
    for r in node_rows:
        if r['Type']=='Drug':drug_key_nodes[r['Node']].add(r['ID'])
    existing_dpi=set();global_degrees=Counter()
    for r in csv.DictReader((KG/'BioKG_DrugBank.txt').open(),delimiter='\t'):
        if r['Relation']!='DDI':
            global_degrees[r['Node 1']]+=1;global_degrees[r['Node 2']]+=1
        if r['Relation']=='DPI':existing_dpi.add((r['Node 1'],r['Node 2']))
    xml_records={};protein_edges=set();xml_edges=[];gene_uniprot=defaultdict(set);matched_keys={}
    version={};total_xml=0
    for event,elem in etree.iterparse(str(XML),events=('start','end'),huge_tree=True):
        if event=='start' and not version:
            version=dict(elem.attrib);continue
        if event!='end' or elem.tag!='{http://www.drugbank.ca}drug':continue
        parent=elem.getparent()
        if parent is None or parent.tag!='{http://www.drugbank.ca}drugbank':continue
        total_xml+=1
        ids=[e.text.strip() for e in elem.findall('d:drugbank-id',NS) if e.text]
        primary=text(elem,"d:drugbank-id[@primary='true']")
        relevant=set(ids)&drugs.keys()
        properties={text(p,'d:kind'):text(p,'d:value') for p in elem.findall('d:calculated-properties/d:property',NS)}
        smiles=properties.get('SMILES','');key=properties.get('InChIKey','')
        if not key and smiles:
            mol=Chem.MolFromSmiles(smiles)
            if mol is not None:key=inchi.MolToInchiKey(mol)
        for section in ['targets','enzymes','carriers','transporters']:
            for target in elem.findall('d:'+section+'/*',NS):
                organism=text(target,'d:organism')
                for poly in target.findall('d:polypeptide',NS):
                    uniprot=poly.get('id','');geneids=[]
                    for external in poly.findall('d:external-identifiers/d:external-identifier',NS):
                        resource=text(external,'d:resource');identifier=text(external,'d:identifier')
                        if resource in ['GenAtlas','HGNC','Entrez Gene','NCBI Gene','GeneID']:
                            geneids.append(resource+':'+identifier)
                        if resource in ['Entrez Gene','NCBI Gene','GeneID']:
                            gene_uniprot[identifier].add(uniprot)
                    if relevant and uniprot:
                        for d in relevant:
                            protein_edges.add((d,section,uniprot))
                            oldnode=drugs[d]['kg_node_id']
                            prot_node=protein_nodes.get(uniprot,'')
                            xml_edges.append(dict(drug_id=d,xml_primary_id=primary,role=section,uniprot_id=uniprot,
                                                  name=text(target,'d:name'),organism=organism,
                                                  actions='&'.join(a.text or '' for a in target.findall('d:actions/d:action',NS)),
                                                  gene_ids='&'.join(geneids),molecbionet_protein_node=prot_node,
                                                  existing_dpi=bool(oldnode and prot_node and ((oldnode,prot_node) in existing_dpi or (prot_node,oldnode) in existing_dpi))))
        for d in relevant:
            candidates=drug_key_nodes.get(key,set())
            if len(candidates)==1:matched_keys[d]=next(iter(candidates))
            xml_records[d]=dict(drug_id=d,xml_primary_id=primary,xml_name=text(elem,'d:name'),
                                xml_inchikey=key,xml_smiles=smiles,xml_smiles_valid=bool(smiles and Chem.MolFromSmiles(smiles) is not None),
                                currently_mapped=bool(drugs[d]['kg_node_id']),
                                exact_molecbionet_node=next(iter(candidates)) if len(candidates)==1 else '',
                                source_inchikey=drugs[d]['inchikey'],structure_key_agrees=key==drugs[d]['inchikey'],
                                pathways=len(elem.findall('d:pathways/d:pathway',NS)),
                                categories=len(elem.findall('d:categories/d:category',NS)),
                                atc_codes=len(elem.findall('d:atc-codes/d:atc-code',NS)))
        elem.clear()
        while elem.getprevious() is not None:del parent[0]
        if total_xml%2000==0:print('XML drugs scanned',total_xml,'dataset matched',len(xml_records),flush=True)
    xml_degree=Counter(d for d,role,p in protein_edges)
    all_rel=defaultdict(set)
    for d,role,p in protein_edges:all_rel[d].add(role)
    for d,r in xml_records.items():
        r['xml_protein_role_edges']=xml_degree[d]
        r['xml_protein_roles']='&'.join(sorted(all_rel[d]))
    source_keys={d:next(iter(drug_key_nodes[drugs[d]['inchikey']])) for d in missing if len(drug_key_nodes.get(drugs[d]['inchikey'],set()))==1}
    candidate_rows=[]
    for d in sorted(missing):
        source_node=source_keys.get(d,'');xml_node=matched_keys.get(d,'')
        candidate_rows.append(dict(drug_id=d,name=drugs[d]['name'],source_structure_node=source_node,
                                   source_node_background_edges=global_degrees[source_node],xml_structure_node=xml_node,
                                   xml_node_background_edges=global_degrees[xml_node],
                                   source_xml_disagreement=bool(source_node and xml_node and source_node!=xml_node),
                                   raw_kg_edges=degrees[d],xml_protein_edges=xml_degree[d]))
    write_csv(OUT/'expanded_node_mapping_candidates.csv',candidate_rows,list(candidate_rows[0]))
    write_csv(OUT/'xml_drug_coverage.csv',list(xml_records.values()),list(next(iter(xml_records.values()))))
    write_csv(OUT/'xml_protein_edges.csv',xml_edges,list(xml_edges[0]))
    coverage=[]
    for d in sorted(missing):
        x=xml_records.get(d,{})
        coverage.append(dict(drug_id=d,name=drugs[d]['name'],raw_kg_edges=degrees[d],raw_kg_neighbors=len(neighbors[d]),
                             in_xml=d in xml_records,xml_exact_molecbionet_node=x.get('exact_molecbionet_node',''),
                             xml_protein_edges=xml_degree[d],xml_pathways=x.get('pathways',0),
                             any_direct_evidence=bool(degrees[d] or xml_degree[d])))
    write_csv(OUT/'missing_drug_supplementation.csv',coverage,list(coverage[0]))
    relation_endpoint=defaultdict(Counter)
    for a,b,r in s0_edges:relation_endpoint[r][names[a].split('::')[0]+'->'+names[b].split('::')[0]]+=1
    summary=dict(current_missing_drugs=len(missing),expanded_molecbionet=dict(
                 drug_node_count=sum(r['Type']=='Drug' for r in node_rows),
                 source_structure_exact_matches=len(source_keys),source_matches_with_background_edges=sum(global_degrees[n]>0 for n in source_keys.values()),
                 source_or_xml_exact_matches=len(source_keys.keys()|(missing&matched_keys.keys())),
                 source_xml_disagreements=[r['drug_id'] for r in candidate_rows if r['source_xml_disagreement']],
                 without_exact_match=[r['drug_id'] for r in candidate_rows if not r['source_structure_node'] and not r['xml_structure_node']],
                 without_any_direct_evidence=[r['drug_id'] for r in candidate_rows if not (r['source_node_background_edges'] or r['xml_node_background_edges'] or r['raw_kg_edges'] or r['xml_protein_edges'])]),
                 raw_kg=dict(rows=sum(counts.values()),unique_edges=len(s0_edges),
                 entities=len(names),invalid_endpoint_rows=invalid,ddi_label_edges=ddi,
                 relations={relations[str(k)]:dict(rows=v,endpoint_types=dict(relation_endpoint[k])) for k,v in sorted(counts.items())},
                 drug_drug_relations={relations[str(k)]:v for k,v in drugdrug.items()},
                 drugs_with_neighbors=sum(degrees[d]>0 for d in drugs),missing_drugs_with_neighbors=sum(degrees[d]>0 for d in missing),
                 drugs_without_neighbors=[d for d in drugs if not degrees[d]],other_splits=subset),
                 xml=dict(root_attributes=version,total_drugs=total_xml,dataset_drugs_matched=len(xml_records),
                          missing_drugs_matched=len(set(xml_records)&missing),missing_drugs_not_found=sorted(missing-xml_records.keys()),
                          missing_drugs_recoverable_by_exact_structure={d:matched_keys[d] for d in sorted(missing&matched_keys.keys())},
                          unique_protein_role_edges=len(protein_edges),role_counts=dict(Counter(role for d,role,p in protein_edges)),
                          missing_drugs_with_protein_edges=sum(xml_degree[d]>0 for d in missing),
                          protein_edge_rows_to_existing_molecbionet_proteins=sum(bool(r['molecbionet_protein_node']) for r in xml_edges),
                          new_protein_edge_rows_vs_existing_dpi=sum(bool(r['molecbionet_protein_node']) and not r['existing_dpi'] for r in xml_edges),
                          unique_protein_role_edges_to_existing_proteins=len({(r['drug_id'],r['role'],r['uniprot_id']) for r in xml_edges if r['molecbionet_protein_node']}),
                          unique_new_protein_role_edges_vs_existing_dpi=len({(r['drug_id'],r['role'],r['uniprot_id']) for r in xml_edges if r['molecbionet_protein_node'] and not r['existing_dpi']}),
                          missing_drugs_with_any_direct_evidence=sum(r['any_direct_evidence'] for r in coverage),
                          missing_drugs_without_any_direct_evidence=[r['drug_id'] for r in coverage if not r['any_direct_evidence']],
                          raw_gene_ids_with_xml_uniprot_crosswalk=len(set(k.split('::',1)[1] for k in entity if k.startswith('Gene::'))&gene_uniprot.keys())))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='raw_kg'},indent=2),flush=True)
    print('RAW KG',sum(counts.values()),'drug coverage',summary['raw_kg']['drugs_with_neighbors'],
          'missing covered',summary['raw_kg']['missing_drugs_with_neighbors'],flush=True)


if __name__=='__main__':main()

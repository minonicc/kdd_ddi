"""Look up unmapped DrugBank IDs in PubChem, accepting exact KG InChIKeys only."""
import concurrent.futures
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote
import requests

OUT=Path('./data/DrugBank2016')
KG=Path('data/external/MolecBioNet/DrugBank/DrugBank_Node_Information.txt')
CACHE=OUT/'audit/official_metadata/pubchem_mapping'
CACHE.mkdir(parents=True,exist_ok=True)


def lookup(row):
    drug=row['drug_id'];path=CACHE/(drug+'.json')
    url='https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/'+quote(drug)+'/property/IsomericSMILES,InChIKey/JSON'
    if path.exists():
        cached=json.loads(path.read_text())
        if not cached.get('error'):return drug,cached,url
    for attempt in range(4):
        try:
            response=requests.get(url,timeout=25)
            if response.status_code==404:
                value={'not_found':True};break
            response.raise_for_status();value=response.json();break
        except Exception as exc:
            value={'error':str(exc)};time.sleep(2*(attempt+1))
    path.write_text(json.dumps(value,indent=2)+'\n')
    return drug,value,url


def main():
    rows=[r for r in csv.DictReader((OUT/'drug_mapping.csv').open()) if not r['kg_node_id']]
    key_to_nodes=defaultdict(set)
    for r in csv.DictReader(KG.open(),delimiter='\t'):
        if r['Type']=='Drug':key_to_nodes[r['Node']].add(r['ID'])
    overrides=json.loads((OUT/'audit/structure_overrides.json').read_text())
    audit=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for i,(drug,value,url) in enumerate(pool.map(lookup,rows),1):
            props=value.get('PropertyTable',{}).get('Properties',[])
            status='not_found' if value.get('not_found') else 'error' if value.get('error') else 'ambiguous_cids' if len(props)!=1 else 'no_exact_kg_node'
            node='';key='';cid=''
            if len(props)==1:
                prop=props[0];key=prop.get('InChIKey','');cid=prop['CID']
                candidates=key_to_nodes.get(key,set())
                if len(candidates)==1:
                    node=next(iter(candidates));status='recovered_exact_inchikey'
                    smiles=prop.get('SMILES',prop.get('IsomericSMILES'))
                    assert smiles
                    overrides[drug]=dict(smiles=smiles,source_url=url,cid=cid,exact_kg_node_id=node)
            audit.append(dict(drug_id=drug,status=status,cid=cid,inchikey=key,kg_node_id=node,source_url=url))
            if i%10==0 or node:print('PubChem',i,'/',len(rows),drug,status,flush=True)
    with (OUT/'audit/pubchem_mapping_recovery.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
    (OUT/'audit/structure_overrides.json').write_text(json.dumps(overrides,indent=2)+'\n')
    print('Recovered',sum(r['status']=='recovered_exact_inchikey' for r in audit),'of',len(audit),flush=True)


if __name__=='__main__':main()

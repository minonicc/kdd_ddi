"""Cache official MeSH definitions and the one unparsable source structure."""
import concurrent.futures
import csv
import json
import time
from pathlib import Path
import requests

OUT = Path('./data/DrugBank2016')
CACHE = OUT / 'audit/official_metadata'
CACHE.mkdir(parents=True, exist_ok=True)


def save_override(record):
    path=OUT/'audit/structure_overrides.json'
    values=json.loads(path.read_text()) if path.exists() else {}
    values['DB11630']=record
    path.write_text(json.dumps(values,indent=2)+'\n')


def fetch_json(url, path):
    if path.exists():
        return json.loads(path.read_text())
    error = None
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=35)
            response.raise_for_status()
            value = response.json()
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
            return value
        except Exception as exc:
            error = exc
            time.sleep(attempt+1)
    raise RuntimeError(str(error))


def mesh_record(mesh):
    url = 'https://id.nlm.nih.gov/mesh/'+mesh+'.json'
    descriptor = fetch_json(url, CACHE / (mesh+'.json'))
    concept_id = descriptor['preferredConcept'].rsplit('/',1)[-1]
    concept = fetch_json('https://id.nlm.nih.gov/mesh/'+concept_id+'.json', CACHE / (concept_id+'.json'))
    return dict(mesh_id=mesh, label=descriptor['label']['@value'],
                scope_note=concept['scopeNote']['@value'], source_url=url,
                concept_url='https://id.nlm.nih.gov/mesh/'+concept_id+'.json')


def main():
    mesh_ids = sorted({m for r in csv.DictReader((OUT/'event_mapping.csv').open()) for m in r['MeSH_ID'].split('&')})
    records, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(mesh_record,m):m for m in mesh_ids}
        for future in concurrent.futures.as_completed(futures):
            mesh = futures[future]
            try:
                record = future.result()
                records.append(record)
                print(mesh,record['label'],flush=True)
            except Exception as exc:
                errors.append(dict(mesh_id=mesh,error=str(exc)))
                print('ERROR',mesh,str(exc),flush=True)
    (OUT/'audit/mesh_definitions.json').write_text(json.dumps(sorted(records,key=lambda r:r['mesh_id']),ensure_ascii=False,indent=2)+'\n')
    (OUT/'audit/mesh_fetch_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
    # Save the official DrugBank structure response verbatim for provenance.
    url = 'https://go.drugbank.com/structures/small_molecule_drugs/DB11630.sdf'
    target = CACHE/'DB11630.sdf'
    try:
        if not target.exists():
            response = requests.get(url,timeout=40)
            response.raise_for_status()
            target.write_text(response.text)
        from rdkit import Chem
        mol = Chem.MolFromMolBlock(target.read_text(),sanitize=True)
        if mol is None:
            raise ValueError('Official SDF cannot be parsed')
        save_override(dict(smiles=Chem.MolToSmiles(mol),source_url=url))
        print('Repaired DB11630 from official DrugBank SDF',flush=True)
    except Exception as exc:
        print('Official SDF unavailable:',str(exc),flush=True)
        url='https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/temoporfin/property/IsomericSMILES,InChIKey/JSON'
        value=fetch_json(url,CACHE/'DB11630_pubchem.json')
        props=value['PropertyTable']['Properties']
        if len(props)!=1:
            raise ValueError('Ambiguous PubChem structure')
        r=props[0]
        smiles=r.get('SMILES',r.get('IsomericSMILES'))
        assert smiles
        save_override(dict(smiles=smiles,source_url=url,cid=r['CID']))
        print('Repaired DB11630 from PubChem named compound; CID',r['CID'],flush=True)
    assert not errors, errors


if __name__=='__main__':
    main()

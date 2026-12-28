"""Verify restored source triples, embedding alignment, and every KG payload."""
import csv
import hashlib
import json
import sqlite3
import zlib
from collections import Counter
from pathlib import Path
import torch
from rdkit import Chem, RDLogger

ROOT=Path('.')
OUT=ROOT/'data/DrugBank2016'
SOURCE=Path('data/external/drugbank-2016')
RDLogger.DisableLog('rdApp.*')


def main():
    torch.set_num_threads(4)
    mapping=list(csv.DictReader((OUT/'drug_mapping.csv').open()))
    drugs={r['drug_id']:r for r in mapping}
    assert len(drugs)==1710 and all(Chem.MolFromSmiles(r['smiles']) is not None for r in mapping)
    ids=json.loads((SOURCE/'node2id.json').read_text())
    relations=json.loads((SOURCE/'relation2id.json').read_text())
    source=[]
    for name in ['train_ddi.txt','valid_ddi.txt','test_ddi.txt']:
        source.extend(tuple(map(int,line.split())) for line in (SOURCE/'S0'/name).read_text().splitlines())
    event_map={r['event_id']:r for r in csv.DictReader((OUT/'event_mapping.csv').open())}
    first={};pairs=set();event_counts=Counter();event_mapped=Counter();missing_drug_counts=Counter();row_count=0
    with (OUT/'DDI_final1.5.csv').open() as f:
        for i,r in enumerate(csv.DictReader(f)):
            row_count+=1
            assert int(r['id'])==i
            assert (ids[r['drug1']],ids[r['drug2']],int(r['event_id']))==source[i]
            assert r['description']==relations[r['event_id']]
            assert r['smiles1']==drugs[r['drug1']]['smiles'] and r['smiles2']==drugs[r['drug2']]['smiles']
            assert all(r[k]==event_map[r['event_id']][k] for k in ['MeSH_ID','Sign','Pattern','description'])
            first.setdefault(r['event_id'],r)
            pairs.add((r['drug1'],r['drug2']))
            event_counts[r['event_id']]+=1
            if all(drugs[r[k]]['kg_node_id'] for k in ['drug1','drug2']):event_mapped[r['event_id']]+=1
            for k in ['drug1','drug2']:
                if not drugs[r[k]]['kg_node_id']:missing_drug_counts[r[k]]+=1
    assert row_count==len(source)==192284 and len(first)==86
    print('Source triples, structures and event attributes verified',flush=True)
    manifest=json.loads((OUT/'output/embedding_manifest.json').read_text())
    assert manifest['ddi_table_sha256']==hashlib.sha256((OUT/'DDI_final1.5.csv').read_bytes()).hexdigest()
    assert [r['event_id'] for r in manifest['events']]==list(map(int,first))
    assert [r['description'] for r in manifest['events']]==[r['description'] for r in first.values()]
    mesh_ids=list(dict.fromkeys(m for r in first.values() for m in r['MeSH_ID'].split('&')))
    assert mesh_ids==[r['mesh_id'] for r in manifest['mesh']]
    shapes={}
    for name,count in [('biobert-base-cased-v1.22.pt',86),('biobert-base-cased-v1.2_mesh_text_embedding.pt',len(mesh_ids))]:
        emb=torch.load(OUT/'output'/name,map_location='cpu')
        mask=torch.load(OUT/'output'/name.replace('.pt','_attention_mask.pt'),map_location='cpu')
        assert emb.shape[0]==count and emb.shape[2]==768 and torch.isfinite(emb).all()
        assert tuple(mask.shape)==tuple(emb.shape[:2]) and set(mask.unique().tolist())<={0,1}
        shapes[name]=list(emb.shape)
    print('Embedding alignment, shapes and finite values verified',flush=True)
    db=sqlite3.connect('file:'+str(OUT/'kg/molecbionet_pair_graph.sqlite')+'?mode=ro',uri=True)
    assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
    metadata={k:json.loads(v) for k,v in db.execute('select key,value from metadata')}
    assert metadata['format']=='molecbionet_pair_graph_v2'
    assert 'DDI' not in metadata['feature_vocabs']['relation'] and 'inverse::DDI' not in metadata['feature_vocabs']['relation']
    assert metadata['drug_mapping']=={r['drug_id']:r['kg_node_id'] for r in mapping if r['kg_node_id']}
    rel_names={v:k for k,v in metadata['feature_vocabs']['relation'].items()}
    stored=set();max_nodes=0;max_edges=0
    for key,payload in db.execute('select pair_key,graph from pairs'):
        a,b=key.split('||');assert (a,b) in pairs
        g=json.loads(zlib.decompress(payload));n=len(g['node_ids']);e=len(g['edge_relations'])
        assert 2<=n<=256 and e<=1024 and e%2==0
        assert g['node_ids'][:2]==[metadata['feature_vocabs']['entity'][drugs[d]['kg_node_id']] for d in [a,b]]
        assert g['node_types'][:2]==[metadata['feature_vocabs']['type']['Drug']]*2
        assert g['distance_to_a'][0]==g['distance_to_b'][1]==1
        for field in ['node_types','distance_to_a','distance_to_b']:assert len(g[field])==n
        for field,vocab in [('node_ids','entity'),('node_types','type')]:
            assert min(g[field])>0 and max(g[field])<metadata['feature_vocab_sizes'][vocab]
        for field in ['distance_to_a','distance_to_b']:assert all(1<=v<6 for v in g[field])
        assert len(g['edge_index'])==2 and all(len(row)==e for row in g['edge_index'])
        assert all(0<=v<n for row in g['edge_index'] for v in row)
        for j in range(0,e,2):
            assert g['edge_index'][0][j]==g['edge_index'][1][j+1] and g['edge_index'][1][j]==g['edge_index'][0][j+1]
            r1,r2=[rel_names[x] for x in g['edge_relations'][j:j+2]]
            assert r2=='inverse::'+r1
        stored.add((a,b));max_nodes=max(max_nodes,n);max_edges=max(max_edges,e//2)
        if len(stored)%25000==0:print('Validated KG graphs',len(stored),flush=True)
    expected={p for p in pairs if all(drugs[d]['kg_node_id'] for d in p)}
    assert stored==expected
    # Exercise the actual training reader for present, reversed, and missing pairs.
    import sys
    sys.path.insert(0,str(ROOT))
    from models.classifier.packed_brics_kg_classifier import KGPairGraphStore
    store=KGPairGraphStore(str(OUT/'kg/molecbionet_pair_graph.sqlite'))
    good=next(iter(stored));bad=next(iter(pairs-stored))
    packed=store.pack(([good[0],good[1],bad[0]],[good[1],good[0],bad[1]]),torch.device('cpu'))
    assert packed.graph_present.tolist()==[True,True,False]
    from datasets.AttriTextBioBERTDatasets import AttriTextBioBERTDataset
    text_dataset=AttriTextBioBERTDataset(Allfilename=str(OUT/'DDI_final1.5.csv'),mode='train',
                                       file_dir=str(OUT),file_name='DDI_final1.5.csv',zsl_mode='train',
                                       output_file=str(OUT/'output'),output_dim=256,device='cpu')
    assert len(text_dataset)==192284
    assert text_dataset.current_dataset_eventid_uni==list(map(int,first))
    assert tuple(text_dataset.rightinput[0].shape)==tuple(shapes['biobert-base-cased-v1.22.pt'])
    assert tuple(text_dataset.rightinput[1].shape)==(86,shapes['biobert-base-cased-v1.2_mesh_text_embedding.pt'][1],768)
    report=dict(status='passed',source_rows=row_count,drugs=len(drugs),valid_smiles=len(drugs),events=len(first),mesh_concepts=len(mesh_ids),
                mapped_drugs=len(metadata['drug_mapping']),unmapped_drugs=len(drugs)-len(metadata['drug_mapping']),
                unique_ordered_pairs=len(pairs),stored_kg_pairs=len(stored),missing_kg_pairs=len(pairs-stored),
                ddi_rows_with_kg=sum(event_mapped.values()),ddi_rows_without_kg=row_count-sum(event_mapped.values()),
                max_nodes=max_nodes,max_original_edges=max_edges,embedding_shapes=shapes,
                checks=['exact source triple order and direction','all SMILES parse','event annotations consistent',
                        'all embedding rows aligned and finite','SQLite integrity','every KG payload and inverse edge',
                        'KG completeness for mapped pairs','actual KGPairGraphStore present/reversed/missing packing',
                        'actual AttriTextBioBERTDataset loads full unsplit data and both caches'])
    (OUT/'audit/validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (OUT/'audit/event_coverage.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['event_id','ddi_rows','with_kg','without_kg']);w.writeheader()
        for event in sorted(first,key=int):w.writerow(dict(event_id=event,ddi_rows=event_counts[event],with_kg=event_mapped[event],without_kg=event_counts[event]-event_mapped[event]))
    with (OUT/'audit/missing_drug_frequency.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['drug_id','name','ddi_endpoint_occurrences']);w.writeheader()
        for d,count in missing_drug_counts.most_common():w.writerow(dict(drug_id=d,name=drugs[d]['name'],ddi_endpoint_occurrences=count))
    (OUT/'README.md').write_text('''# DrugBank 2016：未划分完整数据

本目录从 `data/external/drugbank-2016` 还原，未生成 train/val/test。
总表合并 S0 原始三份文件，并逐行保留药物顺序、关系方向和事件编号 0–85。
所有其他 S1/S2 文件中的 DDI 都属于这个集合；不从原始 KG 文本抽取额外 DDI。

## 当前结果

'''+f'''- DDI：{row_count:,} 条，药物：{len(drugs):,} 个，事件：86 类。
- SMILES：{len(drugs):,} 个均通过 RDKit 解析；结构取自原始 pkl，修复及官方来源见审计表。
- KG 映射：{len(metadata['drug_mapping']):,} 个药物；{len(drugs)-len(metadata['drug_mapping']):,} 个未映射。
- 唯一有序药物对：{len(pairs):,} 个，SQLite 中存有 {len(stored):,} 张子图。
- 有 KG 的 DDI：{sum(event_mapped.values()):,} 条；缺 KG 的 DDI：{row_count-sum(event_mapped.values()):,} 条。
- 事件 BioBERT：{shapes['biobert-base-cased-v1.22.pt']}；MeSH BioBERT：{shapes['biobert-base-cased-v1.2_mesh_text_embedding.pt']}。

'''+'''## 文件与读取约定

- `DDI_final1.5.csv`：完整总表，列为 id、drug1、drug2、smiles1、smiles2、event_id、MeSH_ID、Sign、Pattern、description。
- `drug_mapping.csv`：原节点编号、药物名称、结构、结构来源、KG 节点和匹配方法。
- `event_mapping.csv`：事件属性、对应旧事件、旧 MeSH ID、映射方法和修改理由。
- `kg/molecbionet_pair_graph.sqlite`：`molecbionet_pair_graph_v2`，最多 256 节点、512 条原始有向边；添加反向边后最多 1024 条。排除 DDI 关系。
- `output/`：兼容现有读取器的两个 token 级 BioBERT 缓存、两个 attention mask 和 `embedding_manifest.json`。缓存不是最终 256 维事件表示。
- `audit/validation_report.json`：全量校验结果；`event_coverage.csv`、`unmapped_drugs.csv`、`unmapped_pairs.csv` 和 `missing_drug_frequency.csv` 说明覆盖情况。
- `audit/structure_corrections.csv`：原始结构与最终结构对照；`official_metadata/` 保留官方响应；`pubchem_mapping_recovery.csv` 记录补查结果。
- `audit/source_rows.csv`：仅记录原始样本来源，用于追溯；不作为新数据的划分。

MeSH 属性尽量沿用旧 KnowDDI，但保留当前数据的 Drug1/Drug2 方向。20 类未直接匹配的事件按概念、反向 Sign 或组合概念补齐；其中宽泛概念在 mapping_method / mapping_note 中明确标记，未声称人工金标准标注。
官方定义核验后，修正了抗胆碱活动的旧 D002800，以及血药浓度相关事件中无关的旧 D015060。事件 64 的 Sign 按主效应“排泄率增加”修正为 increase，而非次生后果“血药浓度降低”。变更保留 legacy_MeSH_ID、legacy_Sign。
MeSH 定义来自 NLM 当前官方接口，不是冻结的 2016 版词表。BioBERT 使用本地 dmis-lab 权重、eval 模式、CPU 和 no-grad，未进行微调。

KG 使用 MolecBioNet 的 BioKG_DrugBank.txt、Node_Type.txt 和 DrugBank_Node_Information.txt。可复用的旧子图保留词表索引；反向查询时交换根节点、距离和局部边索引。
未映射药物不强行创建真实 KG 节点，也不删 DDI。缺图对不写入 SQLite；现有 KGPairGraphStore 会返回两个占位根节点，并设置 graph_present=False。
InChIKey first-block 匹配沿用旧处理方式，只表示连接结构一致，不保证立体化学完全相同，可按 drug_mapping.csv 中的方法筛查。

## 复现

在项目根目录，用 `python` 依次运行：

```bash
python tools/prepare_drugbank2016.py
python tools/fetch_drugbank2016_metadata.py
python tools/recover_drugbank2016_mappings.py
python tools/prepare_drugbank2016.py
python tools/build_drugbank2016_artifacts.py kg
python tools/build_drugbank2016_artifacts.py encode
python tools/validate_drugbank2016.py
```

两个 metadata 脚本需要网络，其余使用本地数据。已有官方响应会被缓存。再次构图会优先复用本目录的现有 SQLite；临时文件存在时会停止，避免覆盖未完成的运行。
此目录未接入任何训练配置，也未改动旧 KnowDDI 数据。后续划分完成后，可让 Allfilename 指向本总表，output_file 指向本目录 output，kg_pair_file 指向本 SQLite。
''')
    checksum_files=[OUT/'DDI_final1.5.csv',OUT/'drug_mapping.csv',OUT/'event_mapping.csv',
                    OUT/'kg/molecbionet_pair_graph.sqlite']+sorted((OUT/'output').glob('*'))
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
        return h.hexdigest()
    (OUT/'audit/artifact_checksums.sha256').write_text(''.join(digest(p)+'  '+str(p.relative_to(OUT))+'\n' for p in checksum_files))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()

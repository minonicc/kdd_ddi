_base_ = "../brics_s0_sk_pair_top64_global_entity_molecule_root.py"

model = dict(
    num_events=175,
    kg_pair_file="./data/DrugBank2022/kg/molecbionet_pair_graph_augmented.sqlite",
    leftmodel=dict(
        Allfilename="./data/DrugBank2022/DDI_final2.csv",
        graph_cache_file="./data/DrugBank5.1.9/cache/brics_graphs_v1.pt",
    ),
)

data = {
    name: dict(
        Allfilename="./data/DrugBank2022/DDI_final2.csv",
        file_dir="./data/DrugBank5.1.9/S0",
        output_file="./data/DrugBank2022/output/",
    )
    for name in (
        "train", "zsl_test", "zsl_val", "gzsl_test", "gzsl_val",
        "val_seen", "test_seen",
    )
}

num_epochs = 100
work_dir = "./work_dirs/DrugBank5.1.9/s0_sk_pair_top64_global_entity_molecule_root"

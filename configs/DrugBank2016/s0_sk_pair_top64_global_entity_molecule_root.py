_base_ = "../brics_s0_sk_pair_top64_global_entity_molecule_root.py"

# Same final S0 architecture; independent DrugBank2016 data and vocabularies.
model = dict(
    num_events=86,
    kg_pair_file="./data/DrugBank2016/kg/molecbionet_pair_graph_augmented.sqlite",
    leftmodel=dict(
        Allfilename="./data/DrugBank2016/DDI_final1.5.csv",
        graph_cache_file="./data/DrugBank2016/cache/brics_graphs_v1.pt",
    ),
)

# Keep the supplied raw/S0 memberships and order; no random re-splitting.
data = {
    name: dict(
        Allfilename="./data/DrugBank2016/DDI_final1.5.csv",
        file_dir="./data/DrugBank2016/S0",
        output_file="./data/DrugBank2016/output/",
    )
    for name in (
        "train", "zsl_test", "zsl_val", "gzsl_test", "gzsl_val",
        "val_seen", "test_seen",
    )
}

num_epochs = 100
work_dir = "./work_dirs/DrugBank2016/s0_sk_pair_top64_global_entity_molecule_root"

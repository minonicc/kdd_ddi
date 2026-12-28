_base_ = "./s0_sk_pair_top64_global_entity_molecule_root.py"

data = {
    name: dict(file_dir="./data/DrugBank5.1.9/s0_1")
    for name in (
        "train", "zsl_test", "zsl_val", "gzsl_test", "gzsl_val",
        "val_seen", "test_seen",
    )
}
work_dir = "./work_dirs/DrugBank5.1.9/s0_1_seed14/brics_kg"

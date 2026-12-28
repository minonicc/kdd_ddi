_base_ = "../s1_sk_pair_top64_global.py"

data = {
    name: dict(file_dir="./data/DrugBank5.1.9/final_split/S1")
    for name in (
        "train", "zsl_test", "zsl_val", "gzsl_test", "gzsl_val",
        "val_seen", "test_seen",
    )
}
work_dir = "./work_dirs/DrugBank5.1.9/final_split/s1_sk_pair_top64_global"

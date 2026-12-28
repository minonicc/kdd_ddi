_base_ = "./brics_s0_g_kg_r_global_hybrid_all_hybrid_experts.py"

# Reuse identical chemical/text data and split-independent external KG cache.
all_file = "./data/KnowDDI/drugbank_true_s2/DDI_final1.5.csv"
split_dir = "./data/KnowDDI/drugbank_true_s2"
model = dict(leftmodel=dict(Allfilename=all_file))
data = dict(
    train=dict(Allfilename=all_file, file_dir=split_dir),
    zsl_val=dict(Allfilename=all_file, file_dir=split_dir),
    gzsl_val=dict(Allfilename=all_file, file_dir=split_dir),
    zsl_test=dict(Allfilename=all_file, file_dir=split_dir),
    gzsl_test=dict(Allfilename=all_file, file_dir=split_dir),
    val_seen=dict(Allfilename=all_file, file_dir=split_dir),
    test_seen=dict(Allfilename=all_file, file_dir=split_dir),
)
work_dir = "./work_dirs/brics_s2_g_kg_r_global_hybrid_all_hybrid_experts"

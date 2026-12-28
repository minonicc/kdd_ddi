_base_ = "./brics_s0_g_kg_r_global_hybrid_all_hybrid_experts.py"

# Same architecture and hyperparameters as S0; only the split changes.
# Full CSVs are identical. BRICS/text caches and the external KG pair store
# are split-independent (DDI edges excluded), so retain the verified caches.
all_file = "./data/KnowDDI/drugbank_true_s1/DDI_final1.5.csv"
split_dir = "./data/KnowDDI/drugbank_true_s1"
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
work_dir = "./work_dirs/brics_s1_g_kg_r_global_hybrid_all_hybrid_experts"

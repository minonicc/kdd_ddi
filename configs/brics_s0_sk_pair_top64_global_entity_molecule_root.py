_base_ = "./brics_s0_hybrid_experts_entity_molecule_root.py"

# Same pair Top64 settings as S1, on S0 with global and entity+molecule roots.
model = dict(sk_interaction="pair", sk_dim=64, sk_recompute=True,
             candidate_chunk_size=32, sk_kg_topk=64,
             sk_shared_features=False, sk_candidate_chunk_size=None)
cpu_threads = 4
num_epochs = 100
train_progress_interval = 50
work_dir = "./work_dirs/brics_s0_sk_pair_top64_global_entity_molecule_root"

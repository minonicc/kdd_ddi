_base_ = "./brics_s2_g_kg_r_global_hybrid_all_hybrid_experts.py"

# Original static-routing pair Top64 model on S2; global retained, no entity-ID.
model = dict(sk_interaction="pair", sk_dim=64, sk_recompute=True,
             candidate_chunk_size=32, sk_kg_topk=64,
             sk_shared_features=False, sk_candidate_chunk_size=None)
cpu_threads = 4
num_epochs = 100
train_progress_interval = 50
work_dir = "./work_dirs/brics_s2_sk_pair_top64_global"

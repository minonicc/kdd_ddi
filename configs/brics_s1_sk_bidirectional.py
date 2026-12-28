_base_ = "./brics_s1_hybrid_experts_c_no_global.py"

# All real S/K pairs; no Top-K and no pair-level null.
model = dict(sk_interaction="bidirectional", sk_dim=64, sk_recompute=True, candidate_chunk_size=64)
cpu_threads = 4
work_dir = "./work_dirs/brics_s1_sk_bidirectional"

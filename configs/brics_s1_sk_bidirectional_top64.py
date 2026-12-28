_base_ = "./brics_s1_sk_bidirectional.py"

# Reference execution with per-event real-KG Top-64 only.
model = dict(sk_kg_topk=64, sk_shared_features=False, sk_candidate_chunk_size=None)
num_epochs = 100
train_progress_interval = 50
work_dir = "./work_dirs/brics_s1_sk_bidirectional_top64"

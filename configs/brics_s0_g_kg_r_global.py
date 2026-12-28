_base_ = "./brics_s0_g_kg_r.py"

# Candidate-specific BRICS/KG evidence plus a candidate-independent atom-GIN
# global drug-pair representation in the main scorer.
model = dict(
    include_global_pair=True,
    semantic_aux_mode="none",
)

work_dir = "./work_dirs/brics_s0_g_kg_r_global"


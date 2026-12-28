_base_ = "./brics_s0_g_kg_r_global_hybrid_all_hybrid_experts.py"

# C: keep both hybrid-context evidence experts; remove only the global input
# to the final classifier. Atom-GIN KG-root initialization is unchanged.
# Scorer becomes 512->256->1 without additional layers or normalization.
model = dict(include_global_pair=False)
work_dir = "./work_dirs/brics_s0_hybrid_experts_c_no_global"

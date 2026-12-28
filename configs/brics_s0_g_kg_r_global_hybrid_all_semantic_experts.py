_base_ = "./brics_s0_g_kg_r_global_hybrid_all.py"

# Hybrid event routes BRICS/KG attention and enters the final scorer.
# Separate modality experts interpret each selected evidence stream using only
# the pretrained semantic text event, matching the old M1 no-h expert design.
model = dict(
    use_modality_evidence_experts=True,
)

work_dir = (
    "./work_dirs/"
    "brics_s0_g_kg_r_global_hybrid_all_semantic_experts"
)

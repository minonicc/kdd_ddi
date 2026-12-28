_base_ = "./brics_s0_g_kg_r_global_hybrid_all_hybrid_experts.py"

# Keep graph learning, both modality experts, the hybrid event vector, global
# pair representation, and final scorer unchanged.  Both evidence streams use
# candidate-independent mean pooling before their event-conditioned experts.
model = dict(
    fragment_ddie_attention=False,
    kg_ddie_attention=False,
)

work_dir = (
    "./work_dirs/"
    "brics_s0_g_kg_r_global_hybrid_all_hybrid_experts_no_evidence_attention"
)

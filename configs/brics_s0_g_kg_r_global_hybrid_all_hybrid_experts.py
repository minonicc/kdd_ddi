_base_ = "./brics_s0_g_kg_r_global_hybrid_all_semantic_experts.py"

# Use the same text-plus-learned event vector for evidence selection, the two
# modality experts, and the final scorer. This differs from semantic_experts
# only in the event vector concatenated with selected BRICS/KG evidence.
model = dict(
    modality_evidence_expert_use_scorer_event=True,
)

work_dir = "./work_dirs/brics_s0_g_kg_r_global_hybrid_all_hybrid_experts"

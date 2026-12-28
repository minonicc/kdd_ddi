_base_ = "./brics_s0_g_kg_r_global_hybrid_all_hybrid_experts.py"

# E: no modality experts, keep global, deepen scorer to 768->512->256->1.
# Hidden layers: GELU + dropout(0.1); no added LayerNorm.
# All event routes remain hybrid, including both attentive evidence readouts.
model = dict(
    use_modality_evidence_experts=False,
    modality_evidence_expert_use_scorer_event=False,
    scorer_hidden_dims=[512, 256],
)
work_dir = "./work_dirs/brics_s0_hybrid_experts_e_deep_scorer"

_base_ = "./brics_s0_g_kg_r_global_hybrid_all_hybrid_experts.py"

# D: remove modality experts and direct global input; keep both hybrid queries
# and hybrid final-scorer event input. No replacement capacity is introduced.
model = dict(
    use_modality_evidence_experts=False,
    modality_evidence_expert_use_scorer_event=False,
    include_global_pair=False,
)
work_dir = "./work_dirs/brics_s0_hybrid_experts_d_no_experts_no_global"

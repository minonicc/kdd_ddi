_base_ = "./brics_s0_g_kg_r_global_hybrid_all_hybrid_experts.py"

# S0 counterpart: retain both hybrid experts/global; add entity-ID at KG roots.
model = dict(kg_root_mode="entity_molecule")
work_dir = "./work_dirs/brics_s0_hybrid_experts_entity_molecule_root"

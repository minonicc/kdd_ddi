_base_ = "./brics_s0_g_kg_r_global.py"

# Full hybrid-event experiment:
# - BRICS evidence selection: text + learned event residual
# - KG evidence selection: text + learned event residual
# - final candidate scorer: text + learned event residual
model = dict(
    fragment_ddie_attention=True,
    kg_ddie_attention=True,
    learned_event_for_fragment_attention=True,
    learned_event_for_kg_attention=True,
    learned_event_for_scorer=True,
    learned_event_only=False,
    num_events=197,
)

work_dir = "./work_dirs/brics_s0_g_kg_r_global_hybrid_all"

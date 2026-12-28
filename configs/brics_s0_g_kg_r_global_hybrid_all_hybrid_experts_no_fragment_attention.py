_base_ = "./brics_s0_g_kg_r_global_hybrid_all_hybrid_experts.py"

# Keep both modality experts and the shared hybrid event vector unchanged.
# Only replace the DDIE-conditioned BRICS readout with candidate-independent
# mean pooling.  The fragment expert therefore receives [hybrid event; mean
# fragment evidence], while the KG branch retains DDIE attention.
model = dict(
    fragment_ddie_attention=False,
)

work_dir = (
    "./work_dirs/"
    "brics_s0_g_kg_r_global_hybrid_all_hybrid_experts_no_fragment_attention"
)

_base_ = "./brics_s0_g_kg_r_global_hybrid_all_hybrid_experts.py"

# Keep both modality experts and the shared hybrid event vector unchanged.
# Only replace the DDIE-conditioned KG readout with candidate-independent mean
# pooling.  The KG expert therefore receives [hybrid event; mean KG evidence],
# while the BRICS branch retains DDIE attention.
model = dict(
    kg_ddie_attention=False,
)

work_dir = (
    "./work_dirs/"
    "brics_s0_g_kg_r_global_hybrid_all_hybrid_experts_no_kg_attention"
)

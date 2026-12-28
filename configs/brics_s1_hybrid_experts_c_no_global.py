_base_ = "./brics_s1_g_kg_r_global_hybrid_all_hybrid_experts.py"

# S1 counterpart of C: retain both hybrid queries and hybrid-context experts;
# remove only the direct global-pair input to the final scorer.
model = dict(include_global_pair=False)
work_dir = "./work_dirs/brics_s1_hybrid_experts_c_no_global"

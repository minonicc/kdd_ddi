_base_ = "./brics_s1_sk_pair_top64.py"

# Original learned S/K compatibility branch, retaining direct global input.
model = dict(include_global_pair=True)
work_dir = "./work_dirs/brics_s1_sk_pair_top64_global"

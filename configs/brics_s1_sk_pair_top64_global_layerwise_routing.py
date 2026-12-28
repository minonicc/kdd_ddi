_base_ = "./brics_s1_sk_pair_top64_global.py"

# Recompute edge weights from each layer state; independent second-layer routers.
model = dict(graph_layerwise_routing=True)
work_dir = "./work_dirs/brics_s1_sk_pair_top64_global_layerwise_routing"

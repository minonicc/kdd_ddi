_base_ = "./brics_ddie_base.py"

# Static BRICS graph + static KG graph, queried separately by DDIE readouts.
model = dict(
    type="PackedBricsKGClassifier",
    query_guided_graph=False,
    ddie_attention=True,
    kg_pair_file=(
        "./data/KnowDDI/drugbank_true_s0/kg/molecbionet_pair_graph_s0.sqlite"
    ),
)

work_dir = "./work_dirs/brics_s0_g_kg_r"

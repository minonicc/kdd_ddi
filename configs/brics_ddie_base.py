cudnn_benchmark = False
device = "cuda:0"

# Base setting: query-guided CROSS propagation + DDIE attentive readout (QG+R).
# Ablation configs only override the two explicit switches below.
model = dict(
    type="PackedBricsDDIEClassifier",
    query_guided_graph=True,
    ddie_attention=True,
    guide_intra=False,
    semantic_aux_mode="none",  # none | non_split | brics
    semantic_lambda=0.3,
    hidden_dim=128,
    event_dim=256,
    graph_layers=2,
    cross_topk=12,
    candidate_chunk_size=197,
    dropout=0.1,
    leftmodel=dict(
        type="PackedBricsFragmentEncoder",
        graph_cache_file="./data/KnowDDI/cache/brics_graphs_v1.pt",
        require_graph_cache=True,
        Allfilename="./data/KnowDDI/drugbank_true_s0/DDI_final1.5.csv",
        hidden_dim=128,
        output_dim=256,
        dropout=0.1,
    ),
    rightmodel=dict(
        type="BioTransEffectTextttention",
        output_dim=256,
    ),
)

data = dict(
    train=dict(
        type="AttriTextBioBERTDataset",
        Allfilename="./data/KnowDDI/drugbank_true_s0/DDI_final1.5.csv",
        mode="train",
        file_dir="./data/KnowDDI/drugbank_true_s0",
        file_name="train.csv",
        output_file="./data/KnowDDI/output_s0/",
        zsl_mode="train",
        device=device,
        output_dim=256,
    ),
    zsl_test=dict(
        type="AttriTextBioBERTDataset",
        Allfilename="./data/KnowDDI/drugbank_true_s0/DDI_final1.5.csv",
        mode="test",
        file_dir="./data/KnowDDI/drugbank_true_s0",
        file_name="test.csv",
        output_file="./data/KnowDDI/output_s0/",
        zsl_mode="zsl",
        device=device,
        output_dim=256,
    ),
    zsl_val=dict(
        type="AttriTextBioBERTDataset",
        Allfilename="./data/KnowDDI/drugbank_true_s0/DDI_final1.5.csv",
        mode="val",
        file_dir="./data/KnowDDI/drugbank_true_s0",
        file_name="val.csv",
        output_file="./data/KnowDDI/output_s0/",
        zsl_mode="zsl",
        device=device,
        output_dim=256,
    ),
    gzsl_test=dict(
        type="AttriTextBioBERTDataset",
        Allfilename="./data/KnowDDI/drugbank_true_s0/DDI_final1.5.csv",
        mode="test",
        file_dir="./data/KnowDDI/drugbank_true_s0",
        file_name="test.csv",
        output_file="./data/KnowDDI/output_s0/",
        zsl_mode="gzsl",
        device=device,
        output_dim=256,
    ),
    gzsl_val=dict(
        type="AttriTextBioBERTDataset",
        Allfilename="./data/KnowDDI/drugbank_true_s0/DDI_final1.5.csv",
        mode="val",
        file_dir="./data/KnowDDI/drugbank_true_s0",
        file_name="val.csv",
        output_file="./data/KnowDDI/output_s0/",
        zsl_mode="gzsl",
        device=device,
        output_dim=256,
    ),
    val_seen=dict(
        type="AttriTextBioBERTDataset",
        Allfilename="./data/KnowDDI/drugbank_true_s0/DDI_final1.5.csv",
        mode="val",
        file_dir="./data/KnowDDI/drugbank_true_s0",
        file_name="val.csv",
        output_file="./data/KnowDDI/output_s0/",
        zsl_mode="train",
        device=device,
        output_dim=256,
    ),
    test_seen=dict(
        type="AttriTextBioBERTDataset",
        Allfilename="./data/KnowDDI/drugbank_true_s0/DDI_final1.5.csv",
        mode="test",
        file_dir="./data/KnowDDI/drugbank_true_s0",
        file_name="test.csv",
        output_file="./data/KnowDDI/output_s0/",
        zsl_mode="train",
        device=device,
        output_dim=256,
    ),
)

checkpoint_config = dict(interval=1)
log_config = dict(interval=50, hooks=[dict(type="TextLoggerHook")])
evaluate_training_model = False
evaluate_during_training = False
max_grad_norm = 1.0
parameter_averaging = True
custom_hooks = [dict(type="NumClassCheckHook")]
weight_decay = 0.0
train_batch_size = 128
num_epochs = 100
gradient_accumulation_steps = 1
learning_rate = 0.0001
dist_params = dict(backsend="nccl")
log_level = "INFO"
load_from = None
resume_from = None
save_max_model = True
use_single_cls = False
eval_modes = ["seen"]
eval_interval = 1
selection_metric = "Macro-F1"
detect_anomaly = False
train_progress_interval = 100
work_dir = "./work_dirs/brics_s0_qg_r"


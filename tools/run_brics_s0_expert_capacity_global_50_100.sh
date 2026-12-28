#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ] || [[ ! "$2" =~ ^[0-7]$ ]]; then
    echo "usage: $0 E|C|D GPU" >&2
    exit 2
fi
variant="$1"
gpu="$2"
case "$variant" in
    E) experiment=brics_s0_hybrid_experts_e_deep_scorer ;;
    C) experiment=brics_s0_hybrid_experts_c_no_global ;;
    D) experiment=brics_s0_hybrid_experts_d_no_experts_no_global ;;
    *) echo "unknown variant: $variant" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/.."
config="configs/${experiment}.py"
work_dir="work_dirs/${experiment}"
conda_bin="${CONDA_EXE:-conda}"
seed=42
mkdir -p "$work_dir"
exec > >(tee -a "$work_dir/train_then_eval_seed${seed}.log") 2>&1
pipeline_exit() {
    local status=$?
    echo "[$(date '+%F %T')] PIPELINE_EXIT status=$status variant=$variant GPU=$gpu"
}
trap pipeline_exit EXIT
exec 9>"$work_dir/pipeline.lock"
flock -n 9 || { echo "An experiment pipeline already holds this lock"; exit 1; }
if [ -e "$work_dir/checkpoints/last_seed${seed}.pth" ]; then
    echo "Existing training checkpoint: refusing to overwrite; resume explicitly instead" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu"
run_main() {
    "$conda_bin" run --no-capture-output -n zeroddi python -u main.py \
        --config "$config" --work-dir "$work_dir" --device cuda:0 --seednumber "$seed" "$@"
}
run_test() {
    local epoch="$1"
    local checkpoint="$work_dir/model_parameter/model_best_epoch${epoch}_seen${seed}.pkl"
    test -s "$checkpoint"
    echo "[$(date '+%F %T')] START test epoch=$epoch checkpoint=$checkpoint"
    run_main --max-epochs "$epoch" --seen_para "$checkpoint"
    echo "[$(date '+%F %T')] COMPLETE test epoch=$epoch"
}
echo "[$(date '+%F %T')] START train epochs=50 variant=$variant GPU=$gpu seed=$seed"
run_main --max-epochs 50
run_test 50
resume_checkpoint="$work_dir/checkpoints/last_seed${seed}.pth"
test -s "$resume_checkpoint"
echo "[$(date '+%F %T')] RESUME train epochs=100 checkpoint=$resume_checkpoint"
run_main --max-epochs 100 --resume-from "$resume_checkpoint"
run_test 100
echo "[$(date '+%F %T')] COMPLETE 50/100 train+test variant=$variant GPU=$gpu"

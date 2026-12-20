#!/bin/bash
# Train the dependency predictor on cached TV data.
#
# Uses DDP for distributed training across GPUs.
# Dream model is frozen, only predictor layer is trained (float32).
#
# Usage:
#   bash shared/run_train_dependency_predictor.sh <nproc_per_node> <save_path> [other_configs...]
#
# Example:
#   bash shared/run_train_dependency_predictor.sh 8 ./predictor_exp

set -x

if [ "$#" -lt 2 ]; then
    echo "Usage: shared/run_train_dependency_predictor.sh <nproc_per_node> <save_path> [other_configs...]"
    exit 1
fi

model_id=$1
nproc_per_node=$2
tv_cache_path=$3
save_path=$4
shift 4

torchrun --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
    -m shared.train_dependency_predictor \
    data.train_files=$tv_cache_path \
    data.max_length=512 \
    model.partial_pretrain=$model_id \
    model.trust_remote_code=True \
    optim.lr=1e-5 \
    optim.warmup_steps_ratio=0.05 \
    optim.weight_decay=0.01 \
    +optim.max_grad_norm=1.0 \
    trainer.default_local_dir=$save_path \
    trainer.project_name=dependency-predictor \
    trainer.experiment_name=predictor_training \
    trainer.total_epochs=5 \
    +trainer.batch_size=8 \
    +trainer.gradient_accumulation_steps=1 \
    +trainer.save_steps=5000 \
    "$@"

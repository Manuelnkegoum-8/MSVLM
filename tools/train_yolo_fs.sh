#!/usr/bin/env bash

CONFIG=$1
GPUS=$2
OUT_DIR=$3
port=$6
seed=$4
shot=$5
fusion=$7
echo "GPUs allocated: $GPUS"
echo "config: $CONFIG"
echo "Output directory: $OUT_DIR"
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${MASTER_PORT:-$port}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
export TOKENIZERS_PARALLELISM=false
PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --nproc_per_node=$GPUS \
    --master_port=$PORT \
    $(dirname "$0")/train.py \
    $CONFIG \
    --work-dir $OUT_DIR \
    --launcher pytorch ${@:8} \
    --cfg-options train_dataloader.dataset.dataset.ann_file=few_shot/seed${seed}/${shot}_pseudo.json \
                train_dataset.dataset.ann_file=few_shot/seed${seed}/${shot}_pseudo.json \
                model.fusion_cfg.type=mmdet.$fusion
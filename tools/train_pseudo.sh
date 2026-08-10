#!/usr/bin/env bash

CONFIG=$1
GPUS=$2
OUTPUT_DIR=$3
SEED=$4  # random seed
SHOT=$5  # number of shots
PORT=$6
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${PORT:-$PORT}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}


PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --nproc_per_node=$GPUS \
    --master_port=$PORT \
    $(dirname "$0")/train.py \
    $CONFIG \
    --work-dir $OUTPUT_DIR \
    --launcher pytorch ${@:8} \
    --cfg-options train_dataloader.dataset.ann_file=few_shot/seed${SEED}/${SHOT}_pseudo.json \
                    model.fusion_cfg.type=$7

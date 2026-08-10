#!/bin/bash
size=m
exps_dir=/lustre/fswork/projects/rech/ouo/umc19ta/msvlm/msyolow_exps/ablation/
for dataset in flir m3fd
do
    for shot in 5
    do
        for seed in 1 2 3 4 5 6 7 8 9 10
        do
            for fusion in SimpleFusion ConcatFusion DifferentialAttentionFusion
            do
                echo "Finetuning on $dataset with YOLOWORLD-$size and $fusion"
                output_dir="${exps_dir}/${dataset}/${fusion}/${shot}shot/seed${seed}/"
                ./tools/train_yolo_fs.sh configs/msyolow/ablation/${dataset}_text.py 1 $output_dir $seed $shot $((29761 + seed)) $fusion
                echo "-------------------------------------"
            done
        done
    done
done

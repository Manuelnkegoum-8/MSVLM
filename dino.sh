#!/bin/bash
size=Tiny
exps_dir=/lustre/fswork/projects/rech/ouo/umc19ta/msvlm/msgdino_exps
for dataset in flir m3fd
do
    for shot in 10
    do
        for seed in 1 2 3 4 5 6 7 8 9 10
        do
            for fusion in SimpleFusion ConcatFusion DifferentialAttentionFusion Bridge
            do
                echo "Finetuning on $dataset with MSGDINO-$size and $fusion"
                output_dir="${exps_dir}/${dataset}/${fusion}/${shot}shot/seed${seed}/"
                ./tools/train_pseudo.sh configs/msgdino/few_shot/${dataset}_${size}.py 1 $output_dir $seed $shot $((39761 + seed)) $fusion
                echo "-------------------------------------"
            done
        done
    done
done

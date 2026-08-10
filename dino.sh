#!/bin/bash
#SBATCH --job-name=nom_du_job
#SBATCH -A ouo@h100
#SBATCH --qos=qos_gpu_h100-t4
#SBATCH --gres gpu:1                                                                                                                                                                   
#SBATCH --constraint=h100
#SBATCH --cpus-per-task=20
#SBATCH --time=100:00:00                       # Temps maximum d'exécution (HH:MM:SS) 
#SBATCH --output=/lustre/fswork/projects/rech/ouo/umc19ta/msvlm/resultats_%j.out             # Fichier de sortie
#SBATCH --error=/lustre/fswork/projects/rech/ouo/umc19ta/msvlm/erreurs_%j.err                # Fichier d'erreur
module load arch/h100
module load pytorch-gpu/py3/2.4.0

size=Tiny
exps_dir=/lustre/fswork/projects/rech/ouo/umc19ta/msvlm/msgdino_exps
for dataset in flir m3fd
do
    for shot in 10
    do
        for seed in 1 2 3 4 5 6 7 8 9 10
        do
            for fusion in ConcatFusion DifferentialAttentionFusion Bridge
            do
                echo "Finetuning on $dataset with MSGDINO-$size and $fusion"
                output_dir="${exps_dir}/${dataset}/${fusion}/${shot}shot/seed${seed}/"
                ./tools/train_pseudo.sh configs/msgdino/few_shot/${dataset}_${size}.py 1 $output_dir $seed $shot $((39761 + seed)) $fusion
                echo "-------------------------------------"
            done
        done
    done
done

#!/bin/bash
#SBATCH --job-name=train-micromatch
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=2-00:00:00
#SBATCH --account=nim00020
#SBATCH --nodes=1
#SBATCH -c 32
#SBATCH --mem 128G
#SBATCH --constraint 80gb
#SBATCH --mail-user=marei.freitag@zentr.uni-goettingen.de
#SBATCH --mail-type=all


source ~/.bashrc
micromamba activate micromatch_env

python train_mean_teacher.py -c ./2d_experiments/train_mean_teacher.yaml
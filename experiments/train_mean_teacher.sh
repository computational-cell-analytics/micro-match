#!/bin/bash
#SBATCH --job-name=train-2d_micromatch
#SBATCH --partition=grete-h100:shared
#SBATCH -G H100:1
#SBATCH --time=2-00:00:00
#SBATCH --account=nim00020
#SBATCH --nodes=1
#SBATCH -c 32
#SBATCH --mem 128G
#SBATCH --mail-user=marei.freitag@zentr.uni-goettingen.de
#SBATCH --mail-type=all

source ~/.bashrc
micromamba activate micromatch_env

python train_unetr_mean_teacher.py -c ./train_unetr_mean_teacher.yaml
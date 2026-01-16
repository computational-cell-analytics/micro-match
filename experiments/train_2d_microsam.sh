#!/bin/bash
#SBATCH --job-name=train-2d_micromatch
#SBATCH --partition=grete-h100:shared
#SBATCH -G H100:1
#SBATCH --time=2-00:00:00
#SBATCH --account=nim00020
#SBATCH --nodes=1
#SBATCH -c 32
#SBATCH --mem 128G

source ~/.bashrc
micromamba activate micromatch_env

python train_model.py -c ./2d_experiments/train_2d_microsam.yaml
#!/bin/bash
#SBATCH --job-name=train-3d_micromatch
#SBATCH --partition=grete:shared
#SBATCH -G A100:1
#SBATCH --time=2-00:00:00
#SBATCH --account=nim00020
#SBATCH --nodes=1
#SBATCH -c 32
#SBATCH --mem 984G
#SBATCH --constraint 80gb

source ~/.bashrc
micromamba activate micromatch_env

python train_model.py -c ./train_config_3d.yaml
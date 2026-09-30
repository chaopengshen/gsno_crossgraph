#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=4:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=pde_sep
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env

cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

python pde_separation_model.py     --data-dir NSE_data_forced     --epochs 100     --batch-size 16     --hidden 128     --n-layers 4     --lr 1e-3     --t-input 25     --t-targets 50,75,100


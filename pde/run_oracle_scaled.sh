#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH --gpus=1
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --exclude=p-mc-3471
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
#SBATCH --time=3:00:00
#SBATCH --job-name=oracle_sc
#SBATCH --output=%x_%j.out
python run_oracle_only.py --hidden 96 --n-layers 4 --cheb-order 6 --epochs 200
echo --- h128 cheb4 oracle ---
python run_oracle_only.py --hidden 128 --n-layers 4 --cheb-order 4 --epochs 200

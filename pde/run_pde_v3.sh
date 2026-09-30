#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=6:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=pde_v3
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1

cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

python pde_separation_model.py     --data-dir NSE_data_forced     --epochs 50     --batch-size 32     --hidden 128     --n-layers 6     --lr 1e-3     --nu 0.01     --max-t 200     --dt-steps 4,8


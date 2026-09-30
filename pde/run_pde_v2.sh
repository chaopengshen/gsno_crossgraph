#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=4:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=pde_v2b
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env

cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

export PYTHONUNBUFFERED=1

python pde_separation_model.py     --data-dir NSE_data_forced     --epochs 100     --batch-size 64     --hidden 128     --n-layers 4     --lr 1e-3     --nu 0.01     --max-t 200     --dt-steps 4,8,16


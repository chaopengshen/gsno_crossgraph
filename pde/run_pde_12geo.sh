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
#SBATCH --job-name=pde_12g
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

# Merge all geometry data into one dir
mkdir -p NSE_data_all
cp NSE_data_forced/*.pt NSE_data_all/
cp NSE_data_extra/*.pt NSE_data_all/
# Remove test geometry from training (keep it only for test)
# Test = triangular_with_a_notch_inc (from original set)
ls NSE_data_all/

python pde_fno_model.py     --data-dir NSE_data_all     --epochs 100     --batch-size 8     --hidden 64     --n-layers 4     --n-spatial 2     --lr 1e-3     --t-window 20     --t-start 20


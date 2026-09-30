#!/bin/bash
#SBATCH --job-name=trans9g_na
#SBATCH --output=%x_%j.out
#SBATCH --time=10:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --gpus=1
#SBATCH --mem=120GB
#SBATCH --cpus-per-task=4
#SBATCH --exclude=p-mc-3471
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
# TRULY no augmentation: no --sink, no aug flags. Tests whether scaling alone destabilizes Transolver.
python transolver_baseline.py   --data-dir NSE_data_10geo_clean   --epochs 200   --batch-size 4   --hidden 128 --n-layers 5 --n-head 8 --slice-num 32   --lr 1e-4   --t-window 20 --t-start 20   --no-position   --test-geo triangular_with_a_notch_inc   --ckpt-dir ckpts_trans_9g_truenoaug

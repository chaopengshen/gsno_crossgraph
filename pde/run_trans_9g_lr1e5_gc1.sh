#!/bin/bash
#SBATCH --job-name=trans9g_lr1e5gc1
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
# EXACT SepFNO-matching augmentation: no --sink, explicit aug flags matching SepFNO suite.
python transolver_baseline.py   --data-dir NSE_data_10geo_clean   --epochs 200   --batch-size 4   --hidden 128 --n-layers 5 --n-head 8 --slice-num 32   --lr 1e-5   --t-window 20 --t-start 20   --no-position   --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05   --test-geo triangular_with_a_notch_inc   --grad-clip 1.0 --ckpt-dir ckpts_trans_9g_lr1e5gc1

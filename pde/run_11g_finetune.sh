#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --exclude=p-mc-3471
#SBATCH --job-name=11g_finetune
#SBATCH --output=%x_%j.out
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python pde_fno_model.py \
  --data-dir NSE_data_qp_all \
  --test-geo triangular_with_a_notch_inc \
  --epochs 100 \
  --batch-size 8 \
  --hidden 96 \
  --n-layers 4 \
  --n-spatial 2 \
  --lr 1e-3 \
  --t-window 20 \
  --t-start 20 \
  --no-global-channel \
  --no-position \
  --cheb-order 8 \
  --rotation-aug \
  --bf-dropout 0.3 \
  --omega-scale 0.2 \
  --omega-noise 0.05 \
  --resume ckpts_c8_os02/SepFNO_ep250.pt \
  --finetune-lr 1e-5 \
  --ckpt-dir ckpts_11g_finetune

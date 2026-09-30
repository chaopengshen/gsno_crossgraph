#!/bin/bash
#SBATCH --job-name=sep9g_big
#SBATCH --output=%x_%j.out
#SBATCH --time=18:00:00
#SBATCH --partition=standard
#SBATCH --account=cxs1024_cr_default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=200GB

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

nvidia-smi -L

torchrun --standalone --nproc-per-node=2   pde_fno_model_ddp.py --ddp --only-model SepFNO   --data-dir NSE_data_10geo_clean --epochs 200 --batch-size 4   --hidden 128 --n-layers 6 --n-spatial 2 --lr 1e-3   --t-window 20 --t-start 20 --cheb-order 6   --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05   --test-geo triangular_with_a_notch_inc   --ckpt-dir ckpts_9g_big

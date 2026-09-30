#!/bin/bash
#SBATCH --job-name=15g_2gpu
#SBATCH --output=%x_%j.out
#SBATCH --time=2:00:00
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

# Same config as 15g_ddp4 but on 2 A100s instead of 4. Only 10 epochs for timing measurement.
torchrun --standalone --nproc-per-node=2   pde_fno_model_ddp.py --ddp --only-model SepFNO   --data-dir NSE_data_15g --epochs 10 --batch-size 4   --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3   --t-window 20 --t-start 20 --cheb-order 6   --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05   --test-geo triangular_with_a_notch_inc   --ckpt-dir ckpts_15g_2gpu_timing

#!/bin/bash
#SBATCH --job-name=ddp_smoke
#SBATCH --output=%x_%j.out
#SBATCH --time=1:00:00
#SBATCH --partition=standard
#SBATCH --account=cxs1024_cr_default
#SBATCH --gres=gpu:a100:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200GB
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
nvidia-smi -L
echo '--- launching DDP on 2 GPUs ---'
torchrun --standalone --nproc-per-node=2 pde_fno_model_ddp.py --ddp --only-model SepFNO   --data-dir NSE_data_qp --epochs 5 --batch-size 8   --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3   --t-window 20 --t-start 20 --no-global-channel --no-position   --cheb-order 6 --rotation-aug --bf-dropout 0.3   --omega-scale 0.2 --omega-noise 0.05   --test-geo triangular_with_a_notch_inc   --train-geos ellipse_triangle_hole,meshrectangle_triangle_hole   --ckpt-dir ckpts_ddp_smoke

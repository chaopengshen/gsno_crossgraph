#!/bin/bash
#SBATCH --job-name=phs0_bs16
#SBATCH --output=%x_%j.out
#SBATCH --time=2:00:00
#SBATCH --partition=standard
#SBATCH --account=cxs1024_cr_default
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=200GB
#SBATCH --cpus-per-task=8
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
nvidia-smi -L
echo '--- starting training ---'
python pde_fno_model.py --only-model SepFNO --data-dir NSE_data_qp --epochs 10 --batch-size 16 --hidden 96 --n-layers 4 --n-spatial 2 --lr 2e-3 --t-window 20 --t-start 20 --no-global-channel --no-position --cheb-order 6 --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05 --test-geo triangular_with_a_notch_inc --ckpt-dir ckpts_phs0_bs16

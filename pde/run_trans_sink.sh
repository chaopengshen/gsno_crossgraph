#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH --gpus=1
#SBATCH --time=6:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --exclude=p-mc-3471
#SBATCH --job-name=trans_sink
#SBATCH --output=%x_%j.out
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
pip install einops 2>/dev/null

echo '=== Transolver + sink (no position) 300ep ==='
python transolver_baseline.py --data-dir NSE_data_qp --epochs 300 --batch-size 4 --hidden 128 --n-layers 5 --n-head 8 --slice-num 32 --lr 1e-3 --t-window 20 --t-start 20 --no-position --sink --ckpt-dir ckpts_trans_sink

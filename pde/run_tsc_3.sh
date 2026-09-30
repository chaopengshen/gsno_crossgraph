#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=120GB --gpus=1
#SBATCH --time=2:00:00 --partition=mgc-mri --account=cxs1024_mri --exclude=p-mc-3471
#SBATCH --job-name=tsc_3 --output=%x_%j.out
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
pip install einops 2>/dev/null
python transolver_baseline.py --data-dir NSE_data_qp --batch-size 4 --hidden 128 --n-layers 5 --n-head 8 --slice-num 32 --lr 1e-4 --t-window 20 --t-start 20 --no-position --test-geo triangular_with_a_notch_inc --epochs 200 --train-geos ellipse_triangle_hole,meshrectangle_triangle_hole,six_petal_flower_circular_hole

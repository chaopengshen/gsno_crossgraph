#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=120GB --gpus=1
#SBATCH --time=12:00:00 --partition=mgc-mri --account=cxs1024_mri --exclude=p-mc-3471
#SBATCH --job-name=sc_3 --output=%x_%j.out
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python pde_fno_model.py --epochs 200 --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3 --t-window 20 --t-start 20 --no-global-channel --no-position --cheb-order 6 --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05 --data-dir NSE_data_qp --test-geo triangular_with_a_notch_inc --train-geos ellipse_triangle_hole,meshrectangle_triangle_hole,six_petal_flower_circular_hole --ckpt-dir ckpts_sc_3

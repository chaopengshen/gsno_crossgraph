#!/bin/bash
#SBATCH --job-name=trans9g_qpall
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
python transolver_baseline.py   --data-dir NSE_data_qp_all --train-geos circle_two_holes,ellipse_triangle_hole,hexagon_square_hole,kidney_shape,l_shape,meshrectangle_triangle_hole,pentagon_circle_hole,rect_two_triangles,rectangle_triangle_circle_holes   --epochs 200   --batch-size 4   --hidden 128 --n-layers 5 --n-head 8 --slice-num 32   --lr 3e-5   --t-window 20 --t-start 20   --no-position      --test-geo triangular_with_a_notch_inc   --ckpt-dir ckpts_trans_9g_qpall_noaug

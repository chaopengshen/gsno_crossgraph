#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=4:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=pde_diff
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

# Test with ellipse held out instead of triangle
mkdir -p NSE_data_test_ellipse
cp NSE_data_forced/nse_meshrectangle_triangle_hole.pt NSE_data_test_ellipse/
cp NSE_data_forced/nse_rectangle_triangle_circle_holes.pt NSE_data_test_ellipse/
cp NSE_data_forced/nse_six_petal_flower_circular_hole.pt NSE_data_test_ellipse/
cp NSE_data_forced/nse_triangular_with_a_notch_inc.pt NSE_data_test_ellipse/
cp NSE_data_forced/nse_ellipse_triangle_hole.pt NSE_data_test_ellipse/

python pde_fno_model.py     --data-dir NSE_data_test_ellipse     --epochs 100     --batch-size 8     --hidden 64     --n-layers 4     --n-spatial 2     --lr 1e-3     --t-window 20     --t-start 20


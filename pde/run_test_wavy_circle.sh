#!/bin/bash
#SBATCH --job-name=t_wavy_circle
#SBATCH --output=%x_%j.out
#SBATCH --time=0:30:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --gpus=1
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=4
#SBATCH --exclude=p-mc-3471
#SBATCH --dependency=afterok:52474152
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
ln -sf /storage/group/cxs1024/default/cxs1024/pde_crossgraph/NSE_data_new6/nse_wavy_circle.pt NSE_test_wavy_circle/nse_wavy_circle.pt
python pde_fno_model.py --only-model SepFNO --data-dir NSE_test_wavy_circle --epochs 3 --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3 --t-window 20 --t-start 20 --no-global-channel --no-position --cheb-order 6 --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05 --test-geo ellipse_triangle_hole --train-geos wavy_circle --ckpt-dir ckpts_test_wavy_circle

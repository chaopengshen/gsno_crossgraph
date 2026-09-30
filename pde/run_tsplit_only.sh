#!/bin/bash
#SBATCH --job-name=tsp_only
#SBATCH --output=tsp_only_%j.out
#SBATCH --time=8:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --gpus=1
#SBATCH --mem=120GB
#SBATCH --cpus-per-task=4
#SBATCH --exclude=p-mc-3471
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python pde_fno_model.py --only-model SepFNO   --data-dir NSE_data_qp --epochs 200 --batch-size 4   --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3   --t-window 20 --t-start 20 --no-global-channel --no-position   --cheb-order 6 --rotation-aug --bf-dropout 0.3   --omega-scale 0.2 --omega-noise 0.05   --test-geo triangular_with_a_notch_inc   --train-geos NONE_DUMMY   --test-time-split 0.5   --ckpt-dir ckpts_tsp_only

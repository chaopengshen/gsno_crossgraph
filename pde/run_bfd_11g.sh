#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH --gpus=1
#SBATCH --time=6:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
#SBATCH --job-name=bfd_11g
#SBATCH --output=%x_%j.out
#SBATCH --time=12:00:00
python pde_fno_model.py --data-dir NSE_data_qp_nosqr --epochs 100 --batch-size 4 --hidden 64 --n-layers 4 --n-spatial 2 --lr 1e-3 --t-window 20 --t-start 20 --no-global-channel --no-position --cheb-order 4 --test-geo triangular_with_a_notch_inc --bf-dropout 0.3 --geos-per-epoch 4

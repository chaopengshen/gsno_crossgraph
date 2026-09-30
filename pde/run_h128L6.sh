#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH --gpus=1
#SBATCH --time=8:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
#SBATCH --job-name=h128L6
#SBATCH --output=%x_%j.out
python pde_fno_model.py --data-dir NSE_data_qp --epochs 200 --batch-size 4 --lr 1e-3 --t-window 20 --t-start 20 --no-global-channel --no-position --rotation-aug --bf-dropout 0.3 --hidden 128 --n-layers 6 --n-spatial 2 --cheb-order 4

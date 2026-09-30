#!/bin/bash
#SBATCH --job-name=bnd_trans
#SBATCH --output=%x_%j.out
#SBATCH --time=00:20:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --gpus=1
#SBATCH --mem=24GB
#SBATCH --cpus-per-task=2
#SBATCH --exclude=p-mc-3471
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python bnd_trans.py ckpts_trans_4g_lr3e5_noaug/Transolver_cross-geo_ep200.pt

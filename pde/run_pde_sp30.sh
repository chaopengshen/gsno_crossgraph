#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=6:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=pde_sp30
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

# Use the version WITHOUT derivative ops (baseline was best)
# But with n_spatial=30 for much larger spatial range
python pde_fno_model.py     --data-dir NSE_data_forced     --epochs 100     --batch-size 8     --hidden 64     --n-layers 4     --n-spatial 30     --lr 1e-3     --t-window 20     --t-start 20

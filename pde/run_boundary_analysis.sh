#!/bin/bash
#SBATCH --job-name=bnd_err
#SBATCH --partition=mgc-open
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32GB --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=bnd_err_%j.out
#SBATCH --exclude=p-mc-3471

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python boundary_error_analysis.py

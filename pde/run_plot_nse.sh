#!/bin/bash
#SBATCH --job-name=plot_nse
#SBATCH --output=%x_%j.out
#SBATCH --time=00:15:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --gpus=0
#SBATCH --mem=16GB
#SBATCH --cpus-per-task=2
#SBATCH --exclude=p-mc-3471
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python plot_nse_figs.py

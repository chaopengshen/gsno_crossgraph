#!/bin/bash
#SBATCH --job-name=nse_triangle_with_inverted_triangle_hole
#SBATCH --output=%x_%j.out
#SBATCH --time=4:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --gpus=1
#SBATCH --mem=80GB
#SBATCH --cpus-per-task=4
#SBATCH --exclude=p-mc-3471
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python generate_nse_data.py --geo-dir GEO_files_new6_triangle_with_inverted_triangle_hole --out-dir NSE_data_new6 --n-sample 30 --nu 0.01 --t-end 9.0 --n-steps 1000 --save-every 4 --forcing-amp 1.0

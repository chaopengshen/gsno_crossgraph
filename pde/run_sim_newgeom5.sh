#!/bin/bash
#SBATCH --job-name=sim_newgeom5
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=120GB
#SBATCH -C v100s --gpus=1
#SBATCH --time=12:00:00
#SBATCH --exclude=p-mc-3471
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
# Family-A parameters (match the 10 original geometries the f-series trained on):
#   nu=0.01, forcing_amp=5.0, n_sample=50, t_end=9.0, n_steps=1000, save_every=4 -> T=251
python -u generate_nse_data.py   --geo-dir GEO_files_newgeom5   --out-dir NSE_data_newgeom5   --n-sample 50 --nu 0.01 --forcing-amp 5.0   --t-end 9.0 --n-steps 1000 --save-every 4
echo SIM_NEWGEOM5_DONE

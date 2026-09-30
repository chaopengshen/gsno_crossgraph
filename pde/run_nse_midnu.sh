#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=nse_midnu
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env

cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

# Try nu=0.005 with more timesteps for stability
python generate_nse_data.py     --geo-dir GEO_files     --out-dir NSE_data_nu005     --n-sample 50     --nu 0.005     --t-end 9.0     --n-steps 3000     --save-every 12

echo Done!
ls -lh NSE_data_nu005/

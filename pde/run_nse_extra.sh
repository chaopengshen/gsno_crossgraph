#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=nse_extra
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1

cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

python generate_nse_data.py     --geo-dir GEO_files_extra     --out-dir NSE_data_extra     --n-sample 50     --nu 0.01     --t-end 9.0     --n-steps 1000     --save-every 4     --forcing-amp 5.0

echo Done!
ls -lh NSE_data_extra/

#!/bin/bash
#SBATCH --job-name=nse_new5
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=48GB --gpus=1
#SBATCH --time=8:00:00
#SBATCH --output=nse_new5_%j.out
#SBATCH --exclude=p-mc-3471
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python -u generate_nse_data.py     --geo-dir GEO_files_new     --out-dir NSE_data_new5     --n-sample 50     --nu 0.01     --t-end 9.0     --n-steps 1000     --save-every 4     --forcing-amp 5.0

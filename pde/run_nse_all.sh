#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=nse_gen
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env

cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
ln -sf /storage/group/cxs1024/default/shared/Graph_solvers/GEO_files .

python generate_nse_data.py     --geo-dir GEO_files     --out-dir NSE_data     --n-sample 50     --nu 0.01     --t-end 9.0     --n-steps 1000     --save-every 4

echo Done!
ls -lh NSE_data/

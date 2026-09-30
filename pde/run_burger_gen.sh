#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=burger_gen
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

python generate_burger_data.py     --geo-dir GEO_files     --out-dir Burger_data     --n-sample 50     --nu 0.2     --t-end 1.0     --n-steps 2000     --save-every 20     --forcing-amp 1.0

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
#SBATCH --job-name=burg_mid
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

python generate_burger_data.py     --geo-dir GEO_files     --out-dir Burger_data_midnu     --n-sample 50     --nu 0.1     --t-end 1.0     --n-steps 3000     --save-every 30     --forcing-amp 3.0

export BURGER_DATA=Burger_data_midnu
python run_burger_experiment.py

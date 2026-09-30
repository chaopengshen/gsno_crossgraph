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
#SBATCH --job-name=qp_both
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

echo '=== Generating NSE data (quasi-periodic forcing) ==='
python generate_nse_data.py     --geo-dir GEO_files     --out-dir NSE_data_qp     --n-sample 50     --nu 0.01     --t-end 9.0     --n-steps 1000     --save-every 4     --forcing-amp 5.0

echo '=== Generating Burgers data (quasi-periodic forcing) ==='
python generate_burger_data.py     --geo-dir GEO_files     --out-dir Burger_data_qp     --n-sample 50     --nu 0.1     --t-end 1.0     --n-steps 3000     --save-every 30     --forcing-amp 5.0

echo '=== Running NSE FNO ==='
python pde_fno_model.py     --data-dir NSE_data_qp     --epochs 100     --batch-size 8     --hidden 64     --n-layers 4     --n-spatial 2     --lr 1e-3     --t-window 20     --t-start 20

echo '=== Running Burgers FNO ==='
export BURGER_DATA=Burger_data_qp
python run_burger_experiment.py

#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=pde_moregeo
#SBATCH --output=%x_%j.out
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

echo '=== Step 1: generate 8 extra geometries ==='
python make_extra_geometries.py --out-dir GEO_files_extra

echo '=== Step 2: run NSE solver on 8 extras with qp forcing ==='
python generate_nse_data.py --geo-dir GEO_files_extra --out-dir NSE_data_qp_extra --forcing-amp 5.0 --nu 0.01 --n-sample 50 --t-end 9.0 --n-steps 1000 --save-every 4

echo '=== Step 3: combine data dirs ==='
mkdir -p NSE_data_qp_all
cp NSE_data_qp/*.pt NSE_data_qp_all/
cp NSE_data_qp_extra/*.pt NSE_data_qp_all/ 2>/dev/null || true
ls NSE_data_qp_all/

echo '=== Step 4: train with more geometries, no-position, test=triangular+notch ==='
python pde_fno_model.py --data-dir NSE_data_qp_all --epochs 100 --batch-size 4 --hidden 64 --n-layers 4 --n-spatial 2 --lr 1e-3 --t-window 20 --t-start 20 --no-global-channel --no-position --test-geo triangular_with_a_notch_inc

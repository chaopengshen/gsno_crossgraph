#!/bin/bash
#SBATCH --job-name=oracle_ng5
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=120GB
#SBATCH -C v100s --gpus=1
#SBATCH --time=10:00:00
#SBATCH --exclude=p-mc-3471
#SBATCH --array=0-4
#SBATCH --output=%x_%A_%a.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
GEOS=(car_with_semicircular_wheel_arches cup_shape square_spiral_bar stylized_pistol_geometry toothed_saw)
G=${GEOS[$SLURM_ARRAY_TASK_ID]}
echo "ORACLE for $G (config matched to f-series: 6 feat, gc=True, hidden 96, cheb 6)"
python -u run_oracle_gc.py --data-dir NSE_data_newgeom5 --test-geo $G   --hidden 96 --n-layers 4 --cheb-order 6 --epochs 200 --t-window 20 --lr 1e-3
echo ORACLE_DONE_$G

#!/bin/bash
#SBATCH --job-name=eval_newgeom5
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=120GB
#SBATCH -C v100s --gpus=1
#SBATCH --time=03:00:00
#SBATCH --exclude=p-mc-3471
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
# 5 brand-new geometries, Family-A params (amp=5, nu=0.01) -> no forcing confound.
# Unseen by every model. f-series at ep200.
python -u eval_multigeo.py --data-dir NSE_data_newgeom5   --test-geos car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw   --ckpts ckpts_f5g/SepFNO_ep200.pt:5g,ckpts_f6g/SepFNO_ep200.pt:6g,ckpts_f7g/SepFNO_ep200.pt:7g,ckpts_f9g/SepFNO_ep200.pt:9g   --batch-size 2   --out multigeo_newgeom5_ep200.json
echo EVAL_NEWGEOM5_DONE

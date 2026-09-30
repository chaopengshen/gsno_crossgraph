#!/bin/bash
#SBATCH --job-name=eval_trans_ng5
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
python -u eval_multigeo_trans.py --data-dir NSE_data_newgeom5   --test-geos car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw   --ckpts ckpts_trans_4g_lr3e5_noaug/Transolver_cross-geo_ep200.pt:4g,ckpts_trans_6g_noaug/Transolver_cross-geo_ep200.pt:6g,ckpts_trans_7g_noaug/Transolver_cross-geo_ep200.pt:7g,ckpts_trans_9g_noaug_lr3e5/Transolver_cross-geo_ep200.pt:9g,ckpts_trans_15g_big_noaug/Transolver_cross-geo_ep200.pt:15g   --batch-size 2 --out multigeo_trans_newgeom5.json
echo EVAL_TRANS_NG5_DONE

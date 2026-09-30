#!/bin/bash
#SBATCH --job-name=eval_trans_more
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --exclude=p-mc-3471
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
G=car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw
echo '######## A: matched-aug curve, ALL 5-layer, ep200 (capacity-matched 5 points) ########'
python -u eval_multigeo_trans.py --data-dir NSE_data_newgeom5 --test-geos $G   --ckpts ckpts_trans_4g_lr3e5/Transolver_cross-geo_ep200.pt:4g,ckpts_trans_6g_lr3e5/Transolver_cross-geo_ep200.pt:6g,ckpts_trans_7g_lr3e5/Transolver_cross-geo_ep200.pt:7g,ckpts_trans_9g_lr3e5/Transolver_cross-geo_ep200.pt:9g,ckpts_trans_15g_lr3e5/Transolver_cross-geo_ep200.pt:15g   --batch-size 2 --out multigeo_trans_aug_curve.json
echo '######## B: composition replicates at 5 geometries (4g + one added) ########'
python -u eval_multigeo_trans.py --data-dir NSE_data_newgeom5 --test-geos $G   --ckpts ckpts_trans_5g_hourglass/Transolver_cross-geo_ep200.pt:5g_hourglass,ckpts_trans_5g_sinusoidal/Transolver_cross-geo_ep200.pt:5g_sinusoidal,ckpts_trans_5g_star_shape/Transolver_cross-geo_ep200.pt:5g_star   --batch-size 2 --out multigeo_trans_5g_composition.json
echo EVAL_TRANS_MORE_DONE

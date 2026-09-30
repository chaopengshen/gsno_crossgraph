#!/bin/bash
#SBATCH --job-name=eval_seedpair
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
G=car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw
# matched budget: ALL six runs are T_max=100, evaluated at their annealed ep100
python -u eval_multigeo.py --data-dir NSE_data_newgeom5 --test-geos $G \
  --ckpts ckpts_seed_5g_s101/SepFNO_ep100.pt:5g_s101,ckpts_seed_5g_s202/SepFNO_ep100.pt:5g_s202,ckpts_seed_5g_s303/SepFNO_ep100.pt:5g_s303,ckpts_seed_12g_s101/SepFNO_ep100.pt:12g_s101,ckpts_seed_12g_s202/SepFNO_ep100.pt:12g_s202,ckpts_seed_12g_s303/SepFNO_ep100.pt:12g_s303 \
  --batch-size 2 --out multigeo_seedpair_ep100.json
echo EVAL_SEEDPAIR_DONE

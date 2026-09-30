#!/bin/bash
#SBATCH --job-name=eval_annealed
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
# EVERY point at its own fully-annealed endpoint:
#   f-series trained 300 epochs -> use ep300
#   new runs   trained 200 epochs -> use ep200
python -u eval_multigeo.py --data-dir NSE_data_newgeom5 --test-geos $G \
  --ckpts ckpts_f5g/SepFNO_ep300.pt:5g_ep300,ckpts_f6g/SepFNO_ep300.pt:6g_ep300,ckpts_f7g/SepFNO_ep300.pt:7g_ep300,ckpts_f9g/SepFNO_ep300.pt:9g_ep300,ckpts_11gA_nopos/SepFNO_ep200.pt:11gA_ep200,ckpts_11gB_nopos/SepFNO_ep200.pt:11gB_ep200,ckpts_12g_cv_nopos/SepFNO_ep200.pt:12g_ep200,ckpts_15g_nopos_new/SepFNO_ep200.pt:15g_ep200 \
  --batch-size 2 --out multigeo_sepfno_ANNEALED.json
echo EVAL_ANNEALED_DONE

#!/bin/bash
#SBATCH --job-name=eval_final_sepfno
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --exclude=p-mc-3471
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python -u eval_multigeo.py --data-dir NSE_data_newgeom5 \
  --test-geos car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw \
  --ckpts ckpts_f5g/SepFNO_ep200.pt:5g,ckpts_f6g/SepFNO_ep200.pt:6g,ckpts_f7g/SepFNO_ep200.pt:7g,ckpts_f9g/SepFNO_ep200.pt:9g,ckpts_11gA_nopos/SepFNO_ep200.pt:11gA_noSinus,ckpts_11gB_nopos/SepFNO_ep200.pt:11gB_noStar7,ckpts_12g_cv_nopos/SepFNO_ep200.pt:12g,ckpts_15g_nopos_new/SepFNO_ep200.pt:15g \
  --batch-size 2 --out multigeo_sepfno_FINAL.json
echo EVAL_FINAL_DONE

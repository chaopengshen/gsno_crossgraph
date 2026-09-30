#!/bin/bash
#SBATCH --job-name=eval12g_nopos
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
# wait for ep200 (saved inside the training loop, before the ~1.9h oracle stage)
for i in $(seq 1 180); do
  [ -f ckpts_12g_cv_nopos/SepFNO_ep200.pt ] && break
  echo "waiting for ep200 ($i)..."; sleep 120
done
if [ ! -f ckpts_12g_cv_nopos/SepFNO_ep200.pt ]; then echo 'ep200 never appeared'; exit 1; fi
sleep 30   # let the file finish writing
python -u eval_multigeo.py --data-dir NSE_data_newgeom5   --test-geos car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw   --ckpts ckpts_f5g/SepFNO_ep200.pt:5g,ckpts_f6g/SepFNO_ep200.pt:6g,ckpts_f7g/SepFNO_ep200.pt:7g,ckpts_f9g/SepFNO_ep200.pt:9g,ckpts_12g_cv_nopos/SepFNO_ep200.pt:12g_nopos   --batch-size 2 --out multigeo_newgeom5_with12g_nopos.json
echo EVAL_12G_FAST_DONE

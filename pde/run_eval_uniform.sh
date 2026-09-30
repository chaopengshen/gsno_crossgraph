#!/bin/bash
#SBATCH --job-name=eval_uniform
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
if [ "$WAIT9G" = "1" ]; then
  for i in $(seq 1 72); do
    [ -f ckpts_9g_ep200uniform/SepFNO_ep200.pt ] && { echo "9g ready"; break; }
    echo "waiting for 9g ep200 (poll $i)"; sleep 300
  done
  sleep 30
fi
G=car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw
L="ckpts_5g_ep200uniform/SepFNO_ep200.pt:5g,ckpts_6g_ep200uniform/SepFNO_ep200.pt:6g,ckpts_7g_ep200uniform/SepFNO_ep200.pt:7g"
[ -f ckpts_9g_ep200uniform/SepFNO_ep200.pt ] && L="$L,ckpts_9g_ep200uniform/SepFNO_ep200.pt:9g"
L="$L,ckpts_11gA_nopos/SepFNO_ep200.pt:11gA,ckpts_11gB_nopos/SepFNO_ep200.pt:11gB,ckpts_12g_cv_nopos/SepFNO_ep200.pt:12g,ckpts_15g_nopos_new/SepFNO_ep200.pt:15g"
echo "ALL UNIFORM T_max=200, evaluated at ep200"
python -u eval_multigeo.py --data-dir NSE_data_newgeom5 --test-geos $G --ckpts "$L" --batch-size 2 --out multigeo_UNIFORM_ep200.json
echo EVAL_UNIFORM_DONE

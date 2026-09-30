#!/bin/bash
#SBATCH --job-name=eval_seedcurve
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
# wait for all 9 new seed runs to reach ep100 (up to 8h)
for i in $(seq 1 96); do
  n=$(ls ckpts_seed_6g_s*/SepFNO_ep100.pt ckpts_seed_7g_s*/SepFNO_ep100.pt ckpts_seed_9g_s*/SepFNO_ep100.pt 2>/dev/null | wc -l)
  [ "$n" -ge 9 ] && { echo "all 9 ready"; break; }
  echo "waiting: $n/9 ready (poll $i)"; sleep 300
done
sleep 30
G=car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw
L=""
for N in 5 6 7 9 12; do
  for S in 101 202 303; do
    P=ckpts_seed_${N}g_s${S}/SepFNO_ep100.pt
    [ -f "$P" ] && L="$L,$P:${N}g_s${S}"
  done
done
L=${L#,}
echo "SEEDED CURVE — all T_max=100, ep100, 3 seeds per pool"
python -u eval_multigeo.py --data-dir NSE_data_newgeom5 --test-geos $G --ckpts "$L" --batch-size 2 --out multigeo_SEEDCURVE.json
echo EVAL_SEEDCURVE_DONE

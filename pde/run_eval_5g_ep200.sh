#!/bin/bash
#SBATCH --job-name=eval5g_ep200
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
# wait for all three seeded 5g runs to reach ep200 (up to 9h)
for i in $(seq 1 108); do
  n=$(ls ckpts_seed_5g_s*/SepFNO_ep200.pt 2>/dev/null | wc -l)
  [ "$n" -ge 3 ] && { echo "all 3 seeds at ep200"; break; }
  echo "waiting: $n/3 seeds at ep200 (poll $i)"; sleep 300
done
sleep 30
G=car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw
L="ckpts_f5g/SepFNO_ep200.pt:5g_REPORTED"
for S in 101 202 303; do
  [ -f ckpts_seed_5g_s$S/SepFNO_ep200.pt ] && L="$L,ckpts_seed_5g_s$S/SepFNO_ep200.pt:5g_s$S"
done
L="$L,ckpts_15g_nopos_new/SepFNO_ep200.pt:15g_REPORTED"
echo "evaluating: $L"
python -u eval_multigeo.py --data-dir NSE_data_newgeom5 --test-geos $G \
  --ckpts "$L" --batch-size 2 --out multigeo_5g_seeds_ep200.json
echo EVAL_5G_EP200_DONE

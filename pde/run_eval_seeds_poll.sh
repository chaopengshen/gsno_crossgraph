#!/bin/bash
#SBATCH --job-name=eval_seeds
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
# wait until at least 3 of the 5g seed checkpoints exist (or 7.5h)
for i in $(seq 1 90); do
  n=$(ls ckpts_seed_5g_s*/SepFNO_ep100.pt 2>/dev/null | wc -l)
  [ "$n" -ge 3 ] && { echo "all 3 5g seeds ready"; break; }
  echo "waiting: $n/3 5g seeds ready (poll $i)"; sleep 300
done
G=car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw
# build ckpt list from whatever ep100 checkpoints exist (seed 42 = original runs, same data/config)
L=""
[ -f ckpts_f5g/SepFNO_ep100.pt ]           && L="$L,ckpts_f5g/SepFNO_ep100.pt:5g_s042"
for S in 101 202 303; do
  [ -f ckpts_seed_5g_s$S/SepFNO_ep100.pt ] && L="$L,ckpts_seed_5g_s$S/SepFNO_ep100.pt:5g_s$S"
done
[ -f ckpts_12g_cv_nopos/SepFNO_ep100.pt ]  && L="$L,ckpts_12g_cv_nopos/SepFNO_ep100.pt:12g_s042"
for S in 101 202 303; do
  [ -f ckpts_seed_12g_s$S/SepFNO_ep100.pt ] && L="$L,ckpts_seed_12g_s$S/SepFNO_ep100.pt:12g_s$S"
done
L=${L#,}
echo "evaluating: $L"
python -u eval_multigeo.py --data-dir NSE_data_newgeom5 --test-geos $G \
  --ckpts "$L" --batch-size 2 --out multigeo_seedvar_$(date +%s 2>/dev/null || echo run).json
echo EVAL_SEEDS_DONE

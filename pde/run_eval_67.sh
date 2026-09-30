#!/bin/bash
#SBATCH --job-name=eval67_now
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
G=car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw
L=""
for N in 6 7; do for S in 101 202 303; do
  P=ckpts_seed_${N}g_s${S}/SepFNO_ep100.pt
  [ -f "$P" ] && L="$L,$P:${N}g_s${S}"
done; done
L=${L#,}
echo "early check: 6g and 7g seeds at ep100"
python -u eval_multigeo.py --data-dir NSE_data_newgeom5 --test-geos $G --ckpts "$L" --batch-size 2 --out multigeo_67g_seeds.json
echo EVAL67_DONE

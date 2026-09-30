#!/bin/bash
#SBATCH --job-name=seed9g
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=16:00:00
#SBATCH --array=0-2
#SBATCH --output=%x_%A_%a.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
# 9 geometries: identical to the fser200 9g pool
G9='L_shape,ellipse_triangle_hole,meshrectangle_triangle_hole,rectangle_triangle_circle_holes,six_petal_flower_circular_hole,hourglass,crescent_shape_V2,sinusoidal_channel,star_shape'
case $SLURM_ARRAY_TASK_ID in
  0) SEED=101 ;;
  1) SEED=202 ;;
  2) SEED=303 ;;
esac
CK=ckpts_seed_9g_s${SEED}
echo "9g T_max=100 SEED=$SEED geos=$(echo $G9 | tr ',' '\n' | wc -l)"
R=""
if [ -d "$CK" ]; then
  L=$(ls $CK/SepFNO_ep*.pt 2>/dev/null | sed 's/.*ep\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  if [ -n "$L" ]; then R="--resume $L"; echo "resuming from $L"; fi
fi
python -u pde_fno_model.py --only-model SepFNO \
  --data-dir NSE_data_15g --train-geos "$G9" \
  --test-geo triangular_with_a_notch_inc \
  --epochs 100 --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3 \
  --t-window 20 --t-start 20 --cheb-order 6 --no-position \
  --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05 \
  --seed $SEED --ckpt-dir $CK $R
echo SEED9G_DONE_$SEED

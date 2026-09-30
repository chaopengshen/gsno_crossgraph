#!/bin/bash
#SBATCH --job-name=fser200
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=%x_%A_%a.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
G5='L_shape,ellipse_triangle_hole,meshrectangle_triangle_hole,rectangle_triangle_circle_holes,six_petal_flower_circular_hole'
G6="$G5,hourglass"
G7="$G6,crescent_shape_V2"
G9="$G7,sinusoidal_channel,star_shape"
case $SLURM_ARRAY_TASK_ID in
  0) N=5;  T=$G5 ;;
  1) N=6;  T=$G6 ;;
  2) N=7;  T=$G7 ;;
  3) N=9;  T=$G9 ;;
esac
CK=ckpts_${N}g_ep200uniform
echo "N=$N geos=$(echo $T | tr ',' '\n' | wc -l) ckpt=$CK"
R=""
if [ -d "$CK" ]; then
  L=$(ls $CK/SepFNO_ep*.pt 2>/dev/null | sed 's/.*ep\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  if [ -n "$L" ]; then R="--resume $L"; echo "resuming from $L"; fi
fi
python -u pde_fno_model.py --only-model SepFNO \
  --data-dir NSE_data_15g --train-geos "$T" \
  --test-geo triangular_with_a_notch_inc \
  --epochs 200 --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3 \
  --t-window 20 --t-start 20 --cheb-order 6 --no-position \
  --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05 \
  --ckpt-dir $CK $R
echo FSER200_DONE_${N}g

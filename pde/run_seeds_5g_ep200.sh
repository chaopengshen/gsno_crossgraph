#!/bin/bash
#SBATCH --job-name=seed5g_ep200
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --array=0-2
#SBATCH --output=%x_%A_%a.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
SMALL='L_shape,ellipse_triangle_hole,meshrectangle_triangle_hole,rectangle_triangle_circle_holes,six_petal_flower_circular_hole'
case $SLURM_ARRAY_TASK_ID in
  0) SEED=101 ;;
  1) SEED=202 ;;
  2) SEED=303 ;;
esac
CK=ckpts_seed_5g_s${SEED}
L=$(ls $CK/SepFNO_ep*.pt 2>/dev/null | sed 's/.*ep\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
if [ -z "$L" ]; then echo "ERROR: no checkpoint in $CK"; exit 1; fi
echo "SEED=$SEED extending from $L to ep200"
python -u pde_fno_model.py --only-model SepFNO \
  --data-dir NSE_data_15g --train-geos "$SMALL" \
  --test-geo triangular_with_a_notch_inc \
  --epochs 200 --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3 \
  --t-window 20 --t-start 20 --cheb-order 6 --no-position \
  --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05 \
  --seed $SEED --ckpt-dir $CK --resume $L
echo SEED5G_EP200_DONE_$SEED

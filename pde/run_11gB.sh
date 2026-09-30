#!/bin/bash
#SBATCH --job-name=sep11gB
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=18:00:00
#SBATCH --exclude=p-mc-3471
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
CK=ckpts_11gB_nopos
R=""
if [ -d "$CK" ]; then
  L=$(ls $CK/SepFNO_ep*.pt 2>/dev/null | sed 's/.*ep\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  if [ -n "$L" ]; then R="--resume $L"; echo "resuming from $L"; fi
fi
python -u pde_fno_model.py --only-model SepFNO   --data-dir NSE_data_15g --train-geos 'L_shape,crescent_shape_V2,ellipse_triangle_hole,hourglass,meshrectangle_triangle_hole,porous_media_circles_gmsh,rectangle_triangle_circle_holes,sinusoidal_channel,six_petal_flower_circular_hole,star_shape,triangle_with_inverted_triangle_hole'   --test-geo triangular_with_a_notch_inc   --epochs 200 --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3   --t-window 20 --t-start 20 --cheb-order 6 --no-position   --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05   --ckpt-dir $CK $R
echo SEP11GB_DONE

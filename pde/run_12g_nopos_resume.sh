#!/bin/bash
#SBATCH --job-name=sep12g_nopos_resume
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=120GB
#SBATCH -C v100s --gpus=1
#SBATCH --time=12:00:00
#SBATCH --exclude=p-mc-3471
#SBATCH --output=%x_%j.out
set -e
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
# auto-detect newest checkpoint (job may time out at a non-round epoch)
LAST=$(ls ckpts_12g_cv_nopos/SepFNO_ep*.pt 2>/dev/null | sed 's/.*ep\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
echo "resuming from: $LAST"
TRAIN='L_shape,crescent_shape_V2,ellipse_triangle_hole,hourglass,meshrectangle_triangle_hole,porous_media_circles_gmsh,rectangle_triangle_circle_holes,sinusoidal_channel,six_petal_flower_circular_hole,star_shape,star_shape_7_heads,triangle_with_inverted_triangle_hole'
python -u pde_fno_model.py --only-model SepFNO   --data-dir NSE_data_15g --train-geos "$TRAIN"   --test-geo triangular_with_a_notch_inc   --epochs 200 --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3   --t-window 20 --t-start 20 --cheb-order 6 --no-position   --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05   --ckpt-dir ckpts_12g_cv_nopos --resume "$LAST"
echo SEP12G_RESUME_DONE

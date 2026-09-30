#!/bin/bash
# Submit geometry scaling experiments: 5, 6, 7, 8 training geos
# Hold out geo 12 (triangular_with_a_notch_inc) as test
# 13 geos in NSE_data_qp_all (sorted alphabetically):
#  0: circle_two_holes         (NEW)
#  1: ellipse_triangle_hole    (original)
#  2: hexagon_square_hole      (NEW)
#  3: kidney_shape             (NEW)
#  4: l_shape                  (NEW)
#  5: meshrectangle_triangle   (original)
#  6: pentagon_circle_hole     (NEW)
#  7: rect_two_triangles       (NEW)
#  8: rectangle_tri_circle     (original)
#  9: six_petal_flower          (original)
# 10: square_diamond_hole      (NEW)
# 11: star_5point              (NEW)
# 12: triangular_notch         (original, TEST)

# Original 4 training = 1,5,8,9
# Add extras progressively (diverse shapes):

cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

for N_TRAIN in 5 6 7 8; do
  case $N_TRAIN in
    5) GEOS="0,1,5,8,9" ;;       # +circle_two_holes
    6) GEOS="0,1,2,5,8,9" ;;     # +hexagon
    7) GEOS="0,1,2,5,7,8,9" ;;   # +rect_two_triangles
    8) GEOS="0,1,2,5,6,7,8,9" ;; # +pentagon
  esac

  cat > run_scale_${N_TRAIN}g.sh << JOBEOF
#!/bin/bash
#SBATCH --job-name=scale_${N_TRAIN}g
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32GB --gpus=1
#SBATCH --time=8:00:00
#SBATCH --output=scale_${N_TRAIN}g_%j.out
#SBATCH --exclude=p-mc-3471
module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph
python -u pde_fno_model.py \
    --data-dir NSE_data_qp_all \
    --train-geos ${GEOS} \
    --test-geo 12 \
    --hidden 96 --cheb-order 6 \
    --no-position \
    --rotation-aug --bf-dropout 0.3 \
    --omega-scale 0.2 --omega-noise 0.05 \
    --epochs 200 \
    --ckpt-dir ckpts_scale_${N_TRAIN}g \
    --only-model SepFNO
JOBEOF
  sbatch run_scale_${N_TRAIN}g.sh
done

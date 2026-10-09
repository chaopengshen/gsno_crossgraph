#!/usr/bin/env bash
# Canonical 100-epoch SepFNO pools, one pool/seed per invocation.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
POOL="${POOL:-5}"
SEED="${SEED:-101}"
G5='L_shape,ellipse_triangle_hole,meshrectangle_triangle_hole,rectangle_triangle_circle_holes,six_petal_flower_circular_hole'
G6="$G5,hourglass"
G7="$G6,crescent_shape_V2"
G9="$G7,sinusoidal_channel,star_shape"
G12='L_shape,crescent_shape_V2,ellipse_triangle_hole,hourglass,meshrectangle_triangle_hole,porous_media_circles_gmsh,rectangle_triangle_circle_holes,sinusoidal_channel,six_petal_flower_circular_hole,star_shape,star_shape_7_heads,triangle_with_inverted_triangle_hole'
case "$POOL" in
  5) TRAIN="$G5";; 6) TRAIN="$G6";; 7) TRAIN="$G7";; 9) TRAIN="$G9";; 12) TRAIN="$G12";;
  *) echo 'POOL must be 5, 6, 7, 9 or 12' >&2; exit 2;;
esac
CK="${CROSSGRAPH_RESULTS_ROOT}/pde/seeded/ckpts_seed_${POOL}g_s${SEED}"
if [[ -d "$CK" ]] && compgen -G "$CK/*.pt" > /dev/null; then
  echo "Checkpoint directory already populated: $CK. Set CROSSGRAPH_RESULTS_ROOT to a fresh output location." >&2
  exit 2
fi
python "$GRAPHSTF_ROOT/scripts/pde/expanded/pde_fno_model.py" \
  --only-model SepFNO --data-dir "$PDE_DATA_ROOT/NSE_data_15g" \
  --train-geos "$TRAIN" --test-geo triangular_with_a_notch_inc \
  --epochs 100 --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3 \
  --t-window 20 --t-start 20 --cheb-order 6 --no-position \
  --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05 \
  --seed "$SEED" --ckpt-dir "$CK" "$@"

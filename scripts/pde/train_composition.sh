#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
MODEL="${MODEL:-SepFNO}"
CONTROL="${CONTROL:-A}"
if [[ "$MODEL" == SepFNO ]]; then
  BASE='L_shape,crescent_shape_V2,ellipse_triangle_hole,hourglass,meshrectangle_triangle_hole,porous_media_circles_gmsh,rectangle_triangle_circle_holes,six_petal_flower_circular_hole,star_shape,triangle_with_inverted_triangle_hole'
  case "$CONTROL" in A) TRAIN="$BASE,star_shape_7_heads";; B) TRAIN="$BASE,sinusoidal_channel";; *) echo 'CONTROL must be A or B' >&2; exit 2;; esac
  ARGS=(--only-model SepFNO --hidden 96 --n-layers 4 --n-spatial 2 --lr 1e-3 --cheb-order 6 --rotation-aug --bf-dropout 0.3 --omega-scale 0.2 --omega-noise 0.05)
  ENTRY=scripts.pde.expanded.pde_fno_model
elif [[ "$MODEL" == Transolver ]]; then
  case "$CONTROL" in hourglass|sinusoidal_channel|star_shape) ;; *) echo 'CONTROL must be hourglass, sinusoidal_channel or star_shape' >&2; exit 2;; esac
  TRAIN="ellipse_triangle_hole,meshrectangle_triangle_hole,rectangle_triangle_circle_holes,six_petal_flower_circular_hole,$CONTROL"
  ARGS=(--hidden 128 --n-layers 5 --n-head 8 --slice-num 32 --lr 3e-5)
  ENTRY=scripts.pde.expanded.transolver_baseline
else echo 'MODEL must be SepFNO or Transolver' >&2; exit 2; fi
python -m "$ENTRY" --data-dir "$PDE_DATA_ROOT/NSE_data_15g" --train-geos "$TRAIN" \
  --test-geo triangular_with_a_notch_inc --epochs 200 --batch-size 4 --t-window 20 --t-start 20 \
  --no-position --ckpt-dir "$CROSSGRAPH_RESULTS_ROOT/pde/composition/${MODEL}_${CONTROL}" "${ARGS[@]}" "$@"

#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
POOL="${POOL:-4}"
LAYERS=5
EXTRA=()
case "$POOL" in
  4) DATA="$PDE_DATA_ROOT/NSE_data_qp";;
  6) DATA="$PDE_DATA_ROOT/NSE_data_qp_all"; EXTRA=(--train-geos circle_two_holes,ellipse_triangle_hole,hexagon_square_hole,meshrectangle_triangle_hole,rectangle_triangle_circle_holes,six_petal_flower_circular_hole);;
  7) DATA="$PDE_DATA_ROOT/NSE_data_qp_all"; EXTRA=(--train-geos circle_two_holes,ellipse_triangle_hole,hexagon_square_hole,meshrectangle_triangle_hole,rect_two_triangles,rectangle_triangle_circle_holes,six_petal_flower_circular_hole);;
  9) DATA="$PDE_DATA_ROOT/NSE_data_10geo_clean";;
  15) DATA="$PDE_DATA_ROOT/NSE_data_15g"; LAYERS=6;;
  *) echo 'POOL must be 4, 6, 7, 9 or 15' >&2; exit 2;;
esac
python -m scripts.pde.expanded.transolver_baseline --data-dir "$DATA" \
  --epochs 200 --batch-size 4 --hidden 128 --n-layers "$LAYERS" --n-head 8 \
  --slice-num 32 --lr 3e-5 --t-window 20 --t-start 20 --no-position \
  --test-geo triangular_with_a_notch_inc \
  --ckpt-dir "$CROSSGRAPH_RESULTS_ROOT/pde/transolver_scaling/${POOL}g" "${EXTRA[@]}" "$@"

#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
cd "$GRAPHSTF_ROOT"
# Original small-pool recipe, NOT the later coauthor 5–15g seeded protocol.
pools=(ellipse_triangle_hole six_petal_flower_circular_hole \
  ellipse_triangle_hole,six_petal_flower_circular_hole \
  ellipse_triangle_hole,meshrectangle_triangle_hole,six_petal_flower_circular_hole \
  ellipse_triangle_hole,meshrectangle_triangle_hole,rectangle_triangle_circle_holes,six_petal_flower_circular_hole)
tags=(1a 1b 2 3 4)
for i in "${!pools[@]}"; do
  bash scripts/pde/train.sh --epochs 200 --train-geos "${pools[$i]}" \
    --ckpt-dir "$CROSSGRAPH_RESULTS_ROOT/pde/scaling/${MODEL:-SepFNO}_${tags[$i]}" "$@"
done

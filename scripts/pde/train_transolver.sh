#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
cd "$GRAPHSTF_ROOT"
# Local no-augmentation recipe. Add explicit augmentation flags for matched-aug runs.
exec python -u -m scripts.pde.four_geometry.transolver_baseline \
  --data-dir "$PDE_DATA_ROOT/NSE_data_qp" --epochs 200 --batch-size 4 \
  --hidden 128 --n-layers 5 --n-head 8 --slice-num 32 --lr 1e-4 \
  --t-window 20 --t-start 20 --no-position \
  --test-geo triangular_with_a_notch_inc \
  --ckpt-dir "$CROSSGRAPH_RESULTS_ROOT/pde/checkpoints/Transolver" "$@"

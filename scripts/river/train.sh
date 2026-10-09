#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
cd "$GRAPHSTF_ROOT"
# FFT/sequential SepGFNO share this trainer and recipe.
exec python -u -m scripts.river.train_trunk_leaf_basin \
  --basin yangtze --d-max 50 --epochs 150 --hidden-dim 64 \
  --n-regimes 5 --smooth-w 25 --trunk-repeat 5 --t0 200 --tw 1200 "$@"

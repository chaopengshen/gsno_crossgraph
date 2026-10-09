#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
cd "$GRAPHSTF_ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python -u -m scripts.river.train_graphsage_gru_basin_batched \
  --basin yangtze --d-max 50 --epochs 150 --lr 5e-4 --t0 200 --tw 1200 \
  --hidden-dim 64 --gnn-layers 1 --n-regimes 5 --trunk-repeat 5 \
  --loss-transform log --eval-every 10 --eval-start-epoch 10 \
  --leaf-batch-max-nodes 4096 --leaf-batch-max-graphs 32 \
  --medium-batch-max-graphs 8 --trunk-batch-max-nodes 4096 \
  --q-logit-cap 20 --q-max 1000000 --skip-nonfinite "$@"

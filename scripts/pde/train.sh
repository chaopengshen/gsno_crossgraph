#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
cd "$GRAPHSTF_ROOT"
# MODEL selects an actual implementation; defaults to the 4g SepFNO recipe.
MODEL="${MODEL:-SepFNO}"
case "$MODEL" in SepFNO|MLP_FNO|GCN_FNO|GraphSAGE_FNO|MeshGraphNet) ;; *) echo "Unknown MODEL=$MODEL" >&2; exit 2;; esac
extra=()
if [[ "$MODEL" == MeshGraphNet ]]; then extra+=(--run-meshgraphnet); fi
exec python -u -m scripts.pde.four_geometry.pde_fno_model \
  --only-model "$MODEL" --data-dir "$PDE_DATA_ROOT/NSE_data_qp" \
  --epochs 300 --batch-size 4 --hidden 96 --n-layers 4 --n-spatial 2 \
  --lr 1e-3 --t-window 20 --t-start 20 --no-global-channel \
  --no-position --cheb-order 6 --rotation-aug --bf-dropout 0.3 \
  --omega-scale 0.2 --omega-noise 0.05 \
  --test-geo triangular_with_a_notch_inc \
  --ckpt-dir "$CROSSGRAPH_RESULTS_ROOT/pde/checkpoints/$MODEL" "${extra[@]}" "$@"

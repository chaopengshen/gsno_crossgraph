#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
CKROOT="${TRANSOLVER_CKPT_ROOT:-$CROSSGRAPH_ARTIFACT_ROOT/pde/transolver_scaling}"
CKPTS=()
for POOL in 4 6 7 9 15; do
  CK="$CKROOT/${POOL}g.pt"
  [[ -f "$CK" ]] || CK="$CKROOT/${POOL}g/Transolver_cross-geo_ep200.pt"
  [[ -f "$CK" ]] || { echo "Missing $CK" >&2; exit 2; }
  CKPTS+=("$CK:${POOL}g")
done
LIST=$(IFS=,; echo "${CKPTS[*]}")
python -m scripts.pde.expanded.eval_multigeo_trans --data-dir "$PDE_DATA_ROOT/NSE_data_newgeom5" \
  --test-geos car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw \
  --ckpts "$LIST" --out "$CROSSGRAPH_RESULTS_ROOT/pde/multigeo_trans_newgeom5.json" "$@"

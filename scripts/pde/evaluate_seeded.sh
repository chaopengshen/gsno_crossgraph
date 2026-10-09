#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
CKROOT="${SEEDED_CKPT_ROOT:-$CROSSGRAPH_ARTIFACT_ROOT/pde/seeded}"
CKPTS=()
for POOL in 5 6 7 9 12; do
  for SEED in 101 202 303; do
    CK="$CKROOT/${POOL}g_s${SEED}.pt"
    [[ -f "$CK" ]] || CK="$CKROOT/ckpts_seed_${POOL}g_s${SEED}/SepFNO_ep100.pt"
    [[ -f "$CK" ]] || { echo "Missing checkpoint: $CK" >&2; exit 2; }
    CKPTS+=("$CK:${POOL}g_s${SEED}")
  done
done
mkdir -p "$CROSSGRAPH_RESULTS_ROOT/pde"
LIST=$(IFS=,; echo "${CKPTS[*]}")
python "$GRAPHSTF_ROOT/scripts/pde/expanded/eval_multigeo.py" \
  --data-dir "$PDE_DATA_ROOT/NSE_data_newgeom5" \
  --test-geos car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw \
  --ckpts "$LIST" --batch-size 2 \
  --out "$CROSSGRAPH_RESULTS_ROOT/pde/multigeo_SEEDCURVE.json" "$@"

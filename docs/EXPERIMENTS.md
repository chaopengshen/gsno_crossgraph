# Experiment entries

Complete [setup](SETUP.md) first. Commands run from the repository root; outputs default to `deliver_data/results/`. [DATA](DATA.md) maps inputs and checkpoints; [PROTOCOLS](PROTOCOLS.md) explains settings and comparison limits.

## 1. River routing

| Purpose | Entry |
|---|---|
| SepGFNO training | `scripts/river/train.sh` |
| Sequential temporal/node-identity ablations | Same launcher with flags below |
| GraphSAGE+GRU training | `scripts/river/train_graphsage.sh` |
| D50 graph extraction | `scripts.river.extract_operational` |
| Full-basin evaluation | `scripts.river.full_basin_yangtze_d50`, `full_basin_operational_d50` |
| Diagnostic metrics | `scripts.river.evaluate_scgsno_supp_metrics`, `evaluate_graphsage_gru_supp_metrics` |
| GraphSAGE basin evaluation | `scripts.river.evaluate_graphsage_gru_basin` |
| Target generation / timing | `scripts.river.reproduce_dmc_icds`, `measure_one_epoch_training_timing` |

```bash
bash scripts/river/train.sh
bash scripts/river/train.sh --temporal-solver sequential
bash scripts/river/train.sh --node-embed 50859 --tag nodeembed
bash scripts/river/train_graphsage.sh
python -m scripts.river.full_basin_yangtze_d50
python -m scripts.river.full_basin_operational_d50
python -m scripts.river.evaluate_scgsno_supp_metrics --mode trained
python -m scripts.river.evaluate_scgsno_supp_metrics --mode random
python -m scripts.river.evaluate_graphsage_gru_basin
python -m scripts.river.evaluate_graphsage_gru_supp_metrics
```

Evaluators accept explicit checkpoints/results directories. After changing a checkpoint, use a fresh results directory or `--force-inference` where available. Extraction (`--basin yangtze|mississippi --d-max 50`) writes partitions into the input tree; use a writable copy when regenerating it.

## 2. PDE prediction

### Four-geometry baseline comparison

```bash
bash scripts/pde/train.sh
MODEL=MLP_FNO bash scripts/pde/train.sh --epochs 200
MODEL=GCN_FNO bash scripts/pde/train.sh --epochs 200
MODEL=GraphSAGE_FNO bash scripts/pde/train.sh --epochs 200
MODEL=MeshGraphNet bash scripts/pde/train.sh --epochs 200
bash scripts/pde/train_transolver.sh
python -m scripts.pde.evaluate_heldout
```

Training writes under `results/pde/checkpoints/`. To evaluate new checkpoints, pass `--ckpt-dir "$CROSSGRAPH_RESULTS_ROOT/pde/checkpoints"`; `--models SepFNO` selects a single model. `scripts/pde/scaling_small.sh` implements the separate one-to-four-geometry protocol.

### Expanded scaling

```bash
POOL=5 SEED=101 bash scripts/pde/scaling_seeded.sh
bash scripts/pde/evaluate_seeded.sh
POOL=4 bash scripts/pde/train_transolver_scaling.sh
bash scripts/pde/evaluate_transolver_scaling.sh
```

Repeat SepFNO training for pools **5/6/7/9/12**, seeds **101/202/303**; repeat SepTransolver for pools **4/6/7/9/15**. Evaluators default to delivered reference checkpoints. For newly trained checkpoints, set `SEEDED_CKPT_ROOT="$CROSSGRAPH_RESULTS_ROOT/pde/seeded"` or `TRANSOLVER_CKPT_ROOT="$CROSSGRAPH_RESULTS_ROOT/pde/transolver_scaling"`.

### Composition, oracle and solver

```bash
MODEL=SepFNO CONTROL=A bash scripts/pde/train_composition.sh
MODEL=SepFNO CONTROL=B bash scripts/pde/train_composition.sh
MODEL=Transolver CONTROL=hourglass bash scripts/pde/train_composition.sh
python -m scripts.pde.expanded.run_oracle_gc --data-dir "$PDE_DATA_ROOT/NSE_data_qp" --hidden 96 --cheb-order 6 --epochs 200
```

Transolver controls also accept `sinusoidal_channel` and `star_shape`. Evaluate a retained composition checkpoint using the same five held-out targets:

```bash
python -m scripts.pde.expanded.eval_multigeo \
  --data-dir "$PDE_DATA_ROOT/NSE_data_newgeom5" \
  --test-geos car_with_semicircular_wheel_arches,cup_shape,square_spiral_bar,stylized_pistol_geometry,toothed_saw \
  --ckpts "$CROSSGRAPH_ARTIFACT_ROOT/pde/composition/SepFNO_11gA.pt:11gA" \
  --out "$CROSSGRAPH_RESULTS_ROOT/pde/composition_A.json"
```

Use `scripts.pde.expanded.eval_multigeo_trans` for Transolver checkpoints. The corresponding reference weights are in `artifacts/pde/composition/`. The four-geometry oracle is `scripts.pde.four_geometry.run_oracle_only`; the Transolver oracle is `scripts.pde.expanded.transolver_baseline_oracle`.

For input regeneration, `scripts.pde.expanded.generate_nse_data --geo-dir ... --out-dir ...` takes mesh NPZs; `make_extra_geometries` generates meshes. Optional solver dependencies are listed in SETUP.

## 3. Cylinder flow

The standard and stretched inputs share their respective delivered normalization statistics.

```bash
python -m scripts.schmocker.zsh_simple \
  --ckpt "$CROSSGRAPH_ARTIFACT_ROOT/schmocker/sepfno.pt" \
  --data-dir "$PDE_DATA_ROOT/Schmocker_std_global" \
  --task-min 0 --task-max 40 \
  --out "$CROSSGRAPH_RESULTS_ROOT/schmocker/sepfno_standard.json"
```

For SepTransolver, use `--model-class Transolver` and `artifacts/schmocker/septransolver.pt`. For stretched geometry, use `Schmocker_str_global`. `zero_shot_eval` and `zero_shot_eval_window` provide alternative rollout/window protocols; use their `--help` and keep these metrics separate from single-window RMSE.

Conversion uses `convert_schm_global <task-root> <output-root> <training-task-cutoff> [channel]`; `convert_schm_apply` reuses existing normalization statistics. Native aggregate construction uses `merge_for_training <dataset-name> <output-directory> <train-count> <test-count>`. Put outputs under the bundle's `results/`. Native MGN requires the external repository described in SETUP and has unresolved split/convergence limits.

## 4. Traffic and citation

```bash
python -m scripts.traffic.traffic_v2 --variant best
python -m scripts.traffic.traffic_transfer --help
python -m scripts.traffic.traffic_separation --help
python -m scripts.traffic.traffic_tune --help
python -m scripts.citation.citation_separation --data-dir /path/to/citation --n-runs 5
```

Traffic defaults to the delivered METR-LA splits, sensor adjacency and PEMS-BAY NPZ. `traffic_tune_best`, `citation_tune` and `citation_tune_best` provide additional sweeps. Citation requires `dblpv7.mat`, `acmv9.mat` and `citationv1.mat` outside this bundle.

## 5. Tables and figures

| Output | Entry |
|---|---|
| River metrics table | `scripts.analysis.summarize_river` |
| PDE held-out table | `scripts.analysis.summarize_pde <evaluation.csv>` |
| Seeded scaling table | `scripts.analysis.summarize_seeded_scaling <evaluation.json>` |
| River transfer maps | `scripts.figures.plot_river_transfer` |
| PDE predicted fields | `scripts.figures.plot_pde_predictions` |
| Final reported scaling panel | `scripts.figures.plot_scaling` |
| Timing panel | `scripts.figures.plot_training_timing <timing.json>` |
| NSE verification/gallery panels | `scripts.pde.expanded.plot_nse_figs` |
| Boundary-error panel | `scripts.pde.expanded.plot_boundary_error` |

```bash
python -m scripts.analysis.summarize_seeded_scaling \
  "$CROSSGRAPH_ARTIFACT_ROOT/pde/reported/multigeo_SEEDCURVE.json"
python -m scripts.figures.plot_scaling
python -m scripts.pde.expanded.plot_nse_figs
```

Tables and figures are written to the bundle's `results/` tree. Boundary analysis entries are `scripts.pde.expanded.boundary_error_analysis` and `bnd_trans`; the latter takes a Transolver checkpoint as its first argument. Reported scaling/boundary renderers do not regenerate their underlying training runs.

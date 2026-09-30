# Transferable, Time-Parallel Graph Dynamics via Space-Time Factorization

Code for the NeurIPS 2026 paper (Yang, Shen, Behroozi). Graph-independent learned
temporal operators + parameter-free spatial mixers, evaluated across four domains.

## Layout

| dir | domain | model |
|---|---|---|
| `river/` | river routing (MERIT, Mississippi / Yangtze) | SepGFNO (FFT-IIR) — `river/lib/` is the library |
| `pde/` | Navier–Stokes cross-geometry | SepFNO, SepTransolver, baselines |
| `schmocker/` | Schmöcker 2024 cylinder flow vs MeshGraphNets (high-Re limitation) | SepFNO, MGN |
| `traffic/` | METR-LA → PEMS-BAY | SepGRU |
| `citation/` | GDABench ArnetMiner | appendix |

## Data and environment (ICDS)

Everything lives under one shared root, readable by `cxs1024_collab`:

    P=/storage/group/cxs1024/default/pde_crossgraph

| what | path |
|---|---|
| NS geometries / data | `$P/GEO_files*`, `$P/NSE_data_*` (scaling pool: `NSE_data_15g`; held-out: `NSE_data_newgeom5`) |
| PDE checkpoints | `$P/ckpts_*` (159 dirs) |
| PDE results | `$P/multigeo_*.json` |
| river | `$P/river_data/{data/dmc, river_GSNO/data, river_GSNO/missi_data, missi_river, merit_flowline}` |
| traffic | `$P/traffic_data/{METR-LA, pems-bay, sensor_graph}` |
| Schmöcker | `$P/schmocker_bench` → symlink to `/storage/group/cxs1024/default/schmocker_bench` |
| PDE NSE solver data | `/storage/group/cxs1024/default/shared/Graph_solvers` |
| **citation** | **not on ICDS** — see below |

Environment (Python 3.10, torch 2.7.1+cu118) — every job script activates it:

    source activate $P/conda_env/pde_env        # spec: $P/conda_env/pde_env.yml

Job scripts use `--partition=mgc-mri --account=cxs1024_mri`.

## Reproducing the headline PDE result: cross-geometry scaling

**Canonical** — 5 pool sizes x 3 seeds, identical 100-epoch schedule, zero-shot on 5 unseen geometries:

    cd $P
    sbatch run_seeds.sh          # 5g and 12g, seeds 101/202/303
    sbatch run_seeds_67g.sh      # 6g, 7g
    sbatch run_seeds_9g.sh       # 9g
    sbatch run_eval_seedcurve.sh # -> multigeo_SEEDCURVE.json   (uses pde/eval_multigeo.py)

Expected (relative vorticity L2, mean of 3 seeds):

| train geoms | car | cup | spiral | pistol | saw | mean | seed sd |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5  | 0.0652 | 0.1109 | 0.1668 | 0.0563 | 0.0623 | 0.0923 | 0.0037 |
| 6  | 0.0717 | 0.1147 | 0.1759 | 0.0614 | 0.0675 | 0.0982 | 0.0065 |
| 7  | 0.0591 | 0.1073 | 0.1544 | 0.0511 | 0.0549 | 0.0854 | 0.0068 |
| 9  | 0.0426 | 0.0997 | 0.1177 | 0.0394 | 0.0360 | 0.0671 | 0.0014 |
| 12 | 0.0431 | 0.0969 | 0.1176 | 0.0379 | 0.0359 | 0.0663 | 0.0005 |

**Superseded — do not use for the paper:** `run_5g_ep200_seeds.sh`, `run_seeds_5g_ep200.sh`,
`multigeo_UNIFORM_ep200.json`, `multigeo_fseries.json`. These mix training schedules
(see pitfall 1) and single-seed runs, and produced an ordering that did not replicate.

Checkpoints for the canonical table: `$P/ckpts_seed_{5,6,7,9,12}g_s{101,202,303}/SepFNO_ep100.pt`.

## Other domains

- **Schmöcker / MGN** — `schmocker/zsh_simple.py` (SepFNO/Transolver eval), MGN under
  `$P/schmocker_bench/modulus/cylinder_flow_mgn/`. Per-task Re and RMSE:
  `$P/schmocker_bench/results/re_vs_rmse.json` (Re in [9.6, 235.3]). SepFNO beats MGN
  ~2x for Re < 47 and loses at Re >= 100 (phase drift of the single-shot temporal window).
- **River** — library `river/lib/` (`config.py` holds all data paths); cross-basin
  transfer `river/scripts/experiment_cross_basin.py`; dMC ground truth
  `river/scripts/reproduce_dmc_icds.py` (reproduces dMC to R^2 = 1.0).
- **Traffic** — `traffic/traffic_v2.py` (models, ablations, oracle), `traffic_transfer.py`
  (cross-city). Pass data explicitly:
  `--la-data-dir $P/traffic_data/METR-LA --bay-npz $P/traffic_data/pems-bay/preprocessed.npz`
- **Citation** — `citation/citation_separation.py --data-dir <dir>` expects GDABench
  ArnetMiner `{name}.mat` files. **Not on ICDS**: originals are on smallLinux at
  `/mnt/sdb/cxs1024/gdabench/citation/`; also obtainable from the GDABench release.

## Pitfalls (each of these cost us a rerun)

1. **LR schedule is tied to `--epochs`.** `CosineAnnealingLR(T_max=args.epochs)`: a 300-epoch
   run read at epoch 200 is still at ~25% LR and is *not* comparable to a 200-epoch run.
   Resuming under a different `--epochs` restores the old `T_max` and restarts the cosine cycle.
   Compare checkpoints only from runs with identical `--epochs`.
2. **`--train-geos` takes names, never indices.** Numeric values match nothing, resolve to an
   empty list, and the model "trains" on nothing while still writing checkpoints. Always check
   that the log line `Train: [...]` is non-empty.
3. **Resume picks up whatever is in the ckpt dir.** `rm -rf` the ckpt dir before relaunching an
   aborted run, and check the `Resumed from` log line.
4. **`--no-position`** gives `n_node_feat=6`; omitting it gives 8. Mixing them silently breaks
   comparability. `pde/eval_multigeo.py` infers the config from the checkpoint and loads strictly.
5. **SLURM `--export` splits on commas**, so `--export=TRAIN=a,b,c` passes only `a`.
   Hardcode geometry lists inside the job script.
6. **Line endings.** `.gitattributes` forces LF; a CRLF job script fails at the shebang on ICDS.

## History

The first commit is the code exactly as run, with original per-user ICDS paths (provenance).
The second relocates all paths to the shared root above.

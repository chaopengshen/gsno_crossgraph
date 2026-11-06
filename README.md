# Transferable, Time-Parallel Graph Dynamics via Space-Time Factorization

How can a model learn dynamics on one graph and predict on another with different nodes and connectivity?
This study introduces **space-time factorization**: shared, graph-independent local temporal operators coupled to spatial mixers whose learned parameters do not encode graph identity.
The study identifies and control three sources of information leakage—graph-specific weights, identity features, and graph-correlated training distributions—and demonstrate zero-shot transfer across river networks, irregular PDE meshes, and traffic graphs.
The framework supports both fixed graph operators and learned state attention; non-recurrent temporal solvers also enable time-parallel computation. Cross-geometry experiments further show how prediction improves as training geometries become more numerous and relevant to the target.

**Accepted at NeurIPS 2026.** [Paper on OpenReview](https://neurips.cc/virtual/2026/loc/atlanta/poster/149253)

**Wencong Yang, Chaopeng Shen, and Abdolmehdi Behroozi**<br>
Department of Civil and Environmental Engineering, Penn State University

![Space-time factorization separates shared local temporal operators from spatial mixing, controls three information leaks, and enables cross-graph transfer and time-parallel computation.](docs/method_schematic.png)

*The model reuses learned weights on unseen graphs; non-recurrent implementations compute an output time window in one forward pass.*

## Highlights

| Domain | Transfer setting | Main result |
|---|---|---|
| River flood routing | Yangtze → Mississippi | A 27K-parameter SepGFNO achieves median NSE **0.998** on the boundary-conditioned operational evaluation and trains **5.5× faster** than stabilized GraphSAGE+GRU in a controlled one-epoch workload. |
| Navier–Stokes prediction | Training meshes → five unseen geometries | Three-seed SepFNO mean relative vorticity error falls by about **28%** from 5 to 12 training geometries; SepTransolver shows a complementary trend with a different spatial mixer. |
| Traffic forecasting | METR-LA → PEMS-BAY | SepGRU-v2 with dropout achieves **2.13 MAE** at the 30-minute horizon, within **12.9%** of a target-city-trained oracle. |

## Models

- **SepGFNO:** river routing with learned local Muskingum–Cunge coefficients, an FFT-IIR temporal solver, and fixed upstream propagation. [Model](scripts/river/models/scgsno_model.py); [sequential temporal ablation](scripts/river/models/sep_gfno_sequential_model.py).
- **SepFNO:** cross-geometry PDE prediction with temporal Fourier layers and Chebyshev spatial mixing. [Expanded model](scripts/pde/expanded/pde_fno_model.py); [four-geometry model](scripts/pde/four_geometry/pde_fno_model.py).
- **SepTransolver:** windowed PDE prediction with graph-independent Physics-Attention. [Model](scripts/pde/expanded/transolver_baseline.py).
- **SepGRU:** cross-city traffic transfer with a shared node-wise GRU and feature-conditioned fixed multi-hop diffusion. [Model and experiments](scripts/traffic/traffic_v2.py). Its temporal processor is recurrent.

## Getting started

Use Python 3.12 and an NVIDIA GPU. Install the core dependencies from [requirements.txt](requirements.txt) in a dedicated environment. See [setup](docs/SETUP.md) for CUDA installation options, optional data-generation dependencies, and the external native MeshGraphNet baseline.

Inputs, reference checkpoints, and reference results are distributed separately in the `deliver_data` bundle. Point `CROSSGRAPH_DATA_ROOT` to your copy (the default is `deliver_data/` inside the repository root); [data documentation](docs/DATA.md) describes its contents and checksum manifest.

Run from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
export CROSSGRAPH_DATA_ROOT=/path/to/deliver_data
source env.sh
export CUDA_VISIBLE_DEVICES=0

# Inspect a training entry point without starting a run.
python -m scripts.traffic.traffic_v2 --help
```

New outputs default to `$CROSSGRAPH_DATA_ROOT/results/`. Set `CROSSGRAPH_RESULTS_ROOT` before sourcing `env.sh` to choose another output directory.

## Running experiments

After configuring the environment and data paths, choose a domain:

```bash
# River: train SepGFNO on Yangtze, then evaluate Mississippi transfer.
bash scripts/river/train.sh
python -m scripts.river.full_basin_operational_d50

# PDE: train the four-geometry SepFNO model.
bash scripts/pde/train.sh

# PDE: one run in the expanded geometry-scaling study.
POOL=5 SEED=101 bash scripts/pde/scaling_seeded.sh

# Traffic: run the best SepGRU-v2 variant.
python -m scripts.traffic.traffic_v2 --variant best
```

Evaluators generally default to supplied reference checkpoints. To evaluate newly trained models, select their checkpoint and results paths as described in [experiment instructions](docs/EXPERIMENTS.md). That guide also covers baseline comparisons, seeded scaling, composition controls, cylinder-flow transfer, and paper figures.

## Layout

```text
scripts/
  common/       shared paths and output helpers
  river/        routing models, graph processing, training and evaluation
  pde/          four-geometry and expanded protocols, training and evaluation
  schmocker/    cylinder-flow conversion and evaluation
  traffic/      cross-city models and parameter sweeps
  citation/     citation-network transfer
  analysis/     metric tables
  figures/      figure rendering
docs/           setup, experiment entries, data and protocol notes
env.sh          configurable data and output paths
```

Large inputs, checkpoints, reference results, and generated experiment outputs live in the separate `deliver_data` bundle. The manuscript and the README's overview figure are included here.

## Documentation

1. [Setup](docs/SETUP.md): environment, paths and external dependencies.
2. [Experiments](docs/EXPERIMENTS.md): training, evaluation and figure entries.
3. [Data](docs/DATA.md): bundle contents and checksum inventory.
4. [Protocols](docs/PROTOCOLS.md): experimental settings and interpretation limits.

## Citation

```bibtex
@inproceedings{yang2026transferable,
  title={Transferable, Time-Parallel Graph Dynamics via Space-Time Factorization},
  author={Yang, Wencong and Shen, Chaopeng and Behroozi, Abdolmehdi},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=rjusfdj0um}
}
```

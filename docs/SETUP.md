# Setup

## Environment and paths

Use Python 3.12 and an NVIDIA GPU for training and GPU evaluation. [requirements.txt](../requirements.txt) pins the core dependencies to the versions installed in the reference development environment: PyTorch, NumPy, SciPy, pandas, matplotlib, einops, shapely, and pyarrow.

Run commands from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Reference CUDA 12.6 build; select another build if needed for your driver.
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
export CROSSGRAPH_DATA_ROOT=/path/to/deliver_data
source env.sh
export CUDA_VISIBLE_DEVICES=0
```

Point `CROSSGRAPH_DATA_ROOT` to the downloaded bundle before sourcing `env.sh`; otherwise it defaults to `deliver_data/` inside the repository root. Python entry points use the same default. Inputs and reference checkpoints are read from the bundle; newly generated checkpoints, metrics, tables and figures default to `deliver_data/results/`.

| Variable | Default relative to the bundle |
|---|---|
| `RIVER_DATA_ROOT` | `river/` |
| `PDE_DATA_ROOT` | `pde/` |
| `CROSSGRAPH_ARTIFACT_ROOT` | `artifacts/` |
| `MERIT_FLOWLINE_ROOT` | `maps/flowline/` |
| `CROSSGRAPH_RESULTS_ROOT` | `results/` |

The bundle must be writable for training and plotting. Use a fresh `CROSSGRAPH_RESULTS_ROOT` when changing a checkpoint or repeating a run. Domain launchers accept extra command-line arguments; Python entry points expose `--help`.

## Optional input generation

Navier–Stokes input generation requires `torchdiffeq`; the geometry generator imports `meshpy.triangle`, provided by `meshpy`. Install these only when regenerating inputs:

```bash
python -m pip install torchdiffeq meshpy
```

## External native MeshGraphNet baseline

The cylinder benchmark's native MeshGraphNet application is external: [Schmöcker's modified Modulus repository](https://github.com/codebro634/modulus), also identified by [Zenodo DOI 10.5281/zenodo.11504394](https://doi.org/10.5281/zenodo.11504394). Obtain that repository separately and follow its environment instructions, including DGL and its modified Modulus library. This dependency is for native MGN comparisons; our cylinder SepFNO/SepTransolver evaluators use only code in `scripts/`.

```bash
git clone https://github.com/codebro634/modulus.git /path/to/schmocker_modulus
export SCHMOCKER_MGN_ROOT=/path/to/schmocker_modulus
export PYTHONPATH="$SCHMOCKER_MGN_ROOT:$PYTHONPATH"
```

The supplied reference native checkpoint is `artifacts/schmocker/native_mgn/checkpoint.0.20.pt`. The external application's entry point is `cylinder_flow_mgn/main.py`; use its `--load_name`, `--ckp`, `--data_dir`, `--num_inf_samples` and `--num_inf_time_steps` options. Keep its working/checkpoint/output directories inside `deliver_data/results/schmocker/native_mgn/`.

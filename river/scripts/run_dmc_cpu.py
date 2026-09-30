#!/usr/bin/env python
"""
Run original dMC code on CPU using the local 88-reach dataset.

The cupy_solver has a built-in CPU fallback (scipy spsolve_triangular)
when device=None or CuPy is unavailable. So we just set device='cpu'.

Run from: G:/Work/Claude/River_Transport/travel/project/dmc_travel
  python /g/Work/Claude/river_GSNO/scripts/run_dmc_cpu.py
"""

import sys
import numpy as np
import torch
from pathlib import Path
from omegaconf import OmegaConf
from types import SimpleNamespace

DMC_PATH = Path('/g/Work/Claude/River_Transport/travel/project/dmc_travel')
sys.path.insert(0, str(DMC_PATH))

from dMC.conf.config import Config
from dMC.neural_networks.kan import KANNetwork
from dMC.neural_networks.multimodal import Multimodal
from dMC.physics_models.dMC import dMC as dMC_original
import hydra
import xarray as xr

print("="*70)
print("Running ORIGINAL dMC on CPU — 88-reach local dataset")
print("="*70)

# ── 1. Config ─────────────────────────────────────────────────────────────────
print("\n1. Loading config...")
conf_dir = str(DMC_PATH / 'dMC/conf')
with hydra.initialize_config_dir(version_base="1.3", config_dir=conf_dir):
    config = hydra.compose(config_name="config")
config_dict = OmegaConf.to_object(config)
config_dict["local_rank"] = 0
config_dict["world_size"] = 1
config_dict["device"] = ["cpu"]       # ← CPU instead of GPU
cfg = Config(**config_dict)
cfg.params.use_cupy_solver = True     # cupy_solver has CPU fallback, so this is fine

dt = cfg.params.physics_variables.t   # 3600 s
x  = cfg.params.physics_variables.x   # 0.3
print(f"   dt={dt}s, x_storage={x}")

# ── 2. Load data ──────────────────────────────────────────────────────────────
print("\n2. Loading 88-reach dataset...")
data_path = DMC_PATH / 'notebooks/data_folder'

streamflow_np     = np.load(data_path / 'streamflow.npy')
transfer_np       = np.load(data_path / 'transfer_matrix.npy')
conn_pt           = torch.load(data_path / 'connectivity_matrix.pt', map_location='cpu')
spatial_attrs_pt  = torch.load(data_path / 'spatial_attributes.pt', map_location='cpu')
gage_info         = torch.load(data_path / 'gage_information.pt', weights_only=False, map_location='cpu')
gages_nc          = xr.open_dataarray(data_path / 'gages.nc')
norm_leakance     = torch.load(data_path / 'normalized_leakance_attributes.pt', map_location='cpu')
norm_spatial      = torch.load(data_path / 'normalized_spatial_attributes.pt', map_location='cpu')

print(f"   streamflow: {streamflow_np.shape}")
print(f"   transfer_matrix: {transfer_np.shape}")
print(f"   connectivity: {conn_pt.shape}")

# Compute q_prime (T, m)
streamflow_ts = torch.tensor(streamflow_np)
transfer_ts   = torch.tensor(transfer_np, dtype=torch.float64)
q_prime = streamflow_ts @ transfer_ts
print(f"   q_prime: {q_prime.shape}, range=[{q_prime.min():.4f}, {q_prime.max():.4f}]")

# ── 3. Build hydrofabric ───────────────────────────────────────────────────────
print("\n3. Building hydrofabric...")
hydrofabric = SimpleNamespace()
hydrofabric.observations = SimpleNamespace()
hydrofabric.network      = SimpleNamespace()

hydrofabric.observations.gage_id          = gages_nc
hydrofabric.network.gage_information      = gage_info
hydrofabric.network.matrix                = conn_pt
hydrofabric.spatial_attributes            = spatial_attrs_pt
hydrofabric.normalized_spatial_attributes = norm_spatial
hydrofabric.normalized_leakance_attributes = norm_leakance

# ── 4. Load model ─────────────────────────────────────────────────────────────
print("\n4. Loading trained model...")
networks = {
    "leakance": KANNetwork(cfg=cfg.leakance_mlp, device='cpu'),
    "spatial":  KANNetwork(cfg=cfg.spatial_mlp,  device='cpu'),
}
multimodal = Multimodal(**networks)
ckpt_path  = DMC_PATH / 'dMCv1.1.0-train_gages_global_v3.1-merit_global_v5.0_leak_spatial_epoch_5_mb_0.pt'
state      = torch.load(ckpt_path, map_location='cpu')
multimodal.load_state_dict(state["model_state_dict"])
multimodal.eval()
print(f"   Loaded: {ckpt_path.name}")

# ── 5. Run neural network ──────────────────────────────────────────────────────
print("\n5. Running neural network...")
with torch.no_grad():
    nn_out = multimodal(
        leakance_inputs=norm_leakance,
        spatial_inputs=norm_spatial,
    )
print(f"   nn_out keys: {list(nn_out.keys())}")

# ── 6. Run original dMC on CPU ────────────────────────────────────────────────
print("\n6. Running original dMC on CPU...")
dmc = dMC_original(cfg=cfg)
dmc.device_num = 'cpu'   # override device

dmc_output = dmc(
    hydrofabric=hydrofabric,
    leakance_parameters=nn_out["leakance"],
    spatial_parameters=nn_out["spatial"],
    streamflow=q_prime,
)

# ── 7. Results ────────────────────────────────────────────────────────────────
print("\n7. Results:")
runoff = dmc_output['runoff'].detach().cpu().numpy()
q_prime_out = dmc_output['q_prime'].detach().cpu().numpy()
print(f"   runoff shape: {runoff.shape}  (gage locations)")
print(f"   q_prime shape: {q_prime_out.shape}")
print(f"   runoff[0, :] = {runoff[0, :]}")     # outlet timeseries for gage 0
print(f"   runoff[0, :20] first 20 steps:")
print(f"   {runoff[0, :20]}")

# Save
out_path = Path('/g/Work/Claude/river_GSNO/data')
np.save(out_path / 'dmc_runoff_88reach.npy', runoff)
np.save(out_path / 'dmc_qprime_88reach.npy', q_prime_out)
print(f"\n   Saved dmc_runoff_88reach.npy  {runoff.shape}")
print(f"   Saved dmc_qprime_88reach.npy  {q_prime_out.shape}")
print("\nDone!")

# -*- coding: utf-8 -*-
"""
Extract learned parameters from trained dMC model

Loads the checkpoint and extracts:
- Spatial parameters: n, q_spatial, p_spatial
- Leakance parameters: K_D, d_gw, leakance_factor
"""

import torch
import numpy as np
import sys
from pathlib import Path

# Add dMC to path
dmc_path = Path("G:/Work/Claude/River_Transport/travel/project/dmc_travel")
sys.path.insert(0, str(dmc_path))

from dMC.neural_networks.kan import KANNetwork
from dMC.neural_networks.multimodal import Multimodal
from dMC.physics_models import denormalize

print("="*70)
print("EXTRACTING LEARNED PARAMETERS FROM dMC CHECKPOINT")
print("="*70)

# 1. Load checkpoint
checkpoint_path = Path("G:/Work/Claude/River_Transport/travel/project/dMCv1.1.0-train_gages_global_v3.1-merit_global_v5.0_leak_spatial_epoch_5_mb_0.pt")
print(f"\n1. Loading checkpoint: {checkpoint_path.name}")

state = torch.load(checkpoint_path, map_location='cpu')
print(f"   Keys in checkpoint: {list(state.keys())}")

# 2. Load spatial attributes
data_dir = Path("G:/Work/Claude/River_Transport/travel/project/dmc_travel/notebooks/data_folder")
spatial_attributes = torch.load(data_dir / "spatial_attributes.pt")
print(f"\n2. Loaded spatial attributes: {spatial_attributes.shape}")

# 3. Load normalized attributes (inputs to neural networks)
normalized_spatial = torch.load(data_dir / "normalized_spatial_attributes.pt")
normalized_leakance = torch.load(data_dir / "normalized_leakance_attributes.pt")
print(f"   Normalized spatial: {normalized_spatial.shape}")
print(f"   Normalized leakance: {normalized_leakance.shape}")

# 4. Create neural network (need config for initialization)
print("\n3. Attempting to extract parameters from state dict...")

# Check what's in the state dict
model_state = state["model_state_dict"]
print(f"   Model state dict keys: {list(model_state.keys())[:10]}...")

# Look for parameter bounds (needed for denormalization)
if "parameter_bounds" in state:
    bounds = state["parameter_bounds"]
    print(f"\n4. Parameter bounds found!")
    print(f"   Bounds keys: {list(bounds.keys())}")
else:
    print("\n4. No parameter bounds in checkpoint, using defaults...")
    # Default bounds from typical dMC config
    bounds = {
        'n': {'min': 0.01, 'max': 0.1},
        'q_spatial': {'min': 0.0, 'max': 1.0},
        'p_spatial': {'min': 1.0, 'max': 10.0},
        'K_D': {'min': 0.0, 'max': 1.0},
        'd_gw': {'min': -10.0, 'max': 10.0},
        'leakance_factor': {'min': 0.0, 'max': 1.0}
    }

# 5. Try to get mean parameter values from the model
print("\n5. Extracting parameter statistics...")

# Check if we can find any parameter tensors
for key, value in model_state.items():
    if 'weight' in key or 'bias' in key:
        print(f"   {key}: shape {value.shape}, mean={value.mean().item():.4f}")
        if len(list(model_state.keys())) > 20:
            break

print("\n6. Saving spatial attributes for reference...")
np.save("spatial_attributes_raw.npy", spatial_attributes.numpy())
print("   Saved to spatial_attributes_raw.npy")

# 7. Get raw attribute ranges
print("\n7. Spatial attribute ranges:")
for i, name in enumerate(['length', 'length_direct', 'sinuosity', 'slope',
                          'stream_drop', 'aridity', 'log_uparea']):
    vals = spatial_attributes[:, i]
    print(f"   {name:15s}: [{vals.min():.4f}, {vals.max():.4f}]")

print("\n" + "="*70)
print("NEXT STEP: Need to run the neural networks to get actual parameters")
print("This requires:")
print("  1. Properly initialized KANNetwork with config")
print("  2. Loading the state dict into the networks")
print("  3. Running forward pass with normalized attributes")
print("="*70)

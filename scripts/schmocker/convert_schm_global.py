"""Convert Schmöcker .npy → SepFNO .pt with GLOBAL z-score normalization.

Two-pass:
  Pass 1: compute global mean/std of velocity_x across train tasks (all timesteps, all nodes)
  Pass 2: write each task's .pt with (vx_raw - mean) / std as 'omega_history'
Saves stats.json so eval can denormalize.

Usage: python convert_schm_global.py <task_root> <out_root> <train_max_idx> [chan]
  e.g. python convert_schm_global.py .../standard_cylinder Schmocker_std 280 0
"""
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import os, sys, glob, json
import numpy as np
import torch

src_root = sys.argv[1]
out_root = sys.argv[2]
train_max = int(sys.argv[3])  # tasks with index < this are 'train' for stats
chan = int(sys.argv[4]) if len(sys.argv) > 4 else 0

os.makedirs(out_root, exist_ok=True)
all_dirs = sorted(glob.glob(os.path.join(src_root, 'task_*')),
                   key=lambda p: int(os.path.basename(p).split('_')[1]))
done = [(d, int(os.path.basename(d).split('_')[1])) for d in all_dirs
        if os.path.isfile(os.path.join(d, 'simdata_rest.npy'))]
print(f'found {len(done)} tasks; train_max={train_max}, chan={chan}', flush=True)

# Pass 1: stats
print('PASS 1: computing global mean/std across train tasks...', flush=True)
sum_x = 0.0; sum_x2 = 0.0; n = 0
for d, idx in done:
    if idx >= train_max: continue
    sim = np.load(os.path.join(d, 'simdata_rest.npy'), allow_pickle=True)[0]
    v = sim['velocity'][:, :, chan].astype(np.float64)  # (T, N)
    sum_x += v.sum()
    sum_x2 += (v*v).sum()
    n += v.size
mean = sum_x / n
var = sum_x2 / n - mean*mean
std = max(float(np.sqrt(max(var, 0))), 1e-6)
print(f'global mean={mean:.6f} std={std:.6f} (over {n} samples)', flush=True)

with open(os.path.join(out_root, 'norm_stats.json'), 'w') as f:
    json.dump({'mean': mean, 'std': std, 'channel': chan, 'train_max': train_max}, f)

# Pass 2: convert all
print('PASS 2: converting all tasks with global normalization...', flush=True)
for d, idx in done:
    out_pt = os.path.join(out_root, f'nse_task_{idx}.pt')
    sim = np.load(os.path.join(d, 'simdata_rest.npy'), allow_pickle=True)[0]
    v = sim['velocity'][:, :, chan]            # (T, N)
    cells = sim['cells']                       # (T, M, 3)
    mesh_pos = sim['mesh_pos']                 # (T, N, 2)
    omega = ((torch.from_numpy(v).float() - mean) / std).permute(1, 0).unsqueeze(0)  # (1, N, T)
    vertices = torch.from_numpy(mesh_pos[0]).float()
    triangles = torch.from_numpy(cells[0]).long()
    pos = vertices.unsqueeze(0)
    meta = {'geometry': f'task_{idx}', 'n_sample': 1, 'n_nodes': int(omega.shape[1]),
            'n_timesteps': int(omega.shape[2]), 'global_mean': float(mean),
            'global_std': float(std), 'channel': ['vx','vy'][chan],
            'is_train': idx < train_max}
    torch.save({'pos': pos, 'omega_history': omega, 'vertices': vertices,
                'triangles': triangles, 'metadata': meta}, out_pt)
print(f'CONV_OK {len(done)} files written')

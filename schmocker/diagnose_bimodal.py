"""Diagnose why SepFNO is bimodal: compare best vs worst tasks."""
import json, os, sys, math
import numpy as np
import torch

PDE = '/storage/group/cxs1024/default/cxs1024/pde_crossgraph'
SCRIPTS = '/storage/group/cxs1024/default/cxs1024/schmocker_bench/scripts'
sys.path.insert(0, PDE)
sys.path.insert(0, SCRIPTS)

from zero_shot_eval import build_task_geom, build_sepfno_from_state, sepfno_forward

# Load nopos eval result
d = json.load(open('/storage/group/cxs1024/default/cxs1024/schmocker_bench/results/zsh_sepfno_nopos_ep30_std0_39.json'))
sorted_tasks = sorted(d['per_task'].items(), key=lambda x: x[1])

# Pick best 3 (skip the trivial near-zero ones if same RMSE) and worst 3
best = sorted_tasks[:3]   # smallest RMSE
worst = sorted_tasks[-3:] # largest RMSE
print('=== BEST 3 ===')
for t, v in best: print(f'  task_{t}: {v*1e3:7.2f} x1e-3')
print('=== WORST 3 ===')
for t, v in worst: print(f'  task_{t}: {v*1e3:7.2f} x1e-3')

# Stats per task
def task_stats(idx, label):
    pt = f'/storage/group/cxs1024/default/cxs1024/pde_crossgraph/Schmocker_std_global/nse_task_{idx}.pt'
    data = torch.load(pt, map_location='cpu', weights_only=False)
    omega = data['omega_history']  # (1, N, T) z-scored
    verts = data['vertices']  # (N, 2)
    tris = data['triangles']  # (M, 3)
    # raw vel range from norm stats
    mean = 0.12874251019883104
    std = 0.4017911696060471
    vx_raw = omega * std + mean
    vx_min, vx_max = float(vx_raw.min()), float(vx_raw.max())
    vx_std = float(vx_raw.std())
    n_nodes = verts.shape[0]
    n_tris = tris.shape[0]
    # mesh extent
    xmin, ymin = verts.min(dim=0).values.tolist()
    xmax, ymax = verts.max(dim=0).values.tolist()
    print(f'  {label} task_{idx}: N_nodes={n_nodes} N_tris={n_tris}  extent=[{xmin:.3f},{ymin:.3f}]-[{xmax:.3f},{ymax:.3f}]  vx_raw range=[{vx_min:.3f},{vx_max:.3f}] std={vx_std:.3f}')
    return omega, verts, tris, mean, std

print()
print('=== BEST tasks raw stats ===')
for t, _ in best:  task_stats(int(t), 'BEST  ')
print('=== WORST tasks raw stats ===')
for t, _ in worst: task_stats(int(t), 'WORST ')

# Now look at per-step error within 20-step window for worst task (task_14)
print()
print('=== per-step error within window for WORST task ===')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
ck = torch.load('/storage/group/cxs1024/default/cxs1024/schmocker_bench/ckpts_sepfno_v3_nopos/SepFNO_ep30.pt', map_location=device, weights_only=False)
state = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
model, _ = build_sepfno_from_state(state)
model = model.to(device)
model.load_state_dict(state, strict=False)
model.eval()

mean = 0.12874251019883104
std = 0.4017911696060471
T_w = 20
T_start = 20

with torch.no_grad():
    for tid in [14, 33, 31, 4]:  # 2 worst, 2 best
        pt = f'/storage/group/cxs1024/default/cxs1024/pde_crossgraph/Schmocker_std_global/nse_task_{tid}.pt'
        data = torch.load(pt, map_location='cpu', weights_only=False)
        omega = data['omega_history'].to(device)
        if omega.shape[2] < T_start + 2*T_w:
            print(f'  task_{tid}: too few timesteps')
            continue
        geom = build_task_geom(data, device)
        inp = omega[:, :, T_start:T_start+T_w]
        tgt = omega[:, :, T_start+T_w:T_start+2*T_w]
        pred = sepfno_forward(model, geom, inp)
        # per-step RMSE (raw)
        pred_raw = pred * std + mean
        tgt_raw = tgt * std + mean
        per_step = ((pred_raw - tgt_raw) ** 2).mean(dim=(0, 1)).sqrt()  # (T_w,)
        rmses = [float(x) for x in per_step]
        print(f'  task_{tid:3d}: step1={rmses[0]*1e3:7.2f} step5={rmses[4]*1e3:7.2f} step10={rmses[9]*1e3:7.2f} step15={rmses[14]*1e3:7.2f} step20={rmses[19]*1e3:7.2f} (max={max(rmses)*1e3:7.2f})')

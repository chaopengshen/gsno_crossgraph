"""Convert Schmöcker per-task .npy → SepFNO-format .pt files.

Schmöcker: each task = 1 simulation on 1 unique mesh.
Output: one .pt per task with shape (1, N_t, T) — treating each task as its own 'geometry'.

For tonight's smoke: emit ONLY velocity_x as scalar 'omega' (no model changes needed).
Tomorrow: extend to (vx, vy, p) multi-channel.

Usage: python convert_schmocker_for_sepfno.py <task_dir_root> <out_dir>
"""
import os, sys, glob
import numpy as np
import torch

src_root = sys.argv[1]   # e.g. /storage/.../datasets_per_task/standard_cylinder
out_root = sys.argv[2]   # e.g. /storage/.../pde_crossgraph/Schmocker_std
chan = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # 0=vx, 1=vy

os.makedirs(out_root, exist_ok=True)
done = 0
for task_dir in sorted(glob.glob(os.path.join(src_root, 'task_*'))):
    task_name = os.path.basename(task_dir)
    npy = os.path.join(task_dir, 'simdata_rest.npy')
    if not os.path.isfile(npy): continue
    out_pt = os.path.join(out_root, f'nse_{task_name}.pt')
    if os.path.exists(out_pt):
        done += 1; continue
    try:
        d = np.load(npy, allow_pickle=True)
        sim = d[0]  # list with 1 dict
        v = sim['velocity']            # (T, N, 2) float32
        cells = sim['cells']           # (T, M, 3) int32
        mesh_pos = sim['mesh_pos']     # (T, N, 2) float32
        T_full, N, _ = v.shape
        # Take 1 channel as scalar 'omega'
        vx_raw = torch.from_numpy(v[:, :, chan]).float().permute(1, 0).unsqueeze(0)  # (1, N, T)
        v_mean = vx_raw.mean(); v_std = vx_raw.std() + 1e-6
        omega = (vx_raw - v_mean) / v_std
        vertices = torch.from_numpy(mesh_pos[0]).float()  # (N, 2)
        triangles = torch.from_numpy(cells[0]).long()      # (M, 3)
        pos = vertices.unsqueeze(0)                         # (1, N, 2) — same for all sims
        meta = {'geometry': task_name, 'n_sample': 1, 'n_nodes': int(N), 'n_timesteps': int(T_full),
                'nu': None, 't_end': 3.0, 'n_steps': 12000, 'save_every': 40, 'forcing_amp': 0.0,
                'channel': ['vx','vy'][chan]}
        torch.save({'pos': pos, 'omega_history': omega, 'vertices': vertices,
                    'triangles': triangles, 'metadata': meta}, out_pt)
        done += 1
        if done % 50 == 0: print(f'converted {done}', flush=True)
    except Exception as e:
        print(f'FAIL {task_name}: {e}', flush=True)
print(f'TOTAL converted={done}')

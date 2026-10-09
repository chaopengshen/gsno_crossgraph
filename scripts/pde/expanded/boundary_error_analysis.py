from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import torch, numpy as np, sys, os, glob
from collections import Counter
sys.path.insert(0, str(_REPO / "scripts/pde/expanded"))
from scripts.pde.expanded.pde_fno_model import SepFNO, compute_boundary_features, build_adjacency

data_dir = str(_PDE / 'NSE_data_qp')
d = torch.load(f'{data_dir}/nse_triangular_with_a_notch_inc.pt', map_location='cpu')
verts = d['vertices'].numpy()
tris = d['triangles'].numpy()
n = len(verts)

# Boundary detection
edge_count = Counter()
for t in tris:
    for i in range(3):
        e = tuple(sorted([int(t[i]), int(t[(i+1)%3])]))
        edge_count[e] += 1
boundary_nodes = set()
for e, c in edge_count.items():
    if c == 1: boundary_nodes.update(e)
is_boundary = np.array([i in boundary_nodes for i in range(n)])

from scipy.spatial import KDTree
tree = KDTree(verts[is_boundary])
dist_to_bnd, _ = tree.query(verts)
near_boundary = (~is_boundary) & (dist_to_bnd < 0.08)
interior = (~is_boundary) & (dist_to_bnd >= 0.08)
print(f'Nodes: {n}, Boundary: {is_boundary.sum()}, Near-bnd: {near_boundary.sum()}, Interior: {interior.sum()}')

device = torch.device('cuda')
ckpt_path = str(_ART / "pde/four_geometry/model_sepfno.pt")
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

# Figure out exact architecture from checkpoint keys
state = ckpt['model']
lift_shape = state['lift.weight'].shape
print(f'lift.weight shape: {lift_shape}')  # (hidden, n_node_feat + n_extra)
hidden = lift_shape[0]
total_in = lift_shape[1]  # n_bf + 1(omega) = 7
n_bf = total_in - 1  # 6

# Count fno layers from checkpoint
n_layers = len(set(int(k.split(".")[1]) for k in state if k.startswith("spectral_convs.")))
cheb_order = 0
for k in state:
    if 'spatial_blocks' in k and 'weight' in k:
        # spatial_blocks.L.0.weight has shape (hidden, (cheb_order+1)*hidden)
        sp_shape = state[k].shape
        cheb_order = sp_shape[1] // hidden - 1
        break

has_global = any('global_channel' in k for k in state)
print(f'Architecture: hidden={hidden}, n_layers={n_layers}, cheb_order={cheb_order}, global={has_global}, n_bf={n_bf}')

bf = compute_boundary_features(d['vertices'], d['triangles'], n)
bf = bf[:, :n_bf]  # truncate to match
A = build_adjacency(d['triangles'], n).to(device)

model = SepFNO(n_node_feat=n_bf, hidden=hidden, n_fno_layers=n_layers,
               cheb_order=cheb_order, use_global_channel=has_global).to(device)
model.load_state_dict(state, strict=False)
model.eval()
print('Model loaded')

omega = d['omega_history'].float()
T_w = 20
node_feat = bf.unsqueeze(0).to(device)

per_node_l2 = np.zeros(n)
n_samples = 0
for s in range(min(30, omega.shape[0])):
    oi = omega[s:s+1, :, :T_w].to(device)
    oo = omega[s, :, T_w:2*T_w].numpy()
    with torch.no_grad():
        pred = model(node_feat, oi, A).cpu().numpy()[0]
    err_sq = np.sum((pred - oo)**2, axis=1)
    mag_sq = np.sum(oo**2, axis=1) + 1e-10
    per_node_l2 += err_sq / mag_sq
    n_samples += 1

per_node_l2 /= n_samples

print(f'\n=== Per-node relative L2 by location (avg over {n_samples} samples) ===')
for mask, name in [(is_boundary, 'Boundary'), (near_boundary, 'Near-bnd'), (interior, 'Interior')]:
    vals = per_node_l2[mask]
    print(f'{name:12s} (n={mask.sum():4d}): median={np.median(vals):.4f}  mean={np.mean(vals):.4f}  p75={np.percentile(vals,75):.4f}  p95={np.percentile(vals,95):.4f}')

print(f'\n=== Error vs distance to boundary ===')
for lo, hi in [(0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 1.0)]:
    mask = (dist_to_bnd >= lo) & (dist_to_bnd < hi)
    if mask.sum() > 5:
        print(f'  dist [{lo:.2f}, {hi:.2f}): n={mask.sum():4d}  relL2={np.median(per_node_l2[mask]):.4f}  mean={np.mean(per_node_l2[mask]):.4f}')

print('\nDone!')

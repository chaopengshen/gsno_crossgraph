from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import torch, numpy as np, sys
from collections import Counter
sys.path.insert(0, str(_REPO / "scripts/pde/expanded"))
from scripts.pde.expanded.pde_fno_model import compute_boundary_features
from scripts.pde.expanded.transolver_baseline import Transolver

data_dir = str(_PDE / 'NSE_data_qp')
d = torch.load(f"{data_dir}/nse_triangular_with_a_notch_inc.pt", map_location="cpu")
verts = d["vertices"].numpy()
tris = d["triangles"].numpy()
n = len(verts)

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
print(f"Nodes: {n}, Boundary: {is_boundary.sum()}, Near-bnd: {near_boundary.sum()}, Interior: {interior.sum()}")

device = torch.device("cuda")
ckpt_path = sys.argv[1]
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

# Vanilla Transolver: preprocess.linear_pre.0.weight has shape (n_hidden*2, in_dim)
prep_w = state["preprocess.linear_pre.0.weight"]
n_hidden = prep_w.shape[0] // 2
in_dim = prep_w.shape[1]
n_layers = len({int(k.split(".")[1]) for k in state if k.startswith("blocks.")})
T_w = 20
n_bf = in_dim - T_w
print(f"hidden={n_hidden}, in_dim={in_dim}, n_bf={n_bf}, n_layers={n_layers}")

bf = compute_boundary_features(d["vertices"], d["triangles"], n)
bf = bf[:, :n_bf]
node_feat = bf.unsqueeze(0).to(device)

model = Transolver(in_dim=in_dim, out_dim=T_w, n_hidden=n_hidden, n_layers=n_layers,
                   n_head=8, slice_num=32, mlp_ratio=2, dropout=0.0).to(device)
model.load_state_dict(state, strict=False)
model.eval()
print("Model loaded")

omega = d["omega_history"].float()
per_node_l2 = np.zeros(n)
n_samples = 0
for s in range(min(30, omega.shape[0])):
    oi = omega[s:s+1, :, :T_w].to(device)
    oo = omega[s, :, T_w:2*T_w].numpy()
    x = torch.cat([node_feat, oi], dim=-1)
    with torch.no_grad():
        pred = model(x).cpu().numpy()[0]
    err_sq = np.sum((pred - oo)**2, axis=1)
    mag_sq = np.sum(oo**2, axis=1) + 1e-10
    per_node_l2 += err_sq / mag_sq
    n_samples += 1
per_node_l2 /= n_samples

print(f"\n=== Per-node relative L2 by zone (avg over {n_samples}) ===")
for mask, name in [(is_boundary, "Boundary"), (near_boundary, "Near-bnd"), (interior, "Interior")]:
    vals = per_node_l2[mask]
    print(f"{name:12s} (n={mask.sum():4d}): median={np.median(vals):.4f}  p75={np.percentile(vals,75):.4f}")

print(f"\n=== Error vs distance to boundary ===")
for lo, hi in [(0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 1.0)]:
    mask = (dist_to_bnd >= lo) & (dist_to_bnd < hi)
    if mask.sum() > 5:
        print(f"  dist [{lo:.2f}, {hi:.2f}): n={mask.sum():4d}  median={np.median(per_node_l2[mask]):.4f}")

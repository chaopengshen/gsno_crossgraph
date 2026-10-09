#!/usr/bin/env python
"""
Reproduce dMC output on ICDS 50,859-reach global dataset.

Exact numpy reimplementation of dMC Muskingum-Cunge routing.
Validated to R²=1.0000 on the 88-reach small catchment.

Two key corrections vs naive implementation:
  1. No pre-clamps on Q before velocity (velocity clamp handles Q→0 naturally)
  2. use_leakance=False (dMC default in config.py line 172)

Graph topological sort IS required: sort by upstream area so N is lower-triangular.

Run from the repository root:
  python -m scripts.river.reproduce_dmc_icds
"""

import sys
import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular
from pathlib import Path
import time

from scripts.common.paths import RIVER_ROOT, RESULTS_ROOT
DATA_DIR = RIVER_ROOT / "data_folder"
OUT_DIR = RESULTS_ROOT / "river/dmc_reproduced"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# dMC parameters (from dMC/conf/config.py)
DT         = 3600.0    # seconds (1 hour)
X_STORAGE  = 0.3
SLOPE_MIN  = 1e-4
Q_PRIME_MIN = 0.0
Q_MIN      = 1e-4      # post-solve clamp

print("=" * 70)
print("Reproducing dMC — ICDS 50,859-reach global dataset")
print("=" * 70)
t0 = time.time()

# ── 1. Load parameters ────────────────────────────────────────────────────────
print("\n1. Loading parameters...")

spatial_attrs = torch.load(DATA_DIR / 'spatial_attributes.pt',
                           map_location='cpu', weights_only=False)
if torch.is_tensor(spatial_attrs):
    spatial_attrs = spatial_attrs.float().numpy() if spatial_attrs.dtype == torch.float32 \
                    else spatial_attrs.numpy()
m = spatial_attrs.shape[0]
print(f"   m = {m} reaches")

# Length and slope from spatial_attributes.pt (col 0 = length, col 3 = slope)
length = spatial_attrs[:, 0].copy().astype(np.float64)
slope  = np.maximum(spatial_attrs[:, 3].copy().astype(np.float64), SLOPE_MIN)
print(f"   length: [{length.min():.0f}, {length.max():.0f}] m")
print(f"   slope:  [{slope.min():.2e}, {slope.max():.2e}]")

# NN parameters (pre-extracted, physical units)
# Use .npy files if available, else load .pt
def load_param(npy_name, pt_name):
    npy = DATA_DIR / npy_name
    if npy.exists():
        return np.load(npy).astype(np.float64)
    p = torch.load(DATA_DIR / pt_name, map_location='cpu', weights_only=False)
    return p.double().numpy()

n_param  = load_param('n_manning.npy', 'n.pt')
q_sp     = load_param('q_spatial.npy', 'q_spatial.pt')
p_sp     = load_param('p_spatial.npy', 'p_spatial.pt')

print(f"   n:         [{n_param.min():.4f}, {n_param.max():.4f}]")
print(f"   q_spatial: [{q_sp.min():.4f}, {q_sp.max():.4f}]")
print(f"   p_spatial: [{p_sp.min():.4f}, {p_sp.max():.4f}]")

# ── 2. Load connectivity ──────────────────────────────────────────────────────
print("\n2. Loading connectivity matrix...")
conn_pt = torch.load(DATA_DIR / 'connectivity_matrix.pt',
                     map_location='cpu', weights_only=False)
if torch.is_tensor(conn_pt):
    if conn_pt.layout != torch.strided:
        coo = conn_pt.to_sparse_coo().coalesce()
        indices = coo.indices().numpy()
        N_sparse = sp.coo_matrix((coo.values().double().numpy(),
                                 (indices[0], indices[1])), shape=tuple(coo.shape)).tocsr()
    else:
        N_sparse = sp.csr_matrix(conn_pt.double().numpy())
else:
    N_sparse = sp.csr_matrix(conn_pt)
print(f"   Shape: {N_sparse.shape}, nnz: {N_sparse.nnz}")

# ── 3. Load streamflow and compute q_prime ────────────────────────────────────
print("\n3. Loading streamflow and computing q_prime...")
streamflow = np.load(DATA_DIR / 'streamflow.npy')     # (T, basins)
T, n_basins = streamflow.shape
print(f"   streamflow: {streamflow.shape}, range=[{streamflow.min():.4e},{streamflow.max():.4e}]")

# Transfer matrix: basins → reaches  (shape: basins × reaches)
tm_npz = DATA_DIR / 'transfer_matrix_sparse.npz'
tm_pt  = DATA_DIR / 'transfer_matrix_sparse.pt'
if tm_npz.exists():
    transfer = sp.load_npz(tm_npz)    # scipy sparse (38669, 50859)
    print(f"   transfer_matrix (npz): {transfer.shape}, nnz={transfer.nnz}")
    q_prime = streamflow @ transfer   # (T, 50859) dense
else:
    # Load PyTorch sparse tensor
    tm_t = torch.load(tm_pt, map_location='cpu', weights_only=False)
    if tm_t.is_sparse:
        tm_t = tm_t.to_dense()
    transfer_np = tm_t.double().numpy()
    print(f"   transfer_matrix (pt): {transfer_np.shape}")
    q_prime = streamflow @ transfer_np  # (T, 50859)

print(f"   q_prime: {q_prime.shape}, range=[{q_prime.min():.4e},{q_prime.max():.4e}]")
del streamflow  # free memory

# ── 4. Topological sort by upstream area ─────────────────────────────────────
print("\n4. Sorting network by upstream area (headwaters first)...")
log_uparea = spatial_attrs[:, 6].astype(np.float64)
uparea     = np.exp(log_uparea)
node_sort  = np.argsort(uparea)          # headwaters first, outlet last
old_to_new = np.empty(m, dtype=int)
old_to_new[node_sort] = np.arange(m)

coo    = N_sparse.tocoo()
edges  = np.column_stack([coo.row, coo.col])
sidx   = np.argsort(uparea[edges[:, 0]])
sedges = edges[sidx]
new_edges = np.column_stack([old_to_new[sedges[:, 0]], old_to_new[sedges[:, 1]]])
N_sorted  = sp.csr_matrix(
    (coo.data[sidx], (new_edges[:, 0], new_edges[:, 1])), shape=(m, m)
)

# Reorder all per-reach arrays
for arr in [length, slope, n_param, q_sp, p_sp]:
    arr[:] = arr[node_sort]
q_prime = q_prime[:, node_sort]   # (T, m)

uparea_sorted = uparea[node_sort]
outlet_idx = m - 1
print(f"   Outlet: index={outlet_idx}, uparea={uparea_sorted[-1]:.0f} km²")

# ── 5. Muskingum-Cunge routing ────────────────────────────────────────────────
print(f"\n5. Running Muskingum-Cunge routing...")
print(f"   dt={DT}s ({DT/3600:.0f} h), x={X_STORAGE}, use_leakance=False")
print(f"   T={T} timesteps, m={m} reaches")

def get_celerity(Q, n, q_spatial, slp, p_spatial):
    """Exact match to dMC _get_velocity — no pre-clamps, velocity clamp handles Q→0."""
    num   = Q * n * (q_spatial + 1)
    den   = p_spatial * np.power(slp, 0.5)
    depth = np.power(num / den, 3.0 / (5.0 + 3.0 * q_spatial))
    v     = (1.0 / n) * np.power(depth, 2.0/3.0) * np.power(slp, 0.5)
    return np.clip(v, 0.3, 15.0) * 5.0 / 3.0

# Store full Q for all timesteps (float32 to save memory: ~290MB vs 580MB)
Q = np.zeros((T, m), dtype=np.float32)
Q[0, :] = q_prime[0, :].astype(np.float32)

t_route_start = time.time()
for t in range(1, T):
    Q_prev = Q[t-1].astype(np.float64)

    celerity = get_celerity(Q_prev, n_param, q_sp, slope, p_sp)

    k     = length / celerity
    denom = 2.0 * k * (1.0 - X_STORAGE) + DT
    c1    = (DT - 2.0 * k * X_STORAGE) / denom
    c2    = (DT + 2.0 * k * X_STORAGE) / denom
    c3    = ((2.0 * k * (1.0 - X_STORAGE)) - DT) / denom
    c4    = (2.0 * DT) / denom

    q_clamp = np.maximum(q_prime[t].astype(np.float64), Q_PRIME_MIN)
    i_t     = N_sorted @ Q_prev
    b       = c2 * i_t + c3 * Q_prev + c4 * q_clamp   # use_leakance=False

    # Build A = I - diag(c1_bc) @ N  with boundary condition
    c1_bc    = c1.copy()
    c1_bc[0] = -1.0   # c_1_[0] = 1.0 (headwater boundary)
    A = sp.eye(m, format='csr') - sp.diags(c1_bc, format='csr') @ N_sorted

    try:
        Q_new = spsolve_triangular(A, b, lower=True)
    except Exception as e:
        print(f"   Solver fallback at t={t}: {e}")
        try:
            from scipy.sparse.linalg import spsolve
            Q_new = spsolve(A, b)
        except Exception:
            Q_new = Q_prev

    Q[t, :] = np.maximum(Q_new, Q_MIN).astype(np.float32)

    if t % 200 == 0:
        elapsed = time.time() - t_route_start
        print(f"   t={t:4d}/{T}, outlet Q={Q[t, outlet_idx]:.4f} m³/s  "
              f"({elapsed:.1f}s elapsed)")

print(f"   Routing done in {time.time()-t_route_start:.1f}s")

# ── 6. Compare with reference ─────────────────────────────────────────────────
print("\n6. Comparing with dMC reference...")
ref_path = DATA_DIR / 'streamflow_pred_dmc.npy'
ref = np.load(ref_path).flatten()    # (1416,)
our = Q[:, outlet_idx].astype(np.float64)

print(f"   Reference: shape={ref.shape}, range=[{ref.min():.4f},{ref.max():.4f}], mean={ref.mean():.4f}")
print(f"   Ours:      shape={our.shape}, range=[{our.min():.4f},{our.max():.4f}], mean={our.mean():.4f}")

ss_res = np.sum((ref - our)**2)
ss_tot = np.sum((ref - ref.mean())**2)
r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')
corr = np.corrcoef(ref, our)[0, 1]
rmse = np.sqrt(np.mean((ref - our)**2))
print(f"\n   R²   = {r2:.6f}")
print(f"   corr = {corr:.6f}")
print(f"   RMSE = {rmse:.4f} m³/s")

print("\n   First 10 steps (t, ref, ours, ratio):")
for i in range(10):
    ratio = our[i] / ref[i] if ref[i] > 1e-10 else float('nan')
    print(f"   {i:3d}  {ref[i]:12.4f}  {our[i]:12.4f}  {ratio:.4f}")

# ── 7. Save ────────────────────────────────────────────────────────────────────
print("\n7. Saving...")
out_Q_path = OUT_DIR / 'Q_reproduced_icds.npy'
np.save(out_Q_path, Q)
print(f"   Q_reproduced_icds.npy  {Q.shape}  ({Q.nbytes/1e6:.0f} MB)")

print(f"\nTotal time: {time.time()-t0:.1f}s")
print("Done!")

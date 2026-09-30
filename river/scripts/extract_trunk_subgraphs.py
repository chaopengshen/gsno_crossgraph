#!/usr/bin/env python
"""
Extract trunk subgraphs for training.

Uses reusable functions from src/lib/trunk_utils to:
  1. Compute subtree_depth for every node (longest upstream path)
  2. Identify trunk nodes (subtree_depth > D_MAX)
  3. Partition trunk into segments of D <= D_MAX
  4. Build trunk subgraphs with injected Q_repro boundary inflows
  5. Save combined pkl alongside existing leaf subgraphs
"""

import torch
import numpy as np
import scipy.sparse as sp
import pickle, sys, os, time
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.lib import (
    compute_strahler,
    compute_subtree_depth, identify_trunk_nodes,
    partition_trunk, build_trunk_subgraph,
    T0, TW, D_MAX, DMC_DATA, DMC_OUT, GSNO_DATA,
)

print("=" * 70)
print(f"Extract trunk subgraphs (D_MAX={D_MAX})")
print("=" * 70)
sys.stdout.reconfigure(line_buffering=True)

# ── Load data ────────────────────────────────────────────────────────────────
print("\nLoading data...")
sa  = torch.load(f"{DMC_DATA}/spatial_attributes.pt", map_location='cpu').float()
n_m = torch.from_numpy(np.load(f"{DMC_DATA}/n_manning.npy").astype('f'))
qsp = torch.from_numpy(np.load(f"{DMC_DATA}/q_spatial.npy").astype('f'))
psp = torch.from_numpy(np.load(f"{DMC_DATA}/p_spatial.npy").astype('f'))
m_full = sa.shape[0]
uparea = torch.exp(sa[:, 6])

sf  = np.load(f"{DMC_DATA}/streamflow.npy")
tm  = sp.load_npz(f"{DMC_DATA}/transfer_matrix_sparse.npz")
qp_full = (sf @ tm).astype('f')
del sf

Q_repro = np.load(f"{DMC_OUT}/Q_reproduced_icds.npy")
if Q_repro.shape[0] == m_full:
    Q_repro = Q_repro.T
assert Q_repro.shape == (1416, m_full)

conn_data = np.load(f"{GSNO_DATA}/connectivity_edges.npz")
src_arr = conn_data['indices'][0]
dst_arr = conn_data['indices'][1]

# Build adjacency
parents  = [[] for _ in range(m_full)]
children = [[] for _ in range(m_full)]
for s, d in zip(src_arr, dst_arr):
    parents[int(s)].append(int(d))
    children[int(d)].append(int(s))

topo_order = uparea.argsort().tolist()
outlet = uparea.argmax().item()
strahler = compute_strahler(topo_order, parents).numpy()
print(f"  Full graph: {m_full} nodes, outlet={outlet}")

# ── Compute subtree depths (library call) ────────────────────────────────────
print("\nComputing subtree depths...")
subtree_depth = compute_subtree_depth(topo_order, parents)

print(f"  Max subtree depth: {subtree_depth.max()}")
print(f"  Nodes with depth > D_MAX={D_MAX}: {(subtree_depth > D_MAX).sum()}")
for d_lo, d_hi in [(1,50), (50,100), (100,200), (200,400), (400,700), (700,1200)]:
    n = ((subtree_depth >= d_lo) & (subtree_depth < d_hi)).sum()
    if n > 0:
        print(f"  depth [{d_lo},{d_hi}): {n} nodes")

# ── Identify trunk and partition (library calls) ─────────────────────────────
trunk_nodes = identify_trunk_nodes(subtree_depth, D_MAX)
print(f"\nTrunk nodes: {len(trunk_nodes)}")

# Depth from outlet (needed for partition_trunk)
depth_from_outlet = np.full(m_full, -1, dtype=np.int32)
depth_from_outlet[outlet] = 0
q = deque([outlet])
while q:
    v = q.popleft()
    for u in parents[v]:
        if depth_from_outlet[u] == -1:
            depth_from_outlet[u] = depth_from_outlet[v] + 1
            q.append(u)

all_segments = partition_trunk(trunk_nodes, parents, children,
                               depth_from_outlet, D_MAX)

print(f"  Trunk segments: {len(all_segments)}")
for i, seg in enumerate(all_segments):
    seg_arr = np.array(sorted(seg))
    print(f"    Segment {i}: {len(seg)} nodes, "
          f"depth {depth_from_outlet[seg_arr].min()}-{depth_from_outlet[seg_arr].max()}")

# ── Build trunk subgraphs (library call) ─────────────────────────────────────
print(f"\nBuilding trunk subgraph training data...")
trunk_subgraphs = []
for i, seg in enumerate(all_segments):
    sg = build_trunk_subgraph(
        seg, src_arr=src_arr, dst_arr=dst_arr, parents=parents,
        sa=sa, n_m=n_m, qsp=qsp, psp=psp, uparea=uparea,
        qp_full=qp_full, Q_repro=Q_repro,
        T0=T0, TW=TW, D_MAX=D_MAX, label=f"trunk_{i}",
    )
    if sg is None:
        print(f"  Segment {i}: skipped (no edges)")
        continue
    trunk_subgraphs.append(sg)
    print(f"  Segment {i}: m={sg['m']:4d}  D={sg['diameter']:3d}  "
          f"edges={sg['n_edges']:4d}  injections={sg['n_injections']:3d}  "
          f"S range: {strahler[sg['node_idx']].min()}-{strahler[sg['node_idx']].max()}")

print(f"\n  Built {len(trunk_subgraphs)} trunk subgraphs")
for sg in trunk_subgraphs:
    assert sg['diameter'] <= D_MAX, f"D={sg['diameter']} > D_MAX"

# ── Validate mass balance ────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("Validation: mass balance at trunk segments")
print(f"{'='*70}")
for sg in trunk_subgraphs[:3]:
    oi = sg['outlet_idx']
    qp_total = sg['qp'].numpy().sum(axis=0)
    Q_outlet = sg['Q_target'][oi].numpy()
    ratio = qp_total.mean() / max(Q_outlet.mean(), 1e-8)
    print(f"  Segment (m={sg['m']}, D={sg['diameter']}): "
          f"mean_qp={qp_total.mean():.1f}  mean_Q_outlet={Q_outlet.mean():.1f}  "
          f"ratio={ratio:.3f}")

# ── Save ─────────────────────────────────────────────────────────────────────
print(f"\nLoading existing leaf subgraphs...")
with open(f"{GSNO_DATA}/subgraphs_full_upstream.pkl", 'rb') as f:
    sg_dict = pickle.load(f)

n_leaf_train = len(sg_dict['train'])
n_leaf_test = len(sg_dict['test'])
print(f"  Existing: {n_leaf_train} train, {n_leaf_test} test")

out_path = f"{GSNO_DATA}/subgraphs_trunk.pkl"
with open(out_path, 'wb') as f:
    pickle.dump({
        'trunk': trunk_subgraphs,
        'D_MAX': D_MAX,
        'n_trunk_nodes': len(trunk_nodes),
        'n_leaf_nodes': m_full - len(trunk_nodes),
    }, f)
print(f"\nSaved {len(trunk_subgraphs)} trunk subgraphs to {out_path}")

combined_path = f"{GSNO_DATA}/subgraphs_combined_D{D_MAX}.pkl"
with open(combined_path, 'wb') as f:
    pickle.dump({
        'train': sg_dict['train'],
        'test': sg_dict['test'],
        'trunk': trunk_subgraphs,
    }, f)
print(f"Saved combined set to {combined_path}")

# ── Summary ──────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}")
print(f"  D_MAX = {D_MAX}")
print(f"  Total nodes: {m_full}")
print(f"  Leaf nodes (depth <= D_MAX): {m_full - len(trunk_nodes)}")
print(f"  Trunk nodes (depth > D_MAX): {len(trunk_nodes)}")
print(f"  Trunk segments: {len(trunk_subgraphs)}")
print(f"  Existing leaf training graphs: {n_leaf_train}")
print(f"  Total training graphs (leaf + trunk): {n_leaf_train + len(trunk_subgraphs)}")
print(f"  All diameters <= {D_MAX}: verified")
print(f"\nFor training: load subgraphs_combined_D{D_MAX}.pkl")
print(f"  'train'/'test' entries need build_subgraph() (raw format)")
print(f"  'trunk' entries are pre-built (have N, attrs, qp with inflows, Q_target)")
print(f"\nDone!")

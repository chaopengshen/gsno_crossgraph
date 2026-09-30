#!/usr/bin/env python
"""
Basin-agnostic trunk subgraph extraction.

Computes subtree depth, identifies trunk nodes, partitions into D<=D_MAX
segments, and builds trunk subgraphs with injected Q_repro boundary inflows.
Combines with existing leaf subgraphs into a unified training pkl.

Usage:
  python scripts/extract_trunks_basin.py --basin yangtze
  python scripts/extract_trunks_basin.py --basin mississippi
  python scripts/extract_trunks_basin.py --basin mississippi --t0 200 --tw 1200
"""

import argparse
import torch
import numpy as np
import scipy.sparse as sp
import pickle, sys, os, time
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.lib import (
    compute_strahler,
    compute_subtree_depth, identify_trunk_nodes,
    partition_trunk, partition_trunk_overlapping,
    build_trunk_subgraph,
    D_MAX as DEFAULT_D_MAX,
)
from src.lib.config import get_basin_paths

parser = argparse.ArgumentParser(description="Extract trunk subgraphs for a basin")
parser.add_argument("--basin", type=str, required=True,
                    help="Basin name (any registered in config.py)")
parser.add_argument("--d-max", type=int, default=DEFAULT_D_MAX, help="Max diameter per segment")
parser.add_argument("--t0", type=int, default=None, help="Override T0 warm start offset")
parser.add_argument("--tw", type=int, default=None, help="Override TW window length")
parser.add_argument("--stride", type=int, default=None,
                    help="Stride for overlapping trunk segments (default D_MAX//2). "
                         "Set to D_MAX to disable overlap.")
parser.add_argument("--leaf-suffix", type=str, default="",
                    help="Suffix for the leaf pickle to read "
                         "(e.g. '_D50' -> subgraphs_full_upstream_D50.pkl)")
parser.add_argument("--out-suffix", type=str, default="",
                    help="Suffix for the output combined pickle "
                         "(e.g. '_uniform_D50' -> subgraphs_combined_uniform_D50.pkl). "
                         "If empty, uses 'D{D_MAX}'.")
args = parser.parse_args()

paths = get_basin_paths(args.basin)
data_dir = paths['dmc_data']
gsno_dir = paths['gsno_data']
n_nodes_expected = paths['n_nodes']
n_timesteps = paths['n_timesteps']
D_MAX = args.d_max

# Default T0/TW: use Yangtze defaults for both basins, but allow override
T0 = args.t0 if args.t0 is not None else 200
TW = args.tw if args.tw is not None else 1200

# Validate T0+TW fits within data
assert T0 + TW <= n_timesteps, (
    f"T0={T0} + TW={TW} = {T0+TW} > n_timesteps={n_timesteps} for {args.basin}")

print("=" * 70)
print(f"Extract trunk subgraphs: {args.basin.upper()} (D_MAX={D_MAX})")
print(f"  Data: {data_dir}")
print(f"  T0={T0}, TW={TW}, T_total={n_timesteps}")
print("=" * 70)
sys.stdout.reconfigure(line_buffering=True)

# ── Load data ───────────────────────────────────────────────────────────────
print("\nLoading data...")
sa  = torch.load(f"{data_dir}/spatial_attributes.pt", map_location='cpu').float()
n_m = torch.from_numpy(np.load(f"{data_dir}/n_manning.npy").astype('f'))
qsp = torch.from_numpy(np.load(f"{data_dir}/q_spatial.npy").astype('f'))
psp = torch.from_numpy(np.load(f"{data_dir}/p_spatial.npy").astype('f'))
m_full = sa.shape[0]
uparea = torch.exp(sa[:, 6])
assert m_full == n_nodes_expected, f"Expected {n_nodes_expected}, got {m_full}"

sf  = np.load(f"{data_dir}/streamflow.npy")
tm  = sp.load_npz(f"{data_dir}/transfer_matrix_sparse.npz")
qp_full = (sf @ tm).astype('f')
del sf

# Q_repro: handle both [T, m] and [m, T] formats
Q_repro_path = f"{data_dir}/Q_reproduced.npy"
if not os.path.exists(Q_repro_path):
    # Yangtze uses different naming
    Q_repro_path = f"{paths['dmc_out']}/Q_reproduced_icds.npy"
Q_repro = np.load(Q_repro_path)
if Q_repro.shape[0] == m_full and Q_repro.shape[1] != m_full:
    Q_repro = Q_repro.T
assert Q_repro.shape == (n_timesteps, m_full), f"Q_repro shape {Q_repro.shape} != ({n_timesteps}, {m_full})"

conn_data = np.load(f"{gsno_dir}/connectivity_edges.npz")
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
print(f"  Full graph: {m_full} nodes, outlet={outlet}, S_max={strahler[outlet]}")

# ── Compute subtree depths ─────────────────────────────────────────────────
print("\nComputing subtree depths...")
subtree_depth = compute_subtree_depth(topo_order, parents)

print(f"  Max subtree depth: {subtree_depth.max()}")
print(f"  Nodes with depth > D_MAX={D_MAX}: {(subtree_depth > D_MAX).sum()}")
for d_lo, d_hi in [(1, 50), (50, 100), (100, 200), (200, 400),
                    (400, 700), (700, 1200), (1200, 3000)]:
    n = ((subtree_depth >= d_lo) & (subtree_depth < d_hi)).sum()
    if n > 0:
        print(f"  depth [{d_lo},{d_hi}): {n} nodes")

# ── Identify trunk and partition ───────────────────────────────────────────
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

# Non-overlapping segments (for cascaded inference)
cascade_segments = partition_trunk(trunk_nodes, parents, children,
                                   depth_from_outlet, D_MAX)
print(f"\n  Cascade (non-overlapping) segments: {len(cascade_segments)}")
for i, seg in enumerate(cascade_segments):
    seg_arr = np.array(sorted(seg))
    print(f"    Cascade {i}: {len(seg)} nodes, "
          f"depth {depth_from_outlet[seg_arr].min()}-{depth_from_outlet[seg_arr].max()}")

# Overlapping segments (for training augmentation)
stride = args.stride if args.stride is not None else D_MAX // 2
all_overlapping = partition_trunk_overlapping(
    trunk_nodes, parents, children, depth_from_outlet, D_MAX, stride=stride)

# Deduplicate: remove segments that exactly match a cascade segment
cascade_sets = [frozenset(s) for s in cascade_segments]
aug_segments = [s for s in all_overlapping if frozenset(s) not in cascade_sets]
print(f"  Augmented (overlapping, stride={stride}) segments: {len(aug_segments)}")
for i, seg in enumerate(aug_segments):
    seg_arr = np.array(sorted(seg))
    print(f"    Aug {i}: {len(seg)} nodes, "
          f"depth {depth_from_outlet[seg_arr].min()}-{depth_from_outlet[seg_arr].max()}")

# ── Build trunk subgraphs ──────────────────────────────────────────────────
print(f"\nBuilding cascade trunk subgraphs...")
cascade_subgraphs = []
for i, seg in enumerate(cascade_segments):
    sg = build_trunk_subgraph(
        seg, src_arr=src_arr, dst_arr=dst_arr, parents=parents,
        sa=sa, n_m=n_m, qsp=qsp, psp=psp, uparea=uparea,
        qp_full=qp_full, Q_repro=Q_repro,
        T0=T0, TW=TW, D_MAX=D_MAX, label=f"trunk_{i}",
    )
    if sg is None:
        print(f"  Cascade {i}: skipped (no edges)")
        continue
    cascade_subgraphs.append(sg)
    print(f"  Cascade {i}: m={sg['m']:4d}  D={sg['diameter']:3d}  "
          f"edges={sg['n_edges']:4d}  injections={sg['n_injections']:3d}  "
          f"S range: {strahler[sg['node_idx']].min()}-{strahler[sg['node_idx']].max()}")

print(f"\nBuilding augmented trunk subgraphs...")
aug_subgraphs = []
for i, seg in enumerate(aug_segments):
    sg = build_trunk_subgraph(
        seg, src_arr=src_arr, dst_arr=dst_arr, parents=parents,
        sa=sa, n_m=n_m, qsp=qsp, psp=psp, uparea=uparea,
        qp_full=qp_full, Q_repro=Q_repro,
        T0=T0, TW=TW, D_MAX=D_MAX, label=f"trunk_aug_{i}",
    )
    if sg is None:
        print(f"  Aug {i}: skipped (no edges)")
        continue
    aug_subgraphs.append(sg)
    print(f"  Aug {i}: m={sg['m']:4d}  D={sg['diameter']:3d}  "
          f"edges={sg['n_edges']:4d}  injections={sg['n_injections']:3d}  "
          f"S range: {strahler[sg['node_idx']].min()}-{strahler[sg['node_idx']].max()}")

trunk_subgraphs = cascade_subgraphs + aug_subgraphs
print(f"\n  Total trunk subgraphs: {len(trunk_subgraphs)} "
      f"({len(cascade_subgraphs)} cascade + {len(aug_subgraphs)} augmented)")
for sg in trunk_subgraphs:
    assert sg['diameter'] <= D_MAX, f"D={sg['diameter']} > D_MAX"

# ── Validate mass balance ──────────────────────────────────────────────────
print(f"\n{'='*70}")
print("Validation: mass balance at trunk segments")
print(f"{'='*70}")
for sg in cascade_subgraphs[:3]:
    oi = sg['outlet_idx']
    qp_total = sg['qp'].numpy().sum(axis=0)
    Q_outlet = sg['Q_target'][oi].numpy()
    ratio = qp_total.mean() / max(Q_outlet.mean(), 1e-8)
    print(f"  Segment (m={sg['m']}, D={sg['diameter']}): "
          f"mean_qp={qp_total.mean():.1f}  mean_Q_outlet={Q_outlet.mean():.1f}  "
          f"ratio={ratio:.3f}")

# ── Save ───────────────────────────────────────────────────────────────────
print(f"\nLoading existing leaf subgraphs...")
leaf_path = f"{gsno_dir}/subgraphs_full_upstream{args.leaf_suffix}.pkl"
print(f"  from {leaf_path}")
with open(leaf_path, 'rb') as f:
    sg_dict = pickle.load(f)

n_leaf_train = len(sg_dict['train'])
n_leaf_test = len(sg_dict['test'])
coverage = sg_dict.get('coverage', [])
print(f"  Existing: {n_leaf_train} train, {n_leaf_test} test, {len(coverage)} coverage")

trunk_suffix = args.out_suffix if args.out_suffix else f"_D{D_MAX}"
out_path = f"{gsno_dir}/subgraphs_trunk{trunk_suffix}.pkl"
with open(out_path, 'wb') as f:
    pickle.dump({
        'trunk': trunk_subgraphs,
        'cascade': cascade_subgraphs,
        'D_MAX': D_MAX,
        'n_trunk_nodes': len(trunk_nodes),
        'n_leaf_nodes': m_full - len(trunk_nodes),
    }, f)
print(f"\nSaved {len(trunk_subgraphs)} trunk subgraphs to {out_path}")

combined_path = f"{gsno_dir}/subgraphs_combined{trunk_suffix}.pkl" if args.out_suffix \
                else f"{gsno_dir}/subgraphs_combined_D{D_MAX}.pkl"
with open(combined_path, 'wb') as f:
    pickle.dump({
        'train': sg_dict['train'],
        'test': sg_dict['test'],
        'coverage': coverage,
        'trunk': trunk_subgraphs,
        'cascade': cascade_subgraphs,
    }, f)
print(f"Saved combined set to {combined_path}")

# ── Summary ────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}")
print(f"  Basin: {args.basin}")
print(f"  D_MAX = {D_MAX}, stride = {stride}")
print(f"  Total nodes: {m_full}")
print(f"  Leaf nodes (depth <= D_MAX): {m_full - len(trunk_nodes)}")
print(f"  Trunk nodes (depth > D_MAX): {len(trunk_nodes)}")
print(f"  Cascade segments: {len(cascade_subgraphs)} (for inference)")
print(f"  Augmented segments: {len(aug_subgraphs)} (overlapping, for training)")
print(f"  Total trunk subgraphs: {len(trunk_subgraphs)}")
print(f"  Existing leaf training graphs: {n_leaf_train}")
print(f"  Coverage (gap-fill) graphs: {len(coverage)}")
print(f"  Total training graphs (leaf + trunk): {n_leaf_train + len(trunk_subgraphs)}")
print(f"  All diameters <= {D_MAX}: verified")
print(f"\nFor training: load subgraphs_combined_D{D_MAX}.pkl")
print(f"  'train'/'test' entries need build_subgraph() (raw format)")
print(f"  'trunk' entries are pre-built (have N, attrs, qp with inflows, Q_target)")
print(f"  'cascade' entries are non-overlapping (for cascaded inference)")
print(f"\nDone!")

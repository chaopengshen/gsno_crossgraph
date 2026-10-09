#!/usr/bin/env python
"""
Operational full-basin extraction: proper trunk–leaf decomposition.

Every node belongs to EXACTLY ONE subgraph through a clean two-layer structure:

  1. TRUNK cascade segments (D ≤ D_MAX): cover all nodes with subtree_depth > D_MAX.
     Boundary inflows from tributaries are injected as Q_repro.
  2. TRIBUTARY LEAF subgraphs (D ≤ D_MAX): each is a complete drainage subtree
     rooted at a tributary feeding into the trunk. These are the natural drainage
     units — not randomly sampled outlets — so every leaf node is guaranteed to
     sit in a properly bounded, self-contained subgraph.

Coverage proof:
  - Trunk covers all deep nodes (subtree_depth > D_MAX).
  - Each trunk node's upstream neighbors that are NOT trunk are tributary roots.
  - BFS upstream from each tributary root visits only nodes with
    subtree_depth <= D_MAX, giving D <= D_MAX for the subtree.
  - Union of all tributary subtrees + trunk = full network.

Usage:
  python scripts/extract_operational.py --basin mississippi --d-max 50
  python scripts/extract_operational.py --basin mississippi --d-max 200
"""

import argparse, sys, os, pickle, time
import numpy as np
import torch
from collections import deque

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.river.models.trunk_utils import (
    compute_subtree_depth, identify_trunk_nodes,
    partition_trunk, partition_trunk_overlapping,
    build_trunk_subgraph,
)
from scripts.river.models.config import get_basin_paths

parser = argparse.ArgumentParser(description="Operational trunk-leaf extraction")
parser.add_argument("--basin", type=str, required=True)
parser.add_argument("--d-max", type=int, default=50)
parser.add_argument("--stride", type=int, default=None,
                    help="Trunk overlap stride (default D_MAX//2)")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

paths = get_basin_paths(args.basin)
data_dir = paths['dmc_data']
gsno_dir = paths['gsno_data']
m_full = paths['n_nodes']
D_MAX = args.d_max
np.random.seed(args.seed)
sys.stdout.reconfigure(line_buffering=True)

print("=" * 70)
print(f"OPERATIONAL extraction: {args.basin.upper()} (D_MAX={D_MAX})")
print("=" * 70)

# ── Load data ──────────────────────────────────────────────────────────────
print("\nLoading data...")
conn = np.load(f"{gsno_dir}/connectivity_edges.npz")
src_arr, dst_arr = conn['indices'][0], conn['indices'][1]

sa = torch.load(f"{data_dir}/spatial_attributes.pt", map_location='cpu').float()
n_m = torch.from_numpy(np.load(f"{data_dir}/n_manning.npy").astype('f'))
qsp = torch.from_numpy(np.load(f"{data_dir}/q_spatial.npy").astype('f'))
psp = torch.from_numpy(np.load(f"{data_dir}/p_spatial.npy").astype('f'))
uparea = torch.exp(sa[:, 6])
aridity = sa[:, 5].numpy()

assert sa.shape[0] == m_full
print(f"  {m_full} nodes, {len(src_arr)} edges")

# Build adjacency from downstream connectivity.
# parents[s] = upstream of s (nodes flowing INTO s)
# children[d] = downstream of d (nodes that d flows INTO)
parents  = [[] for _ in range(m_full)]
children = [[] for _ in range(m_full)]
for s, d in zip(src_arr, dst_arr):
    parents[int(s)].append(int(d))
    children[int(d)].append(int(s))

topo_order = uparea.argsort().tolist()
outlet = uparea.argmax().item()

# ── Subtree depth & trunk identification ───────────────────────────────────
print("\nComputing subtree depth...")
subtree_depth = compute_subtree_depth(topo_order, parents)
trunk_set = identify_trunk_nodes(subtree_depth, D_MAX)
n_trunk = len(trunk_set)
n_leaf = m_full - n_trunk
print(f"  Trunk nodes (depth > {D_MAX}): {n_trunk}")
print(f"  Leaf nodes  (depth <= {D_MAX}): {n_leaf}")

# ── Trunk cascade segments ─────────────────────────────────────────────────
print("\nPartitioning trunk...")
depth_from_outlet = np.full(m_full, -1, dtype=np.int32)
depth_from_outlet[outlet] = 0
q = deque([outlet])
while q:
    v = q.popleft()
    for u in parents[v]:
        if depth_from_outlet[u] == -1:
            depth_from_outlet[u] = depth_from_outlet[v] + 1
            q.append(u)

cascade_segments = partition_trunk(trunk_set, parents, children,
                                   depth_from_outlet, D_MAX)
stride = args.stride if args.stride is not None else D_MAX // 2
all_overlapping = partition_trunk_overlapping(
    trunk_set, parents, children, depth_from_outlet, D_MAX, stride=stride)
cascade_sets = [frozenset(s) for s in cascade_segments]
aug_segments = [s for s in all_overlapping if frozenset(s) not in cascade_sets]
print(f"  Cascade segments: {len(cascade_segments)}")
print(f"  Augmented segments: {len(aug_segments)}")

# ── Find tributary roots ───────────────────────────────────────────────────
# A tributary root is a leaf-classified node whose downstream neighbor is trunk.
# Each such root heads a complete drainage subtree with D <= D_MAX.
print("\nFinding tributary roots...")
tributary_roots = []
for node in range(m_full):
    if node in trunk_set:
        continue
    # Check if any downstream neighbor is trunk
    for c in children[node]:  # c = downstream of node
        if c in trunk_set:
            tributary_roots.append(node)
            break

# Also find the basin outlet's tributary roots (nodes flowing into outlet
# that aren't trunk — these are small tributaries of the final outlet)
# And orphan headwaters: leaf nodes with no downstream neighbor in trunk
# (these are nodes whose entire drainage is within D_MAX of the outlet)

# More general: any leaf node whose subtree doesn't feed into any trunk
# node — their outlet is the basin outlet or some intermediate leaf outlet.
# Handle these by finding connected components of the leaf subgraph.

print(f"  Found {len(tributary_roots)} tributary roots")

# ── Extract tributary leaf subgraphs ───────────────────────────────────────
# BFS upstream from each tributary root to collect its complete subtree.
print("\nExtracting tributary leaf subgraphs...")
t0 = time.time()

leaf_covered = np.zeros(m_full, dtype=bool)
leaf_subgraphs_raw = []  # raw format: {indices, category, ...}

# Mark trunk nodes as covered
for n in trunk_set:
    leaf_covered[n] = True

def bfs_upstream_leaf(root):
    """BFS upstream from root, staying within leaf nodes."""
    visited = {root}
    queue = deque([root])
    while queue:
        v = queue.popleft()
        for u in parents[v]:  # u is upstream of v
            if u not in visited and u not in trunk_set:
                visited.add(u)
                queue.append(u)
    return sorted(visited)

# Extract from each tributary root
for root in tributary_roots:
    if leaf_covered[root]:
        continue  # already covered by another tributary
    nodes = bfs_upstream_leaf(root)
    for n in nodes:
        leaf_covered[n] = True
    m = len(nodes)
    if m == 0:
        continue
    # Categorize by size
    if m <= 50:
        cat = 'tiny'
    elif m <= 150:
        cat = 'small'
    elif m <= 500:
        cat = 'medium'
    elif m <= 2000:
        cat = 'large'
    else:
        cat = 'xlarge'
    leaf_subgraphs_raw.append({
        'indices': nodes,
        'size': m,
        'aridity': float(aridity[nodes].mean()),
        'max_uparea': float(uparea[nodes].max()),
        'category': cat,
    })

# ── Catch orphan leaf nodes ────────────────────────────────────────────────
# Some leaf nodes might not be upstream of any tributary root
# (e.g., the trunk's own downstream path to the outlet includes leaf nodes
# between the last trunk node and the basin outlet).
uncovered_leaf = np.where(~leaf_covered)[0]
print(f"  Uncovered leaf nodes after tributaries: {len(uncovered_leaf)}")

if len(uncovered_leaf) > 0:
    # Group uncovered nodes into connected components
    unc_set = set(uncovered_leaf.tolist())
    visited_unc = set()
    orphan_groups = []
    for seed in uncovered_leaf:
        seed = int(seed)
        if seed in visited_unc:
            continue
        comp = set()
        q = deque([seed])
        while q:
            v = q.popleft()
            if v in comp:
                continue
            comp.add(v)
            visited_unc.add(v)
            # Explore neighbors in both directions but only within uncovered
            for u in parents[v]:
                if u in unc_set and u not in comp:
                    q.append(u)
            for c in children[v]:
                if c in unc_set and c not in comp:
                    q.append(c)
        orphan_groups.append(sorted(comp))

    for nodes in orphan_groups:
        for n in nodes:
            leaf_covered[n] = True
        m = len(nodes)
        cat = 'tiny' if m <= 50 else ('small' if m <= 150 else
              ('medium' if m <= 500 else ('large' if m <= 2000 else 'xlarge')))
        leaf_subgraphs_raw.append({
            'indices': nodes,
            'size': m,
            'aridity': float(aridity[nodes].mean()),
            'max_uparea': float(uparea[nodes].max()),
            'category': cat,
        })
    print(f"  Added {len(orphan_groups)} orphan groups")

# Verify 100% coverage
assert leaf_covered.all(), f"Still uncovered: {(~leaf_covered).sum()}"
print(f"\n  Total tributary leaf subgraphs: {len(leaf_subgraphs_raw)}")
print(f"  Extraction time: {time.time() - t0:.1f}s")

# ── Compute diameters ─────────────────────────────────────────────────────
print("\nComputing diameters...")
from scripts.river.models.graph_utils import graph_diameter_bfs

edges_set = set(zip(src_arr.tolist(), dst_arr.tolist()))

max_diam = 0
n_over = 0
for sg in leaf_subgraphs_raw:
    nodes = sg['indices']
    idx_set = set(nodes)
    g2l = {g: l for l, g in enumerate(nodes)}
    local_edges = [(g2l[s], g2l[d]) for s, d in edges_set
                   if s in idx_set and d in idx_set]
    if local_edges:
        diam = graph_diameter_bfs(local_edges, len(nodes))
    else:
        diam = 1
    sg['diameter'] = diam
    sg['n_edges'] = len(local_edges)
    if diam > max_diam:
        max_diam = diam
    if diam > D_MAX:
        n_over += 1

print(f"  Max leaf diameter: {max_diam}")
print(f"  Leaves with D > D_MAX: {n_over}")

# ── Split into train / test ───────────────────────────────────────────────
# 80% train, 20% test, stratified by category
np.random.shuffle(leaf_subgraphs_raw)
by_cat = {}
for sg in leaf_subgraphs_raw:
    by_cat.setdefault(sg['category'], []).append(sg)

train_sg, test_sg = [], []
for cat, sgs in by_cat.items():
    n_train = int(0.8 * len(sgs))
    for i, sg in enumerate(sgs):
        sg['split'] = 'train' if i < n_train else 'test'
    train_sg.extend(sgs[:n_train])
    test_sg.extend(sgs[n_train:])

print(f"\n  Train: {len(train_sg)}, Test: {len(test_sg)}")

# ── Build trunk subgraphs ─────────────────────────────────────────────────
import scipy.sparse as sp

print("\nBuilding trunk subgraphs...")
sf = np.load(f"{data_dir}/streamflow.npy")
tm = sp.load_npz(f"{data_dir}/transfer_matrix_sparse.npz")
qp_full = (sf @ tm).astype('f'); del sf

Q_repro_path = f"{data_dir}/Q_reproduced.npy"
if not os.path.exists(Q_repro_path):
    Q_repro_path = f"{paths.get('dmc_out', data_dir)}/Q_reproduced_icds.npy"
Q_repro = np.load(Q_repro_path)
n_timesteps = paths['n_timesteps']
if Q_repro.shape[0] == m_full and Q_repro.shape[1] != m_full:
    Q_repro = Q_repro.T
assert Q_repro.shape == (n_timesteps, m_full), f"Q_repro {Q_repro.shape}"

T0 = 200; TW = min(2400, n_timesteps - T0 - 1)

cascade_subgraphs = []
for i, seg in enumerate(cascade_segments):
    sg = build_trunk_subgraph(
        seg, src_arr=src_arr, dst_arr=dst_arr, parents=parents,
        sa=sa, n_m=n_m, qsp=qsp, psp=psp, uparea=uparea,
        qp_full=qp_full, Q_repro=Q_repro,
        T0=T0, TW=TW, D_MAX=D_MAX, label=f"trunk_{i}",
    )
    if sg is None:
        print(f"  WARN: cascade {i} skipped (no edges)")
        continue
    cascade_subgraphs.append(sg)
    print(f"  Cascade {i:2d}: m={sg['m']:4d}  D={sg['diameter']:3d}  "
          f"inject={sg['n_injections']:3d}")

aug_subgraphs = []
for i, seg in enumerate(aug_segments):
    sg = build_trunk_subgraph(
        seg, src_arr=src_arr, dst_arr=dst_arr, parents=parents,
        sa=sa, n_m=n_m, qsp=qsp, psp=psp, uparea=uparea,
        qp_full=qp_full, Q_repro=Q_repro,
        T0=T0, TW=TW, D_MAX=D_MAX, label=f"trunk_aug_{i}",
    )
    if sg is not None:
        aug_subgraphs.append(sg)

trunk_all = cascade_subgraphs + aug_subgraphs
print(f"  Trunk subgraphs: {len(trunk_all)} "
      f"({len(cascade_subgraphs)} cascade + {len(aug_subgraphs)} aug)")

# ── Save ───────────────────────────────────────────────────────────────────
out_path = f"{gsno_dir}/subgraphs_operational_D{D_MAX}.pkl"
out_data = {
    'train': train_sg,
    'test': test_sg,
    'trunk': trunk_all,
    'cascade': cascade_subgraphs,
    'D_MAX': D_MAX,
    'extraction_type': 'operational_tributary',
}
with open(out_path, 'wb') as f:
    pickle.dump(out_data, f)
print(f"\nSaved: {out_path}")

# ── Summary ────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(f"OPERATIONAL EXTRACTION SUMMARY")
print(f"{'='*70}")
print(f"  Basin: {args.basin} ({m_full} nodes)")
print(f"  D_MAX: {D_MAX}")
print(f"  Trunk nodes: {n_trunk} -> {len(cascade_subgraphs)} cascade segments")
print(f"  Tributary leaf subgraphs: {len(leaf_subgraphs_raw)}")
print(f"  Coverage: 100% ({m_full}/{m_full})")
print(f"  Max leaf diameter: {max_diam}")
print(f"  Leaves with D > D_MAX: {n_over}")

# Per-category stats
print(f"\n  {'Category':<12} {'Count':>6} {'Train':>6} {'Test':>6} "
      f"{'Size range':>14} {'D range':>12}")
for cat in ['tiny', 'small', 'medium', 'large', 'xlarge']:
    sgs = by_cat.get(cat, [])
    if not sgs:
        continue
    sizes = [s['size'] for s in sgs]
    diams = [s['diameter'] for s in sgs]
    n_tr = sum(1 for s in sgs if s['split'] == 'train')
    n_te = sum(1 for s in sgs if s['split'] == 'test')
    print(f"  {cat:<12} {len(sgs):>6} {n_tr:>6} {n_te:>6} "
          f"{min(sizes):>5}-{max(sizes):<8} {min(diams):>4}-{max(diams):<4}")

# Node-level coverage check
all_nodes = set()
for sg in leaf_subgraphs_raw:
    all_nodes.update(sg['indices'])
for sg in cascade_subgraphs:
    all_nodes.update(sg['node_idx'])
print(f"\n  Node coverage from leaf+cascade: {len(all_nodes)}/{m_full} "
      f"({100*len(all_nodes)/m_full:.1f}%)")

# Overlap check
leaf_node_count = np.zeros(m_full, dtype=np.int32)
for sg in leaf_subgraphs_raw:
    for n in sg['indices']:
        leaf_node_count[n] += 1
trunk_node_count = np.zeros(m_full, dtype=np.int32)
for sg in cascade_subgraphs:
    for n in sg['node_idx']:
        trunk_node_count[n] += 1
overlap = np.sum((leaf_node_count > 0) & (trunk_node_count > 0))
multi_leaf = np.sum(leaf_node_count > 1)
print(f"  Leaf-trunk overlap nodes: {overlap}")
print(f"  Nodes in >1 leaf subgraph: {multi_leaf}")
print(f"\nDone!")

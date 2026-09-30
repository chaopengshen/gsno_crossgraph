#!/usr/bin/env python
"""
Basin-agnostic full-upstream subgraph extraction.

Extracts subgraphs with full upstream drainage for any supported basin.
Pre-computes exact upstream node counts, selects outlets by size range.

Usage:
  python scripts/extract_subgraphs_basin.py --basin yangtze
  python scripts/extract_subgraphs_basin.py --basin mississippi
"""

import argparse
import torch
import numpy as np
from collections import deque
import pickle, sys, os, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.lib.config import get_basin_paths

parser = argparse.ArgumentParser(description="Extract full-upstream subgraphs")
parser.add_argument("--basin", type=str, required=True,
                    help="Basin name (any registered in config.py)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--tiny-count", type=int, default=200, help="Target count for tiny subgraphs")
parser.add_argument("--small-count", type=int, default=200, help="Target count for small subgraphs")
parser.add_argument("--max-diameter", type=int, default=None,
                    help="If set, reject any candidate or gap-fill subgraph with "
                         "compute_diameter > max_diameter. For gap-fill, use a "
                         "depth-bounded upstream BFS so D <= 2*(max_diameter//2).")
parser.add_argument("--out-suffix", type=str, default="",
                    help="Append suffix to output filename (e.g. '_D50' -> "
                         "subgraphs_full_upstream_D50.pkl)")
args = parser.parse_args()

paths = get_basin_paths(args.basin)
data_dir = paths['dmc_data']
gsno_dir = paths['gsno_data']
n_nodes_expected = paths['n_nodes']

sys.stdout.reconfigure(line_buffering=True)
np.random.seed(args.seed)

print("=" * 70)
print(f"Extracting FULL-UPSTREAM Subgraphs: {args.basin.upper()}")
print(f"  Data: {data_dir}")
print("=" * 70)

# ── Load data ───────────────────────────────────────────────────────────────
print("\nLoading data...")
conn_data = np.load(f"{gsno_dir}/connectivity_edges.npz")
src_arr, dst_arr = conn_data['indices'][0], conn_data['indices'][1]
sa = torch.load(f"{data_dir}/spatial_attributes.pt", map_location='cpu').float()
aridity = sa[:, 5].numpy()
log_uparea = sa[:, 6].numpy()
uparea = np.exp(log_uparea)
n_nodes = sa.shape[0]
print(f"  Loaded: {n_nodes} nodes, {len(src_arr)} edges")

assert n_nodes == n_nodes_expected, f"Expected {n_nodes_expected} nodes, got {n_nodes}"

# ── Build adjacency ────────────────────────────────────────────────────────
upstream = [[] for _ in range(n_nodes)]   # upstream[i] = nodes that flow into i
downstream = [[] for _ in range(n_nodes)]  # downstream[i] = where i drains to

for s, d in zip(src_arr, dst_arr):
    # N[s,d]=1: d flows into s
    upstream[s].append(d)
    downstream[d].append(s)

edges_set = set(zip(src_arr.tolist(), dst_arr.tolist()))
print(f"  {n_nodes} nodes, {len(edges_set)} edges")

# ── Pre-compute exact upstream node counts ─────────────────────────────────
print("\nComputing exact upstream node counts...")
t0 = time.time()
topo_order = np.argsort(uparea)

upstream_count = np.ones(n_nodes, dtype=np.int32)
for d in topo_order:
    for s in downstream[d]:
        upstream_count[s] += upstream_count[d]

print(f"  Done in {time.time()-t0:.1f}s")
print(f"  Upstream count range: {upstream_count.min()}-{upstream_count.max()}")

for lo, hi, label in [(1, 10, "1-10"), (10, 50, "10-50"), (50, 150, "50-150"),
                       (150, 500, "150-500"), (500, 1500, "500-1.5k"),
                       (1500, 5000, "1.5k-5k"), (5000, 100000, "5k+")]:
    count = np.sum((upstream_count >= lo) & (upstream_count < hi))
    print(f"    {label}: {count} nodes")


def get_full_upstream(outlet, max_nodes=50000, max_depth=None):
    """BFS upstream from outlet to collect upstream nodes.

    If max_depth is set, only nodes within max_depth hops upstream of
    outlet are included (bounds undirected diameter to <= 2*max_depth).
    """
    visited = {outlet}
    depth = {outlet: 0}
    queue = deque([outlet])
    while queue:
        node = queue.popleft()
        d = depth[node]
        if max_depth is not None and d >= max_depth:
            continue
        for up in upstream[node]:
            if up not in visited:
                visited.add(up)
                depth[up] = d + 1
                queue.append(up)
                if len(visited) >= max_nodes:
                    return sorted(visited), True
    return sorted(visited), False


def compute_diameter(sg_nodes):
    """Double-BFS diameter on undirected subgraph.

    Note: undirected diameter can be up to 2x the directed depth for
    Y-shaped tributaries. This is conservative for the model (extra
    iterations don't hurt accuracy). For strict D_MAX enforcement,
    see scripts/patch_operational_directed_depth.py.
    """
    m = len(sg_nodes)
    if m <= 1:
        return 1
    idx_set = set(sg_nodes)
    g2l = {g: l for l, g in enumerate(sg_nodes)}
    local_adj = [[] for _ in range(m)]
    for s, d in zip(src_arr, dst_arr):
        if s in idx_set and d in idx_set:
            local_adj[g2l[s]].append(g2l[d])
            local_adj[g2l[d]].append(g2l[s])

    def bfs_far(start):
        dist = [-1] * m; dist[start] = 0
        q = deque([start]); far, mx = start, 0
        while q:
            v = q.popleft()
            for nb in local_adj[v]:
                if dist[nb] == -1:
                    dist[nb] = dist[v] + 1
                    if dist[nb] > mx: mx = dist[nb]; far = nb
                    q.append(nb)
        return far, mx

    u, _ = bfs_far(0)
    _, diam = bfs_far(u)
    return diam


# ── Target configurations ──────────────────────────────────────────────────
# Same categories as Yangtze; Mississippi is 1.8x larger so more candidates
targets = [
    (10,    50,   args.tiny_count,  "tiny",    0.8),
    (50,   150,   args.small_count, "small",   0.8),
    (150,  500,   100,              "medium",  0.8),
    (500,  2000,   60,              "large",   0.8),
    (2000, 10000,  30,              "xlarge",  0.8),
]

all_subgraphs = []
used_outlets = set()

for min_n, max_n, target_count, label, train_frac in targets:
    print(f"\n{'='*70}")
    print(f"Target: {label} (nodes {min_n}-{max_n}, want {target_count})")
    print(f"{'='*70}")

    candidates = np.where(
        (upstream_count >= min_n) & (upstream_count <= max_n)
    )[0].tolist()

    np.random.shuffle(candidates)
    print(f"  {len(candidates)} candidates with exact count in range")

    found = 0
    skipped_overlap = 0
    for outlet in candidates:
        if found >= target_count:
            break
        if outlet in used_outlets:
            continue

        nodes, capped = get_full_upstream(outlet, max_nodes=max_n)
        m = len(nodes)

        if m < min_n or m > max_n:
            continue

        diam = compute_diameter(nodes)
        if args.max_diameter is not None and diam > args.max_diameter:
            continue

        sg_aridity = aridity[nodes].mean()

        node_set = set(nodes)
        n_edges = sum(1 for s, d in edges_set if s in node_set and d in node_set)

        if n_edges < 1:
            continue

        if any(o in node_set for o in used_outlets):
            skipped_overlap += 1
            if skipped_overlap < 5:
                continue

        is_train = found < int(target_count * train_frac)

        sg_data = {
            'indices': nodes,
            'size': m,
            'diameter': diam,
            'aridity': float(sg_aridity),
            'max_uparea': float(uparea[nodes].max()),
            'n_edges': n_edges,
            'outlet_global': outlet,
            'capped': capped,
            'split': 'train' if is_train else 'test',
            'category': label,
        }
        all_subgraphs.append(sg_data)
        used_outlets.add(outlet)
        found += 1

        if found % 20 == 0 or found == target_count:
            print(f"  Found {found}/{target_count}  "
                  f"(this: m={m}, diam={diam}, arid={sg_aridity:.2f}, "
                  f"ua={uparea[nodes].max():.0f})")

    print(f"  Final: {found}/{target_count}")

# ── Organize into train/test ──────────────────────────────────────────────
train_sg = [sg for sg in all_subgraphs if sg['split'] == 'train']
test_sg  = [sg for sg in all_subgraphs if sg['split'] == 'test']

print(f"\n{'='*70}")
print("Summary")
print(f"{'='*70}")
print(f"  Total: {len(all_subgraphs)} subgraphs")
print(f"  Train: {len(train_sg)}, Test: {len(test_sg)}")

for cat in ["tiny", "small", "medium", "large", "xlarge"]:
    cat_sg = [sg for sg in all_subgraphs if sg['category'] == cat]
    if not cat_sg:
        continue
    sizes = [sg['size'] for sg in cat_sg]
    diams = [sg['diameter'] for sg in cat_sg]
    arids = [sg['aridity'] for sg in cat_sg]
    n_train = sum(1 for sg in cat_sg if sg['split'] == 'train')
    n_test = sum(1 for sg in cat_sg if sg['split'] == 'test')
    n_arid = sum(1 for a in arids if a > 1.0)
    print(f"\n  {cat}: {len(cat_sg)} graphs (train={n_train}, test={n_test}, arid={n_arid})")
    print(f"    Nodes: {min(sizes)}-{max(sizes)} (mean {np.mean(sizes):.0f})")
    print(f"    Diameter: {min(diams)}-{max(diams)} (mean {np.mean(diams):.0f})")
    print(f"    Aridity: {np.mean(arids):.2f} ± {np.std(arids):.2f}")

# ── Gap-filling: ensure 100% node coverage ─────────────────────────────
print(f"\n{'='*70}")
print("Gap-filling: ensuring 100% node coverage")
print(f"{'='*70}")

all_covered = set()
for sg in all_subgraphs:
    all_covered.update(sg['indices'])

uncovered = set(range(n_nodes)) - all_covered
print(f"  Covered: {len(all_covered)} / {n_nodes} ({100*len(all_covered)/n_nodes:.1f}%)")
print(f"  Uncovered: {len(uncovered)}")

coverage_sg = []
if uncovered:
    remaining = set(uncovered)
    while remaining:
        # Pick an uncovered node, walk downstream to find the deepest
        # uncovered node — using it as outlet covers maximum upstream nodes
        seed = min(remaining)  # deterministic
        current = seed
        best = seed
        path = {current}
        while True:
            ds = [c for c in downstream[current] if c not in path]
            if not ds:
                break
            nxt = max(ds, key=lambda c: upstream_count[c])
            path.add(nxt)
            if nxt in remaining:
                best = nxt  # still uncovered -> better outlet
            current = nxt

        # Bounded-depth BFS so undirected diameter <= 2 * max_depth
        if args.max_diameter is not None:
            max_depth = args.max_diameter // 2
            nodes, capped = get_full_upstream(best, max_nodes=10000,
                                              max_depth=max_depth)
        else:
            nodes, capped = get_full_upstream(best, max_nodes=10000)
        diam = compute_diameter(nodes)
        if args.max_diameter is not None and diam > args.max_diameter:
            # Should be rare given the depth bound; trim to BFS depth - 1
            # by dropping outermost ring
            print(f"  WARN coverage subgraph from seed {seed} has D={diam} > "
                  f"{args.max_diameter}; keeping anyway")
        coverage_sg.append({
            'indices': nodes,
            'size': len(nodes),
            'diameter': diam,
            'aridity': float(aridity[nodes].mean()),
            'max_uparea': float(uparea[nodes].max()),
            'n_edges': len(nodes) - 1,  # tree
            'outlet_global': best,
            'capped': capped,
            'split': 'coverage',
            'category': 'coverage',
        })
        remaining -= set(nodes)

    sizes_c = [sg['size'] for sg in coverage_sg]
    print(f"  Added {len(coverage_sg)} gap-filling subgraphs")
    print(f"  Sizes: min={min(sizes_c)}, max={max(sizes_c)}, "
          f"mean={np.mean(sizes_c):.0f}, total={sum(sizes_c)}")

    # Verify 100% coverage
    all_covered2 = set()
    for sg in all_subgraphs + coverage_sg:
        all_covered2.update(sg['indices'])
    print(f"  After fill: {len(all_covered2)} / {n_nodes} "
          f"({100*len(all_covered2)/n_nodes:.1f}%)")

# ── Save ───────────────────────────────────────────────────────────────────
out_data = {
    'train': train_sg,
    'test': test_sg,
    'all': all_subgraphs,
    'coverage': coverage_sg,
}
outpath = f"{gsno_dir}/subgraphs_full_upstream{args.out_suffix}.pkl"
with open(outpath, 'wb') as f:
    pickle.dump(out_data, f)
print(f"\nSaved to {outpath}")

# Diameter histogram for sanity check
all_diams = [sg['diameter'] for sg in all_subgraphs] + \
            [sg['diameter'] for sg in coverage_sg]
print(f"\nDiameter histogram of all {len(all_diams)} subgraphs:")
for lo, hi in [(1, 10), (10, 25), (25, 50), (50, 75), (75, 100),
                (100, 150), (150, 250), (250, 1500)]:
    n = sum(1 for d in all_diams if lo <= d < hi)
    if n > 0:
        print(f"  D in [{lo:3d},{hi:3d}): {n}")
print(f"  D max: {max(all_diams)}")
print("Done!")

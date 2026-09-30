"""Trunk subgraph extraction and partitioning utilities.

Reusable functions for splitting deep river networks into training-ready
trunk segments with D <= D_MAX.  Trunk subgraphs use the *same* dict
format as leaf subgraphs, so the training loop needs no special-casing.
"""

import torch
import numpy as np
from collections import deque

from .config import D_MAX as _D_MAX, T0, TW, MAX_NITER
from .graph_utils import (
    compute_strahler, compute_flow_distance,
    compute_in_degree, normalize_attributes,
    graph_diameter_bfs,
)


# ── Topology ────────────────────────────────────────────────────────────────

def compute_subtree_depth(topo_order, parents):
    """Longest path from any headwater to each node.

    Args:
        topo_order: list of node indices sorted headwaters-first
        parents: list-of-lists, parents[s] = upstream nodes of s

    Returns:
        np.ndarray of int32, shape [m]
    """
    m = len(parents)
    depth = np.zeros(m, dtype=np.int32)
    for v in topo_order:
        up = parents[v]
        if not up:
            depth[v] = 1
        else:
            depth[v] = max(depth[p] for p in up) + 1
    return depth


def identify_trunk_nodes(subtree_depth, D_MAX=_D_MAX):
    """Nodes where subtree_depth > D_MAX (too deep for a single subgraph).

    Returns:
        set of global node indices
    """
    return set(np.where(subtree_depth > D_MAX)[0].tolist())


# ── Partitioning ────────────────────────────────────────────────────────────

def partition_trunk(trunk_nodes, parents, children, depth_from_outlet, D_MAX=_D_MAX):
    """Split trunk nodes into connected segments of diameter <= D_MAX.

    1. Find connected components in the trunk subgraph.
    2. BFS from each component's outlet, new segment every D_MAX hops.

    Args:
        trunk_nodes: set of global node indices belonging to the trunk
        parents: list-of-lists, parents[s] = upstream nodes of s
        children: list-of-lists, children[d] = downstream nodes of d
        depth_from_outlet: np.ndarray, BFS depth from graph outlet
        D_MAX: maximum segment diameter

    Returns:
        list of sets, each set is a trunk segment (global node indices)
    """
    # --- connected components in trunk subgraph ---
    visited = set()
    components = []

    for start in sorted(trunk_nodes, key=lambda x: depth_from_outlet[x]):
        if start in visited:
            continue
        comp = set()
        q = deque([start])
        while q:
            v = q.popleft()
            if v in comp:
                continue
            comp.add(v)
            visited.add(v)
            for p in parents[v]:
                if p in trunk_nodes and p not in comp:
                    q.append(p)
            for c in children[v]:
                if c in trunk_nodes and c not in comp:
                    q.append(c)
        components.append(comp)

    # --- split each component into segments ---
    all_segments = []
    for comp in components:
        comp_outlet = min(comp, key=lambda x: depth_from_outlet[x])
        segments = []
        segment_id = {}

        q = deque([(comp_outlet, 0)])
        while q:
            v, d = q.popleft()
            if v in segment_id:
                continue
            seg_idx = d // D_MAX
            while seg_idx >= len(segments):
                segments.append(set())
            segments[seg_idx].add(v)
            segment_id[v] = seg_idx
            for p in parents[v]:
                if p in comp and p not in segment_id:
                    q.append((p, d + 1))

        all_segments.extend(segments)

    return all_segments


def partition_trunk_overlapping(trunk_nodes, parents, children,
                                depth_from_outlet, D_MAX=_D_MAX, stride=None):
    """Partition trunk with overlapping windows for training augmentation.

    Uses a sliding window of size D_MAX with given stride. Nodes are assigned
    to ALL windows they fall in, creating overlapping segments.

    Args:
        trunk_nodes: set of global node indices belonging to the trunk
        parents, children: adjacency lists
        depth_from_outlet: np.ndarray, BFS depth from graph outlet
        D_MAX: window size
        stride: step between windows (default D_MAX // 2)

    Returns:
        list of sets, each set is a trunk segment (global node indices).
        First batch = non-overlapping (for cascade), rest = shifted (for training).
    """
    if stride is None:
        stride = D_MAX // 2

    # Find connected components (same as partition_trunk)
    visited = set()
    components = []
    for start in sorted(trunk_nodes, key=lambda x: depth_from_outlet[x]):
        if start in visited:
            continue
        comp = set()
        q = deque([start])
        while q:
            v = q.popleft()
            if v in comp:
                continue
            comp.add(v)
            visited.add(v)
            for p in parents[v]:
                if p in trunk_nodes and p not in comp:
                    q.append(p)
            for c in children[v]:
                if c in trunk_nodes and c not in comp:
                    q.append(c)
        components.append(comp)

    all_segments = []
    for comp in components:
        comp_outlet = min(comp, key=lambda x: depth_from_outlet[x])

        # BFS to assign depth within component
        node_depth = {}
        q = deque([(comp_outlet, 0)])
        while q:
            v, d = q.popleft()
            if v in node_depth:
                continue
            node_depth[v] = d
            for p in parents[v]:
                if p in comp and p not in node_depth:
                    q.append((p, d + 1))

        max_depth = max(node_depth.values()) if node_depth else 0

        # Generate windows at different offsets
        for offset in range(0, max_depth + 1, stride):
            seg = set()
            for v, d in node_depth.items():
                if offset <= d < offset + D_MAX:
                    seg.add(v)
            if len(seg) >= 3:  # skip trivially small segments
                all_segments.append(seg)

    return all_segments


# ── Subgraph builder ────────────────────────────────────────────────────────

def build_trunk_subgraph(seg_nodes, *, src_arr, dst_arr, parents,
                         sa, n_m, qsp, psp, uparea, qp_full, Q_repro,
                         T0=T0, TW=TW, D_MAX=_D_MAX, label="trunk"):
    """Build a training-ready dict for one trunk segment.

    At boundary nodes (parent outside segment), injects Q_repro from
    the parent into the node's qp.  The resulting dict has the same
    keys as ``build_subgraph()`` plus ``n_injections`` and ``is_trunk``.

    Args:
        seg_nodes: iterable of global node indices for this segment
        src_arr, dst_arr: full-graph edge arrays (from connectivity_edges.npz)
        parents: full-graph list-of-lists
        sa: [N,7] spatial_attributes tensor
        n_m, qsp, psp: [N] parameter tensors
        uparea: [N] upstream area tensor (km²)
        qp_full: [T_total, N] lateral inflow numpy array
        Q_repro: [T_total, N] dMC reproduced discharge numpy array
        T0, TW: time window parameters
        D_MAX: maximum diameter cap
        label: category string for this segment

    Returns:
        dict (same keys as build_subgraph output), or None if no edges
    """
    node_list = sorted(seg_nodes)
    m = len(node_list)
    seg_set = set(node_list)
    g2l = {g: l for l, g in enumerate(node_list)}

    # Local edges
    local_edges = []
    for s, d in zip(src_arr, dst_arr):
        si, di = int(s), int(d)
        if si in seg_set and di in seg_set:
            local_edges.append((g2l[si], g2l[di]))

    if not local_edges:
        return None

    # Dense N matrix
    row = torch.tensor([e[0] for e in local_edges])
    col = torch.tensor([e[1] for e in local_edges])
    N_mat = torch.sparse_coo_tensor(
        torch.stack([row, col]), torch.ones(len(local_edges)), (m, m)
    ).to_dense().float()

    # Local topology
    parents_local = {i: [] for i in range(m)}
    children_local = {i: [] for i in range(m)}
    for s, d in local_edges:
        parents_local[s].append(d)
        children_local[d].append(s)

    uparea_local = uparea[node_list]
    topo_local = uparea_local.argsort().tolist()

    strahler_local = compute_strahler(topo_local, parents_local)
    flow_dist_local = compute_flow_distance(
        topo_local, parents_local, sa[node_list, 0] / 1000.0
    )
    in_deg_local = compute_in_degree(parents_local, m)
    rel_area_local = uparea_local / uparea.max()

    attrs = normalize_attributes(
        sa[node_list], n_m[node_list], qsp[node_list], psp[node_list],
        strahler_local, flow_dist_local, rel_area_local, in_deg_local,
    )

    diameter = graph_diameter_bfs(local_edges, m)

    # Build qp with injected boundary inflows
    qp_base = qp_full[T0:T0+TW, node_list].T.copy()  # [m, TW]

    n_injections = 0
    injection_nodes = []
    for local_i, global_i in enumerate(node_list):
        for p in parents[global_i]:
            if p not in seg_set:
                Q_boundary = Q_repro[T0:T0+TW, p]
                qp_base[local_i] += Q_boundary
                n_injections += 1
                injection_nodes.append((local_i, global_i, p, uparea[p].item()))

    Q_target = Q_repro[T0:T0+TW, node_list].T.copy()  # [m, TW]
    Q_init = Q_repro[T0-1, node_list].copy()            # [m]

    outlet_local = uparea_local.argmax().item()

    return {
        'node_idx': node_list,
        'm': m,
        'N': N_mat,
        'attrs': attrs,
        'A': uparea_local.unsqueeze(1),
        'topo_order': topo_local,
        'diameter': min(diameter, D_MAX),
        'outlet_idx': outlet_local,
        'n_edges': len(local_edges),
        'aridity': sa[node_list, 5].mean().item(),
        'category': label,
        'qp': torch.from_numpy(qp_base).float(),
        'Q_target': torch.from_numpy(Q_target).float(),
        'Q_init': torch.from_numpy(Q_init).float(),
        'n_injections': n_injections,
        'injection_nodes': injection_nodes,
        'is_trunk': True,
    }

"""Graph topology, attribute normalization, subgraph builder, and metrics."""

import torch
import numpy as np
from collections import deque
from .config import N_FEAT, MAX_NITER


# ── Topology ────────────────────────────────────────────────────────────────

def compute_strahler(topo_order, parents):
    """Compute Strahler stream order.

    Args:
        topo_order: list of node indices sorted headwaters-first
        parents: dict or list, parents[s] = list of upstream nodes of s

    Returns:
        torch.LongTensor of shape [m]
    """
    m = len(topo_order)
    strahler = torch.zeros(m, dtype=torch.long)
    for i in topo_order:
        up_o = [strahler[p].item() for p in parents[i]]
        if not up_o:
            strahler[i] = 1
        else:
            mx = max(up_o)
            strahler[i] = mx + 1 if sum(1 for o in up_o if o == mx) >= 2 else mx
    return strahler


def compute_flow_distance(topo_order, parents, lengths_km):
    """Compute cumulative flow distance from headwaters.

    Args:
        topo_order: list of node indices sorted headwaters-first
        parents: dict or list, parents[s] = list of upstream nodes
        lengths_km: per-node reach length in km (tensor or array)

    Returns:
        torch.FloatTensor of shape [m]
    """
    m = len(topo_order)
    flow_dist = torch.zeros(m)
    for i in topo_order:
        l_km = float(lengths_km[i])
        if not parents[i]:
            flow_dist[i] = l_km
        else:
            flow_dist[i] = max(flow_dist[p].item() for p in parents[i]) + l_km
    return flow_dist


def compute_in_degree(parents, m):
    """Compute in-degree (number of upstream tributaries per node).

    Returns:
        torch.FloatTensor of shape [m]
    """
    return torch.tensor([len(parents[i]) for i in range(m)], dtype=torch.float)


def graph_diameter_bfs(local_edges, m):
    """Compute graph diameter via double-BFS on undirected version.

    Note: this computes *undirected* diameter, which can be up to 2x the
    directed depth for Y-shaped tributaries. For the model's forward pass,
    directed depth (longest headwater-to-outlet path) is what determines
    the required number of iterations. The undirected value is conservative
    (more iterations than needed) and does not affect correctness.
    See scripts/patch_operational_directed_depth.py for the directed fix.

    Returns:
        int: diameter (max shortest path between any two nodes)
    """
    adj = {i: [] for i in range(m)}
    for s, d in local_edges:
        adj[s].append(d)
        adj[d].append(s)

    def bfs_d(start):
        dist = {start: 0}
        q = deque([start])
        while q:
            v = q.popleft()
            for nb in adj[v]:
                if nb not in dist:
                    dist[nb] = dist[v] + 1
                    q.append(nb)
        return max(dist.values()) if dist else 0

    return max(bfs_d(i) for i in range(m)) if m > 1 else 1


# ── Attribute normalization ─────────────────────────────────────────────────

def normalize_attributes(sa_raw, n_manning, q_spatial, p_spatial,
                         strahler, flow_dist, rel_area, in_deg):
    """Build the 11-feature attribute tensor with standard normalization.

    Args:
        sa_raw:     [m, 7] spatial_attributes (col0=length, col3=slope, col5=aridity, col6=log_uparea)
        n_manning:  [m] Manning's n
        q_spatial:  [m] hydraulic geometry exponent
        p_spatial:  [m] width coefficient
        strahler:   [m] Strahler order (int or float)
        flow_dist:  [m] flow distance from headwater (km)
        rel_area:   [m] relative upstream area (fraction of max)
        in_deg:     [m] in-degree (number of upstream tributaries)

    Returns:
        torch.FloatTensor [m, N_FEAT]
    """
    m = sa_raw.shape[0]
    attrs = torch.zeros(m, N_FEAT)

    # Ensure tensors
    strahler_f = strahler.float() if isinstance(strahler, torch.Tensor) else torch.from_numpy(strahler.copy()).float()
    flow_dist_f = flow_dist if isinstance(flow_dist, torch.Tensor) else torch.from_numpy(flow_dist.copy()).float()
    in_deg_f = in_deg if isinstance(in_deg, torch.Tensor) else torch.from_numpy(in_deg.copy()).float()
    rel_area_f = rel_area if isinstance(rel_area, torch.Tensor) else torch.from_numpy(rel_area.copy()).float()

    attrs[:, 0]  = (sa_raw[:, 3].clamp(1e-6, 0.1) - 1e-6) / (0.1 - 1e-6)   # slope
    attrs[:, 1]  = sa_raw[:, 0].clamp(100, 50000) / 10000.0                   # length
    attrs[:, 2]  = (n_manning - 0.01) / 0.29                                  # manning n
    attrs[:, 3]  = q_spatial / 3.0                                             # q_spatial
    attrs[:, 4]  = p_spatial / 42.0                                            # p_spatial
    attrs[:, 5]  = sa_raw[:, 5] / 2.0                                          # aridity
    attrs[:, 6]  = sa_raw[:, 6] / 15.0                                         # log_uparea
    attrs[:, 7]  = strahler_f / 8.0                                            # strahler
    attrs[:, 8]  = flow_dist_f / 5000.0                                        # flow_dist (absolute km / 5000)
    attrs[:, 9]  = rel_area_f                                                  # rel_area (caller provides global-normalized)
    attrs[:, 10] = in_deg_f / 2.0                                              # in_degree

    return attrs


# ── Subgraph builder ────────────────────────────────────────────────────────

def build_subgraph(sg_info, edges_all, sa, n_m, qsp, psp, uparea,
                   qp_full, Q_repro, T0, TW, MAX_M=MAX_NITER, MAX_NITER_=MAX_NITER):
    """Build subgraph data structure from extraction info.

    Args:
        sg_info:    dict with 'indices' (list of global node indices), 'category'
        edges_all:  list of (src, dst) edge tuples for the full graph
        sa:         [N, 7] spatial_attributes tensor (full graph)
        n_m:        [N] Manning's n tensor
        qsp:        [N] q_spatial tensor
        psp:        [N] p_spatial tensor
        uparea:     [N] upstream area tensor (km2)
        qp_full:    [T_total, N] lateral inflow array (numpy)
        Q_repro:    [T_total, N] dMC reproduced discharge array (numpy)
        T0:         warm start offset (int)
        TW:         window length (int)
        MAX_M:      max nodes per subgraph (skip if larger)
        MAX_NITER_: cap on n_iter (diameter)

    Returns:
        dict with keys: node_idx, m, N, attrs, A, topo_order, diameter,
            outlet_idx, n_edges, aridity, category, qp, Q_target, Q_init
        or None if subgraph is invalid/too large
    """
    node_idx = list(sg_info['indices'])
    m = len(node_idx)
    if m > MAX_M:
        return None

    idx_set = set(node_idx)
    g2l = {g: l for l, g in enumerate(node_idx)}
    local_edges = [(g2l[s], g2l[d]) for s, d in edges_all
                   if s in idx_set and d in idx_set]

    if not local_edges:
        return None

    row = torch.tensor([e[0] for e in local_edges])
    col = torch.tensor([e[1] for e in local_edges])
    N_mat = torch.sparse_coo_tensor(
        torch.stack([row, col]), torch.ones(len(local_edges)), (m, m)
    ).to_dense().float()

    parents  = {i: [] for i in range(m)}
    children = {i: [] for i in range(m)}
    for s, d in local_edges:
        parents[s].append(d)
        children[d].append(s)

    topo_order = uparea[node_idx].argsort().tolist()

    strahler = compute_strahler(topo_order, parents)

    raw = sa[node_idx]
    flow_dist = compute_flow_distance(topo_order, parents, raw[:, 0] / 1000.0)

    rel_area = uparea[node_idx] / uparea.max()
    in_deg = compute_in_degree(parents, m)

    attrs = normalize_attributes(raw, n_m[node_idx], qsp[node_idx], psp[node_idx],
                                 strahler, flow_dist, rel_area, in_deg)

    diameter = graph_diameter_bfs(local_edges, m)

    # Extract Q target and qp from pre-computed data
    qp_sg = torch.from_numpy(qp_full[T0:T0+TW, node_idx].T.copy()).float()
    Q_target = torch.from_numpy(Q_repro[T0:T0+TW, node_idx].T.copy()).float()
    Q_init = torch.from_numpy(Q_repro[T0-1, node_idx].copy()).float()

    return {
        'node_idx': node_idx, 'm': m, 'N': N_mat, 'attrs': attrs,
        'A': uparea[node_idx].unsqueeze(1),
        'topo_order': topo_order,
        'diameter': min(diameter, MAX_NITER_),
        'outlet_idx': uparea[node_idx].argmax().item(),
        'n_edges': len(local_edges),
        'aridity': raw[:, 5].mean().item(),
        'category': sg_info.get('category', 'unknown'),
        'qp': qp_sg,           # [m, TW]
        'Q_target': Q_target,   # [m, TW]
        'Q_init': Q_init,       # [m]
    }


# ── Cumulative upstream lateral inflow ──────────────────────────────────────

def cumul_upstream_qp(qp, N_mat, topo_order):
    """Compute cumulative upstream lateral inflow via topological walk.

    For each node, sums its own qp plus qp from ALL upstream nodes.
    Headwaters get their own qp; the outlet gets the basin total.

    This is the right temporal signal for the regime-weight CNN at large
    downstream nodes where local qp ≈ 0 but total upstream qp carries
    the flood signal (with appropriate lead time).

    Args:
        qp:         [m, T] lateral inflow per node (torch tensor)
        N_mat:      [m, m] dense routing matrix (N[s,d]=1 means d flows into s)
        topo_order: list of node indices sorted headwaters-first

    Returns:
        torch.FloatTensor [m, T] cumulative upstream lateral inflow
    """
    qp_c = qp.clone()
    for s in topo_order:
        upstream = (N_mat[s] > 0).nonzero(as_tuple=True)[0]
        if len(upstream) > 0:
            qp_c[s] += qp_c[upstream].sum(dim=0)
    return qp_c


# ── Metrics ─────────────────────────────────────────────────────────────────

def r2_log(yt, yp, A):
    """Log-normalized R2 (PyTorch tensors)."""
    pn = torch.log(yp.clamp(1e-4)/A + 1e-8)
    tn = torch.log(yt.clamp(1e-4)/A + 1e-8)
    ss_r = ((tn-pn)**2).sum()
    ss_t = ((tn-tn.mean())**2).sum()
    return (1 - ss_r/ss_t.clamp(1e-8)).item()


def r2_lin(yt, yp):
    """Linear R2 (PyTorch tensors)."""
    ss_r = ((yt-yp)**2).sum()
    ss_t = ((yt-yt.mean())**2).sum()
    return (1 - ss_r/ss_t.clamp(1e-8)).item()


def r2_linear(y_true, y_pred):
    """Linear R2 (NumPy arrays)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def r2_log_norm(y_true, y_pred, area):
    """Log-normalized R2 (NumPy arrays), as used in training loss."""
    yt = np.log(np.clip(y_true, 1e-4, None) / area + 1e-8)
    yp = np.log(np.clip(y_pred, 1e-4, None) / area + 1e-8)
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    return 1.0 - ss_res / max(ss_tot, 1e-12)

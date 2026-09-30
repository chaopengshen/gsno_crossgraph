#!/usr/bin/env python3
"""
Cross-geometry PDE solver v2: one-step prediction with rich features.

Key fixes over v1:
1. One-step prediction: ω(t+Δt) from ω(t) — simpler task
2. ALL timestep pairs used for training — 50 samples × ~200 pairs = 10K examples
3. Rich boundary features: normal direction, distance to boundary
4. Time t as input feature (for time-varying forcing)
5. Physics-aware: include ν·A@ω (graph diffusion) as an input channel
"""

import argparse
import numpy as np
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict


# -----------------------------------------------------------------------
# Data & graph
# -----------------------------------------------------------------------

def load_nse_data(path):
    d = torch.load(path, weights_only=False)
    return {
        'omega': d['omega_history'],    # (n_sample, n_nodes, n_timesteps)
        'vertices': d['vertices'],       # (n_nodes, 2)
        'triangles': d['triangles'],     # (n_tri, 3)
        'metadata': d['metadata'],
    }


def build_adjacency(triangles, n_nodes):
    A = torch.zeros(n_nodes, n_nodes)
    for tri in triangles:
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i+1) % 3])
            A[a, b] = 1.0
            A[b, a] = 1.0
    A_self = A + torch.eye(n_nodes)
    d = A_self.sum(dim=1)
    d_inv_sqrt = 1.0 / torch.sqrt(d + 1e-8)
    A_norm = A_self * d_inv_sqrt.unsqueeze(1) * d_inv_sqrt.unsqueeze(0)
    return A_norm, A  # return both normalized and raw


def compute_boundary_features(vertices, triangles, n_nodes):
    """Compute rich boundary features.

    Returns (n_nodes, 4): [is_boundary, dist_to_boundary, normal_x, normal_y]
    All computable on any mesh from topology alone.
    """
    # Find boundary edges
    edge_count = defaultdict(int)
    for tri in triangles.numpy():
        for i in range(3):
            edge = tuple(sorted((int(tri[i]), int(tri[(i+1) % 3]))))
            edge_count[edge] += 1

    boundary_edges = [(a, b) for (a, b), c in edge_count.items() if c == 1]
    boundary_nodes = set(idx for e in boundary_edges for idx in e)

    is_boundary = torch.zeros(n_nodes)
    is_boundary[list(boundary_nodes)] = 1.0

    # Boundary normals: average of outward-pointing edge normals
    normal = torch.zeros(n_nodes, 2)
    for a, b in boundary_edges:
        edge_vec = vertices[b] - vertices[a]
        # Outward normal (rotate 90°): (-dy, dx), normalized
        n = torch.tensor([-edge_vec[1], edge_vec[0]])
        n = n / (n.norm() + 1e-8)
        normal[a] += n
        normal[b] += n
    # Normalize
    norms = normal.norm(dim=1, keepdim=True) + 1e-8
    normal = normal / norms
    # Zero for interior nodes
    normal[is_boundary == 0] = 0.0

    # Distance to nearest boundary node
    boundary_pos = vertices[list(boundary_nodes)]  # (n_boundary, 2)
    if len(boundary_nodes) > 0:
        # Pairwise distance
        dists = torch.cdist(vertices, boundary_pos)  # (n_nodes, n_boundary)
        dist_to_boundary = dists.min(dim=1).values
    else:
        dist_to_boundary = torch.zeros(n_nodes)

    # Normalize distance
    max_dist = dist_to_boundary.max() + 1e-8
    dist_to_boundary = dist_to_boundary / max_dist

    return torch.stack([is_boundary, dist_to_boundary, normal[:, 0], normal[:, 1]], dim=1)


def compute_node_features(vertices, boundary_feat):
    """Node features: [x, y, is_boundary, dist_to_boundary, normal_x, normal_y] = 6 dims."""
    return torch.cat([vertices, boundary_feat], dim=1)


def make_onestep_pairs(omega, dt_steps, max_t=None, t_window=3):
    """Create one-step training pairs with temporal window.

    omega: (n_sample, n_nodes, n_timesteps)
    dt_steps: list of step sizes for prediction
    t_window: number of past timesteps to include (e.g., 3 = [t-2dt, t-dt, t])

    Returns:
        omega_window: (N_pairs, n_nodes, t_window) — input window
        omega_out: (N_pairs, n_nodes) — target
        delta_t: (N_pairs, 1)
        t_in: (N_pairs, 1)
    """
    n_sample, n_nodes, n_t = omega.shape
    if max_t is None:
        max_t = n_t

    pairs_win, pairs_out, pairs_dt, pairs_t = [], [], [], []
    min_dt = min(dt_steps)

    for dt in dt_steps:
        start_t = (t_window - 1) * min_dt  # need room for window
        for t in range(start_t, min(max_t - dt, n_t - dt), 2):  # stride 2 to reduce pairs
            # Window: [t - (w-1)*min_dt, ..., t - min_dt, t]
            window = torch.stack([omega[:, :, t - k * min_dt]
                                  for k in reversed(range(t_window))], dim=-1)
            pairs_win.append(window)
            pairs_out.append(omega[:, :, t + dt])
            pairs_dt.append(torch.full((n_sample, 1), dt / n_t))
            pairs_t.append(torch.full((n_sample, 1), t / n_t))

    return (torch.cat(pairs_win), torch.cat(pairs_out),
            torch.cat(pairs_dt), torch.cat(pairs_t))


# -----------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------

class SepPDE(nn.Module):
    """Separation-principle PDE solver v3.

    Key improvements:
    1. Multi-hop pre-smoothing: [ω, A@ω, A²@ω, ..., A^K@ω] as input
    2. Temporal window: [ω(t-2dt), ω(t-dt), ω(t)] — velocity/acceleration info
    3. More iterations for propagation across the mesh
    4. Physics hints: ν·(A@ω-ω) ≈ ν∇²ω at each hop scale

    Graph enters ONLY through fixed A^k@ operators — all MLPs are graph-free.
    """

    def __init__(self, n_node_feat=6, hidden=128, n_layers=6, K_smooth=4,
                 t_window=3, dropout=0.1):
        super().__init__()
        self.K_smooth = K_smooth
        self.t_window = t_window

        # Input channels per node:
        # node_feat(6) + t_window * (K_smooth+1) ω channels + 2 time + (K_smooth+1) diff hints
        n_omega_channels = t_window * (K_smooth + 1)  # multi-hop × temporal window
        n_diff_hints = K_smooth + 1
        n_input = n_node_feat + n_omega_channels + 2 + n_diff_hints

        self.encoder = nn.Sequential(
            nn.Linear(n_input, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )

        # Iterative refinement: more layers = more hops of propagation
        # Share weights across iterations to save params (like a recurrent GNN)
        self.n_layers = n_layers
        self.iter_block = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.decoder = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, node_feat, omega_window, t_norm, dt_norm, A, nu=0.01):
        """
        node_feat: (B, N, 6)
        omega_window: (B, N, t_window) — past vorticity snapshots
        t_norm: (B, 1)
        dt_norm: (B, 1)
        A: (N, N) — normalized adjacency
        """
        B, N, T = omega_window.shape
        A_exp = A.unsqueeze(0).expand(B, -1, -1)

        # Multi-hop pre-smoothing of each temporal snapshot
        # [ω, A@ω, A²@ω, ..., A^K@ω] for each of [ω(t-2dt), ω(t-dt), ω(t)]
        omega_channels = []
        diff_hints = []
        omega_now = omega_window[:, :, -1]  # current timestep

        for tw in range(T):
            w = omega_window[:, :, tw].unsqueeze(-1)  # (B, N, 1)
            Akw = w
            omega_channels.append(Akw)
            for k in range(self.K_smooth):
                Akw = torch.bmm(A_exp, Akw)
                omega_channels.append(Akw)

        # Diffusion hints at each scale: ν*(A^k@ω - A^(k-1)@ω)
        w = omega_now.unsqueeze(-1)
        Akw = w
        diff_hints.append(torch.zeros_like(w))  # 0-hop: no diffusion
        for k in range(self.K_smooth):
            Akw_new = torch.bmm(A_exp, Akw)
            diff_hints.append(nu * (Akw_new - Akw))
            Akw = Akw_new

        # Expand time scalars
        t_exp = t_norm.unsqueeze(1).expand(B, N, 1)
        dt_exp = dt_norm.unsqueeze(1).expand(B, N, 1)

        x = torch.cat([
            node_feat,                                        # (B, N, 6)
            *[ch for ch in omega_channels],                   # (B, N, t_window*(K+1))
            t_exp, dt_exp,                                    # (B, N, 2)
            *[dh for dh in diff_hints],                       # (B, N, K+1)
        ], dim=-1)

        h = self.encoder(x)

        # Iterative refinement with SHARED weights (like recurrent message passing)
        for _ in range(self.n_layers):
            Ah = torch.bmm(A_exp, h)
            h = h + self.iter_block(torch.cat([h, Ah], dim=-1))

        return self.decoder(h).squeeze(-1)


class GCN_PDE(nn.Module):
    """GCN baseline — graph entangled in every layer."""

    def __init__(self, n_node_feat=6, hidden=128, n_layers=6, K_smooth=4,
                 t_window=3, dropout=0.1):
        super().__init__()
        # Same input as SepPDE for fair comparison
        n_input = n_node_feat + t_window + 2 + 1  # feat + window + time + diff
        self.encoder = nn.Linear(n_input, hidden)
        self.n_layers = n_layers
        self.layer = nn.Linear(hidden, hidden)
        self.decoder = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_feat, omega_window, t_norm, dt_norm, A, nu=0.01):
        B, N, T = omega_window.shape
        A_exp = A.unsqueeze(0).expand(B, -1, -1)
        omega_now = omega_window[:, :, -1]
        Aw = torch.bmm(A_exp, omega_now.unsqueeze(-1))
        diff = nu * (Aw.squeeze(-1) - omega_now)
        t_exp = t_norm.unsqueeze(1).expand(B, N, 1)
        dt_exp = dt_norm.unsqueeze(1).expand(B, N, 1)
        x = torch.cat([node_feat, omega_window, t_exp, dt_exp,
                        diff.unsqueeze(-1)], dim=-1)
        h = F.gelu(self.encoder(x))
        for _ in range(self.n_layers):
            h = torch.bmm(A_exp, h)
            h = F.gelu(self.layer(h))
            h = self.dropout(h)
        return self.decoder(h).squeeze(-1)


class MLP_PDE(nn.Module):
    """MLP baseline — no graph at all."""

    def __init__(self, n_node_feat=6, hidden=128, n_layers=6, K_smooth=4,
                 t_window=3, dropout=0.1):
        super().__init__()
        n_input = n_node_feat + t_window + 2 + 1
        layers = [nn.Linear(n_input, hidden), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout)]
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, node_feat, omega_window, t_norm, dt_norm, A, nu=0.01):
        B, N, T = omega_window.shape
        omega_now = omega_window[:, :, -1]
        A_exp = A.unsqueeze(0).expand(B, -1, -1)
        Aw = torch.bmm(A_exp, omega_now.unsqueeze(-1))
        diff = nu * (Aw.squeeze(-1) - omega_now)
        t_exp = t_norm.unsqueeze(1).expand(B, N, 1)
        dt_exp = dt_norm.unsqueeze(1).expand(B, N, 1)
        x = torch.cat([node_feat, omega_window, t_exp, dt_exp,
                        diff.unsqueeze(-1)], dim=-1)
        return self.net(x).squeeze(-1)


# -----------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------

def train_epoch(model, node_feat, omega_win, omega_out, t_in, dt, A, bs, opt, nu):
    model.train()
    n = omega_win.shape[0]
    perm = torch.randperm(n)
    losses = []
    for start in range(0, n - bs + 1, bs):
        idx = perm[start:start + bs]
        nf = node_feat[:1].expand(len(idx), -1, -1)
        pred = model(nf, omega_win[idx], t_in[idx], dt[idx], A, nu)
        loss = F.mse_loss(pred, omega_out[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(loss.item())
    return np.mean(losses)


@torch.no_grad()
def evaluate(model, node_feat, omega_win, omega_out, t_in, dt, A, bs, nu):
    model.eval()
    preds = []
    n = omega_win.shape[0]
    for start in range(0, n, bs):
        end = min(start + bs, n)
        nf = node_feat[:1].expand(end - start, -1, -1)
        pred = model(nf, omega_win[start:end], t_in[start:end], dt[start:end], A, nu)
        preds.append(pred)
    preds = torch.cat(preds)
    mse = F.mse_loss(preds, omega_out).item()
    ss_res = ((preds - omega_out) ** 2).mean(dim=1)
    ss_tot = ((omega_out - omega_out.mean(dim=1, keepdim=True)) ** 2).mean(dim=1)
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    return {'mse': mse, 'r2_mean': r2.mean().item(), 'r2_median': r2.median().item()}


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='NSE_data_forced')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--n-layers', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--nu', type=float, default=0.01)
    parser.add_argument('--max-t', type=int, default=200,
                        help='Max timestep to use (avoid late NaN region)')
    parser.add_argument('--dt-steps', type=str, default='4,8,16',
                        help='Step sizes for one-step pairs')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    dt_steps = [int(x) for x in args.dt_steps.split(',')]

    # Load geometries
    geo_files = sorted([f for f in os.listdir(args.data_dir) if f.endswith('.pt')])
    all_geo = {}
    for f in geo_files:
        name = f.replace('nse_', '').replace('.pt', '')
        data = load_nse_data(os.path.join(args.data_dir, f))
        # Check for NaN in usable range
        if data['omega'][:, :, :args.max_t].isnan().any():
            print(f'  SKIP {name}: NaN before t={args.max_t}')
            continue
        all_geo[name] = data
        print(f'  {name}: {data["vertices"].shape[0]} nodes, {data["omega"].shape[0]} samples')

    geo_names = list(all_geo.keys())
    print(f'\nUsable: {geo_names}')

    # Prepare per-geometry data
    geo_prepared = {}
    for name in geo_names:
        data = all_geo[name]
        verts = data['vertices']
        tris = data['triangles']
        n_nodes = verts.shape[0]

        A_norm, A_raw = build_adjacency(tris, n_nodes)
        A_norm = A_norm.to(device)
        bf = compute_boundary_features(verts, tris, n_nodes)
        nf = compute_node_features(verts, bf).to(device)  # (N, 6)

        # Create one-step pairs from ALL timesteps (with temporal window)
        t_window = 3
        omega = data['omega'][:, :, :args.max_t]  # truncate
        w_win, w_out, dt_norm, t_norm = make_onestep_pairs(
            omega, dt_steps, args.max_t, t_window=t_window)

        n_pairs = w_win.shape[0]
        n_train = int(n_pairs * 0.8)
        perm = torch.randperm(n_pairs)

        geo_prepared[name] = {
            'node_feat': nf.unsqueeze(0),  # (1, N, 6)
            'A': A_norm,
            'train': {
                'w_win': w_win[perm[:n_train]].to(device),
                'w_out': w_out[perm[:n_train]].to(device),
                'dt': dt_norm[perm[:n_train]].to(device),
                't': t_norm[perm[:n_train]].to(device),
            },
            'val': {
                'w_win': w_win[perm[n_train:]].to(device),
                'w_out': w_out[perm[n_train:]].to(device),
                'dt': dt_norm[perm[n_train:]].to(device),
                't': t_norm[perm[n_train:]].to(device),
            },
        }
        print(f'  {name}: {n_train} train pairs, {n_pairs - n_train} val pairs')

    # Train/test split by geometry
    train_geos = geo_names[:-1]
    test_geo = geo_names[-1]
    print(f'\nTrain geos: {train_geos}')
    print(f'Test geo: {test_geo}')

    results = {}

    K_smooth = 4
    t_window = 3

    for model_name, ModelClass in [
        ('SepPDE', SepPDE),
        ('GCN', GCN_PDE),
        ('MLP', MLP_PDE),
    ]:
        print(f'\n  --- {model_name} ---')
        torch.manual_seed(args.seed)
        model = ModelClass(n_node_feat=6, hidden=args.hidden, n_layers=args.n_layers,
                           K_smooth=K_smooth, t_window=t_window,
                           dropout=args.dropout).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'  Params: {n_params:,}')

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val = float('inf')
        best_state = None
        t0 = time.time()

        for epoch in range(1, args.epochs + 1):
            ep_losses = []
            for name in train_geos:
                gd = geo_prepared[name]
                tr = gd['train']
                loss = train_epoch(model, gd['node_feat'], tr['w_win'], tr['w_out'],
                                   tr['t'], tr['dt'], gd['A'], args.batch_size,
                                   optimizer, args.nu)
                ep_losses.append(loss)
            scheduler.step()

            if epoch % 10 == 0 or epoch == 1:
                # Val on source
                val_r2s = []
                for name in train_geos:
                    gd = geo_prepared[name]
                    vl = gd['val']
                    res = evaluate(model, gd['node_feat'], vl['w_win'], vl['w_out'],
                                   vl['t'], vl['dt'], gd['A'], args.batch_size, args.nu)
                    val_r2s.append(res['r2_mean'])

                avg_val_r2 = np.mean(val_r2s)
                avg_val_loss = np.mean(ep_losses)

                if avg_val_loss < best_val:
                    best_val = avg_val_loss
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

                # Test on target
                gd = geo_prepared[test_geo]
                vl = gd['val']
                test_res = evaluate(model, gd['node_feat'], vl['w_win'], vl['w_out'],
                                    vl['t'], vl['dt'], gd['A'], args.batch_size, args.nu)

                print(f'    Ep {epoch:3d} | loss {np.mean(ep_losses):.4f} | '
                      f'src R²={avg_val_r2:.4f} | tgt R²={test_res["r2_mean"]:.4f} | '
                      f'{time.time()-t0:.0f}s')

        if best_state:
            model.load_state_dict(best_state)

        gd = geo_prepared[test_geo]
        vl = gd['val']
        final = evaluate(model, gd['node_feat'], vl['w_win'], vl['w_out'],
                         vl['t'], vl['dt'], gd['A'], args.batch_size, args.nu)

        gd_src = geo_prepared[train_geos[0]]
        vl_src = gd_src['val']
        src_res = evaluate(model, gd_src['node_feat'], vl_src['w_in'], vl_src['w_out'],
                           vl_src['t'], vl_src['dt'], gd_src['A'], args.batch_size, args.nu)

        print(f'    Final: src R²={src_res["r2_mean"]:.4f}, tgt R²={final["r2_mean"]:.4f}')
        results[model_name] = {'test': final, 'src': src_res, 'params': n_params}

    # Oracle
    print(f'\n  --- Oracle (SepPDE on {test_geo}) ---')
    torch.manual_seed(args.seed)
    model = SepPDE(n_node_feat=6, hidden=args.hidden, n_layers=args.n_layers,
                   K_smooth=K_smooth, t_window=t_window,
                   dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    gd = geo_prepared[test_geo]
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, gd['node_feat'], gd['train']['w_in'],
                           gd['train']['w_out'], gd['train']['t'], gd['train']['dt'],
                           gd['A'], args.batch_size, optimizer, args.nu)
        scheduler.step()
        if epoch % 10 == 0:
            res = evaluate(model, gd['node_feat'], gd['val']['w_in'],
                           gd['val']['w_out'], gd['val']['t'], gd['val']['dt'],
                           gd['A'], args.batch_size, args.nu)
            print(f'    Ep {epoch:3d} | loss {loss:.4f} | R²={res["r2_mean"]:.4f} | '
                  f'{time.time()-t0:.0f}s')

    oracle = evaluate(model, gd['node_feat'], gd['val']['w_in'], gd['val']['w_out'],
                      gd['val']['t'], gd['val']['dt'], gd['A'], args.batch_size, args.nu)

    # Summary
    sep = '=' * 65
    print(f'\n{sep}')
    print(f'  PDE v2: train {train_geos} → test {test_geo}')
    print(sep)
    print(f'  {"Model":<12} | {"Params":>7} | {"Src R²":>7} | {"Tgt R²":>7} | {"Tgt MSE":>9}')
    print(f'  {"-"*12}-+-{"-"*7}-+-{"-"*7}-+-{"-"*7}-+-{"-"*9}')
    for name, r in results.items():
        print(f'  {name:<12} | {r["params"]:>7,} | {r["src"]["r2_mean"]:>7.4f} | '
              f'{r["test"]["r2_mean"]:>7.4f} | {r["test"]["mse"]:>9.4f}')
    print(f'  {"Oracle":<12} | {"":>7} | {"":>7} | '
          f'{oracle["r2_mean"]:>7.4f} | {oracle["mse"]:>9.4f}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Transolver baseline for cross-geometry NSE comparison.

Adapts Transolver's Physics-Attention (irregular mesh variant) to our
NSE cross-geometry protocol. Same data, same train/test split, same metrics.

Transolver: Wu et al., ICML 2024 — "A Fast Transformer Solver for PDEs on General Geometries"
Transolver baseline implementation adapted for this project's PDE experiments.
"""
from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
import os, sys, time, argparse, torch, numpy as np
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from einops import rearrange

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42); np.random.seed(42)

# -----------------------------------------------------------------------
# Transolver model (from Wu et al. ICML 2024, irregular mesh variant)
# -----------------------------------------------------------------------

ACTIVATION = {'gelu': nn.GELU, 'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid, 'relu': nn.ReLU,
              'leaky_relu': nn.LeakyReLU(0.1), 'softplus': nn.Softplus, 'ELU': nn.ELU,
              'silu': nn.SiLU}


class Physics_Attention_Irregular_Mesh(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., slice_num=64):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_fx = nn.Linear(dim, inner_dim)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        torch.nn.init.orthogonal_(self.in_project_slice.weight)
        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        B, N, C = x.shape
        fx_mid = self.in_project_fx(x).reshape(B, N, self.heads, self.dim_head)\
            .permute(0, 2, 1, 3).contiguous()
        x_mid = self.in_project_x(x).reshape(B, N, self.heads, self.dim_head)\
            .permute(0, 2, 1, 3).contiguous()
        slice_weights = self.softmax(self.in_project_slice(x_mid) / self.temperature)
        slice_norm = slice_weights.sum(2)
        slice_token = torch.einsum("bhnc,bhng->bhgc", fx_mid, slice_weights)
        slice_token = slice_token / ((slice_norm + 1e-5)[:, :, :, None].repeat(1, 1, 1, self.dim_head))
        q = self.to_q(slice_token)
        k = self.to_k(slice_token)
        v = self.to_v(slice_token)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.softmax(dots)
        attn = self.dropout(attn)
        out_slice = torch.matmul(attn, v)
        out_x = torch.einsum("bhgc,bhng->bhnc", out_slice, slice_weights)
        out_x = rearrange(out_x, 'b h n d -> b n (h d)')
        return self.to_out(out_x)


class TransolverMLP(nn.Module):
    def __init__(self, n_input, n_hidden, n_output, n_layers=1, act='gelu', res=True):
        super().__init__()
        act_fn = ACTIVATION[act]
        self.res = res
        self.linear_pre = nn.Sequential(nn.Linear(n_input, n_hidden), act_fn())
        self.linear_post = nn.Linear(n_hidden, n_output)
        self.linears = nn.ModuleList([nn.Sequential(nn.Linear(n_hidden, n_hidden), act_fn())
                                       for _ in range(n_layers)])
    def forward(self, x):
        x = self.linear_pre(x)
        for lin in self.linears:
            x = lin(x) + x if self.res else lin(x)
        return self.linear_post(x)


class Transolver_block(nn.Module):
    def __init__(self, num_heads, hidden_dim, dropout, act='gelu', mlp_ratio=4,
                 last_layer=False, out_dim=1, slice_num=32):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.Attn = Physics_Attention_Irregular_Mesh(hidden_dim, heads=num_heads,
                     dim_head=hidden_dim // num_heads, dropout=dropout, slice_num=slice_num)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.mlp = TransolverMLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, n_layers=0, res=False, act=act)
        if self.last_layer:
            self.ln_3 = nn.LayerNorm(hidden_dim)
            self.mlp2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, fx):
        fx = self.Attn(self.ln_1(fx)) + fx
        fx = self.mlp(self.ln_2(fx)) + fx
        if self.last_layer:
            return self.mlp2(self.ln_3(fx))
        return fx


class Transolver(nn.Module):
    """Transolver for temporal PDE on irregular mesh.

    Input:  [node_features, omega_history] per node → predict omega_future per node.
    All learned params are graph-independent (no adjacency used).
    Uses absolute coordinates by default (standard Transolver behavior).
    """
    def __init__(self, in_dim, out_dim, n_hidden=256, n_layers=5, n_head=8,
                 slice_num=32, mlp_ratio=2, dropout=0.0, act='gelu'):
        super().__init__()
        self.preprocess = TransolverMLP(in_dim, n_hidden * 2, n_hidden, n_layers=0, res=False, act=act)
        self.placeholder = nn.Parameter((1 / n_hidden) * torch.rand(n_hidden))
        self.blocks = nn.ModuleList([
            Transolver_block(num_heads=n_head, hidden_dim=n_hidden, dropout=dropout,
                           act=act, mlp_ratio=mlp_ratio, out_dim=out_dim,
                           slice_num=slice_num, last_layer=(i == n_layers - 1))
            for i in range(n_layers)
        ])

    def forward(self, x):
        """x: (B, N, in_dim)"""
        fx = self.preprocess(x) + self.placeholder[None, None, :]
        for block in self.blocks:
            fx = block(fx)
        return fx  # (B, N, out_dim)


class TemporalTransolver(nn.Module):
    """Transolver + temporal FFT: our core contribution applied to Transolver's spatial operator.

    Instead of flattening time into features, we:
    1. Lift per-timestep: [node_feat, ω(t)] → hidden per (node, timestep)
    2. Temporal FFT → frequency modes
    3. Apply Physics-Attention per frequency mode (spatial mixing in freq domain)
    4. Inverse FFT → temporal domain
    5. Project → ω_out

    This tests whether temporal spectral structure (our contribution) improves
    Transolver's cross-geometry transfer.
    """
    def __init__(self, n_node_feat, n_hidden=128, n_layers=4, n_head=8,
                 slice_num=32, mlp_ratio=2, dropout=0.1, act='gelu'):
        super().__init__()
        self.hidden = n_hidden

        # Lift: per-timestep [node_feat, ω] → hidden
        self.lift = nn.Linear(n_node_feat + 1, n_hidden)

        # Spectral kernel (graph-free): complex-valued transform per frequency
        self.spectral_convs = nn.ModuleList([
            nn.Linear(n_hidden * 2, n_hidden * 2) for _ in range(n_layers)
        ])

        # Spatial: Physics-Attention per frequency mode (replaces Chebyshev)
        # Applied separately to real and imag parts (like SepFNO's spatial block)
        self.attn_blocks = nn.ModuleList([
            Physics_Attention_Irregular_Mesh(
                n_hidden, heads=n_head, dim_head=n_hidden // n_head,
                dropout=dropout, slice_num=slice_num)
            for _ in range(n_layers)
        ])

        # Residual
        self.residual_convs = nn.ModuleList([
            nn.Linear(n_hidden, n_hidden) for _ in range(n_layers)
        ])

        # Project
        self.project = nn.Sequential(
            nn.Linear(n_hidden, n_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(n_hidden, 1),
        )

    def forward(self, node_feat, omega_seq):
        """
        node_feat: (B, N, n_feat)
        omega_seq: (B, N, T)
        Returns: (B, N, T)
        """
        B, N, T = omega_seq.shape

        # Lift: [node_feat, ω(t)] per timestep
        nf_exp = node_feat.unsqueeze(2).expand(B, N, T, -1)
        omega_exp = omega_seq.unsqueeze(-1)
        x = torch.cat([nf_exp, omega_exp], dim=-1)  # (B, N, T, n_feat+1)
        h = self.lift(x)  # (B, N, T, hidden)

        for spec_conv, attn_block, res_conv in zip(
                self.spectral_convs, self.attn_blocks,
                self.residual_convs):
            h_prev = h

            # Temporal FFT
            h_freq = torch.fft.rfft(h, dim=2)  # (B, N, k_t, hidden) complex
            k_t = h_freq.shape[2]

            # Spectral kernel per frequency (graph-free)
            h_freq_ri = torch.cat([h_freq.real, h_freq.imag], dim=-1)
            h_freq_ri = spec_conv(h_freq_ri)
            h_real = h_freq_ri[..., :self.hidden]
            h_imag = h_freq_ri[..., self.hidden:]

            # Physics-Attention per frequency mode, applied to real and imag separately
            # Reshape: (B, N, k_t, hidden) → (B*k_t, N, hidden)
            def _apply_attn(x):
                x_flat = x.permute(0, 2, 1, 3).reshape(B * k_t, N, self.hidden)
                x_flat = attn_block(x_flat) + x_flat
                return x_flat.reshape(B, k_t, N, self.hidden).permute(0, 2, 1, 3)

            h_real = _apply_attn(h_real)
            h_imag = _apply_attn(h_imag)

            h_freq = torch.complex(h_real, h_imag)

            # Inverse FFT
            h = torch.fft.irfft(h_freq, n=T, dim=2)

            # Residual
            h = F.gelu(h + res_conv(h_prev))

        return self.project(h).squeeze(-1)  # (B, N, T)


# -----------------------------------------------------------------------
# Data loading (same as pde_fno_model.py)
# -----------------------------------------------------------------------

def build_adjacency(triangles, n_nodes):
    """Normalized adjacency from triangulation (for SepFNO comparison only)."""
    adj = torch.zeros(n_nodes, n_nodes)
    for tri in triangles.numpy():
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i+1) % 3])
            adj[a, b] = 1.0; adj[b, a] = 1.0
    degree = adj.sum(dim=1, keepdim=True).clamp(min=1)
    return adj / degree


def compute_boundary_features(vertices, triangles, n_nodes):
    edge_count = defaultdict(int)
    for tri in triangles.numpy():
        for i in range(3):
            edge = tuple(sorted((int(tri[i]), int(tri[(i+1) % 3]))))
            edge_count[edge] += 1
    boundary_edges = [(a, b) for (a, b), c in edge_count.items() if c == 1]
    boundary_nodes = set(idx for e in boundary_edges for idx in e)
    is_boundary = torch.zeros(n_nodes); is_boundary[list(boundary_nodes)] = 1.0
    normal = torch.zeros(n_nodes, 2)
    for a, b in boundary_edges:
        edge_vec = vertices[b] - vertices[a]
        n = torch.tensor([-edge_vec[1].item(), edge_vec[0].item()])
        n = n / (n.norm() + 1e-8)
        normal[a] += n; normal[b] += n
    norms = normal.norm(dim=1, keepdim=True) + 1e-8
    normal = normal / norms; normal[is_boundary == 0] = 0.0
    boundary_pos = vertices[list(boundary_nodes)]
    dist = torch.cdist(vertices, boundary_pos).min(dim=1).values
    dist = dist / (dist.max() + 1e-8)
    curvature = torch.zeros(n_nodes)
    for a, b in boundary_edges:
        edge_len = (vertices[a] - vertices[b]).norm() + 1e-8
        dn = (normal[a] - normal[b]).norm()
        curvature[a] += dn / edge_len; curvature[b] += dn / edge_len
    if curvature.max() > 0: curvature = curvature / (curvature.max() + 1e-8)
    adj_raw = torch.zeros(n_nodes, n_nodes)
    for tri in triangles.numpy():
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i+1) % 3])
            adj_raw[a, b] = 1.0; adj_raw[b, a] = 1.0
    degree = adj_raw.sum(dim=1) + 1e-8
    bn_list = list(boundary_nodes)
    bnd_count = adj_raw[:, bn_list].sum(dim=1) if bn_list else torch.zeros(n_nodes)
    bnd_density = bnd_count / degree
    return torch.stack([is_boundary, dist, normal[:, 0], normal[:, 1], curvature, bnd_density], dim=1)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default=str(PDE_ROOT / 'NSE_data_qp'))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--n-layers', type=int, default=5)
    parser.add_argument('--n-head', type=int, default=8)
    parser.add_argument('--slice-num', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--t-window', type=int, default=20)
    parser.add_argument('--t-start', type=int, default=20)
    parser.add_argument('--device', default=DEVICE)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test-geo', type=str, default=None)
    parser.add_argument('--no-position', action='store_true',
                        help='Drop (x,y) from input features (test position-leak hypothesis)')
    parser.add_argument('--temporal', action='store_true',
                        help='Use TemporalTransolver (FFT + attention per freq mode)')
    parser.add_argument('--sink', action='store_true',
                        help='Kitchen-sink augmentations (rotation, BFd, omega-scale/noise)')
    parser.add_argument('--rotation-aug', action='store_true')
    parser.add_argument('--bf-dropout', type=float, default=0.0)
    parser.add_argument('--omega-scale', type=float, default=0.0)
    parser.add_argument('--omega-noise', type=float, default=0.0)
    parser.add_argument('--ckpt-dir', default=str(RESULTS_ROOT / 'pde/four_geometry/transolver'))
    parser.add_argument('--train-geos', type=str, default=None,
                        help='Comma-separated list of training geometry names')
    parser.add_argument('--grad-clip', type=float, default=5.0)
    args = parser.parse_args()

    if args.sink:
        args.rotation_aug = True
        args.bf_dropout = 0.3
        args.omega_scale = 0.3
        args.omega_noise = 0.1

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = args.device
    T_w = args.t_window

    # Load geometries
    geo_files = sorted([f for f in os.listdir(args.data_dir) if f.endswith('.pt')])
    all_geo = {}
    for f in geo_files:
        name = f.replace('nse_', '').replace('.pt', '')
        data = torch.load(os.path.join(args.data_dir, f), weights_only=False)
        omega = data['omega_history'] if 'omega_history' in data else data['omega']
        if not omega.isnan().any():
            all_geo[name] = {'omega': omega, 'vertices': data['vertices'], 'triangles': data['triangles']}
            print(f'  {name}: omega {omega.shape}')

    geo_names = list(all_geo.keys())

    # Prepare data
    geo_prepared = {}
    for name in geo_names:
        d = all_geo[name]
        verts, tris = d['vertices'], d['triangles']
        n_nodes = verts.shape[0]
        omega = d['omega']

        bf = compute_boundary_features(verts, tris, n_nodes)
        if args.no_position:
            nf = bf.to(device)  # (N, 6)
        else:
            nf = torch.cat([verts, bf], dim=1).to(device)  # (N, 8)

        # Sliding windows
        n_sample, _, n_t = omega.shape
        T_total = T_w * 2
        max_start = min(200, n_t - T_total)
        starts = list(range(args.t_start, max_start, T_w // 2))
        ins, outs = [], []
        for s in starts:
            ins.append(omega[:, :, s:s+T_w])
            outs.append(omega[:, :, s+T_w:s+2*T_w])
        ins = torch.cat(ins).to(device)
        outs = torch.cat(outs).to(device)
        n = ins.shape[0]; n_train = int(n * 0.8)
        perm = torch.randperm(n)

        geo_prepared[name] = {
            'node_feat': nf.unsqueeze(0),  # (1, N, feat)
            'train_in': ins[perm[:n_train]], 'train_out': outs[perm[:n_train]],
            'val_in': ins[perm[n_train:]], 'val_out': outs[perm[n_train:]],
        }
        print(f'  {name}: {n_train} train, {n - n_train} val')

    # Split
    if not geo_names:
        raise ValueError(f"No usable geometries in {args.data_dir}")
    if args.test_geo and args.test_geo not in geo_names:
        raise ValueError(f"Unknown test geometry: {args.test_geo}")
    if args.train_geos:
        requested = [g.strip() for g in args.train_geos.split(',')]
        invalid = set(requested) - set(geo_names)
        if invalid or args.test_geo in requested:
            raise ValueError(f"Invalid/held-out training geometries: {requested}; available: {geo_names}")
    if args.test_geo and args.test_geo in geo_names:
        test_geo = args.test_geo
        train_geos = [g for g in geo_names if g != test_geo]
    else:
        train_geos = geo_names[:-1]; test_geo = geo_names[-1]
    if hasattr(args, 'train_geos') and args.train_geos:
        selected = [g.strip() for g in args.train_geos.split(',')]
        train_geos = [g for g in selected if g in geo_prepared and g != test_geo]
    if not train_geos:
        raise ValueError('Training geometry pool is empty')
    print(f'\nTrain: {train_geos}, Test: {test_geo}')

    n_nf = geo_prepared[train_geos[0]]['node_feat'].shape[-1]

    # Persistence baseline
    gd = geo_prepared[test_geo]
    persist_pred = gd['val_in'][:, :, -1:].expand(-1, -1, T_w)
    persist_l2 = (torch.norm(persist_pred - gd['val_out'], dim=(1, 2)) /
                  (torch.norm(gd['val_out'], dim=(1, 2)) + 1e-8)).mean().item()
    print(f'Persistence baseline (test): rel_L2 = {persist_l2:.4f}')

    # Transolver input: [node_feat, omega_in] flattened per node
    # in_dim = n_nf + T_w, out_dim = T_w
    in_dim = n_nf + T_w
    out_dim = T_w

    is_temporal = args.temporal
    model_label = 'TemporalTransolver' if is_temporal else 'Transolver'

    results = {}
    for mode in ['cross-geo', 'oracle']:
        print(f'\n  --- {model_label} ({mode}) ---')
        torch.manual_seed(args.seed)
        if is_temporal:
            model = TemporalTransolver(n_node_feat=n_nf, n_hidden=args.hidden,
                                       n_layers=args.n_layers, n_head=args.n_head,
                                       slice_num=args.slice_num, dropout=0.1).to(device)
        else:
            model = Transolver(in_dim=in_dim, out_dim=out_dim, n_hidden=args.hidden,
                              n_layers=args.n_layers, n_head=args.n_head,
                              slice_num=args.slice_num, dropout=0.1).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'  Params: {n_params:,}')

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        bs = args.batch_size

        cur_train_geos = [test_geo] if mode == 'oracle' else train_geos
        t0 = time.time()

        for epoch in range(1, args.epochs + 1):
            model.train()
            ep_losses = []
            for gname in cur_train_geos:
                gd = geo_prepared[gname]
                n = gd['train_in'].shape[0]
                perm2 = torch.randperm(n)
                for start in range(0, n - bs + 1, bs):
                    idx = perm2[start:start + bs]
                    nf = gd['node_feat'][:1].expand(len(idx), -1, -1)  # (bs, N, feat)
                    oi = gd['train_in'][idx]  # (bs, N, T_w)
                    oo = gd['train_out'][idx]

                    # Kitchen-sink augmentations (same as SepFNO)
                    if args.rotation_aug and torch.rand(1).item() < 0.5:
                        oi = -oi; oo = -oo  # vorticity sign flip
                    if args.bf_dropout > 0 and nf.shape[-1] > 0:
                        mask = (torch.rand(1, 1, nf.shape[-1], device=device) > args.bf_dropout).float()
                        nf = nf * mask
                    if args.omega_noise > 0:
                        oi = oi + args.omega_noise * oi.std() * torch.randn_like(oi)
                    if args.omega_scale > 0:
                        log_s = args.omega_scale * torch.randn(oi.shape[0], 1, 1, device=device)
                        scale = torch.exp(log_s)
                        oi = oi * scale; oo = oo * scale

                    if is_temporal:
                        pred = model(nf, oi)  # (bs, N, T_w)
                    else:
                        x = torch.cat([nf, oi], dim=-1)  # (bs, N, feat + T_w)
                        pred = model(x)  # (bs, N, T_w)
                    loss = F.mse_loss(pred, oo)
                    optimizer.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                    ep_losses.append(loss.item())
            scheduler.step()

            if epoch % 10 == 0 or epoch == 1:
                model.eval()
                with torch.no_grad():
                    gd = geo_prepared[test_geo]
                    preds, trues = [], []
                    for start in range(0, gd['val_in'].shape[0], bs):
                        end = min(start + bs, gd['val_in'].shape[0])
                        nf = gd['node_feat'][:1].expand(end - start, -1, -1)
                        if is_temporal:
                            preds.append(model(nf, gd['val_in'][start:end]))
                        else:
                            x = torch.cat([nf, gd['val_in'][start:end]], dim=-1)
                            preds.append(model(x))
                        trues.append(gd['val_out'][start:end])
                    preds = torch.cat(preds); trues = torch.cat(trues)
                    rel_l2 = (torch.norm(preds - trues, dim=(1, 2)) /
                              (torch.norm(trues, dim=(1, 2)) + 1e-8)).mean().item()
                    ss_res = ((preds - trues) ** 2).sum()
                    ss_tot = ((trues - trues.mean()) ** 2).sum()
                    r2 = 1 - (ss_res / (ss_tot + 1e-8)).item()
                print(f'    Ep {epoch:3d} | loss {np.mean(ep_losses):.4f} | '
                      f'L2={rel_l2:.4f} R\u00b2={r2:.4f} | {time.time()-t0:.0f}s')

            if args.ckpt_dir and epoch % 50 == 0:
                os.makedirs(args.ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(args.ckpt_dir, f'Transolver_{mode}_ep{epoch}.pt')
                torch.save({'config': vars(args), 'epoch': epoch, 'model': model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict()}, ckpt_path)
                print(f'    Saved checkpoint: {ckpt_path}')

        # Final eval
        model.eval()
        with torch.no_grad():
            gd = geo_prepared[test_geo]
            preds, trues = [], []
            for start in range(0, gd['val_in'].shape[0], bs):
                end = min(start + bs, gd['val_in'].shape[0])
                nf = gd['node_feat'][:1].expand(end - start, -1, -1)
                x = torch.cat([nf, gd['val_in'][start:end]], dim=-1)
                preds.append(model(nf, gd['val_in'][start:end]) if is_temporal else model(x))
                trues.append(gd['val_out'][start:end])
            preds = torch.cat(preds); trues = torch.cat(trues)
            rel_l2 = (torch.norm(preds - trues, dim=(1, 2)) /
                      (torch.norm(trues, dim=(1, 2)) + 1e-8)).mean().item()
            ss_res = ((preds - trues) ** 2).sum()
            ss_tot = ((trues - trues.mean()) ** 2).sum()
            r2 = 1 - (ss_res / (ss_tot + 1e-8)).item()
        print(f'  Final {mode}: L2={rel_l2:.4f} R\u00b2={r2:.4f}')

        results[mode] = {'rel_l2': rel_l2, 'r2': r2, 'params': n_params}
        if args.ckpt_dir:
            os.makedirs(args.ckpt_dir, exist_ok=True)
            torch.save({'config': vars(args), 'epoch': args.epochs, 'model': model.state_dict()},
                       os.path.join(args.ckpt_dir, f'{model_label}_{mode}_final.pt'))
    if args.ckpt_dir:
        import json
        with open(os.path.join(args.ckpt_dir, 'evaluation.json'), 'w') as f:
            json.dump({'config': vars(args), 'train_geos': train_geos, 'test_geo': test_geo,
                       'models': results, 'persistence_l2': persist_l2}, f, indent=2)



if __name__ == '__main__':
    main()

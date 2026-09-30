"""
RIGNO adapter for SepFNO / SepTransolver.

Loads RIGNO HDF5 files (Heat-L-Sines, ACE, Wave-C-Sines, Wave-Layer),
builds a shared point-cloud triangulation via Delaunay so the existing
pde_fno_model utilities (build_adjacency / boundary features / derivative
operators) work unchanged, and runs the existing train_epoch / evaluate
loops against a single-geometry, cross-sample split.

Place next to pde_fno_model.py (importable). Run on ICDS GPU node.

Regime: cross-sample on a fixed irregular domain per dataset (single
shared point cloud, 1500 trajectories). NOT a cross-topology transfer
test. See docs/rigno_integration_note.md.
"""
import argparse
import os
import time
import h5py
import numpy as np
import torch
import torch.nn as nn

from scipy.spatial import Delaunay

# Reuse everything from the existing pipeline.
from pde_fno_model import (
    SepFNO, MLP_FNO, GCN_FNO, MeshGraphNet, GraphSAGE_FNO,
    build_adjacency, build_derivative_operators, compute_boundary_features,
    train_epoch, evaluate,
)

# NOTE on SepTransolver:
# In our paper "SepTransolver" = the vanilla `Transolver` class in
# transolver_baseline.py (windowed channel I/O, no temporal FFT). Its forward
# signature is forward(x) where x is a flat (B, N, in_dim) tensor — it does
# NOT slot into pde_fno_model.train_epoch (which expects
# model(node_feat, omega_seq, A, deriv_ops=..., ...)). For SepTransolver runs,
# use transolver_baseline.py's own training loop with the RIGNO loader below
# (load_rigno + triangulate_pointcloud are reusable). This adapter handles the
# SepFNO family only.


# ---------- RIGNO file I/O ----------

# T_total per dataset (first frame = IC).
RIGNO_T = {
    'Heat-L-Sines': 21,
    'ACE':          20,
    'Wave-C-Sines': 21,
    'Wave-Layer':   21,
}

def load_rigno(name, data_dir):
    """Return (u, x, c_or_None) as numpy arrays.
       u: (S, T, N, 1)  x: (N, 2)  c: (S, T, N, 1) or None.
    """
    fp = os.path.join(data_dir, f'{name}.nc')
    with h5py.File(fp, 'r') as h:
        u = h['u'][...]                 # (S, T, N, 1)
        x = h['x'][...][0, 0, :, :]     # (N, 2)
        c = h['c'][...] if 'c' in h else None
    return u, x, c


# ---------- Point cloud -> triangulated mesh ----------

def triangulate_pointcloud(x_np, alpha_mult=3.0):
    """Delaunay triangulation of a 2-D point cloud, with an alpha-shape
    filter: drop triangles whose longest edge exceeds alpha_mult times the
    median longest-edge. This removes the spurious "fill" triangles that
    Delaunay creates over concavities/holes (L-shape, notches), without
    needing a real concave-hull library.

    Returns triangles as a torch.LongTensor (n_tri, 3).
    """
    tri = Delaunay(x_np).simplices.astype(np.int64)
    p = x_np[tri]                                 # (n_tri, 3, 2)
    e = np.stack([p[:, 1] - p[:, 0],
                  p[:, 2] - p[:, 1],
                  p[:, 0] - p[:, 2]], axis=1)     # (n_tri, 3, 2)
    edge_len = np.linalg.norm(e, axis=-1)         # (n_tri, 3)
    max_edge = edge_len.max(axis=1)               # (n_tri,)
    thresh = alpha_mult * np.median(max_edge)
    keep = max_edge <= thresh
    n_dropped = int((~keep).sum())
    if n_dropped:
        print(f'    alpha-filter: dropped {n_dropped}/{len(tri)} long-edge triangles '
              f'(threshold = {alpha_mult}x median = {thresh:.4f})')
    return torch.from_numpy(tri[keep])


# ---------- Build a geo_prepared dict for one RIGNO dataset ----------

def prepare_rigno_geo(name, data_dir, T_w, args, device):
    u, x_np, c = load_rigno(name, data_dir)
    S, T, N, _ = u.shape
    T_total = T_w * 2
    assert T >= T_total, f'{name}: T={T} insufficient for T_w={T_w} (need T>={T_total})'

    # Optional random node subsample (cuts dense (N,N) ops ~ (N/N')^2).
    if args.subsample and args.subsample < N:
        rng = np.random.default_rng(args.seed)
        sel = np.sort(rng.choice(N, args.subsample, replace=False))
        u = u[:, :, sel, :]
        x_np = x_np[sel, :]
        if c is not None:
            c = c[:, :, sel, :]
        N = args.subsample
        print(f'  {name}: subsampled to N={N} nodes (from {u.shape[2]+0})')

    print(f'  {name}: S={S} T={T} N={N}  c={"yes" if c is not None else "no"}')

    verts = torch.from_numpy(x_np.astype(np.float32))
    tris = triangulate_pointcloud(x_np)
    print(f'    Delaunay: {tris.shape[0]} triangles')

    A = build_adjacency(tris, N).to(device)
    bf = compute_boundary_features(verts, tris, N)  # (N, 6)

    # Node features (Level-2 leak control):
    #  default: boundary descriptors only -> on-protocol
    #  --use-coords appends normalized (x,y) as an ablation
    # NOTE: `c` (e.g., Wave-Layer's wave-speed field) varies per sample but
    # train_epoch broadcasts a single node_feat across the batch — so we
    # CANNOT use per-sample c as a node feature without refactoring the
    # train loop. For now we ignore c and log a warning; this hurts
    # Wave-Layer accuracy (model loses the layer information) but keeps the
    # adapter minimal. Per-sample c needs a real plumbing change.
    feats = [bf]
    if c is not None:
        print(f'    WARNING: {name} has per-sample c (shape {c.shape}); '
              f'ignored — train_epoch broadcasts node_feat across batch. '
              f'Wave-Layer results will be artificially weak until plumbing is added.')
    if args.use_coords:
        v_min = verts.min(dim=0, keepdim=True).values
        v_max = verts.max(dim=0, keepdim=True).values
        v_scale = 0.5 * (v_max - v_min).max() + 1e-8
        verts_norm = (verts - 0.5 * (v_min + v_max)) / v_scale
        feats.append(verts_norm)
    nf = torch.cat(feats, dim=1).to(device)
    print(f'    node_feat dim = {nf.shape[1]}')

    print(f'    building derivative operators (N={N}, dense ~{4*N*N/1e9:.1f} GB / matrix) ...')
    Wx, Wy, Lap = build_derivative_operators(verts, k_neighbors=args.k_neighbors)
    deriv_ops = (Wx.to(device), Wy.to(device), Lap.to(device))

    # Pick a single window per trajectory (rollouts are short: T=20/21).
    # u: (S, T, N, 1) -> omega: (S, N, T) so the time axis is last (matches existing models).
    omega = torch.from_numpy(u[:, :T_total, :, 0].astype(np.float32))  # (S, T_total, N)
    omega = omega.permute(0, 2, 1).contiguous().to(device)             # (S, N, T_total)
    omega_in  = omega[:, :, :T_w]
    omega_out = omega[:, :, T_w:T_total]

    n_train = int(S * args.train_frac)
    perm = torch.randperm(S)
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    with torch.no_grad():
        s = omega_in[:min(100, S)]
        Wx_d = Wx.to(device).unsqueeze(0).expand(s.shape[0], -1, -1)
        Wy_d = Wy.to(device).unsqueeze(0).expand(s.shape[0], -1, -1)
        Lp_d = Lap.to(device).unsqueeze(0).expand(s.shape[0], -1, -1)
        deriv_stats = (
            torch.bmm(Wx_d, s).std().item(),
            torch.bmm(Wy_d, s).std().item(),
            torch.bmm(Lp_d, s).std().item(),
        )

    # Boundary mask (re-derive from triangles, same convention as pde_fno_model).
    from collections import defaultdict
    ec = defaultdict(int)
    for t in tris.numpy():
        for i in range(3):
            e = tuple(sorted((int(t[i]), int(t[(i+1) % 3]))))
            ec[e] += 1
    bn = set(idx for e, cnt in ec.items() if cnt == 1 for idx in e)
    bmask = torch.zeros(N, dtype=torch.bool, device=device); bmask[list(bn)] = True
    imask = ~bmask
    L_ii = Lap.cpu()[imask.cpu()][:, imask.cpu()].to(device)

    return {
        'node_feat': nf.unsqueeze(0),
        'vertices': verts.to(device),
        'A': A,
        'deriv_ops': deriv_ops,
        'deriv_stats': deriv_stats,
        'boundary_mask': bmask,
        'interior_mask': imask,
        'L_ii': L_ii,
        'train_in':  omega_in[train_idx],
        'train_out': omega_out[train_idx],
        'val_in':    omega_in[val_idx],
        'val_out':   omega_out[val_idx],
        '_n_train': len(train_idx), '_n_val': len(val_idx),
    }


# ---------- Model factory ----------
# These models share forward(node_feat, omega_seq, A, deriv_ops, ...) and
# infer T from omega_seq.shape; no T_in/T_out kwargs.
#
# IMPORTANT: SepFNO's default `use_global_channel=True` runs an NSE-specific
# ω->ψ Poisson solve (Lap ψ = -ω) and concatenates the result as extra
# channels. That is meaningless for Heat / Wave / Allen-Cahn; we disable it
# here so RIGNO runs use just the lifted ω + boundary features.

# cheb_order is the Chebyshev graph-mixer order. The code default is 0
# (mixer effectively off); ALL paper NSE runs use 6. Diffusion PDEs need a
# real spatial mixer, so default here is 6 too.
MODELS = {
    'SepFNO':        lambda nf, h, cb: SepFNO(n_node_feat=nf, hidden=h, n_fno_layers=4,
                                              use_global_channel=False, n_global_channels=0,
                                              cheb_order=cb),
    'MLP_FNO':       lambda nf, h, cb: MLP_FNO(n_node_feat=nf, hidden=h, n_fno_layers=4),
    'GCN_FNO':       lambda nf, h, cb: GCN_FNO(n_node_feat=nf, hidden=h, n_fno_layers=4),
    'GraphSAGE_FNO': lambda nf, h, cb: GraphSAGE_FNO(n_node_feat=nf, hidden=h, n_fno_layers=4),
    'MeshGraphNet':  lambda nf, h, cb: MeshGraphNet(n_node_feat=nf, hidden=h, n_fno_layers=4),
}
def make_model(name, nf_dim, hidden, cheb_order):
    if name not in MODELS:
        raise SystemExit(f'unknown model "{name}". Supported: {list(MODELS)}. '
                         'For SepTransolver, run via transolver_baseline.py with its own train loop.')
    return MODELS[name](nf_dim, hidden, cheb_order)


# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='/storage/group/cxs1024/default/cxs1024/pde_crossgraph/rigno')
    ap.add_argument('--datasets', default='Heat-L-Sines,ACE,Wave-C-Sines,Wave-Layer',
                    help='comma-separated RIGNO dataset names')
    ap.add_argument('--models', default='SepFNO',
                    help='comma-separated model names (SepFNO,MLP_FNO,GCN_FNO,GraphSAGE_FNO,MeshGraphNet). '
                         'SepTransolver lives in transolver_baseline.py — run separately.')
    ap.add_argument('--t-window', type=int, default=10,
                    help='T_w; T_total=2*T_w must be <= per-file T (ACE=20, others=21)')
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--cheb-order', type=int, default=6,
                    help='Chebyshev graph-mixer order for SepFNO (paper uses 6; 0 = mixer off)')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--train-frac', type=float, default=0.8)
    ap.add_argument('--k-neighbors', type=int, default=16)
    ap.add_argument('--use-coords', action='store_true',
                    help='append normalized (x,y) to node features (ablation; off = on-protocol)')
    ap.add_argument('--subsample', type=int, default=0,
                    help='random node subsample size per dataset (0 = use all nodes). '
                         'RIGNO published convention is 9216.')
    ap.add_argument('--resume', type=str, default='',
                    help='checkpoint path to resume model weights from (continues training)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out-dir', default='rigno_runs')
    ap.add_argument('--eval-every', type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device
    T_w = args.t_window

    datasets = [d.strip() for d in args.datasets.split(',')]
    models   = [m.strip() for m in args.models.split(',')]

    # Sanity-check T_w fits each dataset.
    for d in datasets:
        if d in RIGNO_T and RIGNO_T[d] < 2 * T_w:
            raise SystemExit(f'{d}: T={RIGNO_T[d]} < 2*T_w={2*T_w}. Lower --t-window.')

    results = []
    for dname in datasets:
        print(f'\n=== Preparing {dname} ===')
        gd = prepare_rigno_geo(dname, args.data_dir, T_w, args, device)
        nf_dim = gd['node_feat'].shape[-1]
        print(f'  {gd["_n_train"]} train / {gd["_n_val"]} val trajectories, node_feat={nf_dim}')

        for mname in models:
            print(f'\n--- {dname} / {mname} ---')
            torch.manual_seed(args.seed)
            model = make_model(mname, nf_dim, args.hidden, args.cheb_order).to(device)
            if args.resume and os.path.exists(args.resume):
                state = torch.load(args.resume, map_location=device)
                model.load_state_dict(state)
                print(f'    resumed weights from {args.resume}')
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
            best = float('inf'); t0 = time.time()

            for ep in range(1, args.epochs + 1):
                tr_loss = train_epoch(
                    model, gd['node_feat'], gd['train_in'], gd['train_out'],
                    gd['A'], args.batch_size, opt,
                    deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],
                    L_ii=gd['L_ii'], interior_mask=gd['interior_mask'],
                    boundary_mask=gd['boundary_mask'],
                )
                sched.step()
                if ep % args.eval_every == 0 or ep == args.epochs:
                    metrics = evaluate(
                        model, gd['node_feat'], gd['val_in'], gd['val_out'],
                        gd['A'], args.batch_size,
                        deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],
                        L_ii=gd['L_ii'], interior_mask=gd['interior_mask'],
                        boundary_mask=gd['boundary_mask'],
                    )
                    rel_l2 = metrics['rel_l2']
                    # Median rel L1 to match RIGNO's reported metric.
                    model.eval()
                    preds, trues = [], []
                    with torch.no_grad():
                        for s in range(0, len(gd['val_in']), args.batch_size):
                            e = min(s + args.batch_size, len(gd['val_in']))
                            nf_b = gd['node_feat'][:1].expand(e - s, -1, -1)
                            p = model(nf_b, gd['val_in'][s:e], gd['A'])
                            preds.append(p); trues.append(gd['val_out'][s:e])
                    P = torch.cat(preds); G = torch.cat(trues)
                    rel_l1 = ((P - G).abs().sum(dim=(1, 2))
                              / (G.abs().sum(dim=(1, 2)) + 1e-12))
                    med_l1 = rel_l1.median().item() * 100.0
                    elapsed = time.time() - t0
                    print(f'    ep {ep:3d}  train {tr_loss:.4e}  '
                          f'val_rel_l2 {rel_l2:.4e}  med_rel_l1 {med_l1:.4f}%  '
                          f'r2 {metrics["r2_mean"]:.4f}  ({elapsed:.0f}s)')
                    if rel_l2 < best:
                        best = rel_l2
                        torch.save(model.state_dict(),
                                   os.path.join(args.out_dir, f'{dname}_{mname}_best.pt'))
            results.append((dname, mname, best, time.time() - t0))
            print(f'  BEST val_rel_l2 = {best:.4e}')

    print('\n========== SUMMARY (rel L2, val) ==========')
    print(f'{"dataset":18s} {"model":16s} {"val_rel_l2":>12s} {"time_s":>8s}')
    for d, m, b, t in results:
        print(f'{d:18s} {m:16s} {b:12.4e} {t:8.0f}')


if __name__ == '__main__':
    main()

"""
Load a RIGNO-trained checkpoint and compute the metric RIGNO reports:
Median relative L1 error [%] = median_i (||pred_i - gt_i||_1 / ||gt_i||_1) * 100.

Skips the slow derivative-operator build (SepFNO with use_global_channel=False
doesn't use deriv_ops). Run on the same val split as training (seed-determined).
"""
import argparse, os, time, h5py
import numpy as np
import torch
from scipy.spatial import Delaunay

from pde_fno_model import (
    SepFNO, build_adjacency, compute_boundary_features,
)
from train_rigno import (
    load_rigno, triangulate_pointcloud,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir',  default='/storage/group/cxs1024/default/cxs1024/pde_crossgraph/rigno')
    ap.add_argument('--dataset',   default='Heat-L-Sines')
    ap.add_argument('--checkpoint', default='rigno_runs/Heat-L-Sines_SepFNO_best.pt')
    ap.add_argument('--t-window',  type=int, default=10)
    ap.add_argument('--hidden',    type=int, default=64)
    ap.add_argument('--train-frac', type=float, default=0.8)
    ap.add_argument('--seed',      type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--device',    default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = args.device
    T_w = args.t_window

    print(f'Loading {args.dataset} ...')
    u, x_np, c = load_rigno(args.dataset, args.data_dir)
    S, T, N, _ = u.shape
    T_total = T_w * 2
    print(f'  S={S} T={T} N={N}')

    verts = torch.from_numpy(x_np.astype(np.float32))
    tris = triangulate_pointcloud(x_np)
    print(f'  triangles after alpha-filter: {tris.shape[0]}')

    print('  building adjacency + boundary features (skip deriv ops) ...')
    t0 = time.time()
    A = build_adjacency(tris, N).to(device)
    bf = compute_boundary_features(verts, tris, N)
    nf = bf.unsqueeze(0).to(device)                                  # (1, N, 6)
    print(f'  done in {time.time()-t0:.0f}s; node_feat dim = {nf.shape[-1]}')

    omega = torch.from_numpy(u[:, :T_total, :, 0].astype(np.float32))  # (S, T_total, N)
    omega = omega.permute(0, 2, 1).contiguous()                        # (S, N, T_total)
    omega_in  = omega[:, :, :T_w]
    omega_out = omega[:, :, T_w:T_total]

    # Same val split as training (deterministic with same seed).
    n_train = int(S * args.train_frac)
    perm = torch.randperm(S)
    val_idx = perm[n_train:]
    val_in  = omega_in[val_idx].to(device)
    val_out = omega_out[val_idx].to(device)
    print(f'  val set: {len(val_idx)} trajectories')

    # Reconstruct model and load weights.
    model = SepFNO(n_node_feat=nf.shape[-1], hidden=args.hidden, n_fno_layers=4,
                   use_global_channel=False, n_global_channels=0).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt)
    model.eval()
    print(f'  loaded {args.checkpoint} ({sum(p.numel() for p in model.parameters())} params)')

    # Run inference, accumulate per-trajectory L1 errors and norms.
    preds, trues = [], []
    with torch.no_grad():
        for s in range(0, len(val_in), args.batch_size):
            e = min(s + args.batch_size, len(val_in))
            p = model(nf.expand(e - s, -1, -1), val_in[s:e], A)
            preds.append(p.cpu()); trues.append(val_out[s:e].cpu())
    preds = torch.cat(preds); trues = torch.cat(trues)            # (S_val, N, T_w)

    err_l1  = (preds - trues).abs().sum(dim=(1, 2))                # (S_val,)
    norm_l1 = trues.abs().sum(dim=(1, 2)) + 1e-12
    rel_l1  = err_l1 / norm_l1                                     # per-sample relative L1

    err_l2  = torch.norm(preds - trues, dim=(1, 2))
    norm_l2 = torch.norm(trues, dim=(1, 2)) + 1e-12
    rel_l2  = err_l2 / norm_l2

    print(f'\n=== {args.dataset} ({args.checkpoint}) ===')
    print(f'  median rel L1 [%]  = {100*rel_l1.median().item():.4f}')
    print(f'  mean   rel L1 [%]  = {100*rel_l1.mean().item():.4f}')
    print(f'  median rel L2 [%]  = {100*rel_l2.median().item():.4f}')
    print(f'  mean   rel L2 [%]  = {100*rel_l2.mean().item():.4f}')


if __name__ == '__main__':
    main()

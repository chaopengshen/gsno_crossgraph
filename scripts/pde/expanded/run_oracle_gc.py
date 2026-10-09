#!/usr/bin/env python3
"""Run oracle-only for a specific SepFNO config (skip cross-geo, just oracle on test geo)."""
from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import torch, numpy as np, sys, time, argparse
sys.path.insert(0, '.')
from scripts.pde.expanded.pde_fno_model import (SepFNO, build_adjacency, compute_boundary_features,
                            build_derivative_operators, train_epoch, evaluate)

parser = argparse.ArgumentParser()
parser.add_argument('--data-dir', default=str(PDE_ROOT / 'NSE_data_qp'))
parser.add_argument('--test-geo', default='triangular_with_a_notch_inc')
parser.add_argument('--hidden', type=int, default=64)
parser.add_argument('--n-layers', type=int, default=4)
parser.add_argument('--cheb-order', type=int, default=4)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--t-window', type=int, default=20)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--out-dir', type=_Path, default=RESULTS_ROOT / 'pde/oracle_global')
args = parser.parse_args()

torch.manual_seed(42); np.random.seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
T_w = args.t_window

f = f'{args.data_dir}/nse_{args.test_geo}.pt'
data = torch.load(f, weights_only=False)
omega = data['omega_history'] if 'omega_history' in data else data['omega']
verts, tris = data['vertices'], data['triangles']
n_nodes = verts.shape[0]
A = build_adjacency(tris, n_nodes).to(device)
bf = compute_boundary_features(verts, tris, n_nodes)
nf = bf.to(device)  # no-position

Wx, Wy, Lap = build_derivative_operators(verts)
deriv_ops = (Wx.to(device), Wy.to(device), Lap.to(device))

n_sample, _, n_t = omega.shape
starts = list(range(20, min(200, n_t - T_w * 2), T_w // 2))
ins, outs = [], []
for s in starts:
    ins.append(omega[:, :, s:s+T_w])
    outs.append(omega[:, :, s+T_w:s+2*T_w])
ins = torch.cat(ins).to(device)
outs = torch.cat(outs).to(device)
n = ins.shape[0]; nt = int(n * 0.8)
perm = torch.randperm(n)
tr_in, tr_out = ins[perm[:nt]], outs[perm[:nt]]
vl_in, vl_out = ins[perm[nt:]], outs[perm[nt:]]

model = SepFNO(n_node_feat=6, hidden=args.hidden, n_fno_layers=args.n_layers,
               n_spatial_iters=2, dropout=0.1, use_global_channel=True, n_global_channels=2,
               cheb_order=args.cheb_order).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f'Oracle params: {n_params:,}')

opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
t0 = time.time()
for ep in range(1, args.epochs + 1):
    loss = train_epoch(model, nf.unsqueeze(0), tr_in, tr_out, A, 4, opt, deriv_ops=deriv_ops)
    sch.step()
    if ep % 10 == 0:
        res = evaluate(model, nf.unsqueeze(0), vl_in, vl_out, A, 4, deriv_ops=deriv_ops)
        print(f'  Ep {ep:3d} | L2={res["rel_l2"]:.4f} R2={res["r2_mean"]:.4f} | {time.time()-t0:.0f}s')

res = evaluate(model, nf.unsqueeze(0), vl_in, vl_out, A, 4, deriv_ops=deriv_ops)
print(f'Final oracle: L2={res["rel_l2"]:.4f} R2={res["r2_mean"]:.4f}')

args.out_dir.mkdir(parents=True, exist_ok=True)
import json
config = {k: str(v) if isinstance(v, _Path) else v for k,v in vars(args).items()}
torch.save({'model':model.state_dict(), 'epoch':args.epochs, 'config':config}, args.out_dir/'model.pt')
(args.out_dir/'metrics.json').write_text(json.dumps(res, indent=2)+'\n')

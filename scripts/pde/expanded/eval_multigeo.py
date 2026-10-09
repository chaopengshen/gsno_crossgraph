#!/usr/bin/env python
"""Cross-validation-style evaluation: evaluate existing scaling checkpoints on
MULTIPLE held-out geometries they never trained on.

Answers Reviewer 6uxQ-Q2 ("multiple held-out geometries and multiple train/test
splits"). Inference only -- no retraining.

Builds preprocessing ONCE per geometry, then loops over (checkpoint, geometry).
Model config is auto-detected from the checkpoint's lift-layer shape, and
load_state_dict(strict=True) verifies it -- a wrong guess fails loudly.

Usage:
  python eval_multigeo.py --data-dir NSE_data_15g \
      --test-geos triangular_with_a_notch_inc,T_beam,cross,wavy_circle \
      --ckpts ckpts_f5g/SepFNO_ep200.pt:5g,ckpts_f6g/SepFNO_ep200.pt:6g,... \
      --out multigeo_results.json
"""
from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import argparse, json, os, time
import numpy as np
import torch

from scripts.pde.expanded.pde_fno_model import (
    SepFNO, build_adjacency, compute_boundary_features,
    build_derivative_operators, evaluate, load_nse_data,
)

ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', default=str(PDE_ROOT / 'NSE_data_15g'))
ap.add_argument('--test-geos', required=True, help='comma-separated geometry names')
ap.add_argument('--ckpts', required=True,
                help='comma-separated path:label pairs')
ap.add_argument('--hidden', type=int, default=96)
ap.add_argument('--n-layers', type=int, default=4)
ap.add_argument('--n-spatial', type=int, default=2)
ap.add_argument('--cheb-order', type=int, default=6)
ap.add_argument('--t-window', type=int, default=20)
ap.add_argument('--t-start', type=int, default=20)
ap.add_argument('--batch-size', type=int, default=4)
ap.add_argument('--normalize-position', action='store_true')
ap.add_argument('--out', default=str(RESULTS_ROOT / "pde" / 'multigeo_results.json'))
args = ap.parse_args()
if hasattr(args, "out"):
    _Path(args.out).parent.mkdir(parents=True, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
T_w = args.t_window
T_total = 2 * T_w
torch.manual_seed(42); np.random.seed(42)

test_geos = [g.strip() for g in args.test_geos.split(',')]
ckpts = []
for item in args.ckpts.split(','):
    path, _, label = item.strip().partition(':')
    ckpts.append((path, label or os.path.basename(os.path.dirname(path))))

print(f'device={device} | {len(ckpts)} ckpts x {len(test_geos)} geometries')


def infer_cfg(sd):
    """Infer node-feat dim / global-channel usage from the lift layer.
    lift.in = n_node_feat + 1 [+ 3 + 3*n_global_channels if global channel]."""
    in_dim = sd['lift.weight'].shape[1]
    has_gc = any(k.startswith('global_channel.') for k in sd)
    ngc = 2 if has_gc else 0
    extra = (3 + 3 * ngc) if has_gc else 0
    n_nf = in_dim - 1 - extra
    return n_nf, has_gc, ngc


# ---------- preprocess each test geometry once ----------
prep = {}
for name in test_geos:
    fp = os.path.join(args.data_dir, f'nse_{name}.pt')
    if not os.path.exists(fp):
        print(f'  SKIP {name}: {fp} not found'); continue
    t0 = time.time()
    d = load_nse_data(fp)
    verts, tris, omega = d['vertices'], d['triangles'], d['omega']
    N = verts.shape[0]
    if omega[:, :, :args.t_start + T_total + 50].isnan().any():
        print(f'  SKIP {name}: NaN'); continue

    A = build_adjacency(tris, N).to(device)
    bf = compute_boundary_features(verts, tris, N)
    Wx, Wy, Lap = build_derivative_operators(verts)
    deriv = (Wx.to(device), Wy.to(device), Lap.to(device))

    n_sample, _, n_t = omega.shape
    max_start = min(200, n_t - T_total)
    starts = list(range(args.t_start, max_start, T_w // 2))
    oi = torch.cat([omega[:, :, s:s + T_w] for s in starts], 0).to(device)
    oo = torch.cat([omega[:, :, s + T_w:s + T_total] for s in starts], 0).to(device)

    with torch.no_grad():
        s = oi[:100]
        n = s.shape[0]
        ds = (torch.bmm(Wx.to(device).unsqueeze(0).expand(n, -1, -1), s).std().item(),
              torch.bmm(Wy.to(device).unsqueeze(0).expand(n, -1, -1), s).std().item(),
              torch.bmm(Lap.to(device).unsqueeze(0).expand(n, -1, -1), s).std().item())

    from collections import defaultdict
    ec = defaultdict(int)
    for t in tris.numpy():
        for i in range(3):
            ec[tuple(sorted((int(t[i]), int(t[(i + 1) % 3]))))] += 1
    bn = set(i for e, c in ec.items() if c == 1 for i in e)
    bmask = torch.zeros(N, dtype=torch.bool, device=device); bmask[list(bn)] = True
    imask = ~bmask
    L_ii = Lap.cpu()[imask.cpu()][:, imask.cpu()].to(device)

    prep[name] = dict(verts=verts, bf=bf, A=A, deriv=deriv, ds=ds,
                      bmask=bmask, imask=imask, L_ii=L_ii,
                      oi=oi, oo=oo, N=N, n_win=oi.shape[0])
    print(f'  prepped {name}: N={N} windows={oi.shape[0]} ({time.time()-t0:.0f}s)')


def node_feat(name, n_nf):
    p = prep[name]
    if n_nf == 6:
        return p['bf'].to(device)
    v = p['verts']
    if args.normalize_position:
        vmin, vmax = v.min(0, keepdim=True).values, v.max(0, keepdim=True).values
        v = (v - 0.5 * (vmin + vmax)) / (0.5 * (vmax - vmin).max() + 1e-8)
    return torch.cat([v, p['bf']], 1).to(device)


# ---------- evaluate ----------
results = []
for path, label in ckpts:
    if not os.path.exists(path):
        print(f'MISSING ckpt {path}'); continue
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck['model'] if 'model' in ck else ck
    n_nf, has_gc, ngc = infer_cfg(sd)
    model = SepFNO(n_node_feat=n_nf, hidden=args.hidden, n_fno_layers=args.n_layers,
                   n_spatial_iters=args.n_spatial, cheb_order=args.cheb_order,
                   use_global_channel=has_gc, n_global_channels=ngc).to(device)
    model.load_state_dict(sd)   # strict -- wrong config fails here
    model.eval()
    print(f'\n{label}: {path} (ep{ck.get("epoch","?")}, n_node_feat={n_nf}, gc={has_gc})')
    for name in prep:
        p = prep[name]
        r = evaluate(model, node_feat(name, n_nf).unsqueeze(0), p['oi'], p['oo'],
                     p['A'], args.batch_size, deriv_ops=p['deriv'], deriv_stats=p['ds'],
                     boundary_mask=p['bmask'], L_ii=p['L_ii'], interior_mask=p['imask'])
        # persistence reference on the same windows
        with torch.no_grad():
            pers = (torch.norm(p['oi'][:, :, -1:].expand_as(p['oo']) - p['oo'], dim=(1, 2))
                    / (torch.norm(p['oo'], dim=(1, 2)) + 1e-8)).mean().item()
        results.append(dict(ckpt=label, geo=name, rel_l2=r['rel_l2'],
                            r2=r['r2_mean'], persistence=pers, n_win=p['n_win']))
        print(f'   {name:38s} relL2={r["rel_l2"]:.4f} R2={r["r2_mean"]:.4f} (pers {pers:.3f})')

json.dump(results, open(args.out, 'w'), indent=2)

# ---------- summary table ----------
labels = [l for _, l in ckpts if any(x['ckpt'] == l for x in results)]
geos = list(prep.keys())
print('\n' + '=' * 100)
print('CROSS-GEOMETRY rel L2 -- rows = training-pool size, cols = held-out geometry')
print('=' * 100)
hdr = f'{"train":8s}' + ''.join(f'{g[:16]:>18s}' for g in geos) + f'{"mean":>9s}{"std":>8s}'
print(hdr); print('-' * len(hdr))
for l in labels:
    row = {x['geo']: x['rel_l2'] for x in results if x['ckpt'] == l}
    vals = [row[g] for g in geos if g in row]
    line = f'{l:8s}' + ''.join(f'{row.get(g, float("nan")):18.4f}' for g in geos)
    print(line + f'{np.mean(vals):9.4f}{np.std(vals):8.4f}')
print(f'\nwrote {args.out}')

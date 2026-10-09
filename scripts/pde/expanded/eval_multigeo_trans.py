#!/usr/bin/env python
"""SepTransolver (vanilla Transolver, windowed channel I/O) evaluated on multiple
held-out geometries. Companion to eval_multigeo.py (which handles SepFNO).

Architecture is inferred from each checkpoint, so a config mismatch cannot pass
silently: load_state_dict is strict.

Input convention matches transolver_baseline.py:  x = cat([node_feat, omega_in], -1)
"""
from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import argparse, json, os, time
import numpy as np
import torch

from scripts.pde.expanded.pde_fno_model import compute_boundary_features, load_nse_data
from scripts.pde.expanded.transolver_baseline import Transolver

ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', default=str(PDE_ROOT / 'NSE_data_newgeom5'))
ap.add_argument('--test-geos', required=True)
ap.add_argument('--ckpts', required=True, help='path:label,...')
ap.add_argument('--t-window', type=int, default=20)
ap.add_argument('--t-start', type=int, default=20)
ap.add_argument('--batch-size', type=int, default=2)
ap.add_argument('--out', default=str(RESULTS_ROOT / "pde" / 'multigeo_trans.json'))
args = ap.parse_args()
if hasattr(args, "out"):
    _Path(args.out).parent.mkdir(parents=True, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
T_w = args.t_window; T_total = 2 * T_w
torch.manual_seed(42); np.random.seed(42)

geos = [g.strip() for g in args.test_geos.split(',')]
ckpts = [(p.partition(':')[0], p.partition(':')[2] or p) for p in args.ckpts.split(',')]

# ---------- prep (no adjacency / derivative ops needed) ----------
prep = {}
for name in geos:
    fp = os.path.join(args.data_dir, f'nse_{name}.pt')
    if not os.path.exists(fp):
        print(f'  SKIP {name}: not found'); continue
    d = load_nse_data(fp)
    verts, tris, omega = d['vertices'], d['triangles'], d['omega']
    N = verts.shape[0]
    if omega[:, :, :args.t_start + T_total + 50].isnan().any():
        print(f'  SKIP {name}: NaN'); continue
    bf = compute_boundary_features(verts, tris, N).to(device)   # (N, 6) - no position
    n_t = omega.shape[2]
    starts = list(range(args.t_start, min(200, n_t - T_total), T_w // 2))
    oi = torch.cat([omega[:, :, s:s + T_w] for s in starts], 0).to(device)
    oo = torch.cat([omega[:, :, s + T_w:s + T_total] for s in starts], 0).to(device)
    prep[name] = dict(bf=bf, oi=oi, oo=oo, N=N)
    print(f'  prepped {name}: N={N} windows={oi.shape[0]}')


def build_from_sd(sd):
    """Infer Transolver architecture from a state dict."""
    n_layers = len({int(k.split('.')[1]) for k in sd if k.startswith('blocks.')})
    n_hidden = sd['placeholder'].shape[0]
    in_dim = sd['preprocess.linear_pre.0.weight'].shape[1]
    slice_num, dim_head = sd['blocks.0.Attn.in_project_slice.weight'].shape
    out_dim = sd[f'blocks.{n_layers-1}.mlp2.weight'].shape[0]
    n_head = max(1, n_hidden // dim_head)
    m = Transolver(in_dim=in_dim, out_dim=out_dim, n_hidden=n_hidden,
                   n_layers=n_layers, n_head=n_head, slice_num=slice_num, dropout=0.0)
    return m, dict(in_dim=in_dim, out_dim=out_dim, n_hidden=n_hidden,
                   n_layers=n_layers, n_head=n_head, slice_num=slice_num)


results = []
for path, label in ckpts:
    if not os.path.exists(path):
        print(f'MISSING {path}'); continue
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck.get('model', ck)
    model, cfg = build_from_sd(sd)
    model.load_state_dict(sd)          # strict
    model = model.to(device).eval()
    print(f"\n{label}: {os.path.basename(path)}  {cfg}")
    for name, p in prep.items():
        oi, oo, bf = p['oi'], p['oo'], p['bf']
        assert bf.shape[1] + T_w == cfg['in_dim'], \
            f"feature mismatch: bf={bf.shape[1]} + T_w={T_w} != in_dim={cfg['in_dim']}"
        preds = []
        with torch.no_grad():
            for s in range(0, len(oi), args.batch_size):
                e = min(s + args.batch_size, len(oi))
                nf = bf.unsqueeze(0).expand(e - s, -1, -1)
                preds.append(model(torch.cat([nf, oi[s:e]], dim=-1)))
        P = torch.cat(preds)
        rel = (torch.norm(P - oo, dim=(1, 2)) / (torch.norm(oo, dim=(1, 2)) + 1e-8)).mean().item()
        ss_res = ((P - oo) ** 2).sum(dim=(1, 2)); ss_tot = ((oo - oo.mean()) ** 2).sum(dim=(1, 2))
        r2 = (1 - ss_res / (ss_tot + 1e-8)).mean().item()
        pers = (torch.norm(oi[:, :, -1:].expand_as(oo) - oo, dim=(1, 2))
                / (torch.norm(oo, dim=(1, 2)) + 1e-8)).mean().item()
        results.append(dict(ckpt=label, geo=name, rel_l2=rel, r2=r2, persistence=pers))
        print(f'   {name:38s} relL2={rel:.4f} R2={r2:.4f} (pers {pers:.3f})')

json.dump(results, open(args.out, 'w'), indent=2)

labels = [l for _, l in ckpts if any(r['ckpt'] == l for r in results)]
gl = list(prep.keys())
print('\n' + '=' * 100)
print('SepTransolver CROSS-GEOMETRY rel L2 -- rows = training pool, cols = held-out geometry')
print('=' * 100)
hdr = f'{"train":10s}' + ''.join(f'{g[:16]:>18s}' for g in gl) + f'{"mean":>9s}{"std":>8s}'
print(hdr); print('-' * len(hdr))
for l in labels:
    row = {r['geo']: r['rel_l2'] for r in results if r['ckpt'] == l}
    v = [row[g] for g in gl if g in row]
    print(f'{l:10s}' + ''.join(f'{row.get(g, float("nan")):18.4f}' for g in gl)
          + f'{np.mean(v):9.4f}{np.std(v):8.4f}')
print(f'\nwrote {args.out}')

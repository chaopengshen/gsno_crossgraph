import torch, numpy as np, sys, os, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
sys.path.insert(0, '.')
from pde_fno_model import *

device = 'cuda'
torch.manual_seed(42); np.random.seed(42)

data_dir = 'NSE_data_forced'
T_w = 20
geo_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.pt')])
all_geo = {}
for f in geo_files:
    name = f.replace('nse_', '').replace('.pt', '')
    d = load_nse_data(os.path.join(data_dir, f))
    if not d['omega'][:,:,:200].isnan().any():
        all_geo[name] = d
geo_names = list(all_geo.keys())
print(f'Geos: {geo_names}')

geo_prepared = {}
for name in geo_names:
    data = all_geo[name]
    verts, tris = data['vertices'], data['triangles']
    n_nodes = verts.shape[0]
    A = build_adjacency(tris, n_nodes).to(device)
    bf = compute_boundary_features(verts, tris, n_nodes)
    nf = torch.cat([verts, bf], dim=1).to(device)
    omega = data['omega'][:,:,:200]
    starts = list(range(20, 200 - 2*T_w, T_w//2))
    ins, outs = [], []
    for s in starts:
        ins.append(omega[:,:,s:s+T_w])
        outs.append(omega[:,:,s+T_w:s+2*T_w])
    ins = torch.cat(ins).to(device)
    outs = torch.cat(outs).to(device)
    n = ins.shape[0]; nt = int(n*0.8)
    perm = torch.randperm(n)
    geo_prepared[name] = {
        'nf': nf.unsqueeze(0), 'A': A,
        'tr_in': ins[perm[:nt]], 'tr_out': outs[perm[:nt]],
        'vl_in': ins[perm[nt:]], 'vl_out': outs[perm[nt:]],
    }
    print(f'  {name}: {nt} train, {n-nt} val')

train_geos = geo_names[:-1]
test_geo = geo_names[-1]
print(f'Train: {train_geos}, Test: {test_geo}')

preds_all = {}
for mname, MCls in [('SepFNO', SepFNO), ('MLP_FNO', MLP_FNO), ('GCN_FNO', GCN_FNO)]:
    print(f'\nTraining {mname} (50 ep)...')
    torch.manual_seed(42)
    model = MCls(n_node_feat=6, hidden=64, n_fno_layers=4, n_spatial_iters=2, dropout=0.1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    for ep in range(1, 51):
        model.train()
        for gn in train_geos:
            gd = geo_prepared[gn]
            n = gd['tr_in'].shape[0]
            perm2 = torch.randperm(n)
            for s in range(0, n-8, 8):
                idx = perm2[s:s+8]
                nf2 = gd['nf'][:1].expand(len(idx),-1,-1)
                p = model(nf2, gd['tr_in'][idx], gd['A'])
                loss = torch.nn.functional.mse_loss(p, gd['tr_out'][idx])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        sch.step()
        if ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                gd = geo_prepared[test_geo]
                ps = []
                for s in range(0, gd['vl_in'].shape[0], 8):
                    e = min(s+8, gd['vl_in'].shape[0])
                    nf2 = gd['nf'][:1].expand(e-s,-1,-1)
                    ps.append(model(nf2, gd['vl_in'][s:e], gd['A']))
                ps = torch.cat(ps)
                l2 = (torch.norm(ps-gd['vl_out'],dim=(1,2))/(torch.norm(gd['vl_out'],dim=(1,2))+1e-8)).mean()
                print(f'  ep{ep}: tgt L2={l2:.4f}')

    model.eval()
    with torch.no_grad():
        gd = geo_prepared[test_geo]
        nf2 = gd['nf'][:1]
        pred = model(nf2, gd['vl_in'][:1], gd['A']).cpu().numpy()[0]
        true = gd['vl_out'][:1].cpu().numpy()[0]
        inp = gd['vl_in'][:1].cpu().numpy()[0]
    preds_all[mname] = pred
    print(f'  {mname} pred shape: {pred.shape}')

# Persistence
persist = np.tile(inp[:, -1:], (1, T_w))

# Plot
print('Plotting...')
verts = all_geo[test_geo]['vertices'].numpy()
tris = all_geo[test_geo]['triangles'].numpy()
triang = mtri.Triangulation(verts[:,0], verts[:,1], tris)

out_steps = [0, 4, 9, 14, 19]
fig, axes = plt.subplots(5, len(out_steps), figsize=(4*len(out_steps), 20))
vmin, vmax = np.percentile(true, [2, 98])

rows = [('Ground Truth', true), ('SepFNO', preds_all['SepFNO']),
        ('MLP_FNO', preds_all['MLP_FNO']), ('GCN_FNO', preds_all['GCN_FNO']),
        ('Persistence', persist)]

for row, (label, field) in enumerate(rows):
    for col, ti in enumerate(out_steps):
        ax = axes[row, col]
        ax.tripcolor(triang, field[:, ti], shading='flat', cmap='RdBu_r', vmin=vmin, vmax=vmax)
        ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(f'Step {ti+1}/{T_w}', fontsize=11)
        if col == 0:
            ax.set_ylabel(label, fontsize=12)
        if label != 'Ground Truth':
            rmse = np.sqrt(((field[:,ti] - true[:,ti])**2).mean())
            rel = np.linalg.norm(field[:,ti]-true[:,ti])/(np.linalg.norm(true[:,ti])+1e-8)
            ax.text(0.02, 0.02, f'relL2={rel:.3f}', transform=ax.transAxes,
                    fontsize=8, color='white', bbox=dict(boxstyle='round', fc='black', alpha=0.7))

plt.suptitle('Cross-Geometry PDE: Predictions on Unseen Triangle+Notch Geometry', fontsize=14)
plt.tight_layout()
plt.savefig('pde_solution_maps.png', dpi=150, bbox_inches='tight')
print('Saved pde_solution_maps.png')

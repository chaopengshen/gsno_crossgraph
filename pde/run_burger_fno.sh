#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH -C v100s
#SBATCH --gpus=1
#SBATCH --time=4:00:00
#SBATCH --partition=mgc-mri
#SBATCH --account=cxs1024_mri
#SBATCH --job-name=burger_fno
#SBATCH --output=%x_%j.out

module load anaconda/2023.09
source activate /storage/group/cxs1024/default/cxs1024/conda_envs/pde_env
export PYTHONUNBUFFERED=1
cd /storage/group/cxs1024/default/cxs1024/pde_crossgraph

python -c "
import torch, numpy as np, os, sys, time
import torch.nn as nn, torch.nn.functional as F
from collections import defaultdict

device = 'cuda'
torch.manual_seed(42); np.random.seed(42)

# Reuse boundary/adjacency functions
sys.path.insert(0, '.')
from pde_fno_model import build_adjacency, compute_boundary_features

# Load Burgers data
data_dir = 'Burger_data'
geo_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.pt')])
all_geo = {}
for f in geo_files:
    name = f.replace('burger_', '').replace('.pt', '')
    d = torch.load(os.path.join(data_dir, f), weights_only=False)
    sol = d['solution']  # (50, N, T, 2)
    if not sol.isnan().any():
        all_geo[name] = d
        print(f'  {name}: {sol.shape}')
geo_names = list(all_geo.keys())

# For Burgers: use magnitude |u| = sqrt(u^2 + v^2) as single field
# This makes it compatible with the NSE FNO model (1 field)
T_w = 20

geo_prepared = {}
for name in geo_names:
    d = all_geo[name]
    verts = d['vertices']
    tris = d['triangles']
    n_nodes = verts.shape[0]
    sol = d['solution']  # (50, N, T, 2)
    # Compute velocity magnitude
    speed = torch.sqrt(sol[..., 0]**2 + sol[..., 1]**2)  # (50, N, T)
    
    A = build_adjacency(tris, n_nodes).to(device)
    bf = compute_boundary_features(verts, tris, n_nodes)
    nf = torch.cat([verts, bf], dim=1).to(device)
    
    # Sliding windows
    n_t = speed.shape[2]
    starts = list(range(5, n_t - 2*T_w, T_w//2))
    ins, outs = [], []
    for s in starts:
        ins.append(speed[:, :, s:s+T_w])
        outs.append(speed[:, :, s+T_w:s+2*T_w])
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

# Persistence baseline
gd = geo_prepared[test_geo]
persist = gd['vl_in'][:, :, -1:].expand(-1, -1, T_w)
persist_l2 = (torch.norm(persist - gd['vl_out'], dim=(1,2)) / (torch.norm(gd['vl_out'], dim=(1,2)) + 1e-8)).mean().item()
print(f'Persistence (test): L2={persist_l2:.4f}')

# Import SepFNO model
from pde_fno_model import SepFNO, GCN_FNO, MLP_FNO

results = {}
for mname, MCls in [('SepFNO', SepFNO), ('MLP_FNO', MLP_FNO), ('GCN_FNO', GCN_FNO)]:
    print(f'\n--- {mname} ---')
    torch.manual_seed(42)
    model = MCls(n_node_feat=8, hidden=64, n_fno_layers=4, n_spatial_iters=2, dropout=0.1).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  Params: {n_params:,}')
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
    t0 = time.time()
    for ep in range(1, 101):
        model.train()
        for gn in train_geos:
            gd = geo_prepared[gn]
            n = gd['tr_in'].shape[0]
            perm2 = torch.randperm(n)
            for s in range(0, n-8, 8):
                idx = perm2[s:s+8]
                nf2 = gd['nf'][:1].expand(len(idx), -1, -1)
                pred = model(nf2, gd['tr_in'][idx], gd['A'])
                loss = F.mse_loss(pred, gd['tr_out'][idx])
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
                    nf2 = gd['nf'][:1].expand(e-s, -1, -1)
                    ps.append(model(nf2, gd['vl_in'][s:e], gd['A']))
                ps = torch.cat(ps)
                l2 = (torch.norm(ps - gd['vl_out'], dim=(1,2)) / (torch.norm(gd['vl_out'], dim=(1,2)) + 1e-8)).mean().item()
            print(f'  Ep{ep}: tgt L2={l2:.4f} | {time.time()-t0:.0f}s')
    
    model.eval()
    with torch.no_grad():
        gd = geo_prepared[test_geo]
        ps = []
        for s in range(0, gd['vl_in'].shape[0], 8):
            e = min(s+8, gd['vl_in'].shape[0])
            nf2 = gd['nf'][:1].expand(e-s, -1, -1)
            ps.append(model(nf2, gd['vl_in'][s:e], gd['A']))
        ps = torch.cat(ps)
        final_l2 = (torch.norm(ps - gd['vl_out'], dim=(1,2)) / (torch.norm(gd['vl_out'], dim=(1,2)) + 1e-8)).mean().item()
    results[mname] = final_l2
    print(f'  Final: tgt L2={final_l2:.4f}')

# Oracle
print(f'\n--- Oracle ---')
torch.manual_seed(42)
model = SepFNO(n_node_feat=8, hidden=64, n_fno_layers=4, n_spatial_iters=2, dropout=0.1).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
gd = geo_prepared[test_geo]
for ep in range(1, 101):
    model.train()
    n = gd['tr_in'].shape[0]; perm2 = torch.randperm(n)
    for s in range(0, n-8, 8):
        idx = perm2[s:s+8]; nf2 = gd['nf'][:1].expand(len(idx),-1,-1)
        pred = model(nf2, gd['tr_in'][idx], gd['A'])
        loss = F.mse_loss(pred, gd['tr_out'][idx])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    sch.step()
    if ep % 20 == 0:
        model.eval()
        with torch.no_grad():
            ps = []
            for s in range(0, gd['vl_in'].shape[0], 8):
                e = min(s+8, gd['vl_in'].shape[0]); nf2 = gd['nf'][:1].expand(e-s,-1,-1)
                ps.append(model(nf2, gd['vl_in'][s:e], gd['A']))
            ps = torch.cat(ps)
            l2 = (torch.norm(ps-gd['vl_out'],dim=(1,2))/(torch.norm(gd['vl_out'],dim=(1,2))+1e-8)).mean().item()
        print(f'  Ep{ep}: L2={l2:.4f}')

model.eval()
with torch.no_grad():
    ps = []
    for s in range(0, gd['vl_in'].shape[0], 8):
        e = min(s+8, gd['vl_in'].shape[0]); nf2 = gd['nf'][:1].expand(e-s,-1,-1)
        ps.append(model(nf2, gd['vl_in'][s:e], gd['A']))
    ps = torch.cat(ps)
    oracle_l2 = (torch.norm(ps-gd['vl_out'],dim=(1,2))/(torch.norm(gd['vl_out'],dim=(1,2))+1e-8)).mean().item()

print(f'\n{"=" * 60}')
print(f'  BURGERS: train {train_geos} -> test {test_geo}')
print("=" * 60)')
for m, l2 in results.items():
    gap = (l2/oracle_l2 - 1)*100 if oracle_l2 > 0 else float('nan')
    print(f'  {m:<12}: L2={l2:.4f} (gap={gap:+.0f}%)')
print(f'  Oracle      : L2={oracle_l2:.4f}')
print(f'  Persistence : L2={persist_l2:.4f}')
"

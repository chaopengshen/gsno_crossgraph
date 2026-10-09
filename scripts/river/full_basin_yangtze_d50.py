#!/usr/bin/env python3
"""Full-basin operational D50 forward pass for Yangtze.
Same model as Mississippi transfer (model_trunk_leaf_k5_hybrid_best.pt).
Saves per-node R2 for the dual-basin transfer figure.
"""
import sys, os, pickle, time
import numpy as np
import torch
import scipy.sparse as sp_sparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.river.models.scgsno_model import FloodAwareSCGSNO_WS
from scripts.river.models.config import get_basin_paths, MAX_M, MAX_NITER
from scripts.river.models.graph_utils import build_subgraph

from scripts.common.paths import RIVER_ROOT, RIVER_CHECKPOINT, RESULTS_ROOT
bp = get_basin_paths('yangtze')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
m_full = bp['n_nodes']
print(f'Device: {device}')

# Load data
sa  = torch.load(f"{bp['dmc_data']}/spatial_attributes.pt", map_location='cpu').float()
n_m = torch.from_numpy(np.load(f"{bp['dmc_data']}/n_manning.npy").astype('f'))
qsp = torch.from_numpy(np.load(f"{bp['dmc_data']}/q_spatial.npy").astype('f'))
psp = torch.from_numpy(np.load(f"{bp['dmc_data']}/p_spatial.npy").astype('f'))
uparea = torch.exp(sa[:, 6])

tm = sp_sparse.load_npz(f"{bp['dmc_data']}/transfer_matrix_sparse.npz")
sf = np.load(f"{bp['dmc_data']}/streamflow.npy").astype('f')
qp_full = (sf @ tm).astype('f')
Q_repro = np.load(f"{bp['dmc_out']}/Q_reproduced_icds.npy").astype('f')
if Q_repro.shape[0] != qp_full.shape[0]: Q_repro = Q_repro.T
print(f'Data: qp {qp_full.shape}, Q_repro {Q_repro.shape}')

conn = np.load(f"{bp['gsno_data']}/connectivity_edges.npz")
edges_all = list(zip(conn['indices'][0].tolist(), conn['indices'][1].tolist()))

T0, TW = 200, 1200

# Load model (same Yangtze-trained checkpoint used for Mississippi transfer)
ckpt = torch.load(str(RIVER_CHECKPOINT),
                  map_location=device, weights_only=False)
enc_in = ckpt['model_state']['enc.0.weight'].shape[1]
model = FloodAwareSCGSNO_WS(
    hidden_dim=ckpt.get('hidden_dim', 64),
    n_regimes=ckpt.get('n_regimes', 5),
    n_feat=enc_in,
    smooth_w=ckpt.get('smooth_w', 25)).to(device)
model.load_state_dict(ckpt['model_state']); model.eval()
print(f'Model loaded: K={ckpt.get("n_regimes",5)}')

# Load D50 subgraphs
with open(f"{bp['gsno_data']}/subgraphs_operational_D50.pkl", 'rb') as f:
    sg_dict = pickle.load(f)
print(f'D50: train={len(sg_dict["train"])}, test={len(sg_dict["test"])}, cascade={len(sg_dict["cascade"])}')

node_r2  = np.full(m_full, np.nan, dtype=np.float32)
node_cv  = np.full(m_full, np.nan, dtype=np.float32)
node_covered = np.zeros(m_full, dtype=bool)

# Run leaves
print('\n=== Leaf subgraphs ===')
t_start = time.time()
all_leaves = sg_dict['train'] + sg_dict['test']
for gi, sg_meta in enumerate(all_leaves):
    sg = build_subgraph(sg_meta, edges_all, sa, n_m, qsp, psp, uparea,
                        qp_full, Q_repro, T0, TW, MAX_M, MAX_NITER)
    if sg is None: continue
    try:
        model.N = sg['N'].to(device)
        model.n_iter = sg['diameter']
        with torch.no_grad():
            Qp = model(sg['qp'].to(device), sg['attrs'].to(device)[:,:enc_in],
                       Q_init=sg['Q_init'].to(device)).cpu().numpy()
        Qt = sg['Q_target'].numpy()
        for j in range(sg['m']):
            gj = sg['node_idx'][j]
            if node_covered[gj]: continue
            qt = Qt[j]; qp_ = Qp[j]
            cv_val = qt.std() / (qt.mean() + 1e-8)
            node_cv[gj] = cv_val
            ss = float(np.sum((qt - qt.mean())**2))
            if ss > 1e-8 and cv_val >= 0.05:
                node_r2[gj] = 1.0 - float(np.sum((qt - qp_)**2)) / ss
            else:
                node_r2[gj] = np.nan
            node_covered[gj] = True
    except Exception as e:
        if gi < 5: print(f'  Error sg {gi}: {e}')
    if (gi+1) % 500 == 0:
        print(f'  [{gi+1}/{len(all_leaves)}] covered={node_covered.sum()}/{m_full} ({100*node_covered.sum()/m_full:.1f}%)')

print(f'  Leaves done: {node_covered.sum()}/{m_full} in {time.time()-t_start:.1f}s')

# Run cascade
print('\n=== Cascade segments ===')
t_casc = time.time()
cascade_segs = sg_dict['cascade']
for si, sg_meta in enumerate(cascade_segs):
    nl = sg_meta['node_idx']
    qp_base = qp_full[T0:T0+TW, nl].T.copy()
    for (li, gi_idx, pg, pu) in sg_meta.get('injection_nodes', []):
        qp_base[li] += Q_repro[T0:T0+TW, pg]
    sg_meta['qp'] = torch.from_numpy(qp_base).float()
    sg_meta['Q_target'] = torch.from_numpy(Q_repro[T0:T0+TW, nl].T.copy()).float()
    sg_meta['Q_init'] = torch.from_numpy(Q_repro[max(T0-1,0), nl].copy()).float()
    try:
        model.N = sg_meta['N'].to(device)
        model.n_iter = sg_meta['diameter']
        with torch.no_grad():
            Qp = model(sg_meta['qp'].to(device), sg_meta['attrs'].to(device)[:,:enc_in],
                       Q_init=sg_meta['Q_init'].to(device)).cpu().numpy()
        Qt = sg_meta['Q_target'].numpy()
        for j in range(sg_meta['m']):
            gj = nl[j]
            if node_covered[gj]: continue
            qt = Qt[j]; qp_ = Qp[j]
            cv_val = qt.std() / (qt.mean() + 1e-8)
            node_cv[gj] = cv_val
            ss = float(np.sum((qt - qt.mean())**2))
            if ss > 1e-8 and cv_val >= 0.05:
                node_r2[gj] = 1.0 - float(np.sum((qt - qp_)**2)) / ss
            node_covered[gj] = True
    except Exception as e:
        print(f'  Cascade seg {si}: {e}')

print(f'  Cascade done: {node_covered.sum()}/{m_full} in {time.time()-t_casc:.1f}s')

# Summary
valid = ~np.isnan(node_r2)
active = valid & (node_cv >= 0.05)
print(f'\n{"="*60}')
print(f'YANGTZE FULL-BASIN: OPERATIONAL D50')
print(f'{"="*60}')
print(f'Coverage: {node_covered.sum()}/{m_full} ({100*node_covered.sum()/m_full:.1f}%)')
print(f'Valid R2 (CV >= 0.05): {active.sum()}')
print(f'Median R2: {np.nanmedian(node_r2[active]):.4f}')
print(f'R2 > 0.9: {(node_r2[active] > 0.9).sum()} ({100*(node_r2[active] > 0.9).mean():.1f}%)')
print(f'R2 > 0.99: {(node_r2[active] > 0.99).sum()} ({100*(node_r2[active] > 0.99).mean():.1f}%)')
print(f'R2 < 0.5: {(node_r2[active] < 0.5).sum()}')

# Save
out_dir = str(RESULTS_ROOT / 'river/yangtze')
os.makedirs(out_dir, exist_ok=True)
np.save(f'{out_dir}/node_r2_operational_d50.npy', node_r2)
np.save(f'{out_dir}/node_cv_operational_d50.npy', node_cv)
print(f'\nSaved: {out_dir}/node_r2_operational_d50.npy')

# Also save as npz with uparea for the figure script
np.savez(f'{out_dir}/node_diagnostics_yangtze_d50.npz',
         global_ids=np.where(node_covered)[0],
         r2=node_r2[node_covered],
         cv=node_cv[node_covered],
         uparea=uparea.numpy()[node_covered])
print(f'Saved: {out_dir}/node_diagnostics_yangtze_d50.npz')
print('Done!')

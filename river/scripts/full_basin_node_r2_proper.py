#!/usr/bin/env python3
"""Full-basin per-node R² with proper D_MAX strategy:
  - Humid nodes (aridity < 2.0): use D200 hybrid pickle (leaves + cascade)
  - Arid nodes (aridity >= 2.0): use D50 pickle only

This ensures no arid node is evaluated at D>50.
"""
import sys, os, pickle, time
import numpy as np, torch
import scipy.sparse as sp_sparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from lib.scgsno_model import FloodAwareSCGSNO_WS
from lib.config import get_basin_paths, MAX_M, MAX_NITER
from lib.graph_utils import build_subgraph

bp = get_basin_paths('mississippi')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

sa = torch.load(f'{bp["dmc_data"]}/spatial_attributes.pt', map_location='cpu').float()
n_m = torch.from_numpy(np.load(f'{bp["dmc_data"]}/n_manning.npy').astype('f'))
qsp = torch.from_numpy(np.load(f'{bp["dmc_data"]}/q_spatial.npy').astype('f'))
psp = torch.from_numpy(np.load(f'{bp["dmc_data"]}/p_spatial.npy').astype('f'))
uparea = torch.exp(sa[:, 6])
aridity = sa[:, 5].numpy()
m_full = bp['n_nodes']

# Load 2010 data
missi_raw = "/storage/group/cxs1024/default/hjj5218/other_people/cxs1024/missi_river"
tm = sp_sparse.load_npz(f'{bp["dmc_data"]}/transfer_matrix_sparse.npz')
qp_b = torch.load(f"{missi_raw}/q_prime_20100101_20101230.pt", map_location='cpu')
if torch.is_tensor(qp_b): qp_b = qp_b.numpy()
qp_b = qp_b.astype(np.float32)
if qp_b.shape[1] != tm.shape[0] and qp_b.shape[0] == tm.shape[0]:
    qp_b = qp_b.T
qp_full = (qp_b @ tm).astype('f'); del qp_b
Q_repro = np.load(f'{bp["dmc_data"]}/Q_reproduced_2010.npy')
if Q_repro.shape[0] != qp_full.shape[0]: Q_repro = Q_repro.T
print(f"2010 data: qp {qp_full.shape}, Q_repro {Q_repro.shape}")

conn = np.load(f'{bp["gsno_data"]}/connectivity_edges.npz')
edges_all = list(zip(conn['indices'][0].tolist(), conn['indices'][1].tolist()))

T0, TW = 200, 2400

# Load model
ckpt = torch.load('missi_data/model_trunk_leaf_k5_hybrid_best.pt',
                   map_location=device, weights_only=False)
enc_in = ckpt['model_state']['enc.0.weight'].shape[1]
model = FloodAwareSCGSNO_WS(
    hidden_dim=ckpt.get('hidden_dim', 64),
    n_regimes=ckpt.get('n_regimes', 5),
    n_feat=enc_in,
    smooth_w=ckpt.get('smooth_w', 25)).to(device)
model.load_state_dict(ckpt['model_state']); model.eval()

node_r2 = np.full(m_full, np.nan, dtype=np.float32)
node_cv = np.full(m_full, np.nan, dtype=np.float32)
node_covered = np.zeros(m_full, dtype=bool)

def eval_subgraphs(pickle_path, label, aridity_filter=None):
    """Run model on subgraphs from a pickle. aridity_filter: 'humid', 'arid', or None."""
    with open(pickle_path, 'rb') as f:
        sg_dict = pickle.load(f)

    all_graphs = []
    # Build leaves
    for split in ['train', 'test', 'coverage']:
        for g in sg_dict.get(split, []):
            s = build_subgraph(g, edges_all, sa, n_m, qsp, psp, uparea,
                               qp_full, Q_repro, T0, TW, MAX_M, MAX_NITER)
            if s is None: continue
            mean_arid = float(aridity[s['node_idx']].mean())
            if aridity_filter == 'humid' and mean_arid >= 2.0: continue
            if aridity_filter == 'arid' and mean_arid < 2.0: continue
            all_graphs.append(s)

    # Build cascade segments
    for sg in sg_dict.get('cascade', sg_dict.get('trunk', [])):
        nl = sg['node_idx']
        mean_arid = float(aridity[nl].mean())
        if aridity_filter == 'humid' and mean_arid >= 2.0: continue
        if aridity_filter == 'arid' and mean_arid < 2.0: continue
        qp_base = qp_full[T0:T0+TW, nl].T.copy()
        for (li, gi, pg, pu) in sg.get('injection_nodes', []):
            qp_base[li] += Q_repro[T0:T0+TW, pg]
        sg['qp'] = torch.from_numpy(qp_base).float()
        sg['Q_target'] = torch.from_numpy(Q_repro[T0:T0+TW, nl].T.copy()).float()
        sg['Q_init'] = torch.from_numpy(Q_repro[max(T0-1, 0), nl].copy()).float()
        all_graphs.append(sg)

    print(f"  {label}: {len(all_graphs)} subgraphs")
    t0 = time.perf_counter()
    n_new = 0
    for gi, sg in enumerate(all_graphs):
        try:
            model.N = sg['N'].to(device)
            model.n_iter = sg['diameter']
            with torch.no_grad():
                Qp = model(sg['qp'].to(device),
                           sg['attrs'].to(device)[:, :enc_in],
                           Q_init=sg['Q_init'].to(device)).cpu().numpy()
            Qt = sg['Q_target'].numpy()
            nidx = sg['node_idx']
            for j in range(sg['m']):
                gj = nidx[j]
                if node_covered[gj]: continue
                qt = Qt[j]; qp = Qp[j]
                cv = float(np.std(qt) / max(np.mean(qt), 1e-10))
                node_cv[gj] = cv
                if cv < 0.05:
                    node_r2[gj] = np.nan  # low-CV: R² meaningless
                else:
                    ss = float(np.sum((qt - qt.mean()) ** 2))
                    if ss > 1e-8:
                        node_r2[gj] = 1.0 - float(np.sum((qt - qp) ** 2)) / ss
                node_covered[gj] = True
                n_new += 1
        except Exception as e:
            continue
        if (gi + 1) % 200 == 0:
            print(f"    [{gi+1}/{len(all_graphs)}] {time.perf_counter()-t0:.0f}s")
    print(f"    Covered {n_new} new nodes ({time.perf_counter()-t0:.0f}s)")

# Step 1: Humid nodes from D200 hybrid pickle
print("\n=== Step 1: Humid nodes (D200 hybrid pickle) ===")
eval_subgraphs('missi_data/subgraphs_combined_hybrid.pkl', 'humid D200', aridity_filter='humid')

# Step 2: Arid nodes from D50 pickle
print("\n=== Step 2: Arid nodes (D50 pickle) ===")
eval_subgraphs('missi_data/subgraphs_combined_D50.pkl', 'arid D50', aridity_filter='arid')

# Summary
covered = node_covered.sum()
valid = ~np.isnan(node_r2)
print(f"\n=== Summary ===")
print(f"Coverage: {covered}/{m_full} ({100*covered/m_full:.1f}%)")
print(f"Valid R² (CV>=0.05): {valid.sum()}")
print(f"Median R²: {np.nanmedian(node_r2):.4f}")
print(f"R² > 0.9: {(node_r2[valid] > 0.9).sum()} ({100*(node_r2[valid] > 0.9).sum()/valid.sum():.1f}%)")

# Arid vs humid breakdown
arid_mask = aridity > 2.0
for label, mask in [('Humid', ~arid_mask), ('Arid', arid_mask)]:
    v = valid & mask
    if v.sum() > 0:
        print(f"  {label}: n={v.sum()}, median R²={np.nanmedian(node_r2[v]):.4f}")

np.save('missi_data/node_r2_hybrid_2010.npy', node_r2)
np.save('missi_data/node_cv_2010.npy', node_cv)
print(f"\nSaved: node_r2_hybrid_2010.npy, node_cv_2010.npy")

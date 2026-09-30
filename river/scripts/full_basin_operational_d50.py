#!/usr/bin/env python3
"""Full-basin forward pass using operational D50 pickle.

Runs ALL 5,236 tributaries + 18 cascade segments, collects:
  - Per-node R² (comparable to node_r2_hybrid_2010.npy from D200 run)
  - Wall-clock timing per subgraph category
  - Total inference time

Compare output against the D200 hybrid run to answer:
  "Is there a point of using D_max=200 in humid?"
"""
import sys, os, pickle, time
import numpy as np
import torch
import scipy.sparse as sp_sparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from lib.scgsno_model import FloodAwareSCGSNO_WS
from lib.config import get_basin_paths, MAX_M, MAX_NITER
from lib.graph_utils import build_subgraph

bp = get_basin_paths('mississippi')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
m_full = bp['n_nodes']
print(f"Device: {device}")

# ── Load data (2010 holdout) ───────────────────────────────────────────────
sa  = torch.load(f"{bp['dmc_data']}/spatial_attributes.pt", map_location='cpu').float()
n_m = torch.from_numpy(np.load(f"{bp['dmc_data']}/n_manning.npy").astype('f'))
qsp = torch.from_numpy(np.load(f"{bp['dmc_data']}/q_spatial.npy").astype('f'))
psp = torch.from_numpy(np.load(f"{bp['dmc_data']}/p_spatial.npy").astype('f'))
uparea = torch.exp(sa[:, 6])
aridity = sa[:, 5].numpy()

missi_raw = "/storage/group/cxs1024/default/hjj5218/other_people/cxs1024/missi_river"
tm  = sp_sparse.load_npz(f"{bp['dmc_data']}/transfer_matrix_sparse.npz")
qp_b = torch.load(f"{missi_raw}/q_prime_20100101_20101230.pt", map_location='cpu')
if torch.is_tensor(qp_b): qp_b = qp_b.numpy()
qp_b = qp_b.astype(np.float32)
if qp_b.shape[1] != tm.shape[0] and qp_b.shape[0] == tm.shape[0]:
    qp_b = qp_b.T
qp_full = (qp_b @ tm).astype('f'); del qp_b
Q_repro = np.load(f"{bp['dmc_data']}/Q_reproduced_2010.npy")
if Q_repro.shape[0] != qp_full.shape[0]: Q_repro = Q_repro.T
print(f"2010 data: qp {qp_full.shape}, Q_repro {Q_repro.shape}")

conn = np.load(f"{bp['gsno_data']}/connectivity_edges.npz")
edges_all = list(zip(conn['indices'][0].tolist(), conn['indices'][1].tolist()))

T0, TW = 200, 2400

# ── Load model ─────────────────────────────────────────────────────────────
ckpt = torch.load('missi_data/model_trunk_leaf_k5_hybrid_best.pt',
                  map_location=device, weights_only=False)
enc_in = ckpt['model_state']['enc.0.weight'].shape[1]
model = FloodAwareSCGSNO_WS(
    hidden_dim=ckpt.get('hidden_dim', 64),
    n_regimes=ckpt.get('n_regimes', 5),
    n_feat=enc_in,
    smooth_w=ckpt.get('smooth_w', 25)).to(device)
model.load_state_dict(ckpt['model_state']); model.eval()

# ── Load operational D50 pickle ────────────────────────────────────────────
with open('missi_data/subgraphs_operational_D50.pkl', 'rb') as f:
    sg_dict = pickle.load(f)
print(f"Operational D50: train={len(sg_dict['train'])}, test={len(sg_dict['test'])}, "
      f"cascade={len(sg_dict['cascade'])}")

# ── Per-node R² arrays ────────────────────────────────────────────────────
node_r2  = np.full(m_full, np.nan, dtype=np.float32)
node_cv  = np.full(m_full, np.nan, dtype=np.float32)
node_covered = np.zeros(m_full, dtype=bool)

# Timing accumulators: {category: (total_seconds, n_subgraphs, n_nodes)}
timing = {}

def record_time(cat, dt, n_nodes):
    if cat not in timing:
        timing[cat] = [0.0, 0, 0]
    timing[cat][0] += dt
    timing[cat][1] += 1
    timing[cat][2] += n_nodes

# ── Run leaf subgraphs (all train + test) ──────────────────────────────────
print("\n=== Leaf subgraphs ===")
all_leaves = sg_dict['train'] + sg_dict['test']
t_leaf_start = time.perf_counter()

for gi, g in enumerate(all_leaves):
    try:
        t0 = time.perf_counter()
        s = build_subgraph(g, edges_all, sa, n_m, qsp, psp, uparea,
                           qp_full, Q_repro, T0, TW, MAX_M, MAX_NITER)
        if s is None:
            continue
        model.N = s['N'].to(device)
        model.n_iter = s['diameter']
        with torch.no_grad():
            Qp = model(s['qp'].to(device),
                       s['attrs'].to(device)[:, :enc_in],
                       Q_init=s['Q_init'].to(device)).cpu().numpy()
        dt = time.perf_counter() - t0

        Qt = s['Q_target'].numpy()
        nidx = s['node_idx']
        cat = s.get('category', g.get('category', 'unknown'))
        record_time(cat, dt, s['m'])

        for j in range(s['m']):
            gj = nidx[j]
            if node_covered[gj]:
                continue
            qt = Qt[j]; qp_ = Qp[j]
            cv = float(np.std(qt) / max(np.mean(qt), 1e-10))
            node_cv[gj] = cv
            if cv < 0.05:
                node_r2[gj] = np.nan
            else:
                ss = float(np.sum((qt - qt.mean()) ** 2))
                if ss > 1e-8:
                    node_r2[gj] = 1.0 - float(np.sum((qt - qp_) ** 2)) / ss
            node_covered[gj] = True
    except Exception as e:
        continue

    if (gi + 1) % 500 == 0:
        print(f"  [{gi+1}/{len(all_leaves)}] covered={node_covered.sum()}/{m_full} "
              f"({100*node_covered.sum()/m_full:.1f}%) {time.perf_counter()-t_leaf_start:.0f}s")

t_leaf_total = time.perf_counter() - t_leaf_start
print(f"  Leaves done: {node_covered.sum()}/{m_full} in {t_leaf_total:.1f}s")

# ── Run cascade segments ───────────────────────────────────────────────────
print("\n=== Cascade segments ===")
t_cascade_start = time.perf_counter()

for sg in sg_dict['cascade']:
    try:
        t0 = time.perf_counter()
        nl = sg['node_idx']
        qp_base = qp_full[T0:T0+TW, nl].T.copy()
        # Inject ground-truth (Q_repro) boundary inflows at cascade cut points.
        # This matches the Table 1b "cascaded mode" evaluation protocol.
        # Separately validated: replacing Q_repro with model-predicted upstream
        # discharge degrades cascade median R² by only 0.001 (see paper §3.1).
        for (li, gi_inj, pg, pu) in sg.get('injection_nodes', []):
            qp_base[li] += Q_repro[T0:T0+TW, pg]
        sg_qp = torch.from_numpy(qp_base).float()
        sg_Qt = torch.from_numpy(Q_repro[T0:T0+TW, nl].T.copy()).float()
        sg_Qi = torch.from_numpy(Q_repro[max(T0-1, 0), nl].copy()).float()

        model.N = sg['N'].to(device)
        model.n_iter = sg['diameter']
        with torch.no_grad():
            Qp = model(sg_qp.to(device),
                       sg['attrs'].to(device)[:, :enc_in],
                       Q_init=sg_Qi.to(device)).cpu().numpy()
        dt = time.perf_counter() - t0

        Qt = sg_Qt.numpy()
        record_time('cascade_D50', dt, sg['m'])

        for j in range(sg['m']):
            gj = nl[j]
            if node_covered[gj]:
                continue
            qt = Qt[j]; qp_ = Qp[j]
            cv = float(np.std(qt) / max(np.mean(qt), 1e-10))
            node_cv[gj] = cv
            if cv < 0.05:
                node_r2[gj] = np.nan
            else:
                ss = float(np.sum((qt - qt.mean()) ** 2))
                if ss > 1e-8:
                    node_r2[gj] = 1.0 - float(np.sum((qt - qp_) ** 2)) / ss
            node_covered[gj] = True
    except Exception as e:
        print(f"  CASCADE ERROR: {e}")
        continue

t_cascade_total = time.perf_counter() - t_cascade_start
print(f"  Cascade done: {node_covered.sum()}/{m_full} in {t_cascade_total:.1f}s")

# ── Summary ────────────────────────────────────────────────────────────────
t_total = t_leaf_total + t_cascade_total
covered = node_covered.sum()
valid = ~np.isnan(node_r2)

print(f"\n{'='*70}")
print(f"FULL-BASIN FORWARD: OPERATIONAL D50 (2010 holdout)")
print(f"{'='*70}")
print(f"Coverage: {covered}/{m_full} ({100*covered/m_full:.1f}%)")
print(f"Valid R² (CV >= 0.05): {valid.sum()}")
print(f"Median R²: {np.nanmedian(node_r2):.4f}")
print(f"Mean R²: {np.nanmean(node_r2):.4f}")
print(f"R² > 0.9: {(node_r2[valid] > 0.9).sum()} ({100*(node_r2[valid] > 0.9).sum()/valid.sum():.1f}%)")
print(f"R² > 0.99: {(node_r2[valid] > 0.99).sum()} ({100*(node_r2[valid] > 0.99).sum()/valid.sum():.1f}%)")
print(f"R² < 0.5: {(node_r2[valid] < 0.5).sum()}")

# Arid vs humid
arid_mask = aridity > 2.0
for label, mask in [('Humid', ~arid_mask), ('Arid', arid_mask)]:
    v = valid & mask
    if v.sum() > 0:
        print(f"  {label}: n={v.sum()}, median R²={np.nanmedian(node_r2[v]):.4f}, "
              f"R²>0.9={100*(node_r2[v]>0.9).sum()/v.sum():.1f}%")

# Timing
print(f"\n{'='*70}")
print(f"TIMING")
print(f"{'='*70}")
print(f"Total wall-clock: {t_total:.1f}s "
      f"(leaves {t_leaf_total:.1f}s + cascade {t_cascade_total:.1f}s)")
print(f"\n{'Category':<16} {'n_sg':>6} {'n_nodes':>8} {'time(s)':>8} {'ms/node':>8}")
print("-" * 50)
for cat in ['tiny', 'small', 'medium', 'large', 'cascade_D50']:
    if cat in timing:
        t, n_sg, n_nd = timing[cat]
        ms = 1000 * t / max(n_nd, 1)
        print(f"{cat:<16} {n_sg:>6} {n_nd:>8} {t:>8.1f} {ms:>8.2f}")

# Compare to D200 hybrid if available
d200_path = 'missi_data/node_r2_hybrid_2010.npy'
if os.path.exists(d200_path):
    print(f"\n{'='*70}")
    print("COMPARISON: Operational D50 vs D200 Hybrid")
    print(f"{'='*70}")
    r2_d200 = np.load(d200_path)
    v_both = valid & ~np.isnan(r2_d200)
    if v_both.sum() > 0:
        diff = node_r2[v_both] - r2_d200[v_both]
        print(f"Nodes compared: {v_both.sum()}")
        print(f"  D50 median R²:  {np.nanmedian(node_r2[v_both]):.4f}")
        print(f"  D200 median R²: {np.nanmedian(r2_d200[v_both]):.4f}")
        print(f"  Diff (D50-D200): median={np.median(diff):.4f}, "
              f"mean={np.mean(diff):.4f}")
        print(f"  D50 better:  {(diff > 0.001).sum()}")
        print(f"  D50 worse:   {(diff < -0.001).sum()}")
        print(f"  Within ±0.001: {((diff >= -0.001) & (diff <= 0.001)).sum()}")
        # By climate
        for label, mask in [('Humid', ~arid_mask), ('Arid', arid_mask)]:
            v = v_both & mask
            if v.sum() > 0:
                d = node_r2[v] - r2_d200[v]
                print(f"\n  {label} (n={v.sum()}):")
                print(f"    D50:  median={np.nanmedian(node_r2[v]):.4f}")
                print(f"    D200: median={np.nanmedian(r2_d200[v]):.4f}")
                print(f"    Diff: median={np.median(d):.5f}, "
                      f"better={( d > 0.001).sum()}, "
                      f"worse={( d < -0.001).sum()}")

# Save
np.save('missi_data/node_r2_operational_d50_2010.npy', node_r2)
np.save('missi_data/node_cv_operational_d50_2010.npy', node_cv)
print(f"\nSaved: node_r2_operational_d50_2010.npy, node_cv_operational_d50_2010.npy")

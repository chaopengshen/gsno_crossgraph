#!/usr/bin/env python
"""
Basin-agnostic cascaded trunk inference.

Two modes:
  A) Independent: each trunk segment uses Q_repro at boundaries (same as training)
  B) Cascaded:    upstream segments feed predictions into downstream boundaries

Usage:
  python scripts/infer_cascaded_trunk_basin.py --basin yangtze --checkpoint data/model_best.pt
  python scripts/infer_cascaded_trunk_basin.py --basin mississippi --checkpoint missi_data/model_best.pt
"""

import argparse
import torch
import numpy as np
import scipy.sparse as sp
import pickle, sys, os, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.lib import (
    FloodAwareSCGSNO_WS, build_subgraph as _build_subgraph,
    r2_log, r2_lin,
    N_FEAT, HIDDEN_DIM, N_REGIMES, MAX_M, MAX_NITER, D_MAX,
)
from src.lib.config import get_basin_paths

parser = argparse.ArgumentParser()
parser.add_argument('--basin', type=str, required=True,
                    help="Basin name (any registered in config.py)")
parser.add_argument('--checkpoint', type=str, required=True)
parser.add_argument('--t0', type=int, default=200)
parser.add_argument('--tw', type=int, default=1200)
parser.add_argument('--d-max', type=int, default=D_MAX)
parser.add_argument('--full-basin', action='store_true',
                    help="Evaluate ALL subgraphs (train+test+coverage) for full-basin node coverage")
args = parser.parse_args()

paths = get_basin_paths(args.basin)
data_dir = paths['dmc_data']
gsno_dir = paths['gsno_data']
m_expected = paths['n_nodes']
T_total = paths['n_timesteps']
T0 = args.t0
TW = args.tw

torch.manual_seed(42); np.random.seed(42)
print("=" * 70)
print(f"Cascaded Trunk Inference: {args.basin.upper()}")
print(f"  T0={T0}, TW={TW}")
print("=" * 70)
sys.stdout.reconfigure(line_buffering=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name()}")

# ── Load data ────────────────────────────────────────────────────────────────
print("\nLoading data...")
sa  = torch.load(f"{data_dir}/spatial_attributes.pt", map_location='cpu').float()
n_m = torch.from_numpy(np.load(f"{data_dir}/n_manning.npy").astype('f'))
qsp = torch.from_numpy(np.load(f"{data_dir}/q_spatial.npy").astype('f'))
psp = torch.from_numpy(np.load(f"{data_dir}/p_spatial.npy").astype('f'))
uparea = torch.exp(sa[:, 6])
m_full = sa.shape[0]

sf  = np.load(f"{data_dir}/streamflow.npy")
tm  = sp.load_npz(f"{data_dir}/transfer_matrix_sparse.npz")
qp_full = (sf @ tm).astype('f')
del sf

# Load Q_repro
Q_repro = None
for fname in ['Q_reproduced.npy', 'Q_reproduced_icds.npy']:
    for d in [data_dir, paths['dmc_out'], gsno_dir]:
        p = f"{d}/{fname}"
        if os.path.exists(p):
            Q_repro = np.load(p)
            break
    if Q_repro is not None:
        break
assert Q_repro is not None, "Could not find Q_reproduced*.npy"
if Q_repro.shape[0] == m_full and Q_repro.shape[1] != m_full:
    Q_repro = Q_repro.T
assert Q_repro.shape == (T_total, m_full)

conn_data = np.load(f"{gsno_dir}/connectivity_edges.npz")
edges_all = list(zip(conn_data['indices'][0].tolist(),
                     conn_data['indices'][1].tolist()))

# ── Load combined subgraphs ──────────────────────────────────────────────────
combined_path = f"{gsno_dir}/subgraphs_combined_D{args.d_max}.pkl"
print(f"Loading {combined_path} ...")
with open(combined_path, 'rb') as f:
    sg_dict = pickle.load(f)

test_raw = sg_dict['test']
# Use 'cascade' (non-overlapping) segments for inference; fall back to 'trunk'
trunk_prebuilt = sg_dict.get('cascade', sg_dict['trunk'])

# Rebuild trunk temporal data for current T0/TW
for sg in trunk_prebuilt:
    node_list = sg['node_idx']
    qp_base = qp_full[T0:T0+TW, node_list].T.copy()
    for (local_i, global_i, parent_global, parent_uparea) in sg.get('injection_nodes', []):
        Q_boundary = Q_repro[T0:T0+TW, parent_global]
        qp_base[local_i] += Q_boundary
    sg['qp'] = torch.from_numpy(qp_base).float()
    sg['Q_target'] = torch.from_numpy(Q_repro[T0:T0+TW, node_list].T.copy()).float()
    sg['Q_init'] = torch.from_numpy(Q_repro[max(T0-1, 0), node_list].copy()).float()

print(f"  Test leaf (raw): {len(test_raw)}")
print(f"  Trunk segments: {len(trunk_prebuilt)}")

# ── Preprocess test leaf subgraphs ───────────────────────────────────────────
_bsg = lambda g: _build_subgraph(g, edges_all, sa, n_m, qsp, psp, uparea,
                                  qp_full, Q_repro, T0, TW, MAX_M, MAX_NITER)
print("Preprocessing test leaf subgraphs...")
test_leaf = []
for g in test_raw:
    sg_d = _bsg(g)
    if sg_d is not None:
        test_leaf.append(sg_d)
print(f"  Valid test leaf: {len(test_leaf)}")

# ── Load model ───────────────────────────────────────────────────────────────
print(f"\nLoading checkpoint: {args.checkpoint}")
ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
hidden_dim = ckpt.get('hidden_dim', HIDDEN_DIM)
n_regimes = ckpt.get('n_regimes', N_REGIMES)
# Auto-detect n_feat from checkpoint encoder input dim
enc_in = ckpt['model_state']['enc.0.weight'].shape[1]
model = FloodAwareSCGSNO_WS(hidden_dim=hidden_dim, n_regimes=n_regimes,
                              n_feat=enc_in).to(device)
model.load_state_dict(ckpt['model_state'])
model.eval()
print(f"  epoch={ckpt.get('epoch', '?')}, hidden_dim={hidden_dim}, K={n_regimes}, n_feat={enc_in}")

EVAL_SPLIT = int(TW * 0.67)

import math

def _prepare_attrs(sg_d, enc_in):
    """Prepare attributes for model input, handling different n_feat configs."""
    attrs = sg_d['attrs'].to(device)
    if enc_in == 7:
        # 7-feature models: [slope, length, n, q_sp, p_sp, aridity, log_uparea]
        return attrs[:, :7]
    elif enc_in == 10:
        # graph-ctx: 7 base + log_diam, log_m, rel_uparea
        base = attrs[:, :7]
        m = base.shape[0]
        log_diam = math.log(max(sg_d['diameter'], 1)) / 6.0
        log_m = math.log(max(sg_d['m'], 1)) / 8.0
        ctx = torch.full((m, 2), 0.0, device=device)
        ctx[:, 0] = log_diam
        ctx[:, 1] = log_m
        A = sg_d['A'].to(device)
        rel_up = (A / A.max().clamp(min=1e-8)).squeeze(-1)
        return torch.cat([base, ctx, rel_up.unsqueeze(1)], dim=1)
    else:
        # 11-feature or other: use as-is
        return attrs[:, :enc_in]

# ── Helper ───────────────────────────────────────────────────────────────────
def run_subgraph(sg_d):
    model.N = sg_d['N'].to(device)
    model.n_iter = sg_d['diameter']
    attrs_in = _prepare_attrs(sg_d, enc_in)
    Qp = model(sg_d['qp'].to(device), attrs_in,
               Q_init=sg_d['Q_init'].to(device))
    return Qp.cpu()

# ── 1. Leaf test evaluation ──────────────────────────────────────────────────
print(f"\n{'='*70}")
print("1. Leaf test subgraphs")
print(f"{'='*70}")

cat_metrics = {}
with torch.no_grad():
    for sg_d in test_leaf:
        Qp = run_subgraph(sg_d)
        Qt = sg_d['Q_target']
        oi = sg_d['outlet_idx']
        cat = sg_d['category']
        if cat not in cat_metrics:
            cat_metrics[cat] = {'early': [], 'late': []}
        cat_metrics[cat]['early'].append(r2_lin(Qt[oi, :EVAL_SPLIT], Qp[oi, :EVAL_SPLIT]))
        cat_metrics[cat]['late'].append(r2_lin(Qt[oi, EVAL_SPLIT:], Qp[oi, EVAL_SPLIT:]))

for cat in ['tiny', 'small', 'medium', 'large', 'xlarge']:
    if cat in cat_metrics:
        e = np.mean(cat_metrics[cat]['early'])
        l = np.mean(cat_metrics[cat]['late'])
        print(f"  {cat:8s}: R2[0,{EVAL_SPLIT})={e:.4f}  R2[{EVAL_SPLIT},{TW})={l:.4f}  "
              f"n={len(cat_metrics[cat]['early'])}")

# ── 2. Independent trunk evaluation ─────────────────────────────────────────
print(f"\n{'='*70}")
print("2. Independent trunk (Q_repro boundaries)")
print(f"{'='*70}")

n_seg = len(trunk_prebuilt)
seg_order_upstream = list(range(n_seg - 1, -1, -1))

indep_node_r2 = {}
indep_seg_r2 = []

with torch.no_grad():
    for seg_i in range(n_seg):
        sg_d = trunk_prebuilt[seg_i]
        Qp = run_subgraph(sg_d)
        Qt = sg_d['Q_target']
        oi = sg_d['outlet_idx']
        out_r2 = r2_lin(Qt[oi], Qp[oi])
        mass = (Qp[oi].sum() / Qt[oi].sum()).item()
        indep_seg_r2.append(out_r2)

        seg_node_r2s = []
        for local_j in range(sg_d['m']):
            global_j = sg_d['node_idx'][local_j]
            nr2 = r2_lin(Qt[local_j], Qp[local_j])
            indep_node_r2[global_j] = nr2
            seg_node_r2s.append(nr2)

        inj = sg_d.get('n_injections', 0)
        print(f"  Seg {seg_i}: m={sg_d['m']:4d}  D={sg_d['diameter']:3d}  "
              f"inj={inj:3d}  outlet_R2={out_r2:.4f}  mass={mass:.3f}  "
              f"median_node_R2={np.median(seg_node_r2s):.4f}  "
              f"pct>0.9={100*np.mean(np.array(seg_node_r2s)>0.9):.1f}%")

print(f"\n  All trunk nodes: {len(indep_node_r2)}")
all_r2 = np.array(list(indep_node_r2.values()))
print(f"  Median R2: {np.median(all_r2):.4f}")
print(f"  %R2>0.9: {100*(all_r2>0.9).mean():.1f}%")

# ── 3. Cascaded trunk ───────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("3. Cascaded trunk (model predictions at boundaries)")
print(f"{'='*70}")

global_pred = {}
cascade_node_r2 = {}
cascade_seg_r2 = []

with torch.no_grad():
    for seg_i in seg_order_upstream:
        sg_d = trunk_prebuilt[seg_i]
        node_idx = sg_d['node_idx']
        injection_nodes = sg_d.get('injection_nodes', [])

        qp_cascade = sg_d['qp'].clone()
        n_replaced = 0
        n_kept_repro = 0
        for (local_i, global_i, parent_global, parent_uparea) in injection_nodes:
            if parent_global in global_pred:
                Q_repro_parent = Q_repro[T0:T0+TW, parent_global]
                Q_model_parent = global_pred[parent_global]
                qp_cascade[local_i] -= torch.from_numpy(Q_repro_parent).float()
                qp_cascade[local_i] += torch.from_numpy(Q_model_parent).float()
                n_replaced += 1
            else:
                n_kept_repro += 1

        model.N = sg_d['N'].to(device)
        model.n_iter = sg_d['diameter']
        attrs_in = _prepare_attrs(sg_d, enc_in)
        Qp = model(qp_cascade.to(device), attrs_in,
                    Q_init=sg_d['Q_init'].to(device)).cpu()
        Qt = sg_d['Q_target']
        oi = sg_d['outlet_idx']

        out_r2 = r2_lin(Qt[oi], Qp[oi])
        mass = (Qp[oi].sum() / Qt[oi].sum()).item()
        cascade_seg_r2.append(out_r2)

        seg_node_r2s = []
        for local_j in range(sg_d['m']):
            global_j = node_idx[local_j]
            global_pred[global_j] = Qp[local_j].numpy()
            nr2 = r2_lin(Qt[local_j], Qp[local_j])
            cascade_node_r2[global_j] = nr2
            seg_node_r2s.append(nr2)

        print(f"  Seg {seg_i}: m={sg_d['m']:4d}  D={sg_d['diameter']:3d}  "
              f"replaced={n_replaced}  kept_repro={n_kept_repro}  "
              f"outlet_R2={out_r2:.4f}  mass={mass:.3f}  "
              f"median_node_R2={np.median(seg_node_r2s):.4f}  "
              f"pct>0.9={100*np.mean(np.array(seg_node_r2s)>0.9):.1f}%")

print(f"\n  All trunk nodes (cascaded): {len(cascade_node_r2)}")
all_r2_c = np.array(list(cascade_node_r2.values()))
print(f"  Median R2: {np.median(all_r2_c):.4f}")
print(f"  %R2>0.9: {100*(all_r2_c>0.9).mean():.1f}%")
print(f"  %R2>0.5: {100*(all_r2_c>0.5).mean():.1f}%")

# ── 4. Comparison ────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("4. Comparison: Independent vs Cascaded")
print(f"{'='*70}")

common = set(indep_node_r2.keys()) & set(cascade_node_r2.keys())
if common:
    r2_indep = np.array([indep_node_r2[n] for n in common])
    r2_casc = np.array([cascade_node_r2[n] for n in common])
    diff = r2_casc - r2_indep

    print(f"  Nodes compared: {len(common)}")
    print(f"  Independent: median={np.median(r2_indep):.4f}  mean={np.mean(r2_indep):.4f}")
    print(f"  Cascaded:    median={np.median(r2_casc):.4f}  mean={np.mean(r2_casc):.4f}")
    print(f"  Difference:  median={np.median(diff):.4f}  mean={np.mean(diff):.4f}")
    print(f"  Cascade better: {(diff>0).sum()}/{len(common)}")

    print(f"\n  Per-segment outlet R2:")
    for seg_i in range(n_seg):
        sg_d = trunk_prebuilt[seg_i]
        oi = sg_d['outlet_idx']
        global_outlet = sg_d['node_idx'][oi]
        r_i = indep_node_r2.get(global_outlet, float('nan'))
        r_c = cascade_node_r2.get(global_outlet, float('nan'))
        print(f"    Seg {seg_i}: indep={r_i:.4f}  cascade={r_c:.4f}  diff={r_c-r_i:+.4f}")

# ── 5. Full-basin node predictions (optional) ────────────────────────────
if args.full_basin:
    print(f"\n{'='*70}")
    print("5. Full-basin node predictions (ALL subgraphs)")
    print(f"{'='*70}")

    # Build ALL leaf subgraphs: train + test + coverage
    # Use relaxed MAX_M for full-basin (GPU can handle larger graphs for inference)
    FULL_BASIN_MAX_M = 50000
    _bsg_full = lambda g: _build_subgraph(g, edges_all, sa, n_m, qsp, psp, uparea,
                                           qp_full, Q_repro, T0, TW,
                                           FULL_BASIN_MAX_M, MAX_NITER)
    all_raw = sg_dict.get('train', []) + sg_dict.get('test', []) + sg_dict.get('coverage', [])
    print(f"  Building subgraphs: {len(sg_dict.get('train',[]))} train + "
          f"{len(sg_dict.get('test',[]))} test + "
          f"{len(sg_dict.get('coverage',[]))} coverage = {len(all_raw)} total")
    print(f"  (MAX_M relaxed to {FULL_BASIN_MAX_M} for full-basin inference)")

    all_leaf = []
    for i, g in enumerate(all_raw):
        sg_d = _bsg_full(g)
        if sg_d is not None:
            all_leaf.append(sg_d)
        if (i+1) % 100 == 0:
            print(f"    Built {i+1}/{len(all_raw)} ...")
    print(f"  Valid leaf subgraphs: {len(all_leaf)}")

    # Run inference on all leaf subgraphs
    # Priority: outlet node of subgraph > internal node of smaller subgraph
    # Store: (priority, r2) where priority = (is_not_outlet, subgraph_size)
    node_best = {}  # global_j -> (priority_tuple, r2_value, cv)
    MIN_CV = 0.05  # same threshold as training

    print(f"  Running inference on {len(all_leaf)} leaf subgraphs...")
    with torch.no_grad():
        for i, sg_d in enumerate(all_leaf):
            try:
                Qp = run_subgraph(sg_d)
            except RuntimeError:
                torch.cuda.empty_cache()
                continue
            Qt = sg_d['Q_target']
            oi = sg_d['outlet_idx']
            m_sg = sg_d['m']
            for local_j in range(m_sg):
                global_j = sg_d['node_idx'][local_j]
                nr2 = r2_lin(Qt[local_j], Qp[local_j])
                qt_np = Qt[local_j].numpy()
                cv = float(np.std(qt_np) / max(np.mean(qt_np), 1e-10))
                is_outlet = (local_j == oi)
                # Lower priority = better: (0, size) for outlet, (1, size) for internal
                prio = (0 if is_outlet else 1, m_sg)
                if global_j not in node_best or prio < node_best[global_j][0]:
                    node_best[global_j] = (prio, nr2, cv)
            if (i+1) % 100 == 0:
                print(f"    Inferred {i+1}/{len(all_leaf)} ...")

    # Add trunk cascade predictions (highest priority)
    for gj, r2 in cascade_node_r2.items():
        node_best[gj] = ((-1, 0), r2, 1.0)  # trunk nodes always active

    # Report
    all_r2_full = np.array([v[1] for v in node_best.values()])
    all_cv = np.array([v[2] for v in node_best.values()])
    active_mask = all_cv >= MIN_CV
    active_r2 = all_r2_full[active_mask]
    n_covered = len(node_best)
    n_active = int(active_mask.sum())
    n_lowvar = n_covered - n_active

    print(f"\n  Nodes with predictions: {n_covered} / {m_full} "
          f"({100*n_covered/m_full:.1f}%)")
    print(f"  Active nodes (CV>={MIN_CV}): {n_active}  "
          f"Low-var skipped: {n_lowvar}")

    print(f"\n  ALL nodes ({n_covered}):")
    print(f"    Median R2: {np.median(all_r2_full):.4f}")
    print(f"    Mean R2:   {np.mean(all_r2_full):.4f}")
    print(f"    % > 0.9:   {100*(all_r2_full > 0.9).mean():.1f}%")
    print(f"    % > 0.5:   {100*(all_r2_full > 0.5).mean():.1f}%")
    print(f"    % > 0.0:   {100*(all_r2_full > 0.0).mean():.1f}%")

    print(f"\n  ACTIVE nodes ({n_active}, CV>={MIN_CV}):")
    print(f"    Median R2: {np.median(active_r2):.4f}")
    print(f"    Mean R2:   {np.mean(active_r2):.4f}")
    print(f"    % > 0.9:   {100*(active_r2 > 0.9).mean():.1f}%")
    print(f"    % > 0.5:   {100*(active_r2 > 0.5).mean():.1f}%")
    print(f"    % > 0.0:   {100*(active_r2 > 0.0).mean():.1f}%")

    # Breakdown by source
    n_outlet = sum(1 for v in node_best.values() if v[0][0] == 0)
    n_internal = sum(1 for v in node_best.values() if v[0][0] == 1)
    n_trunk = sum(1 for v in node_best.values() if v[0][0] == -1)
    print(f"\n  Source breakdown:")
    print(f"    Trunk cascade:     {n_trunk:6d} nodes")
    print(f"    Leaf outlet:       {n_outlet:6d} nodes")
    print(f"    Leaf internal:     {n_internal:6d} nodes")

    # Outlet R2 (basin outlet = node with max uparea)
    outlet = uparea.argmax().item()
    if outlet in node_best:
        print(f"\n  Basin outlet (node {outlet}): R2={node_best[outlet][1]:.4f}")

print(f"\nDone!")

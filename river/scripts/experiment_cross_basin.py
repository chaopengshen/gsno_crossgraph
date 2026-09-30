#!/usr/bin/env python
"""
Cross-basin transfer experiment: train on one basin, evaluate on another.

Modes
-----
1. Transfer (default):
   Load a checkpoint trained on one basin, evaluate on the target basin.
     python experiment_cross_basin.py --source-ckpt path/to/model.pt --target-basin mississippi

2. Eval-only (within-basin holdout):
   Evaluate a checkpoint on the same basin it was trained on.
     python experiment_cross_basin.py --source-ckpt path/to/model.pt --target-basin yangtze --eval-only

3. Joint training:
   Train on combined data from both basins, evaluate on each separately.
     python experiment_cross_basin.py --joint --epochs 200

Usage
-----
  # Cross-basin transfer: Yangtze -> Mississippi
  python experiment_cross_basin.py \\
      --source-ckpt data/model_trunk_leaf_best.pt \\
      --target-basin mississippi

  # Within-basin holdout evaluation
  python experiment_cross_basin.py \\
      --source-ckpt data/model_trunk_leaf_best.pt \\
      --target-basin yangtze --eval-only

  # Joint training on both basins
  python experiment_cross_basin.py --joint --epochs 200 --lr 1e-3
"""

import argparse, torch, torch.nn.functional as F
import numpy as np, scipy.sparse as sp
import pickle, sys, os, time, random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.lib import (
    FloodAwareSCGSNO_WS, build_subgraph as _build_subgraph,
    r2_log, r2_lin,
    N_FEAT, HIDDEN_DIM, N_REGIMES, MAX_M, MAX_NITER, D_MAX,
)
from src.lib.config import get_basin_paths

# ── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Cross-basin transfer experiment")
parser.add_argument("--source-ckpt", type=str, default=None,
                    help="Path to source model checkpoint")
parser.add_argument("--target-basin", type=str, default="mississippi",
                    choices=["yangtze", "mississippi"],
                    help="Target basin for evaluation (default: mississippi)")
parser.add_argument("--t0", type=int, default=200,
                    help="Warm start offset (default: 200)")
parser.add_argument("--tw", type=int, default=1200,
                    help="Window length (default: 1200)")
parser.add_argument("--joint", action="store_true",
                    help="Joint training on both basins")
parser.add_argument("--epochs", type=int, default=200,
                    help="Training epochs for joint mode (default: 200)")
parser.add_argument("--lr", type=float, default=1e-3,
                    help="Learning rate for joint mode (default: 1e-3)")
parser.add_argument("--eval-only", action="store_true",
                    help="Within-basin holdout evaluation")
parser.add_argument("--hidden-dim", type=int, default=None,
                    help="Override hidden dim (default: from checkpoint or 64)")
parser.add_argument("--d-max", type=int, default=D_MAX,
                    help="D_MAX for subgraph pkl filename (default: %(default)s)")
parser.add_argument("--tag", type=str, default="",
                    help="Tag for output checkpoint filenames")
args = parser.parse_args()

T0 = args.t0
TW = args.tw
TAG = f"_{args.tag}" if args.tag else ""
EVAL_SPLIT = int(TW * 0.67)  # ~2/3 for early, 1/3 for late
LAMBDA_MASS = 1.0

torch.manual_seed(42); np.random.seed(42); random.seed(42)

print("=" * 70)
if args.joint:
    print("Cross-basin experiment: JOINT training on both basins")
elif args.eval_only:
    print(f"Cross-basin experiment: Within-basin EVAL on {args.target_basin}")
else:
    print(f"Cross-basin experiment: Transfer -> {args.target_basin}")
print(f"  T0={T0}, TW={TW}, eval_split={EVAL_SPLIT}")
print("=" * 70)
sys.stdout.reconfigure(line_buffering=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name()}")
    print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# ── Data loading helpers ─────────────────────────────────────────────────────

def load_basin_data(basin_name):
    """Load all data for a given basin and return a dict.

    Returns:
        dict with keys: sa, n_m, qsp, psp, uparea, qp_full, Q_repro,
            edges_all, sg_dict, paths
    """
    paths = get_basin_paths(basin_name)
    dmc_data = paths['dmc_data']
    dmc_out = paths['dmc_out']
    gsno_data = paths['gsno_data']

    print(f"\n--- Loading {basin_name} data ---")
    print(f"  dmc_data:  {dmc_data}")
    print(f"  gsno_data: {gsno_data}")

    sa = torch.load(f"{dmc_data}/spatial_attributes.pt", map_location='cpu').float()
    n_m = torch.from_numpy(np.load(f"{dmc_data}/n_manning.npy").astype('f'))
    qsp = torch.from_numpy(np.load(f"{dmc_data}/q_spatial.npy").astype('f'))
    psp = torch.from_numpy(np.load(f"{dmc_data}/p_spatial.npy").astype('f'))
    uparea = torch.exp(sa[:, 6])
    m = sa.shape[0]

    sf = np.load(f"{dmc_data}/streamflow.npy")
    tm = sp.load_npz(f"{dmc_data}/transfer_matrix_sparse.npz")
    qp_full = (sf @ tm).astype('f')
    del sf

    Q_repro = None
    for fname in ['Q_reproduced.npy', 'Q_reproduced_icds.npy']:
        for d in [dmc_data, dmc_out, gsno_data]:
            p = f"{d}/{fname}"
            if os.path.exists(p):
                Q_repro = np.load(p)
                print(f"  Loaded Q_repro from {p}")
                break
        if Q_repro is not None:
            break
    assert Q_repro is not None, f"Could not find Q_reproduced*.npy for {basin_name}"
    if Q_repro.shape[0] == m:
        Q_repro = Q_repro.T
    print(f"    Q_repro shape: {Q_repro.shape}")

    conn_data = np.load(f"{gsno_data}/connectivity_edges.npz")
    edges_all = list(zip(conn_data['indices'][0].tolist(),
                         conn_data['indices'][1].tolist()))

    # Load combined subgraphs
    sg_pkl_path = f"{gsno_data}/subgraphs_combined_D{args.d_max}.pkl"
    print(f"  Loading subgraphs: {sg_pkl_path}")
    with open(sg_pkl_path, 'rb') as f:
        sg_dict = pickle.load(f)

    print(f"  Nodes: {m}")
    print(f"  Timesteps: {qp_full.shape[0]}")
    print(f"  Edges: {len(edges_all)}")
    for key in sg_dict:
        if isinstance(sg_dict[key], list):
            print(f"  sg_dict['{key}']: {len(sg_dict[key])} items")

    return {
        'sa': sa, 'n_m': n_m, 'qsp': qsp, 'psp': psp,
        'uparea': uparea, 'qp_full': qp_full, 'Q_repro': Q_repro,
        'edges_all': edges_all, 'sg_dict': sg_dict, 'paths': paths,
        'basin': basin_name,
    }


def build_subgraphs_from_dict(basin_data, split='train', max_niter=MAX_NITER):
    """Build subgraph data dicts from the raw pkl entries.

    Args:
        basin_data: output of load_basin_data()
        split: 'train' or 'test'
        max_niter: cap on n_iter (diameter)

    Returns:
        list of subgraph dicts (leaf), list of trunk dicts
    """
    sg_dict = basin_data['sg_dict']
    sa = basin_data['sa']
    n_m = basin_data['n_m']
    qsp = basin_data['qsp']
    psp = basin_data['psp']
    uparea = basin_data['uparea']
    qp_full = basin_data['qp_full']
    Q_repro = basin_data['Q_repro']
    edges_all = basin_data['edges_all']

    bsg = lambda g: _build_subgraph(g, edges_all, sa, n_m, qsp, psp, uparea,
                                    qp_full, Q_repro, T0, TW, MAX_M, max_niter)

    raw_list = sg_dict.get(split, [])
    trunk_list = sg_dict.get('trunk', [])

    leaf_sgs = []
    for i, g in enumerate(raw_list):
        sg_d = bsg(g)
        if sg_d is None:
            continue
        sg_d['basin'] = basin_data['basin']
        leaf_sgs.append(sg_d)
        if (i + 1) % 100 == 0:
            print(f"  {basin_data['basin']} {split}: {i+1}/{len(raw_list)} -> "
                  f"{len(leaf_sgs)} valid")

    # Trunk subgraphs are pre-built dicts already (from extract_trunk_subgraphs)
    trunk_sgs = []
    for sg_d in trunk_list:
        if isinstance(sg_d, dict) and 'N' in sg_d:
            # Already pre-built
            sg_d['basin'] = basin_data['basin']
            trunk_sgs.append(sg_d)
        else:
            # Raw format, needs building
            built = bsg(sg_d)
            if built is not None:
                built['basin'] = basin_data['basin']
                trunk_sgs.append(built)

    return leaf_sgs, trunk_sgs


# ── Inference helpers ────────────────────────────────────────────────────────

def run_inference(model, sg_list, label=""):
    """Run inference on a list of subgraphs and return per-graph results.

    Returns:
        list of result dicts with keys: m, diam, cat, basin, out_early,
            out_late, out_full, r2_log_full, mass, arid
    """
    model.eval()
    results = []

    with torch.no_grad():
        for sg_d in sg_list:
            model.N = sg_d['N'].to(device)
            model.n_iter = sg_d['diameter']

            Qp = model(sg_d['qp'].to(device), sg_d['attrs'].to(device),
                       Q_init=sg_d['Q_init'].to(device)).cpu()
            Qt = sg_d['Q_target']
            oi = sg_d['outlet_idx']

            r = {
                'm': sg_d['m'],
                'diam': sg_d['diameter'],
                'cat': sg_d.get('category', 'unknown'),
                'basin': sg_d.get('basin', 'unknown'),
                'arid': sg_d.get('aridity', 0.0),
                'out_early': r2_lin(Qt[oi, :EVAL_SPLIT], Qp[oi, :EVAL_SPLIT]),
                'out_late': r2_lin(Qt[oi, EVAL_SPLIT:], Qp[oi, EVAL_SPLIT:]),
                'out_full': r2_lin(Qt[oi], Qp[oi]),
                'r2_log_full': r2_log(Qt, Qp, sg_d['A']),
                'mass': (Qp[oi].sum() / Qt[oi].sum()).item(),
            }
            results.append(r)

    return results


def report_results(results, label="", per_basin=False):
    """Print a formatted report of R2 results by category."""
    if not results:
        print(f"\n{label}: No results to report.")
        return

    print(f"\n{'='*70}")
    print(f"{label}: {len(results)} subgraphs")
    print(f"{'='*70}")

    # Group by category
    by_cat = {}
    for r in results:
        cat = r['cat']
        by_cat.setdefault(cat, []).append(r)

    for cat in sorted(by_cat.keys()):
        rlist = by_cat[cat]
        print(f"\n  {cat} ({len(rlist)} graphs):")
        for period, key in [("[0,split)", 'out_early'), ("[split,TW)", 'out_late'),
                            ("full", 'out_full')]:
            vals = [r[key] for r in rlist]
            print(f"    Outlet R2 {period:14s}: mean={np.mean(vals):.4f}  "
                  f"median={np.median(vals):.4f}  "
                  f"min={np.min(vals):.4f}  max={np.max(vals):.4f}")
        log_vals = [r['r2_log_full'] for r in rlist]
        mass_vals = [r['mass'] for r in rlist]
        print(f"    Log R2:                 mean={np.mean(log_vals):.4f}")
        print(f"    Mass ratio:             mean={np.mean(mass_vals):.4f}")

    # Overall
    all_early = [r['out_early'] for r in results]
    all_late = [r['out_late'] for r in results]
    all_full = [r['out_full'] for r in results]
    all_log = [r['r2_log_full'] for r in results]
    all_mass = [r['mass'] for r in results]

    print(f"\n  OVERALL ({len(results)} graphs):")
    print(f"    Outlet R2 early:  mean={np.mean(all_early):.4f}  median={np.median(all_early):.4f}")
    print(f"    Outlet R2 late:   mean={np.mean(all_late):.4f}  median={np.median(all_late):.4f}")
    print(f"    Outlet R2 full:   mean={np.mean(all_full):.4f}  median={np.median(all_full):.4f}")
    print(f"    Log R2 full:      mean={np.mean(all_log):.4f}")
    print(f"    Mass ratio:       mean={np.mean(all_mass):.4f}")

    # Per-basin breakdown (for joint mode)
    if per_basin:
        by_basin = {}
        for r in results:
            b = r['basin']
            by_basin.setdefault(b, []).append(r)
        for basin_name in sorted(by_basin.keys()):
            rlist = by_basin[basin_name]
            vals = [r['out_full'] for r in rlist]
            log_vals = [r['r2_log_full'] for r in rlist]
            print(f"\n  Basin={basin_name} ({len(rlist)} graphs):")
            print(f"    Outlet R2 full: mean={np.mean(vals):.4f}  median={np.median(vals):.4f}")
            print(f"    Log R2 full:    mean={np.mean(log_vals):.4f}")

    # By diameter bucket
    print(f"\n  By diameter:")
    for d_lo, d_hi, label_d in [(0, 15, 'D<15'), (15, 50, 'D~30'),
                                 (50, 100, 'D~75'), (100, 170, 'D~130'),
                                 (170, 300, 'D~200+')]:
        subset = [r for r in results if d_lo <= r['diam'] < d_hi]
        if subset:
            print(f"    {label_d:8s} ({len(subset):3d}): "
                  f"out_full={np.mean([r['out_full'] for r in subset]):.4f}  "
                  f"log={np.mean([r['r2_log_full'] for r in subset]):.4f}")


# ── Training loop (for joint mode) ──────────────────────────────────────────

def train_model(model, train_sgs, test_sgs_by_basin, n_epochs, lr,
                save_prefix="model_joint"):
    """Train model on combined subgraphs, evaluate per-basin.

    Args:
        model: FloodAwareSCGSNO_WS on device
        train_sgs: list of subgraph dicts (combined from all basins)
        test_sgs_by_basin: dict mapping basin_name -> list of test subgraph dicts
        n_epochs: number of epochs
        lr: learning rate
        save_prefix: prefix for checkpoint filenames
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

    # Category-balanced loss weights
    cat_counts = {}
    for sg in train_sgs:
        c = sg.get('category', 'unknown')
        cat_counts[c] = cat_counts.get(c, 0) + 1
    cat_weight = {c: 1.0 / cnt for c, cnt in cat_counts.items()}
    mean_w = sum(cat_weight[sg.get('category', 'unknown')] for sg in train_sgs) / len(train_sgs)
    cat_weight = {c: w / mean_w for c, w in cat_weight.items()}
    print(f"  Loss weights: { {c: f'{w:.2f}' for c, w in sorted(cat_weight.items())} }")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")
    print(f"  Train graphs: {len(train_sgs)}")
    for basin_name, test_list in test_sgs_by_basin.items():
        print(f"  Test graphs ({basin_name}): {len(test_list)}")

    best_min_r2 = -float('inf')
    t0_train = time.time()

    for epoch in range(n_epochs):
        model.train()
        ep_loss = 0.0
        n_samples = 0

        order = list(range(len(train_sgs)))
        random.shuffle(order)

        for sg_idx in order:
            sg_d = train_sgs[sg_idx]
            model.N = sg_d['N'].to(device)
            model.n_iter = sg_d['diameter']
            attrs_d = sg_d['attrs'].to(device)
            A_d = sg_d['A'].to(device)
            qp_d = sg_d['qp'].to(device)
            Qt_d = sg_d['Q_target'].to(device)
            Qi_d = sg_d['Q_init'].to(device)

            opt.zero_grad()
            Qp = model(qp_d, attrs_d, Q_init=Qi_d)

            # Log-normalized shape loss
            pn = torch.log(Qp.clamp(1e-4) / A_d + 1e-8)
            tn = torch.log(Qt_d.clamp(1e-4) / A_d + 1e-8)
            shape_loss = F.mse_loss(pn, tn)

            # Mass conservation loss
            vol_pred = Qp.sum()
            vol_true = Qt_d.sum()
            mass_loss = ((vol_pred - vol_true) / vol_true.clamp(1e-4)) ** 2

            w = cat_weight.get(sg_d.get('category', 'unknown'), 1.0)
            loss = w * (shape_loss + LAMBDA_MASS * mass_loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_loss += loss.item()
            n_samples += 1

        sched.step()

        # ── Periodic evaluation ──────────────────────────────────────────
        if (epoch + 1) % 25 == 0 or epoch == 0:
            model.eval()
            parts = [f"Ep {epoch+1:3d}  loss={ep_loss / max(n_samples, 1):.4f}"]

            basin_r2s = {}
            with torch.no_grad():
                for basin_name, test_list in test_sgs_by_basin.items():
                    results = run_inference(model, test_list)
                    if results:
                        mean_full = np.mean([r['out_full'] for r in results])
                        basin_r2s[basin_name] = mean_full
                        parts.append(f"{basin_name}={mean_full:.3f}")

            min_r2 = min(basin_r2s.values()) if basin_r2s else -999
            mem_gb = (torch.cuda.max_memory_allocated() / 1e9
                      if device.type == 'cuda' else 0)
            parts.append(f"min={min_r2:.3f}  mem={mem_gb:.1f}GB  "
                         f"({time.time()-t0_train:.0f}s)")
            print("  " + "  ".join(parts))

            # Save best checkpoint
            if min_r2 > best_min_r2:
                best_min_r2 = min_r2
                gsno_data_dir = list(test_sgs_by_basin.values())[0][0]['paths']['gsno_data'] \
                    if test_sgs_by_basin else "."
                best_path = f"{gsno_data_dir}/{save_prefix}{TAG}_best.pt"
                torch.save({
                    'model_state': model.state_dict(),
                    'n_regimes': N_REGIMES,
                    'hidden_dim': model.enc[0].in_features
                        if hasattr(model.enc[0], 'in_features') else HIDDEN_DIM,
                    'n_feat': N_FEAT,
                    'T0': T0, 'TW': TW, 'epoch': epoch + 1,
                    'min_basin_r2': float(min_r2),
                    'basin_r2s': {k: float(v) for k, v in basin_r2s.items()},
                    'mode': 'joint',
                }, best_path)
                print(f"    ** Best min_R2={min_r2:.4f} at ep{epoch+1} -> {best_path}")

            # Periodic checkpoint
            if (epoch + 1) % 50 == 0:
                gsno_data_dir = list(test_sgs_by_basin.values())[0][0]['paths']['gsno_data'] \
                    if test_sgs_by_basin else "."
                ep_path = f"{gsno_data_dir}/{save_prefix}{TAG}_ep{epoch+1}.pt"
                torch.save({
                    'model_state': model.state_dict(),
                    'n_regimes': N_REGIMES,
                    'hidden_dim': model.enc[0].in_features
                        if hasattr(model.enc[0], 'in_features') else HIDDEN_DIM,
                    'n_feat': N_FEAT,
                    'T0': T0, 'TW': TW, 'epoch': epoch + 1,
                    'mode': 'joint',
                }, ep_path)
                print(f"    Saved: {ep_path}")

    print(f"\nTraining done. Total: {time.time()-t0_train:.0f}s")
    return model


# ── Main ─────────────────────────────────────────────────────────────────────

if args.joint:
    # ── Joint training mode ──────────────────────────────────────────────
    print("\n--- Joint training mode ---")

    # Load both basins
    yangtze_data = load_basin_data('yangtze')
    mississippi_data = load_basin_data('mississippi')

    # Build subgraphs for both basins
    print("\nBuilding Yangtze subgraphs...")
    t_pre = time.time()
    y_train_leaf, y_train_trunk = build_subgraphs_from_dict(yangtze_data, 'train')
    y_test_leaf, y_test_trunk = build_subgraphs_from_dict(yangtze_data, 'test')
    # Store paths in test graphs for checkpoint saving
    for sg in y_test_leaf + y_test_trunk:
        sg['paths'] = yangtze_data['paths']
    print(f"  Yangtze: {len(y_train_leaf)} train leaf, {len(y_train_trunk)} train trunk, "
          f"{len(y_test_leaf)} test leaf, {len(y_test_trunk)} test trunk "
          f"({time.time()-t_pre:.0f}s)")

    print("\nBuilding Mississippi subgraphs...")
    t_pre = time.time()
    m_train_leaf, m_train_trunk = build_subgraphs_from_dict(mississippi_data, 'train')
    m_test_leaf, m_test_trunk = build_subgraphs_from_dict(mississippi_data, 'test')
    for sg in m_test_leaf + m_test_trunk:
        sg['paths'] = mississippi_data['paths']
    print(f"  Mississippi: {len(m_train_leaf)} train leaf, {len(m_train_trunk)} train trunk, "
          f"{len(m_test_leaf)} test leaf, {len(m_test_trunk)} test trunk "
          f"({time.time()-t_pre:.0f}s)")

    # Combine training sets
    train_combined = (y_train_leaf + y_train_trunk +
                      m_train_leaf + m_train_trunk)
    print(f"\nCombined training set: {len(train_combined)} subgraphs")
    print(f"  Yangtze: {len(y_train_leaf) + len(y_train_trunk)}")
    print(f"  Mississippi: {len(m_train_leaf) + len(m_train_trunk)}")

    # Test sets by basin (leaf + trunk)
    test_by_basin = {
        'yangtze': y_test_leaf + y_test_trunk,
        'mississippi': m_test_leaf + m_test_trunk,
    }

    # Create model
    hdim = args.hidden_dim if args.hidden_dim is not None else HIDDEN_DIM
    model = FloodAwareSCGSNO_WS(hidden_dim=hdim, n_regimes=N_REGIMES).to(device)

    print(f"\n{'='*60}")
    print(f"Training: {len(train_combined)} graphs, {args.epochs} epochs")
    print(f"  K={N_REGIMES}, hidden_dim={hdim}, T0={T0}, TW={TW}")
    print(f"{'='*60}")

    model = train_model(model, train_combined, test_by_basin,
                        n_epochs=args.epochs, lr=args.lr,
                        save_prefix="model_cross_basin_joint")

    # Final evaluation per basin
    model.eval()
    for basin_name, test_list in test_by_basin.items():
        results = run_inference(model, test_list, label=f"Final {basin_name}")
        report_results(results, label=f"FINAL: {basin_name}")

    # Combined report
    all_test = []
    for test_list in test_by_basin.values():
        all_test.extend(test_list)
    all_results = run_inference(model, all_test)
    report_results(all_results, label="FINAL: Combined (both basins)", per_basin=True)

else:
    # ── Transfer or eval-only mode ──────────────────────────────────────
    if args.source_ckpt is None:
        parser.error("--source-ckpt is required for transfer/eval-only mode")

    target_basin = args.target_basin
    target_data = load_basin_data(target_basin)

    # Build target subgraphs
    print(f"\nBuilding {target_basin} subgraphs...")
    t_pre = time.time()
    test_leaf, test_trunk = build_subgraphs_from_dict(target_data, 'test')
    train_leaf, train_trunk = build_subgraphs_from_dict(target_data, 'train')
    print(f"  Test leaf: {len(test_leaf)}, test trunk: {len(test_trunk)}")
    print(f"  Train leaf: {len(train_leaf)}, train trunk: {len(train_trunk)}")
    print(f"  Built in {time.time()-t_pre:.0f}s")

    # Load source checkpoint
    print(f"\nLoading checkpoint: {args.source_ckpt}")
    ckpt = torch.load(args.source_ckpt, map_location=device, weights_only=False)

    hdim = args.hidden_dim or ckpt.get('hidden_dim', HIDDEN_DIM)
    n_regimes = ckpt.get('n_regimes', N_REGIMES)
    n_feat = ckpt.get('n_feat', N_FEAT)

    model = FloodAwareSCGSNO_WS(
        hidden_dim=hdim,
        n_regimes=n_regimes,
        n_feat=n_feat,
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    ckpt_epoch = ckpt.get('epoch', '?')
    ckpt_mode = ckpt.get('mode', ckpt.get('experiment', 'unknown'))
    print(f"  Loaded: epoch={ckpt_epoch}, hidden_dim={hdim}, "
          f"K={n_regimes}, n_feat={n_feat}, mode={ckpt_mode}")

    # Run inference on all target subgraphs
    all_target = test_leaf + test_trunk

    if args.eval_only:
        # Also include train subgraphs in eval (holdout analysis)
        train_results = run_inference(model, train_leaf + train_trunk,
                                      label=f"Train holdout ({target_basin})")
        report_results(train_results,
                       label=f"WITHIN-BASIN HOLDOUT (train set): {target_basin}")

    print(f"\nRunning inference on {len(all_target)} target subgraphs "
          f"({len(test_leaf)} leaf + {len(test_trunk)} trunk)...")
    t_inf = time.time()
    results = run_inference(model, all_target,
                            label=f"Target={target_basin}")
    print(f"Inference done in {time.time()-t_inf:.0f}s")

    # Report
    mode_label = "WITHIN-BASIN EVAL" if args.eval_only else "CROSS-BASIN TRANSFER"
    report_results(results, label=f"{mode_label}: {target_basin}")

    # Per-graph details
    print(f"\n{'='*70}")
    print(f"Per-graph details ({target_basin})")
    print(f"{'='*70}")

    for i, (sg_d, r) in enumerate(zip(all_target, results)):
        tag = "trunk" if sg_d.get('is_trunk') or sg_d.get('category', '') == 'trunk' else "leaf"
        arid_tag = " ARID" if r['arid'] > 1.0 else ""
        print(f"  [{tag:5s}] {i:3d}  m={r['m']:4d}  D={r['diam']:3d}  "
              f"cat={r['cat']:8s}  arid={r['arid']:.2f}{arid_tag}  "
              f"out[0-{EVAL_SPLIT}]={r['out_early']:.4f}  "
              f"out[{EVAL_SPLIT}-{TW}]={r['out_late']:.4f}  "
              f"log={r['r2_log_full']:.4f}  mass={r['mass']:.3f}")


# ── Summary ──────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print("DONE")
print(f"{'='*70}")

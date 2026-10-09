#!/usr/bin/env python
"""GraphSAGE+GRU counterpart for the river trunk+leaf trainer."""

import argparse
import copy
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
import pickle, sys, os, time, random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))


from scripts.river.models import (
    build_subgraph as _build_subgraph,
    compute_mc_anchors,
    r2_log, r2_lin,
    N_FEAT, HIDDEN_DIM, N_REGIMES, MAX_M, MAX_NITER, D_MAX,
)
from scripts.river.models.config import get_basin_paths, register_basin
from scripts.river.models.graphsage_gru_model_batched import GraphSAGERiverGRU


from scripts.common.paths import RIVER_ROOT, RESULTS_ROOT, RIVER_CHECKPOINT, GRAPHSAGE_CHECKPOINT

DEFAULT_DATA_ROOT = str(RIVER_ROOT)
DEFAULT_RESULTS_DIR = str(RESULTS_ROOT / "river/graphsage_gru")


def resolve_existing_path(*paths):
    for path in paths:
        if path and os.path.exists(path):
            return path
    return paths[0]


def configure_local_basin_paths(data_root):
    yangtze_data = resolve_existing_path(
        os.path.join(data_root, "data_folder"),
        os.path.join(data_root, "data"),
    )
    register_basin(
        "yangtze",
        dmc_data=yangtze_data,
        dmc_out=data_root,
        gsno_data=os.path.join(data_root, "data"),
        n_nodes=50859,
        n_timesteps=1416,
    )
    missi_data = os.path.join(data_root, "missi_data")
    register_basin(
        "mississippi",
        dmc_data=missi_data,
        dmc_out=missi_data,
        gsno_data=missi_data,
        n_nodes=91830,
        n_timesteps=8736,
    )


# ── Adaptive loss weighting (Kendall et al.) ─────────────────────────────────

class AutomaticWeightedLoss(nn.Module):
    """Learnable multi-task loss weighting via homoscedastic uncertainty."""
    def __init__(self, num=2):
        super().__init__()
        self.params = nn.Parameter(torch.ones(num))

    def forward(self, *losses):
        total = 0
        for i, loss in enumerate(losses):
            total += 0.5 / (self.params[i] ** 2) * loss + torch.log(1 + self.params[i] ** 2)
        return total


# ── Sensitivity Constraint (SC) helpers ──────────────────────────────────────

def differentiable_physics_coeffs(slope, length, n_manning, q_sp, p_sp, Q_median,
                                  dt=3600.0, x_storage=0.3):
    """Compute IIR-stable MC coefficients, fully differentiable w.r.t. inputs."""
    slope = slope.clamp(min=1e-4)
    Q_abs = Q_median.clamp(min=1e-4)
    depth = torch.pow(
        Q_abs * n_manning * (q_sp + 1) / (p_sp * torch.pow(slope, 0.5)),
        3.0 / (5.0 + 3.0 * q_sp),
    )
    v = (1.0 / n_manning) * torch.pow(depth, 2.0 / 3.0) * torch.pow(slope, 0.5)
    celerity = v.clamp(0.3, 15.0) * 5.0 / 3.0
    K_travel = length / (celerity + 1e-10)
    K_eff = torch.maximum(K_travel, torch.full_like(K_travel, 0.5 * dt))
    c3 = torch.exp(-dt / K_eff).clamp(0.01, 0.99)
    sum_c12 = 1.0 - c3
    num = dt - 2.0 * K_travel * x_storage
    den = dt + 2.0 * K_travel * x_storage
    ratio = (num / (den + 1e-10)).clamp(-0.5, 1.0)
    frac = 1.0 / (1.0 + ratio + 1e-10)
    c2 = sum_c12 * frac
    c1 = sum_c12 - c2
    c4 = sum_c12
    return c1, c2, c3, c4


def physics_route(qp, c1, c2, c3, c4, N_mat, Q_init, n_iter=10):
    """Run FFT-IIR routing with explicit physics coefficients (single regime)."""
    m, Tw = qp.shape
    t_idx = torch.arange(Tw, device=qp.device, dtype=qp.dtype)
    h_t = torch.exp(t_idx[None, :] * torch.log(c3.clamp(1e-8))[:, None])
    n_fft = 2 * Tw
    H = torch.fft.rfft(h_t, n=n_fft, dim=-1)
    if Q_init is not None:
        Q_homo = Q_init[:, None] * c3[:, None] * h_t
    else:
        Q_homo = torch.zeros(m, Tw, device=qp.device)
    Q = torch.fft.irfft(
        torch.fft.rfft(c4[:, None] * qp, n=n_fft, dim=-1) * H,
        n=n_fft, dim=-1)[:, :Tw]
    Q = (Q + Q_homo).clamp(min=0)
    for _ in range(n_iter):
        upstream = N_mat @ Q
        upstream_prev = torch.zeros_like(upstream)
        upstream_prev[:, 1:] = upstream[:, :-1]
        u = c1[:, None] * upstream + c2[:, None] * upstream_prev + c4[:, None] * qp
        Q = torch.fft.irfft(
            torch.fft.rfft(u, n=n_fft, dim=-1) * H,
            n=n_fft, dim=-1)[:, :Tw]
        Q = (Q + Q_homo).clamp(min=0, max=1e6)
    return F.relu(Q)


def compute_sc_loss(Q_model, Q_phys, sc_params, outlet_idx, t_samples):
    """SC loss: match dQ_outlet/d(physics_vars) between model and physics.

    sc_params: list of leaf tensors with requires_grad=True, shape [m] each.
    Raw MSE with clamp. Skip variables where physics sensitivity is zero.
    """
    losses = []
    for t in t_samples:
        dQm = torch.autograd.grad(
            Q_model[outlet_idx, t], sc_params,
            create_graph=True, retain_graph=True)
        dQp = torch.autograd.grad(
            Q_phys[outlet_idx, t], sc_params,
            retain_graph=True)
        for dm, dp in zip(dQm, dQp):
            if dp.abs().max() > 1e-4:
                losses.append((dm - dp.detach()).pow(2).mean())
    if not losses:
        return torch.tensor(0.0, device=Q_model.device)
    sc = torch.stack(losses).mean()
    return sc.clamp(max=10.0)  # cap extreme outlier subgraphs

# ── CLI ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Basin-agnostic SCGSNO trunk+leaf training")
parser.add_argument("--basin", type=str, required=True,
                    help="Basin name (any registered in config.py, or 'joint' for multi-basin)")
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--d-max", type=int, default=D_MAX)
parser.add_argument("--max-m", type=int, default=MAX_M, help="Max nodes per subgraph (default 2000)")
parser.add_argument("--subgraph-pkl", type=str, default=None,
                    help="Override subgraph pickle path (e.g., for modified train/test splits)")
parser.add_argument("--tag", type=str, default="")
parser.add_argument("--peak-alpha", type=float, default=0.0,
                    help="Peak-weighting alpha for shape loss. 0=off, 2.0=recommended. "
                         "Adds weight (1 + alpha * I[Qt > P75]) per timestep per node.")
parser.add_argument("--peak-linear-weight", type=float, default=0.0,
                    help="Weight for a linear-space peak-matching loss term. "
                         "L_peak_lin = mean[((max_t Qp - max_t Qt)/max_t Qt)^2] "
                         "computed per node and averaged. Attacks peak undershoot "
                         "that log-space loss cannot correct. Try 0.5-2.0.")
parser.add_argument("--trunk-repeat", type=int, default=1)
parser.add_argument("--large-repeat", type=int, default=1,
                    help="Repeat large leaf subgraphs N times per epoch")
parser.add_argument("--trunk-only", action="store_true")
parser.add_argument("--augment", action="store_true")
parser.add_argument("--loss-transform", type=str, default="log",
                    choices=["log", "sqrt"],
                    help="Transform for shape loss: log (default) or sqrt")
parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
parser.add_argument("--cnn-embed-dim", type=int, default=32,
                    help="Temporal CNN embed dimension (default 32)")
parser.add_argument("--n-regimes", type=int, default=N_REGIMES, help="Number of routing regimes K")
parser.add_argument("--categories", type=str, nargs='+', default=None,
                    help="Train only on these categories (e.g., --categories tiny small)")
parser.add_argument("--min-aridity", type=float, default=None,
                    help="Filter to subgraphs with aridity >= this value")
parser.add_argument("--t0", type=int, default=200, help="Warm start offset")
parser.add_argument("--tw", type=int, default=1200, help="Training window length")
parser.add_argument("--smart-t0", action="store_true",
                    help="Search for active T0 windows when outlet Q has low variance")
parser.add_argument("--min-outlet-cv", type=float, default=0.05,
                    help="Minimum outlet CV to accept a T0 window (with --smart-t0)")
parser.add_argument("--multi-window", type=int, default=1,
                    help="Number of temporal windows per tiny/small subgraph")
parser.add_argument("--multi-window-categories", type=str, nargs='+',
                    default=['tiny', 'small'],
                    help="Categories that get multi-window augmentation")
parser.add_argument("--curriculum", action="store_true",
                    help="Curriculum learning: medium/large first, then small, then tiny")
parser.add_argument("--phase2-epoch", type=int, default=30,
                    help="Epoch to add small subgraphs (curriculum mode)")
parser.add_argument("--phase3-epoch", type=int, default=60,
                    help="Epoch to add tiny subgraphs (curriculum mode)")
parser.add_argument("--sc", action="store_true",
                    help="Enable sensitivity constraint loss (dQ/dslope, dQ/dn) with adaptive weighting")
parser.add_argument("--sc-warmup", type=int, default=0,
                    help="Start SC loss only after this epoch (0=from start)")
parser.add_argument("--sc-categories", type=str, nargs='+',
                    default=['tiny', 'small'],
                    help="Categories to apply SC loss on")
parser.add_argument("--sc-weight", type=float, default=None,
                    help="Fixed SC loss weight (if set, disables AWL; use e.g. 0.1 or 1.0)")
parser.add_argument("--pretrain-physics", type=int, default=0,
                    help="Pre-train MLP on physics MC coefficients for N epochs before main training")
parser.add_argument("--n-feat", type=int, default=N_FEAT,
                    help="Number of input features (7=physics-only, 11=all)")
parser.add_argument("--gnn-layers", type=int, default=0,
                    help="GNN pre-encoder layers (0=off, 2=recommended). "
                         "Adds topology awareness before MLP coefficient prediction.")
parser.add_argument("--anchored", action="store_true",
                    help="Physics-anchored coefficients: compute MC c1-c4 from Manning's "
                         "using accumulated upstream qp, MLP learns perturbation.")
parser.add_argument("--graph-ctx", action="store_true",
                    help="Append graph-level context features to MLP input: "
                         "log(diameter), log(m), rel_uparea. Adds 3 extra features.")
parser.add_argument("--smooth-w", type=int, default=0,
                    help="Kernel size for regime weight smoothing (0=off, 25=1day)")
parser.add_argument("--w-smooth-loss", type=float, default=0.0,
                    help="Weight for dw/dt smoothness penalty on regime weights")
parser.add_argument("--cnn-dilation-max", type=int, default=8,
                    help="Max dilation for temporal CNN (8=default RF~73h, 32=RF~217h)")
parser.add_argument("--uparea-weight", action="store_true",
                    help="Weight loss by log_uparea: downstream nodes get ~5x more weight")
parser.add_argument("--cnn-attr", type=int, default=0,
                    help="Extra CNN attribute channels (0=Q only, 2=Q+uparea+slope)")
parser.add_argument("--trunk-random-t0", action="store_true",
                    help="Randomly shift trunk T0 each epoch for temporal diversity. "
                         "Respects --test-holdout to avoid data leakage.")
parser.add_argument("--test-holdout", type=int, default=2000,
                    help="Hours at end of time series reserved for temporal test "
                         "(trunk random T0 will not sample from this period)")
parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT,
                    help="Root directory containing copied river_GSNO data")
parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR,
                    help="Directory for checkpoints and evaluation outputs")
parser.add_argument("--run-name", type=str, default=None,
                    help="Optional explicit prefix for saved outputs")
parser.add_argument("--leaf-batch-max-nodes", type=int, default=4096,
                    help="Max total nodes per batched leaf work item")
parser.add_argument("--leaf-batch-max-graphs", type=int, default=32,
                    help="Max graphs per batched tiny/small leaf work item")
parser.add_argument("--medium-batch-max-graphs", type=int, default=8,
                    help="Max graphs per batched medium leaf work item")
parser.add_argument("--trunk-batch-max-nodes", type=int, default=4096,
                    help="Max total nodes per batched trunk work item")
parser.add_argument("--eval-every", type=int, default=50,
                    help="Run full evaluation every N epochs")
parser.add_argument("--eval-start-epoch", type=int, default=50,
                    help="Delay full evaluation until this epoch number")
parser.add_argument("--max-train-graphs", type=int, default=None,
                    help="Optional cap on number of training subgraphs after filtering")
parser.add_argument("--max-test-graphs", type=int, default=None,
                    help="Optional cap on number of test leaf subgraphs after filtering")
parser.add_argument("--subset-seed", type=int, default=42,
                    help="Seed used when subsampling smoke-test graph subsets")
parser.add_argument("--final-eval-split", type=str, default="test",
                    choices=["test", "train"],
                    help="Which split to use for final evaluation summary")
parser.add_argument("--subset-mode", type=str, default="random",
                    choices=["random", "highest_cv"],
                    help="How to choose capped smoke-test subsets")
parser.add_argument("--q-logit-cap", type=float, default=20.0,
                    help="Clamp model readout logits before softplus to avoid overflow")
parser.add_argument("--q-max", type=float, default=1e6,
                    help="Clamp predicted discharge to a finite physical upper bound")
parser.add_argument("--skip-nonfinite", action="store_true",
                    help="Skip batches that produce non-finite outputs/loss/grads instead of crashing")
parser.add_argument("--save-every", type=int, default=10,
                    help="Save a periodic recovery checkpoint every N epochs (0 disables)")
parser.add_argument("--max-nonfinite-frac", type=float, default=0.05,
                    help="Abort training after an epoch if skipped non-finite batches exceed this fraction of active graphs")
args = parser.parse_args()

TAG = f"_{args.tag}" if args.tag else ""
T0 = args.t0
TW = args.tw

configure_local_basin_paths(args.data_root)
os.makedirs(args.results_dir, exist_ok=True)
run_prefix = args.run_name or f"graphsage_gru_batched_{args.basin}_d{args.d_max}{TAG}"

torch.manual_seed(42); np.random.seed(42); random.seed(42)

basin_list = ['yangtze', 'mississippi'] if args.basin == 'joint' else [args.basin]
gsno_dir = args.results_dir

print("=" * 60)
print(f"GraphSAGE+GRU Batched: Trunk + Leaf training — {args.basin.upper()}")
print(f"  T0={T0}, TW={TW}, basins={basin_list}")
print(f"  data_root={args.data_root}")
print(f"  results_dir={args.results_dir}")
print("=" * 60)
sys.stdout.reconfigure(line_buffering=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name()}")
    print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ── Settings ─────────────────────────────────────────────────────────────────
N_EPOCHS    = args.epochs
LR          = args.lr
LAMBDA_MASS = 1.0
EVAL_SPLIT  = int(TW * 0.67)  # ~67% for train, 33% for eval within window


# ── Per-basin loading function ───────────────────────────────────────────────
def load_basin(basin_name, t0, tw, smart_t0, min_cv):
    """Load data + build subgraphs for one basin. Returns (train_leaf, test_leaf, trunk)."""
    paths = get_basin_paths(basin_name)
    data_dir = paths['dmc_data']
    gsno_d = paths['gsno_data']
    m_expected = paths['n_nodes']
    T_total = paths['n_timesteps']

    assert t0 + tw <= T_total, f"{basin_name}: T0={t0}+TW={tw}={t0+tw} > T_total={T_total}"

    print(f"\n--- Loading {basin_name} ({m_expected} nodes, {T_total} timesteps) ---")
    sa  = torch.load(f"{data_dir}/spatial_attributes.pt", map_location='cpu').float()
    n_m = torch.from_numpy(np.load(f"{data_dir}/n_manning.npy").astype('f'))
    qsp = torch.from_numpy(np.load(f"{data_dir}/q_spatial.npy").astype('f'))
    psp = torch.from_numpy(np.load(f"{data_dir}/p_spatial.npy").astype('f'))
    uparea = torch.exp(sa[:, 6])
    m_full = sa.shape[0]
    assert m_full == m_expected

    sf  = np.load(f"{data_dir}/streamflow.npy")
    tm  = sp.load_npz(f"{data_dir}/transfer_matrix_sparse.npz")
    qp_full = (sf @ tm).astype('f')
    del sf

    Q_repro = None
    for fname in ['Q_reproduced.npy', 'Q_reproduced_icds.npy']:
        for d in [data_dir, paths['dmc_out'], gsno_d]:
            p = f"{d}/{fname}"
            if os.path.exists(p):
                Q_repro = np.load(p)
                print(f"  Q_repro from {p}, shape={Q_repro.shape}")
                break
        if Q_repro is not None:
            break
    assert Q_repro is not None, f"{basin_name}: Q_reproduced*.npy not found"
    if Q_repro.shape[0] == m_full and Q_repro.shape[1] != m_full:
        Q_repro = Q_repro.T
    assert Q_repro.shape == (T_total, m_full)

    conn_data = np.load(f"{gsno_d}/connectivity_edges.npz")
    edges_all = list(zip(conn_data['indices'][0].tolist(),
                         conn_data['indices'][1].tolist()))

    combined_path = args.subgraph_pkl or resolve_existing_path(
        f"{gsno_d}/subgraphs_combined_D{args.d_max}.pkl",
        f"{gsno_d}/subgraphs_operational_D{args.d_max}.pkl",
        f"{gsno_d}/subgraphs_combined.pkl",
    )
    with open(combined_path, 'rb') as f:
        sg_dict = pickle.load(f)
    required_keys = {"train", "test", "trunk"}
    if not required_keys.issubset(sg_dict.keys()):
        raise ValueError(
            f"{combined_path} is not a trainable trunk+leaf sample pickle; "
            f"expected keys {sorted(required_keys)}, got {sorted(sg_dict.keys())}"
        )
    train_raw = sg_dict['train']
    test_raw  = sg_dict['test']
    trunk_pre = sg_dict['trunk']
    print(f"  Leaf: {len(train_raw)} train, {len(test_raw)} test")
    print(f"  Trunk: {len(trunk_pre)} segments")

    def _raw_matches_filters(sg_info):
        if args.categories:
            if sg_info.get('category', 'unknown') not in args.categories:
                return False
        if args.min_aridity is not None:
            raw_arid = sg_info.get('aridity')
            if raw_arid is not None and raw_arid < args.min_aridity:
                return False
        return True

    def _raw_outlet_cv(sg_info):
        node_idx = list(sg_info['indices'])
        outlet_g = node_idx[int(np.argmax([uparea[g].item() for g in node_idx]))]
        q_win = Q_repro[t0:t0 + tw, outlet_g]
        return float(np.std(q_win) / max(np.mean(q_win), 1e-10))

    def _preselect_raw(raw_list, limit, label, seed_offset):
        if limit is None:
            return raw_list
        candidates = [sg for sg in raw_list if _raw_matches_filters(sg)]
        if not candidates:
            return []

        if args.subset_mode == "highest_cv":
            candidates = sorted(candidates, key=_raw_outlet_cv, reverse=True)
        else:
            rng = random.Random(args.subset_seed + seed_offset)
            candidates = candidates.copy()
            rng.shuffle(candidates)

        keep = min(len(candidates), max(limit * 4, limit))
        if keep < len(candidates):
            print(f"  Raw preselect {label}: {len(candidates)} -> {keep}")
        return candidates[:keep]

    train_raw = _preselect_raw(train_raw, args.max_train_graphs, "train", 0)
    test_raw = _preselect_raw(test_raw, args.max_test_graphs, "test", 1)

    # Smart T0 helper (closure over basin-specific Q_repro, uparea, T_total)
    use_smart = smart_t0 and T_total > t0 + tw + 500
    def find_active_t0(sg_info):
        if not use_smart:
            return t0
        node_idx = list(sg_info['indices'])
        outlet_g = node_idx[int(np.argmax([uparea[g].item() for g in node_idx]))]
        Q_w = Q_repro[t0:t0+tw, outlet_g]
        cv = np.std(Q_w) / max(np.mean(Q_w), 1e-10)
        if cv >= min_cv:
            return t0
        min_t0, max_t0 = 100, T_total - tw
        step = max(1, (max_t0 - min_t0) // 30)
        best_t0, best_cv = t0, cv
        for t in range(min_t0, max_t0 + 1, step):
            Q_w2 = Q_repro[t:t+tw, outlet_g]
            c = np.std(Q_w2) / max(np.mean(Q_w2), 1e-10)
            if c > best_cv:
                best_cv, best_t0 = c, t
                if c >= min_cv:
                    break
        return best_t0

    def bsg(g, t0_ov=None):
        t = t0_ov if t0_ov is not None else t0
        return _build_subgraph(g, edges_all, sa, n_m, qsp, psp, uparea,
                               qp_full, Q_repro, t, tw, args.max_m, MAX_NITER)

    def find_multiple_active_windows(sg_info, n_windows):
        """Find n_windows non-overlapping active T0 values for a subgraph."""
        node_idx = list(sg_info['indices'])
        outlet_g = node_idx[int(np.argmax([uparea[g].item() for g in node_idx]))]
        min_t0, max_t0 = 100, T_total - tw
        step = max(1, (max_t0 - min_t0) // 60)
        candidates = []
        for t in range(min_t0, max_t0 + 1, step):
            Q_w = Q_repro[t:t+tw, outlet_g]
            cv = np.std(Q_w) / max(np.mean(Q_w), 1e-10)
            candidates.append((cv, t))
        candidates.sort(reverse=True)
        selected = []
        for cv, t in candidates:
            if cv < min_cv * 0.5:
                break
            if all(abs(t - s) >= tw for s in selected):
                selected.append(t)
                if len(selected) >= n_windows:
                    break
        return selected if selected else [t0]

    # Build leaf subgraphs
    t_pre = time.time()
    train_leaf, test_leaf = [], []
    n_shifted = 0
    n_multiwin = 0
    for i, g in enumerate(train_raw):
        cat = g.get('category', 'unknown')
        n_win = args.multi_window if (
            args.multi_window > 1
            and cat in args.multi_window_categories
            and T_total > t0 + tw + 500
        ) else 1

        if n_win > 1:
            window_t0s = find_multiple_active_windows(g, n_win)
            n_multiwin += len(window_t0s) - 1
        else:
            t0_use = find_active_t0(g)
            if t0_use != t0:
                n_shifted += 1
            window_t0s = [t0_use]

        for t0_use in window_t0s:
            sg_d = bsg(g, t0_use)
            if sg_d is not None:
                sg_d['t0_used'] = t0_use
                sg_d['basin'] = basin_name
                train_leaf.append(sg_d)
        if (i+1) % 100 == 0:
            print(f"  Train: {i+1}/{len(train_raw)} -> {len(train_leaf)} valid ({time.time()-t_pre:.0f}s)")

    for g in test_raw:
        t0_use = find_active_t0(g)
        sg_d = bsg(g, t0_use)
        if sg_d is not None:
            sg_d['t0_used'] = t0_use
            sg_d['basin'] = basin_name
            test_leaf.append(sg_d)

    if use_smart:
        print(f"  Smart T0: shifted {n_shifted}/{len(train_raw)} subgraphs")
    if n_multiwin > 0:
        print(f"  Multi-window: {n_multiwin} extra windows added ({args.multi_window} max per subgraph)")
    print(f"  Built: {len(train_leaf)} train, {len(test_leaf)} test ({time.time()-t_pre:.0f}s)")

    # Rebuild trunk temporal data for current T0/TW
    for sg in trunk_pre:
        node_list = sg['node_idx']
        qp_base = qp_full[t0:t0+tw, node_list].T.copy()
        for (local_i, global_i, parent_global, parent_uparea) in sg.get('injection_nodes', []):
            Q_boundary = Q_repro[t0:t0+tw, parent_global]
            qp_base[local_i] += Q_boundary
        sg['qp'] = torch.from_numpy(qp_base).float()
        sg['Q_target'] = torch.from_numpy(Q_repro[t0:t0+tw, node_list].T.copy()).float()
        sg['Q_init'] = torch.from_numpy(Q_repro[max(t0-1, 0), node_list].copy()).float()
        sg['basin'] = basin_name

    return train_leaf, test_leaf, trunk_pre, qp_full, Q_repro, T_total


# ── Trunk window rebuild helper ──────────────────────────────────────────────
def rebuild_trunk_windows(trunk_segs, qp_full, Q_repro, T_total, tw,
                          test_holdout=2000):
    """Randomize T0 for each trunk segment, respecting temporal holdout."""
    max_t0 = T_total - tw - test_holdout
    min_t0 = 100
    if max_t0 <= min_t0:
        max_t0 = T_total - tw  # fallback if holdout too large

    for sg in trunk_segs:
        t0_rand = random.randint(min_t0, max_t0)
        node_list = sg['node_idx']
        qp_base = qp_full[t0_rand:t0_rand+tw, node_list].T.copy()
        for (local_i, global_i, parent_global, parent_uparea) in sg.get('injection_nodes', []):
            Q_boundary = Q_repro[t0_rand:t0_rand+tw, parent_global]
            qp_base[local_i] += Q_boundary
        sg['qp'] = torch.from_numpy(qp_base).float()
        sg['Q_target'] = torch.from_numpy(Q_repro[t0_rand:t0_rand+tw, node_list].T.copy()).float()
        sg['Q_init'] = torch.from_numpy(Q_repro[max(t0_rand-1, 0), node_list].copy()).float()


# ── Load all basins ──────────────────────────────────────────────────────────
all_train_leaf, all_test_leaf, all_trunk = [], [], []
basin_data = {}  # store per-basin data for trunk window rebuild
for b in basin_list:
    tl, tel, tp, qp_f, Q_r, T_tot = load_basin(b, T0, TW, args.smart_t0, args.min_outlet_cv)
    basin_data[b] = {'qp_full': qp_f, 'Q_repro': Q_r, 'T_total': T_tot}
    all_train_leaf.extend(tl)
    all_test_leaf.extend(tel)
    all_trunk.extend(tp)

train_leaf = all_train_leaf
test_leaf = all_test_leaf
trunk_prebuilt = all_trunk

print(f"\nCombined: {len(train_leaf)} train leaf, {len(test_leaf)} test leaf, "
      f"{len(trunk_prebuilt)} trunk segments")
if len(basin_list) > 1:
    for b in basin_list:
        ntl = sum(1 for s in train_leaf if s.get('basin') == b)
        nte = sum(1 for s in test_leaf if s.get('basin') == b)
        ntr = sum(1 for s in trunk_prebuilt if s.get('basin') == b)
        print(f"  {b}: {ntl} train, {nte} test, {ntr} trunk")

# ── Filter by category / aridity if requested ──────────────────────────────
def _filter(sg_list, label):
    before = len(sg_list)
    if args.categories:
        sg_list = [s for s in sg_list if s['category'] in args.categories]
    if args.min_aridity is not None:
        sg_list = [s for s in sg_list if s.get('aridity', 0) >= args.min_aridity]
    if len(sg_list) != before:
        print(f"  {label}: {before} -> {len(sg_list)} after filtering")
    return sg_list

if args.categories or args.min_aridity is not None:
    print(f"\nFiltering: categories={args.categories}, min_aridity={args.min_aridity}")
    train_leaf = _filter(train_leaf, "train_leaf")
    test_leaf  = _filter(test_leaf, "test_leaf")
    if args.categories and not any(c.startswith('trunk') for c in args.categories):
        trunk_prebuilt = []
        print(f"  trunk: excluded (no trunk categories requested)")


def _subset_graphs(sg_list, limit, label):
    if limit is None or len(sg_list) <= limit:
        return sg_list
    if args.subset_mode == "highest_cv":
        scored = []
        for sg_d in sg_list:
            oi = sg_d['outlet_idx']
            qt = sg_d['Q_target'][oi].numpy()
            cv = float(np.std(qt) / max(np.mean(qt), 1e-10))
            scored.append((cv, sg_d))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = [sg for _, sg in scored[:limit]]
    else:
        rng = random.Random(args.subset_seed)
        idx = list(range(len(sg_list)))
        rng.shuffle(idx)
        keep = sorted(idx[:limit])
        out = [sg_list[i] for i in keep]
    print(f"  {label}: {len(sg_list)} -> {len(out)} after subset cap")
    return out


if args.max_train_graphs is not None:
    train_leaf = _subset_graphs(train_leaf, args.max_train_graphs, "train_leaf")
if args.max_test_graphs is not None:
    test_leaf = _subset_graphs(test_leaf, args.max_test_graphs, "test_leaf")

# ── Combine train set: leaf + trunk ──────────────────────────────────────────
if args.trunk_only:
    train_sg = trunk_prebuilt * max(args.trunk_repeat, 1)
    print(f"\nTRUNK-ONLY mode: {len(train_sg)} graphs")
else:
    # Optionally repeat large leaf subgraphs for better peak representation
    if args.large_repeat > 1:
        large_leaf = [sg for sg in train_leaf if sg.get('category') in ('large', 'medium')]
        extra = large_leaf * (args.large_repeat - 1)
        train_leaf_aug = train_leaf + extra
        print(f"  Large/medium repeat: {len(large_leaf)} x {args.large_repeat} "
              f"({len(extra)} extra)")
    else:
        train_leaf_aug = train_leaf
    train_sg = train_leaf_aug + trunk_prebuilt * args.trunk_repeat
    print(f"\nTotal training subgraphs: {len(train_sg)} "
          f"({len(train_leaf_aug)} leaf + {len(trunk_prebuilt)} trunk x {args.trunk_repeat})")
if args.augment:
    print(f"  Augmentation: ON")

# Category breakdown
for split_name, sg_list in [("Train", train_sg), ("Test-leaf", test_leaf), ("Trunk", trunk_prebuilt)]:
    cats = {}
    for sg in sg_list:
        c = sg['category']
        cats[c] = cats.get(c, 0) + 1
    print(f"  {split_name}: {cats}")

# Category-balanced loss weights
def compute_cat_weights(sg_list):
    cc = {}
    for sg in sg_list:
        c = sg['category']
        cc[c] = cc.get(c, 0) + 1
    cw = {c: 1.0 / cnt for c, cnt in cc.items()}
    mw = sum(cw[sg['category']] for sg in sg_list) / len(sg_list)
    return {c: w / mw for c, w in cw.items()}

cat_weight = compute_cat_weights(train_sg)
print(f"  Loss weights: { {c: f'{w:.2f}' for c, w in sorted(cat_weight.items())} }")

# Curriculum: pre-partition by phase
if args.curriculum:
    sg_phase1 = [sg for sg in train_sg if sg['category'] in
                 ('medium', 'large', 'xlarge') or sg.get('is_trunk')]
    sg_phase2 = [sg for sg in train_sg if sg['category'] == 'small']
    sg_phase3 = [sg for sg in train_sg if sg['category'] == 'tiny']
    print(f"\n  Curriculum: phase1={len(sg_phase1)} (med/lg/trunk), "
          f"phase2=+{len(sg_phase2)} (small), phase3=+{len(sg_phase3)} (tiny)")
    print(f"    Phase transitions at ep {args.phase2_epoch} and ep {args.phase3_epoch}")

sizes = [sg['m'] for sg in train_sg]
diams = [sg['diameter'] for sg in train_sg]
print(f"  Sizes: min={min(sizes)} max={max(sizes)} mean={np.mean(sizes):.0f}")
print(f"  Diameters: min={min(diams)} max={max(diams)} mean={np.mean(diams):.0f}")

# ── Model ────────────────────────────────────────────────────────────────────
N_FEAT_BASE = args.n_feat  # base features from attrs (7 or 11)
N_FEAT_USE = N_FEAT_BASE + (3 if args.graph_ctx else 0)
model = GraphSAGERiverGRU(hidden_dim=args.hidden_dim, n_regimes=args.n_regimes,
                          n_feat=N_FEAT_USE,
                          gnn_layers=args.gnn_layers,
                          anchored=args.anchored,
                          smooth_w=args.smooth_w,
                          cnn_dilation_max=args.cnn_dilation_max,
                          cnn_attr_channels=args.cnn_attr,
                          cnn_embed_dim=args.cnn_embed_dim,
                          q_logit_cap=args.q_logit_cap,
                          q_max=args.q_max).to(device)
if args.gnn_layers > 0:
    print(f"  GraphSAGE layers: {max(1, args.gnn_layers)}")
else:
    print("  GraphSAGE layers: 2 (default baseline)")
if args.anchored:
    print("  Note: --anchored is ignored for GraphSAGE+GRU.")
if args.graph_ctx:
    print(f"  Graph-context features: +3 (log_diam, log_m, rel_uparea) → {N_FEAT_USE} total")
elif N_FEAT_USE != N_FEAT:
    print(f"  Using {N_FEAT_USE} features (physics-only, no topology features)")
awl = None
sc_fixed_weight = None
if args.sc:
    if args.sc_weight is not None:
        sc_fixed_weight = args.sc_weight
        print(f"  SC loss: ON (fixed weight={sc_fixed_weight}, categories={args.sc_categories})")
    else:
        awl = AutomaticWeightedLoss(num=2).to(device)  # 2 losses: data + SC
        print(f"  SC loss: ON (adaptive AWL weighting, categories={args.sc_categories})")

start_epoch = 0
if args.resume:
    print(f"\nLoading checkpoint: {args.resume}")
    try:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(args.resume, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    if awl and 'awl_state' in ckpt:
        awl.load_state_dict(ckpt['awl_state'])
    start_epoch = ckpt.get('epoch', 0)
    print(f"  Resumed from epoch {start_epoch}")

param_groups = [{'params': model.parameters(), 'lr': LR, 'weight_decay': 1e-4}]
if awl is not None:
    param_groups.append({'params': awl.parameters(), 'lr': LR, 'weight_decay': 0.0})
opt   = torch.optim.AdamW(param_groups)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nParameters: {n_params:,}")


def _append_graph_ctx(attrs, sg_d):
    """Append graph-level context features: log(diameter), log(m), rel_uparea."""
    if not args.graph_ctx:
        return attrs
    m = attrs.shape[0]
    log_diam = math.log(max(sg_d['diameter'], 1)) / 6.0  # norm by ~log(400)
    log_m = math.log(max(sg_d['m'], 1)) / 8.0            # norm by ~log(3000)
    ctx = torch.full((m, 2), 0.0, device=attrs.device)
    ctx[:, 0] = log_diam
    ctx[:, 1] = log_m
    # rel_uparea: node's position within this graph (0=headwater, 1=outlet)
    A = sg_d['A'].to(attrs.device)
    rel_up = (A / A.max().clamp(min=1e-8)).squeeze(-1)  # [m]
    return torch.cat([attrs, ctx, rel_up.unsqueeze(1)], dim=1)


def _get_anchors(sg_d, N_dev, n_regimes, attrs_slice=None):
    """Compute MC anchors for a subgraph. Returns None if --anchored not set."""
    if not args.anchored or not getattr(model, "supports_anchors", False):
        return None
    a = attrs_slice if attrs_slice is not None else sg_d['attrs'][:, :N_FEAT_BASE].to(device)
    slope_p = (a[:, 0] * (0.1 - 1e-6) + 1e-6).clamp(min=1e-4)
    length_p = (a[:, 1] * 10000.0).clamp(min=100)
    n_man_p = (a[:, 2] * 0.29 + 0.01).clamp(min=0.01)
    q_sp_p = (a[:, 3] * 3.0).clamp(min=0.01)
    p_sp_p = (a[:, 4] * 42.0).clamp(min=0.01)
    return compute_mc_anchors(sg_d['qp'].to(device), N_dev,
                              slope_p, length_p, n_man_p, q_sp_p, p_sp_p,
                              n_regimes=n_regimes, n_prop=sg_d['diameter'])

if args.pretrain_physics > 0:
    raise ValueError("GraphSAGE+GRU baseline does not support --pretrain-physics.")

eval_history = []


class NonFiniteBatchError(RuntimeError):
    """Raised when a batch produces non-finite outputs, loss, or gradients."""

    pass


def _release_model_graph_state():
    model.N = None
    model._N_t_dense = None
    model._N_t_coo = None
    model._up_deg = None
    model._down_deg = None


def _model_has_nonfinite_params():
    for param in model.parameters():
        if not torch.isfinite(param).all():
            return True
    return False


def _snapshot_model_state_cpu():
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _restore_model_state_cpu(state_cpu):
    model.load_state_dict(state_cpu)


def _maybe_pin(tensor):
    if device.type == 'cuda':
        return tensor.pin_memory()
    return tensor


def _prepare_graph_static_features(sg_list):
    for sg_d in sg_list:
        if 'attrs_model' not in sg_d:
            sg_d['attrs_model'] = _maybe_pin(
                _append_graph_ctx(sg_d['attrs'][:, :N_FEAT_BASE], sg_d).contiguous()
            )
        if 'A_model' not in sg_d:
            sg_d['A_model'] = _maybe_pin(sg_d['A'].contiguous())
        if 'N_model' not in sg_d:
            sg_d['N_model'] = sg_d['N'].contiguous()
        if 'flow_scale_model' not in sg_d:
            flow_scale = sg_d['Q_target'].mean(dim=1).clamp(min=1.0)
            sg_d['flow_scale_model'] = _maybe_pin(flow_scale.contiguous())


def _make_graph_payload_cpu(N_block):
    N_block = N_block.contiguous().float()
    up_deg = N_block.sum(dim=1, keepdim=True).clamp(min=1.0)
    down_deg = N_block.sum(dim=0, keepdim=True).T.clamp(min=1.0)
    payload = {
        'dense': N_block,
        'up_deg': up_deg,
        'down_deg': down_deg,
    }
    if N_block.shape[0] > 200:
        sparse = N_block.to_sparse_coo().coalesce()
        payload['sparse'] = sparse
        payload['dense_t'] = None
        payload['sparse_t'] = sparse.transpose(0, 1).coalesce()
        payload['dense'] = None
    else:
        payload['sparse'] = None
        payload['dense_t'] = N_block.T.contiguous()
        payload['sparse_t'] = None
    return payload


def _batch_graphs(sg_group, max_nodes, max_graphs):
    batches = []
    current = []
    total_nodes = 0
    for sg_d in sg_group:
        m = sg_d['m']
        if current and (len(current) >= max_graphs or total_nodes + m > max_nodes):
            batches.append(current)
            current = []
            total_nodes = 0
        current.append(sg_d)
        total_nodes += m
    if current:
        batches.append(current)
    return batches


def _build_batch_item(sg_list, batch_name):
    graph_payload = _make_graph_payload_cpu(torch.block_diag(*[sg['N_model'] for sg in sg_list]))
    item = {
        'kind': 'batch',
        'name': batch_name,
        'graph_count': len(sg_list),
        'graphs': sg_list,
        'graph_payload_cpu': graph_payload,
        'attrs_cpu': _maybe_pin(torch.cat([sg['attrs_model'] for sg in sg_list], dim=0).contiguous()),
        'A_cpu': _maybe_pin(torch.cat([sg['A_model'] for sg in sg_list], dim=0).contiguous()),
        'qp_cpu': _maybe_pin(torch.cat([sg['qp'] for sg in sg_list], dim=0).contiguous()),
        'Qt_cpu': _maybe_pin(torch.cat([sg['Q_target'] for sg in sg_list], dim=0).contiguous()),
        'Qi_cpu': _maybe_pin(torch.cat([sg['Q_init'] for sg in sg_list], dim=0).contiguous()),
        'flow_scale_cpu': _maybe_pin(torch.cat([sg['flow_scale_model'] for sg in sg_list], dim=0).contiguous()),
        'total_nodes': int(sum(sg['m'] for sg in sg_list)),
        'max_diameter': int(max(sg['diameter'] for sg in sg_list)),
        'category': sg_list[0].get('category', 'unknown'),
        'is_trunk_batch': any(sg.get('is_trunk') for sg in sg_list),
        'avg_weight': float(np.mean([
            cat_weight.get(sg['category'], cat_weight.get(sg.get('trunk_id', 'trunk_0'), 1.0))
            for sg in sg_list
        ])),
    }
    return item


def _build_epoch_work_items(active_sg):
    leaf_groups = {'tiny': [], 'small': [], 'medium': [], 'large': [], 'xlarge': []}
    trunk_graphs = []
    for sg_d in active_sg:
        if sg_d.get('is_trunk'):
            trunk_graphs.append(sg_d)
        else:
            leaf_groups.setdefault(sg_d['category'], []).append(sg_d)

    work_items = []

    for cat in ('tiny', 'small'):
        grouped = _batch_graphs(leaf_groups[cat], args.leaf_batch_max_nodes, args.leaf_batch_max_graphs)
        for bi, sg_list in enumerate(grouped):
            work_items.append(_build_batch_item(sg_list, f"{cat}_batch_{bi}"))

    grouped_medium = _batch_graphs(leaf_groups['medium'], args.leaf_batch_max_nodes, args.medium_batch_max_graphs)
    for bi, sg_list in enumerate(grouped_medium):
        work_items.append(_build_batch_item(sg_list, f"medium_batch_{bi}"))

    for cat in ('large', 'xlarge'):
        for bi, sg_d in enumerate(leaf_groups[cat]):
            work_items.append(_build_batch_item([sg_d], f"{cat}_single_{bi}"))

    grouped_trunk = _batch_graphs(trunk_graphs, args.trunk_batch_max_nodes, 3)
    for bi, sg_list in enumerate(grouped_trunk):
        work_items.append(_build_batch_item(sg_list, f"trunk_batch_{bi}"))

    return work_items


def _move_graph_payload_to_device(payload_cpu):
    non_blocking = device.type == 'cuda'
    payload_dev = {
        'dense': None if payload_cpu['dense'] is None else payload_cpu['dense'].to(device, non_blocking=non_blocking),
        'sparse': None if payload_cpu['sparse'] is None else payload_cpu['sparse'].to(device),
        'dense_t': None if payload_cpu['dense_t'] is None else payload_cpu['dense_t'].to(device, non_blocking=non_blocking),
        'sparse_t': None if payload_cpu['sparse_t'] is None else payload_cpu['sparse_t'].to(device),
        'up_deg': payload_cpu['up_deg'].to(device, non_blocking=non_blocking),
        'down_deg': payload_cpu['down_deg'].to(device, non_blocking=non_blocking),
    }
    return payload_dev


def _materialize_item(item, tw_slice=None):
    non_blocking = device.type == 'cuda'
    qp_cpu = item['qp_cpu'] if tw_slice is None else item['qp_cpu'][:, tw_slice]
    Qt_cpu = item['Qt_cpu'] if tw_slice is None else item['Qt_cpu'][:, tw_slice]
    return {
        'graph_payload': _move_graph_payload_to_device(item['graph_payload_cpu']),
        'attrs': item['attrs_cpu'].to(device, non_blocking=non_blocking),
        'A': item['A_cpu'].to(device, non_blocking=non_blocking),
        'qp': qp_cpu.to(device, non_blocking=non_blocking),
        'Qt': Qt_cpu.to(device, non_blocking=non_blocking),
        'Qi': item['Qi_cpu'].to(device, non_blocking=non_blocking),
        'flow_scale': item['flow_scale_cpu'].to(device, non_blocking=non_blocking),
    }


def _should_eval(epoch_num):
    return epoch_num >= args.eval_start_epoch and (epoch_num % args.eval_every == 0)


_prepare_graph_static_features(train_sg)
_prepare_graph_static_features(test_leaf)
_prepare_graph_static_features(trunk_prebuilt)

static_train_work_items = None
if not args.curriculum and not args.trunk_random_t0:
    static_train_work_items = _build_epoch_work_items(train_sg)
eval_leaf_work_items = _build_epoch_work_items(test_leaf)
eval_trunk_work_items = _build_epoch_work_items(trunk_prebuilt)
final_eval_leaf_work_items = _build_epoch_work_items(train_leaf if args.final_eval_split == "train" else test_leaf)
final_eval_label = "Train-leaf" if args.final_eval_split == "train" else "Test-leaf"


def _compute_loss_terms(Qp, Qt_d, A_d, attrs_d, avg_weight):
    if args.loss_transform == "sqrt":
        pn = torch.sqrt(Qp.clamp(min=0) / A_d + 1e-6)
        tn = torch.sqrt(Qt_d.clamp(min=0) / A_d + 1e-6)
    else:
        pn = torch.log(Qp.clamp(1e-4) / A_d + 1e-8)
        tn = torch.log(Qt_d.clamp(1e-4) / A_d + 1e-8)

    with torch.no_grad():
        flow_mask = (Qt_d > 0.1).float()
        w_t = flow_mask
        if args.peak_alpha > 0:
            q75 = Qt_d.quantile(0.75, dim=1, keepdim=True)
            w_t = w_t * (1.0 + args.peak_alpha * (Qt_d > q75).float())
        if args.uparea_weight:
            w_up = attrs_d[:, 6:7]
            w_t = w_t * (1.0 + w_up * 4.0)

    shape_loss = (w_t * (pn - tn) ** 2).mean()
    vol_pred = Qp.sum()
    vol_true = Qt_d.sum()
    mass_loss = ((vol_pred - vol_true) / vol_true.clamp(1e-4)) ** 2

    if args.peak_linear_weight > 0:
        qp_max = Qp.max(dim=1).values
        qt_max = Qt_d.max(dim=1).values.clamp(min=1e-4)
        peak_lin_loss = ((qp_max - qt_max) / qt_max).pow(2).mean()
    else:
        peak_lin_loss = torch.zeros((), device=Qp.device)

    loss = avg_weight * (shape_loss + LAMBDA_MASS * mass_loss
                         + args.peak_linear_weight * peak_lin_loss)
    if args.w_smooth_loss > 0 and hasattr(model, '_w_smooth_loss'):
        loss = loss + args.w_smooth_loss * model._w_smooth_loss
    return loss


def _run_work_item(item, train_mode=True):
    tw_slice = None
    if item['graph_count'] == 1 and item['total_nodes'] > 1500 and item['qp_cpu'].shape[1] > 1200:
        tw_use = 1200
        max_offset = item['qp_cpu'].shape[1] - tw_use
        t_offset = random.randint(0, max_offset) if max_offset > 0 else 0
        tw_slice = slice(t_offset, t_offset + tw_use)
    batch_dev = None
    Qp = None
    Qt_cpu = None
    Qp_cpu = None
    try:
        batch_dev = _materialize_item(item, tw_slice=tw_slice)
        model.N = batch_dev['graph_payload']
        model.n_iter = item['max_diameter']
        qp_d = batch_dev['qp']
        Qt_d = batch_dev['Qt']
        Qi_d = batch_dev['Qi']
        attrs_d = batch_dev['attrs']
        A_d = batch_dev['A']
        flow_scale_d = batch_dev['flow_scale']

        if train_mode and args.augment:
            cat = item['category']
            if item['is_trunk_batch'] or cat in ('large',):
                alpha = torch.empty(1, device=device).log_normal_(0, 0.3).clamp(0.6, 3.0)
            elif cat in ('medium',):
                alpha = torch.empty(1, device=device).log_normal_(0, 0.2).clamp(0.5, 2.0)
            else:
                alpha = torch.empty(1, device=device).log_normal_(0, 0.1).clamp(0.7, 1.5)
            qp_d = qp_d * alpha
            Qt_d = Qt_d * alpha
            Qi_d = Qi_d * alpha

        if train_mode:
            opt.zero_grad()
            pre_step_state = _snapshot_model_state_cpu()
        else:
            pre_step_state = None
        Qp = model(qp_d, attrs_d, Q_init=Qi_d, anchors=None, flow_scale=flow_scale_d)
        if not torch.isfinite(Qp).all():
            raise NonFiniteBatchError(
                f"{item['name']}: non-finite prediction "
                f"(Qp_min={float(torch.nan_to_num(Qp, nan=0.0, posinf=0.0, neginf=0.0).min()):.3e}, "
                f"Qp_max={float(torch.nan_to_num(Qp, nan=0.0, posinf=0.0, neginf=0.0).max()):.3e})"
            )
        loss = _compute_loss_terms(Qp, Qt_d, A_d, attrs_d, item['avg_weight'])
        if not torch.isfinite(loss):
            raise NonFiniteBatchError(
                f"{item['name']}: non-finite loss "
                f"(Qp_max={float(Qp.max()):.3e}, Qt_max={float(Qt_d.max()):.3e}, "
                f"A_min={float(A_d.min()):.3e}, flow_scale_max={float(flow_scale_d.max()):.3e})"
            )
        if train_mode:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                opt.zero_grad(set_to_none=True)
                raise NonFiniteBatchError(f"{item['name']}: non-finite grad_norm={float(grad_norm)}")
            opt.step()
            if _model_has_nonfinite_params():
                _restore_model_state_cpu(pre_step_state)
                opt.zero_grad(set_to_none=True)
                raise NonFiniteBatchError(f"{item['name']}: parameters became non-finite after opt.step()")
        Qp_cpu = Qp.detach().cpu()
        Qt_cpu = Qt_d.detach().cpu()
        return float(loss.item()), int(item['graph_count']), Qp_cpu, Qt_cpu
    finally:
        _release_model_graph_state()
        del batch_dev, Qp, Qt_cpu, Qp_cpu

# ── Physics pre-training ──────────────────────────────────────────────────────
if args.pretrain_physics > 0 and start_epoch == 0:
    print(f"\n{'='*60}")
    print(f"Physics pre-training: {args.pretrain_physics} epochs")
    print(f"  Training MLP to match MC coefficients (c2, c3, c4)")
    print(f"{'='*60}")
    pretrain_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for pt_ep in range(args.pretrain_physics):
        pt_loss_sum = 0.0
        pt_n = 0
        random.shuffle(train_sg)
        for sg_d in train_sg:
            if sg_d.get('is_trunk'):
                continue
            attrs_full = sg_d['attrs'].to(device)
            attrs_d = _append_graph_ctx(attrs_full[:, :N_FEAT_BASE], sg_d)
            Qt_d = sg_d['Q_target'].to(device)

            # Compute physics coefficients for each node
            slope = (attrs_d[:, 0] * (0.1 - 1e-6) + 1e-6).clamp(min=1e-4)
            length = attrs_d[:, 1] * 10000.0
            n_man = (attrs_d[:, 2] * 0.29 + 0.01).clamp(min=0.01)
            q_sp = (attrs_d[:, 3] * 3.0).clamp(min=0.01)
            p_sp = (attrs_d[:, 4] * 42.0).clamp(min=0.01)
            Q_med = Qt_d.mean(dim=1).clamp(min=1e-4)

            c1_t, c2_t, c3_t, c4_t = differentiable_physics_coeffs(
                slope, length, n_man, q_sp, p_sp, Q_med)

            # Model coefficients: enc → heads
            h = model.enc(attrs_d)
            c2_pred = torch.sigmoid(model.c2_head(h)) * 1.5       # [m, K]
            c3_pred = torch.sigmoid(model.c3_head(h)) * 0.98 + 0.01
            c4_pred = torch.sigmoid(model.c4_head(h)) * 1.9 + 0.1

            # Match all K regimes to physics (they'll diverge during main training)
            loss = (F.mse_loss(c2_pred, c2_t.detach()[:, None].expand_as(c2_pred))
                  + F.mse_loss(c3_pred, c3_t.detach()[:, None].expand_as(c3_pred))
                  + F.mse_loss(c4_pred, c4_t.detach()[:, None].expand_as(c4_pred)))

            pretrain_opt.zero_grad()
            loss.backward()
            pretrain_opt.step()
            pt_loss_sum += loss.item()
            pt_n += 1

        print(f"  pretrain ep {pt_ep+1:3d}  loss={pt_loss_sum/max(pt_n,1):.6f}")
    print(f"Physics pre-training complete.\n")

# ── Training ─────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Training: {len(train_sg)} graphs, epochs {start_epoch+1}-{start_epoch+N_EPOCHS}")
print(f"  K={args.n_regimes}, T0={T0}, TW={TW}, basin={args.basin}")
print(f"  Eval split: [0,{EVAL_SPLIT}) train, [{EVAL_SPLIT},{TW}) eval")
print(f"{'='*60}")

best_min_r2 = -float('inf')
best_epoch = -1

t0_train = time.time()
cur_phase = 0
for epoch in range(start_epoch, start_epoch + N_EPOCHS):
    ep_local = epoch - start_epoch
    # Per-epoch random trunk window for temporal diversity
    if args.trunk_random_t0 and all_trunk:
        for b_name, b_data in basin_data.items():
            b_trunks = [s for s in all_trunk if s.get('basin') == b_name]
            if b_trunks:
                rebuild_trunk_windows(b_trunks, b_data['qp_full'],
                                      b_data['Q_repro'], b_data['T_total'],
                                      TW, args.test_holdout)

    model.train()
    ep_loss = 0.0
    n_samples = 0

    # Curriculum: select active subgraphs for this epoch
    if args.curriculum:
        rel_ep = epoch - start_epoch
        if rel_ep >= args.phase3_epoch:
            active_sg = sg_phase1 + sg_phase2 + sg_phase3
            phase = 3
        elif rel_ep >= args.phase2_epoch:
            active_sg = sg_phase1 + sg_phase2
            phase = 2
        else:
            active_sg = sg_phase1
            phase = 1
        if phase != cur_phase:
            cat_weight = compute_cat_weights(active_sg)
            print(f"  >> Curriculum phase {phase}: {len(active_sg)} graphs, "
                  f"weights={{{', '.join(f'{c}: {w:.2f}' for c, w in sorted(cat_weight.items()))}}}")
            cur_phase = phase
    else:
        active_sg = train_sg

    n_oom = 0
    n_oom_retry = 0
    n_nonfinite = 0
    n_nonfinite_retry = 0
    work_items = static_train_work_items
    if work_items is None or args.curriculum or args.trunk_random_t0:
        work_items = _build_epoch_work_items(active_sg)
    work_items = work_items.copy()
    random.shuffle(work_items)

    if args.sc:
        raise ValueError("The batched trainer does not support --sc; use the non-batched trainer for SC runs.")

    for item in work_items:
        try:
            loss_val, sample_count, _, _ = _run_work_item(item, train_mode=True)
            ep_loss += loss_val * sample_count
            n_samples += sample_count
        except NonFiniteBatchError as e:
            n_nonfinite += 1
            msg = f"  !! Non-finite batch skipped at ep{epoch+1:3d}: {e}"
            if args.skip_nonfinite:
                print(msg, flush=True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
            raise RuntimeError(msg) from e
        except RuntimeError as e:
            if 'out of memory' not in str(e):
                raise
            torch.cuda.empty_cache()
            if item['graph_count'] > 1:
                retry_ok = 0
                for sg_d in item['graphs']:
                    try:
                        single_item = _build_batch_item([sg_d], f"{item['name']}_retry")
                        loss_val, sample_count, _, _ = _run_work_item(single_item, train_mode=True)
                        ep_loss += loss_val * sample_count
                        n_samples += sample_count
                        retry_ok += 1
                    except NonFiniteBatchError as inner_e:
                        n_nonfinite += 1
                        n_nonfinite_retry += 1
                        if args.skip_nonfinite:
                            print(f"  !! Non-finite retry skipped at ep{epoch+1:3d}: {inner_e}", flush=True)
                            opt.zero_grad(set_to_none=True)
                            _release_model_graph_state()
                            torch.cuda.empty_cache()
                            continue
                        raise RuntimeError(
                            f"  !! Non-finite retry at ep{epoch+1:3d}: {inner_e}"
                        ) from inner_e
                    except RuntimeError as inner_e:
                        if 'out of memory' not in str(inner_e):
                            raise
                        _release_model_graph_state()
                        torch.cuda.empty_cache()
                        n_oom += 1
                if retry_ok > 0:
                    n_oom_retry += retry_ok
            else:
                n_oom += 1

    sched.step()

    # Brief progress line every epoch (full eval only every 25)
    oom_info = f" oom={n_oom}" if n_oom > 0 else ""
    retry_info = f" oom_retry={n_oom_retry}" if n_oom_retry > 0 else ""
    nonfinite_info = f" nonfinite={n_nonfinite}" if n_nonfinite > 0 else ""
    batch_info = ""
    print(f"  ep{epoch+1:3d}  loss={ep_loss/max(n_samples,1):.4f}  "
          f"n={n_samples}/{len(active_sg)}{oom_info}{retry_info}{nonfinite_info}{batch_info}  ({time.time()-t0_train:.0f}s)",
          flush=True)

    if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
        ep_path = os.path.join(gsno_dir, f"{run_prefix}_ep{epoch+1}.pt")
        ep_dict = {
            'model_state': model.state_dict(),
            'model_class': type(model).__name__,
            'n_regimes': args.n_regimes, 'hidden_dim': args.hidden_dim, 'n_feat': N_FEAT_USE, 'anchored': False,
            'smooth_w': 0, 'cnn_embed_dim': args.cnn_embed_dim,
            'T0': T0, 'TW': TW, 'epoch': epoch+1,
            'basin': args.basin,
            'data_root': args.data_root,
        }
        if awl is not None:
            ep_dict['awl_state'] = awl.state_dict()
        torch.save(ep_dict, ep_path)
        print(f"    Saved checkpoint: {ep_path}")

    nonfinite_frac = n_nonfinite / max(len(active_sg), 1)
    if n_nonfinite > 0 and nonfinite_frac >= args.max_nonfinite_frac:
        print(f"    Aborting after ep{epoch+1}: nonfinite fraction {nonfinite_frac:.3f} "
              f">= threshold {args.max_nonfinite_frac:.3f}", flush=True)
        break

    # ── Periodic evaluation ──────────────────────────────────────────────
    if _should_eval(epoch + 1):
        model.eval()
        cat_metrics = {}       # all subgraphs
        cat_metrics_act = {}   # only "active" subgraphs (outlet CV >= threshold)
        all_mass = []
        MIN_CV_EVAL = args.min_outlet_cv

        with torch.no_grad():
            for item in eval_leaf_work_items:
                _, _, Qp, Qt = _run_work_item(item, train_mode=False)
                offset = 0
                for sg_d in item['graphs']:
                    m = sg_d['m']
                    Qp_s = Qp[offset:offset + m]
                    Qt_s = Qt[offset:offset + m]
                    oi = sg_d['outlet_idx']
                    cat = sg_d['category']
                    r2_early = r2_lin(Qt_s[oi, :EVAL_SPLIT], Qp_s[oi, :EVAL_SPLIT])
                    qt_np = Qt_s[oi].numpy()
                    outlet_cv = np.std(qt_np) / max(np.mean(qt_np), 1e-10)
                    is_active = outlet_cv >= MIN_CV_EVAL
                    if cat not in cat_metrics:
                        cat_metrics[cat] = []
                        cat_metrics_act[cat] = []
                    cat_metrics[cat].append(r2_early)
                    if is_active:
                        cat_metrics_act[cat].append(r2_early)
                    all_mass.append((Qp_s.sum() / Qt_s.sum()).item())
                    offset += m

            trunk_r2s = []
            for item in eval_trunk_work_items:
                _, _, Qp, Qt = _run_work_item(item, train_mode=False)
                offset = 0
                for sg_d in item['graphs']:
                    m = sg_d['m']
                    Qp_s = Qp[offset:offset + m]
                    Qt_s = Qt[offset:offset + m]
                    oi = sg_d['outlet_idx']
                    trunk_r2s.append(r2_lin(Qt_s[oi], Qp_s[oi]))
                    offset += m

        # Compute stats on active-only subgraphs (skip zero-variance)
        cat_r2s_mean = {}
        cat_r2s_median = {}
        n_skipped = 0
        for cat in ['tiny', 'small', 'medium', 'large']:
            vals = cat_metrics_act.get(cat, [])
            n_all = len(cat_metrics.get(cat, []))
            n_skipped += n_all - len(vals)
            if vals:
                cat_r2s_mean[cat] = np.mean(vals)
                cat_r2s_median[cat] = np.median(vals)
        if trunk_r2s:
            cat_r2s_mean['trunk'] = np.mean(trunk_r2s)
            cat_r2s_median['trunk'] = np.median(trunk_r2s)
        # For curriculum, only consider active categories for best-checkpoint
        if args.curriculum:
            active_cats = {'medium', 'large', 'xlarge', 'trunk'}
            if cur_phase >= 2:
                active_cats.add('small')
            if cur_phase >= 3:
                active_cats.add('tiny')
            active_medians = {c: v for c, v in cat_r2s_median.items() if c in active_cats}
            min_median_r2 = min(active_medians.values()) if active_medians else -999
        else:
            min_median_r2 = min(cat_r2s_median.values()) if cat_r2s_median else -999

        mem_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else 0
        parts = [f"Ep {epoch+1:3d}  loss={ep_loss/max(n_samples,1):.4f}"]
        for cat in ['tiny', 'small', 'medium', 'large']:
            if cat in cat_r2s_median:
                mn = cat_r2s_mean[cat]
                md = cat_r2s_median[cat]
                parts.append(f"{cat}={md:.3f}({mn:.3f})")
        if 'trunk' in cat_r2s_median:
            parts.append(f"trunk={cat_r2s_median['trunk']:.3f}")
        skip_str = f"  skip={n_skipped}" if n_skipped > 0 else ""
        oom_str = f"  oom={n_oom}" if n_oom > 0 else ""
        if n_oom_retry > 0:
            oom_str += f"  oom_retry={n_oom_retry}"
        if n_nonfinite > 0:
            oom_str += f"  nonfinite={n_nonfinite}"
        awl_str = ""
        if sc_fixed_weight is not None:
            awl_str = f"  sc_w={sc_fixed_weight}"
        elif awl is not None:
            w_data = 0.5 / (awl.params[0].item() ** 2)
            w_sc = 0.5 / (awl.params[1].item() ** 2)
            awl_str = f"  awl=[{w_data:.3f},{w_sc:.4f}]"
        parts.append(f"minMed={min_median_r2:.3f}  mass={np.mean(all_mass):.3f}{skip_str}{oom_str}{awl_str}  "
                      f"mem={mem_gb:.1f}GB  ({time.time()-t0_train:.0f}s)")
        print("  " + "  ".join(parts))

        eval_history.append({
            'epoch': epoch + 1,
            'loss': float(ep_loss / max(n_samples, 1)),
            'min_median_r2': float(min_median_r2),
            'cat_r2s_mean': {k: float(v) for k, v in cat_r2s_mean.items()},
            'cat_r2s_median': {k: float(v) for k, v in cat_r2s_median.items()},
            'mass_mean': float(np.mean(all_mass)) if all_mass else None,
            'n_skipped': int(n_skipped),
            'n_oom': int(n_oom),
            'n_oom_retry': int(n_oom_retry),
            'n_nonfinite': int(n_nonfinite),
            'n_nonfinite_retry': int(n_nonfinite_retry),
        })

        if min_median_r2 > best_min_r2:
            best_min_r2 = min_median_r2
            best_epoch = epoch + 1
            best_path = os.path.join(gsno_dir, f"{run_prefix}_best.pt")
            ckpt_dict = {
                'model_state': model.state_dict(),
                'model_class': type(model).__name__,
                'n_regimes': args.n_regimes, 'hidden_dim': args.hidden_dim, 'n_feat': N_FEAT_USE, 'anchored': False,
                'smooth_w': 0, 'cnn_embed_dim': args.cnn_embed_dim,
                'T0': T0, 'TW': TW, 'epoch': epoch+1,
                'basin': args.basin,
                'data_root': args.data_root,
                'min_median_r2': float(min_median_r2),
                'cat_r2s_mean': {k: float(v) for k, v in cat_r2s_mean.items()},
                'cat_r2s_median': {k: float(v) for k, v in cat_r2s_median.items()},
            }
            if awl is not None:
                ckpt_dict['awl_state'] = awl.state_dict()
            torch.save(ckpt_dict, best_path)
            print(f"    ** Best minMed_R2={min_median_r2:.4f} at ep{epoch+1} -> {best_path}")

# ── Final evaluation ─────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Final evaluation")
print(f"  Split: {final_eval_label}")
print(f"{'='*60}")

model.eval()
results_by_cat = {}

with torch.no_grad():
    i = 0
    for item in final_eval_leaf_work_items:
        _, _, Qp, Qt = _run_work_item(item, train_mode=False)
        offset = 0
        for sg_d in item['graphs']:
            m = sg_d['m']
            Qp_s = Qp[offset:offset + m]
            Qt_s = Qt[offset:offset + m]
            oi = sg_d['outlet_idx']
            cat = sg_d['category']

            qt_np = Qt_s[oi].numpy()
            outlet_cv = float(np.std(qt_np) / max(np.mean(qt_np), 1e-10))

            r = {
                'i': i, 'm': sg_d['m'], 'diam': sg_d['diameter'],
                'arid': sg_d['aridity'], 'cat': cat,
                'basin': sg_d.get('basin', args.basin),
                'outlet_cv': outlet_cv,
                'active': outlet_cv >= args.min_outlet_cv,
                'out_early':   r2_lin(Qt_s[oi, :EVAL_SPLIT], Qp_s[oi, :EVAL_SPLIT]),
                'out_late':    r2_lin(Qt_s[oi, EVAL_SPLIT:],  Qp_s[oi, EVAL_SPLIT:]),
                'out_full':    r2_lin(Qt_s[oi], Qp_s[oi]),
                'r2_log_full': r2_log(Qt_s, Qp_s, sg_d['A']),
                'mass':        (Qp_s[oi].sum() / Qt_s[oi].sum()).item(),
            }
            if cat not in results_by_cat:
                results_by_cat[cat] = []
            results_by_cat[cat].append(r)
            offset += m
            i += 1

    # Trunk segments
    print(f"\n  {'='*50}")
    print(f"  Trunk segment evaluation")
    print(f"  {'='*50}")
    i = 0
    for item in eval_trunk_work_items:
        _, _, Qp, Qt = _run_work_item(item, train_mode=False)
        offset = 0
        for sg_d in item['graphs']:
            m = sg_d['m']
            Qp_s = Qp[offset:offset + m]
            Qt_s = Qt[offset:offset + m]
            oi = sg_d['outlet_idx']
            outlet_r2 = r2_lin(Qt_s[oi], Qp_s[oi])
            mass = (Qp_s[oi].sum() / Qt_s[oi].sum()).item()
            inj = sg_d.get('n_injections', 0)
            bname = sg_d.get('basin', '?')
            print(f"  Trunk {i}: m={sg_d['m']:4d}  D={sg_d['diameter']:3d}  "
                  f"basin={bname}  inj={inj:3d}  outlet_R2={outlet_r2:.4f}  mass={mass:.3f}")
            offset += m
            i += 1

# ── Summary ──────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"SUMMARY: {args.basin.upper()}, K={args.n_regimes}, T0={T0}+TW={TW}")
print(f"{'='*60}")

for cat in ['tiny', 'small', 'medium', 'large', 'xlarge']:
    results = results_by_cat.get(cat, [])
    if not results:
        continue
    active = [r for r in results if r['active']]
    inactive = [r for r in results if not r['active']]
    print(f"\n{cat} ({len(results)} total, {len(active)} active, {len(inactive)} low-var skipped):")
    for period, key in [(f"[0,{EVAL_SPLIT})", 'out_early'),
                         (f"[{EVAL_SPLIT},{TW})", 'out_late'),
                         ("full", 'out_full')]:
        vals_all = [r[key] for r in results]
        vals_act = [r[key] for r in active]
        print(f"  Outlet R2 {period:12s}: "
              f"active mean={np.mean(vals_act):.4f} median={np.median(vals_act):.4f}  "
              f"(all mean={np.mean(vals_all):.4f})")
    print(f"  Mass ratio: mean={np.mean([r['mass'] for r in active]):.4f}")
    if inactive:
        print(f"  Low-var subgraphs ({len(inactive)}): "
              f"mean CV={np.mean([r['outlet_cv'] for r in inactive]):.4f}")
    # Per-basin breakdown (for joint mode)
    if len(basin_list) > 1:
        for b in basin_list:
            ba = [r for r in active if r.get('basin') == b]
            if ba:
                vals = [r['out_early'] for r in ba]
                print(f"    {b}: n={len(ba)} median={np.median(vals):.4f}")

# Save final model
ckpt_path = os.path.join(gsno_dir, f"{run_prefix}.pt")
final_dict = {
    'model_state': model.state_dict(),
    'model_class': type(model).__name__,
    'n_regimes': args.n_regimes, 'hidden_dim': args.hidden_dim, 'n_feat': N_FEAT_USE, 'anchored': False,
    'T0': T0, 'TW': TW, 'epoch': start_epoch + N_EPOCHS,
    'basin': args.basin,
    'data_root': args.data_root,
}
if awl is not None:
    final_dict['awl_state'] = awl.state_dict()
torch.save(final_dict, ckpt_path)

summary_payload = {
    'model_class': type(model).__name__,
    'run_prefix': run_prefix,
    'basin': args.basin,
    'data_root': args.data_root,
    'results_dir': args.results_dir,
    'epochs': start_epoch + N_EPOCHS,
    'best_epoch': best_epoch,
    'best_min_median_r2': float(best_min_r2),
    'history': eval_history,
    'final_counts': {k: len(v) for k, v in results_by_cat.items()},
}
with open(os.path.join(gsno_dir, f"{run_prefix}_summary.json"), "w") as f:
    json.dump(summary_payload, f, indent=2)
with open(os.path.join(gsno_dir, f"{run_prefix}_results.pkl"), "wb") as f:
    pickle.dump(results_by_cat, f)

print(f"\nModel saved to {ckpt_path}")
print(f"Best checkpoint: epoch {best_epoch}, min_cat_R2={best_min_r2:.4f}")
print(f"Done! Total: {time.time()-t0_train:.0f}s")

#!/usr/bin/env python3
"""
Separation-principle v2: Learned per-node diffusion coefficients.

Key design: MLP(local_features) → per-node multi-hop combination weights.
- Structure (A): fixed from graph topology
- Strength (alpha): learned per-node from local features via graph-free MLP
- Combination: learned shared projection

Uses DCRNN data format and masked evaluation metrics.
"""

from scripts.common.paths import DATA_ROOT, RESULTS_ROOT
from scripts.common.experiment_io import save_run

import argparse
import numpy as np
import os
import sys
import time
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from traffic_separation import (
    SepGRU, StandardScaler,
    masked_mae_loss, masked_mae_np, masked_rmse_np, masked_mape_np,
    load_data, load_adj, row_normalize
)


# -----------------------------------------------------------------------
# Local feature computation (graph-free, per-sensor statistics)
# -----------------------------------------------------------------------

def compute_local_features(x_data):
    """Compute per-sensor local features from training data.

    Args:
        x_data: (N_samples, seq_len, N_sensors, 2) — DCRNN format

    Returns:
        features: (N_sensors, 5) — [mean_speed, std_speed, freeflow, congestion_frac, speed_range]
    """
    # Extract speed channel, reshape to (total_timesteps, N_sensors)
    speeds = x_data[:, :, :, 0].reshape(-1, x_data.shape[2])  # unnormalized if pre-scaling

    mean_speed = speeds.mean(axis=0)
    std_speed = speeds.std(axis=0)
    freeflow = np.percentile(speeds, 95, axis=0)
    congestion_frac = (speeds < speeds.mean() - speeds.std()).mean(axis=0)  # relative congestion
    speed_range = np.percentile(speeds, 95, axis=0) - np.percentile(speeds, 5, axis=0)

    feats = np.stack([mean_speed, std_speed, freeflow, congestion_frac, speed_range], axis=1)
    return feats.astype(np.float32)


def normalize_local_features(feats, mu=None, sigma=None):
    """Z-normalize local features. Returns (normalized, mu, sigma)."""
    if mu is None:
        mu = feats.mean(axis=0, keepdims=True)
        sigma = feats.std(axis=0, keepdims=True) + 1e-8
    return (feats - mu) / sigma, mu, sigma


# -----------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------

class SepGRUv2(nn.Module):
    """Separation-principle with learned per-node diffusion coefficients.

    Architecture:
      1. GRU encoder: per-sensor (NO GRAPH)
      2. Coefficient MLP: local_features → per-node hop combination weights
      3. Decoder: at each step, combines multi-hop features using per-node weights
      4. Shared projection: weighted features → prediction

    All learned parameters are graph-independent → 100% transferable.
    """

    def __init__(self, num_nodes, input_dim=2, hidden=64, horizon=12, K=2,
                 n_local_feat=5, dynamic=False):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden = hidden
        self.horizon = horizon
        self.K = K
        self.dynamic = dynamic

        # Encoder GRU: per-sensor temporal processing (NO GRAPH)
        self.encoder = nn.GRU(input_dim, hidden, num_layers=2, batch_first=True)

        # Coefficient predictor: local features → per-node diffusion weights
        coeff_in = n_local_feat + (hidden if dynamic else 0)
        self.coeff_mlp = nn.Sequential(
            nn.Linear(coeff_in, 32),
            nn.ReLU(),
            nn.Linear(32, K + 1),  # weights for [self, 1-hop, 2-hop, ...]
        )

        # Decoder
        self.decoder = nn.GRUCell(1, hidden)
        self.out_proj = nn.Linear(hidden, 1)

    def forward(self, x, A_powers, local_feat=None, teacher=None, teacher_ratio=0.5):
        """
        x: (B, seq_len, N, input_dim)
        A_powers: list of (N, N) tensors
        local_feat: (N, n_local_feat) — per-sensor features
        """
        B, T, N, D = x.shape

        # Encode per-sensor (NO GRAPH)
        x_flat = x.permute(0, 2, 1, 3).reshape(B * N, T, D)
        _, h_n = self.encoder(x_flat)
        h = h_n[-1]  # (B*N, hidden)

        # Local features: (N, feat) → (B*N, feat)
        if local_feat is not None:
            lf = local_feat.unsqueeze(0).expand(B, -1, -1).reshape(B * N, -1)

        outputs = []
        dec_input = x_flat[:, -1, 0:1]

        for t in range(self.horizon):
            h = self.decoder(dec_input, h)

            # Compute per-node hop weights
            if local_feat is not None:
                if self.dynamic:
                    coeff_in = torch.cat([lf, h], dim=-1)
                else:
                    coeff_in = lf
                alpha = torch.softmax(self.coeff_mlp(coeff_in), dim=-1)  # (B*N, K+1)
            else:
                # No local features → uniform weights (falls back to average)
                alpha = torch.ones(B * N, self.K + 1, device=x.device) / (self.K + 1)

            alpha = alpha.view(B, N, self.K + 1)  # (B, N, K+1)

            # Graph propagation with per-node weights
            h_graph = h.view(B, N, self.hidden)
            weighted = alpha[:, :, 0:1] * h_graph  # 0-hop (self)
            Ah = h_graph
            for k in range(self.K):
                Ah = torch.bmm(A_powers[k].unsqueeze(0).expand(B, -1, -1), Ah)
                weighted = weighted + alpha[:, :, k+1:k+2] * Ah

            pred = self.out_proj(weighted).squeeze(-1)  # (B, N)
            outputs.append(pred)

            if teacher is not None and np.random.random() < teacher_ratio:
                dec_input = teacher[:, t, :, 0].reshape(B * N, 1)
            else:
                dec_input = pred.reshape(B * N, 1)

        return torch.stack(outputs, dim=1)


class SepGRUv2_Residual(nn.Module):
    """Variant: physics-inspired residual diffusion.

    output = h + alpha * (A@h - h)

    Where alpha is predicted per-node from local features.
    Equivalent to: output = (1-alpha)*h + alpha*A@h
    This is analogous to MC routing where alpha plays the role of the
    Courant number (how much of the upstream signal reaches this node).
    """

    def __init__(self, num_nodes, input_dim=2, hidden=64, horizon=12, K=2,
                 n_local_feat=5, dynamic=False):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden = hidden
        self.horizon = horizon
        self.K = K
        self.dynamic = dynamic

        self.encoder = nn.GRU(input_dim, hidden, num_layers=2, batch_first=True)

        # Predicts K diffusion strengths per node
        coeff_in = n_local_feat + (hidden if dynamic else 0)
        self.coeff_mlp = nn.Sequential(
            nn.Linear(coeff_in, 32),
            nn.ReLU(),
            nn.Linear(32, K),
        )

        self.decoder = nn.GRUCell(1, hidden)
        self.out_proj = nn.Linear(hidden, 1)

    def forward(self, x, A_powers, local_feat=None, teacher=None, teacher_ratio=0.5):
        B, T, N, D = x.shape
        x_flat = x.permute(0, 2, 1, 3).reshape(B * N, T, D)
        _, h_n = self.encoder(x_flat)
        h = h_n[-1]

        if local_feat is not None:
            lf = local_feat.unsqueeze(0).expand(B, -1, -1).reshape(B * N, -1)

        outputs = []
        dec_input = x_flat[:, -1, 0:1]

        for t in range(self.horizon):
            h = self.decoder(dec_input, h)

            h_graph = h.view(B, N, self.hidden)

            # Residual diffusion: iteratively mix with neighbors
            current = h_graph
            if local_feat is not None:
                if self.dynamic:
                    coeff_in = torch.cat([lf, h], dim=-1)
                else:
                    coeff_in = lf
                beta = torch.sigmoid(self.coeff_mlp(coeff_in))  # (B*N, K) ∈ [0,1]
                beta = beta.view(B, N, self.K)
            else:
                beta = torch.ones(B, N, self.K, device=x.device) * 0.5

            for k in range(self.K):
                neighbor = torch.bmm(A_powers[0].unsqueeze(0).expand(B, -1, -1), current)
                bk = beta[:, :, k:k+1]  # (B, N, 1)
                current = (1 - bk) * current + bk * neighbor

            pred = self.out_proj(current).squeeze(-1)
            outputs.append(pred)

            if teacher is not None and np.random.random() < teacher_ratio:
                dec_input = teacher[:, t, :, 0].reshape(B * N, 1)
            else:
                dec_input = pred.reshape(B * N, 1)

        return torch.stack(outputs, dim=1)


# -----------------------------------------------------------------------
# Training & Evaluation (supports local features)
# -----------------------------------------------------------------------

def compute_sc_loss(model, local_feat, device):
    """Sensitivity Constraint: Jacobian regularization on coeff_mlp.

    Penalizes ||∂α/∂local_features||²_F to keep the feature→coefficient
    mapping smooth. Prevents overfitting to source-graph feature distribution,
    improving cross-graph transfer.

    Analogous to river routing SC (match ∂Q/∂physics_params), but without
    a physics reference — instead regularizes for smoothness.
    """
    if local_feat is None or not hasattr(model, 'coeff_mlp'):
        return torch.tensor(0.0, device=device)

    # Enable grad for local features
    lf = local_feat.detach().requires_grad_(True)  # (N, n_feat)
    logits = model.coeff_mlp(lf)  # (N, K+1)

    # Compute Jacobian norm via sum-of-squared-gradients trick
    # For each output dim, compute grad w.r.t. input, accumulate squared norms
    jac_norm = torch.tensor(0.0, device=device)
    for k in range(logits.shape[1]):
        grad_k = torch.autograd.grad(
            logits[:, k].sum(), lf, create_graph=True)[0]  # (N, n_feat)
        jac_norm = jac_norm + grad_k.pow(2).mean()

    return jac_norm


def train_epoch(model, x_train, y_train, A_powers, scaler, local_feat,
                batch_size, optimizer, device, epoch, max_epochs,
                sc_weight=0.0):
    model.train()
    N = x_train.shape[0]
    perm = np.random.permutation(N)
    losses = []
    teacher_ratio = max(0.0, 1.0 - epoch / (max_epochs * 0.5))

    for start in range(0, N - batch_size, batch_size):
        idx = perm[start:start + batch_size]
        x = torch.tensor(x_train[idx], dtype=torch.float32, device=device)
        y = torch.tensor(y_train[idx], dtype=torch.float32, device=device)

        pred = model(x, A_powers, local_feat=local_feat,
                     teacher=y[..., :1], teacher_ratio=teacher_ratio)
        pred_raw = scaler.inverse_transform(pred)
        y_raw = scaler.inverse_transform(y[..., 0])
        loss = masked_mae_loss(pred_raw, y_raw, null_val=0.)

        # SC: Jacobian regularization on coeff_mlp
        if sc_weight > 0:
            sc_loss = compute_sc_loss(model, local_feat, device)
            loss = loss + sc_weight * sc_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(loss.item())

    return np.mean(losses)


@torch.no_grad()
def evaluate(model, x_data, y_data, A_powers, scaler, local_feat,
             batch_size, device, horizons=[3, 6, 12]):
    model.eval()
    all_preds = []
    N = x_data.shape[0]

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x = torch.tensor(x_data[start:end], dtype=torch.float32, device=device)
        pred = model(x, A_powers, local_feat=local_feat)
        all_preds.append(pred.cpu().numpy())

    preds = np.concatenate(all_preds, axis=0)
    preds_raw = scaler.inverse_transform(preds)
    trues_raw = scaler.inverse_transform(y_data[..., 0])

    results = {}
    for h in horizons:
        h_idx = h - 1
        p = preds_raw[:, h_idx, :]
        t = trues_raw[:, h_idx, :]
        results[h] = {
            'mae': masked_mae_np(p, t, null_val=0.),
            'rmse': masked_rmse_np(p, t, null_val=0.),
            'mape': masked_mape_np(p, t, null_val=0.),
        }
    return results


def generate_dcrnn_data(velocity, seq_len=12, horizon=12):
    """Generate DCRNN-format sliding windows from raw velocity."""
    T, N = velocity.shape
    time_of_day = np.tile(np.arange(288) / 288.0, T // 288 + 1)[:T]
    xs, ys = [], []
    for t in range(T - seq_len - horizon + 1):
        x_speed = velocity[t:t+seq_len]
        y_speed = velocity[t+seq_len:t+seq_len+horizon]
        x_tod = np.broadcast_to(time_of_day[t:t+seq_len, None], (seq_len, N))
        y_tod = np.broadcast_to(time_of_day[t+seq_len:t+seq_len+horizon, None], (horizon, N))
        xs.append(np.stack([x_speed, x_tod], axis=-1))
        ys.append(np.stack([y_speed, y_tod], axis=-1))
    return np.array(xs), np.array(ys)


# -----------------------------------------------------------------------
# Experiment runner
# -----------------------------------------------------------------------

def run_experiment(model_name, model, la_data, la_scaler, la_A_powers, la_local_feat,
                   bay_data, bay_A_powers, bay_local_feat,
                   args, device, horizons=[3, 6, 12], sc_weight=0.0):
    """Train on LA, evaluate on LA test, transfer to BAY."""

    n_params = sum(p.numel() for p in model.parameters())
    sc_tag = f", SC={sc_weight}" if sc_weight > 0 else ""
    print(f"\n{'='*65}")
    print(f"  {model_name} ({n_params:,} params{sc_tag})")
    print(f"{'='*65}")

    # Train on LA
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[20, 30, 40], gamma=0.1)

    best_val = float('inf')
    best_state = None

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, la_data['x_train'], la_data['y_train'],
                           la_A_powers, la_scaler, la_local_feat,
                           args.batch_size, optimizer, device, epoch, args.epochs,
                           sc_weight=sc_weight)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            val_res = evaluate(model, la_data['x_val'], la_data['y_val'],
                               la_A_powers, la_scaler, la_local_feat,
                               args.batch_size, device, horizons=[6])
            val_mae = val_res[6]['mae']
            print(f"  Ep {epoch:3d} | loss {loss:.3f} | val MAE(30min) {val_mae:.2f} | "
                  f"{time.time()-t0:.0f}s")

            if val_mae < best_val:
                best_val = val_mae
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)

    # LA test
    print(f"\n  --- METR-LA Test ---")
    la_test = evaluate(model, la_data['x_test'], la_data['y_test'],
                       la_A_powers, la_scaler, la_local_feat,
                       args.batch_size, device, horizons)
    for h in horizons:
        r = la_test[h]
        print(f"    {h*5:>3}min: MAE={r['mae']:.2f}, RMSE={r['rmse']:.2f}, MAPE={r['mape']*100:.1f}%")

    # Transfer to BAY
    if bay_data is not None:
        print(f"\n  --- PEMS-BAY Transfer ---")
        bay_num_nodes = bay_data['x_test'].shape[2]

        # Create BAY model with same architecture but different num_nodes
        bay_model = model.__class__(
            num_nodes=bay_num_nodes,
            hidden=model.hidden,
            K=model.K,
            **(dict(dynamic=model.dynamic) if hasattr(model, 'dynamic') else {})
        ).to(device)

        # Transfer weights
        src = model.state_dict()
        tgt = bay_model.state_dict()
        transferred, skipped = 0, 0
        for key in src:
            if key in tgt and src[key].shape == tgt[key].shape:
                tgt[key] = src[key]
                transferred += 1
            else:
                skipped += 1
                print(f"    [skip] {key}: {src[key].shape} -> {tgt[key].shape}")
        bay_model.load_state_dict(tgt)
        print(f"    Transferred {transferred}/{transferred+skipped} params")

        bay_test = evaluate(bay_model, bay_data['x_test'], bay_data['y_test'],
                            bay_A_powers, la_scaler, bay_local_feat,
                            args.batch_size, device, horizons)
        for h in horizons:
            r = bay_test[h]
            print(f"    {h*5:>3}min: MAE={r['mae']:.2f}, RMSE={r['rmse']:.2f}, MAPE={r['mape']*100:.1f}%")
    else:
        bay_test = None

    metrics = {'la': la_test, 'bay': bay_test, 'params': n_params}
    save_run(args.output_dir, model_name, model, vars(args), metrics,
             scaler={'mean': la_scaler.mean, 'std': la_scaler.std},
             selection='source-validation-best')
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(RESULTS_ROOT / "traffic/traffic_v2"))
    parser.add_argument("--la-data-dir", default=str(DATA_ROOT / "traffic/METR-LA"))
    parser.add_argument("--la-adj-pkl", default=str(DATA_ROOT / "traffic/sensor_graph/adj_mx.pkl"))
    parser.add_argument("--bay-npz", default=str(DATA_ROOT / "traffic/pems-bay/preprocessed.npz"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--K", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sc-weight", type=float, default=0.0,
                        help="Sensitivity constraint weight (Jacobian reg on coeff_mlp)")
    parser.add_argument("--variant", default="all",
                        choices=["all", "comparison", "sweep_K", "dynamic", "residual",
                                 "best", "oracle", "robustness", "sc_sweep"])
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device

    # =================================================================
    # Load METR-LA
    # =================================================================
    print("Loading METR-LA...")
    la_data = load_data(args.la_data_dir, args.batch_size)
    la_scaler = la_data['scaler']
    la_adj = load_adj(args.la_adj_pkl)
    la_num_nodes = la_adj.shape[0]
    la_A_norm = row_normalize(la_adj)
    la_A_t = torch.tensor(la_A_norm, dtype=torch.float32, device=device)
    la_A_powers = [la_A_t]
    Ak = la_A_t
    for k in range(1, max(args.K, 3)):  # precompute up to K=3
        Ak = Ak @ la_A_t
        la_A_powers.append(Ak)
    print(f"  LA: {la_data['x_train'].shape[0]} train, {la_num_nodes} sensors")

    # Compute local features from training data
    la_local_raw = compute_local_features(la_data['x_train'])
    la_local, feat_mu, feat_sigma = normalize_local_features(la_local_raw)
    la_local_feat = torch.tensor(la_local, dtype=torch.float32, device=device)
    print(f"  Local features: {la_local.shape}")

    # =================================================================
    # Load PEMS-BAY
    # =================================================================
    bay_data = None
    bay_A_powers = None
    bay_local_feat = None

    if os.path.exists(args.bay_npz):
        print("\nLoading PEMS-BAY...")
        bay_raw = np.load(args.bay_npz, allow_pickle=True)
        bay_vel = bay_raw['velocity']
        bay_adj = bay_raw['adj_knn']
        bay_num_nodes = bay_vel.shape[1]

        bay_x, bay_y = generate_dcrnn_data(bay_vel)
        n_total = bay_x.shape[0]
        n_test = int(n_total * 0.2)
        bay_x_test = bay_x[-n_test:]
        bay_y_test = bay_y[-n_test:]

        # Normalize with LA scaler
        bay_x_test[..., 0] = la_scaler.transform(bay_x_test[..., 0])
        bay_y_test[..., 0] = la_scaler.transform(bay_y_test[..., 0])

        bay_data = {'x_test': bay_x_test, 'y_test': bay_y_test}

        # BAY adjacency
        bay_A_norm = row_normalize(bay_adj)
        bay_A_t = torch.tensor(bay_A_norm, dtype=torch.float32, device=device)
        bay_A_powers = [bay_A_t]
        Ak = bay_A_t
        for k in range(1, max(args.K, 3)):
            Ak = Ak @ bay_A_t
            bay_A_powers.append(Ak)

        # BAY local features (use LA normalization stats for transfer)
        bay_local_raw = compute_local_features(bay_x[:int(n_total*0.7)])
        bay_local, _, _ = normalize_local_features(bay_local_raw, feat_mu, feat_sigma)
        bay_local_feat = torch.tensor(bay_local, dtype=torch.float32, device=device)
        print(f"  BAY: {bay_x_test.shape[0]} test, {bay_num_nodes} sensors")

    horizons = [3, 6, 12]
    all_results = {}

    # =================================================================
    # Run experiments based on variant
    # =================================================================

    if args.variant in ["all", "comparison"]:
        # --- Baseline: original SepGRU ---
        model = SepGRU(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K).to(device)
        # Wrap to accept local_feat argument
        class SepGRUWrapper(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base
                self.hidden = base.hidden
                self.K = base.K
                self.horizon = base.horizon
                self.num_nodes = base.num_nodes
            def forward(self, x, A_powers, local_feat=None, teacher=None, teacher_ratio=0.5):
                return self.base(x, A_powers, teacher=teacher, teacher_ratio=teacher_ratio)
            def __class__(self):
                return type(self.base)

        # Can't easily wrap, let's just test v2 variants
        # SepGRU baseline already tested, skip

        # --- v2 static: local features → hop weights ---
        model = SepGRUv2(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K,
                         dynamic=False).to(device)
        all_results['v2-static'] = run_experiment(
            "SepGRU-v2 (static coeff)", model,
            la_data, la_scaler, la_A_powers, la_local_feat,
            bay_data, bay_A_powers, bay_local_feat, args, device, horizons)

        # --- v2 dynamic: hidden + local features → hop weights ---
        model = SepGRUv2(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K,
                         dynamic=True).to(device)
        all_results['v2-dynamic'] = run_experiment(
            "SepGRU-v2 (dynamic coeff)", model,
            la_data, la_scaler, la_A_powers, la_local_feat,
            bay_data, bay_A_powers, bay_local_feat, args, device, horizons)

        # --- v2 residual: physics-inspired ---
        model = SepGRUv2_Residual(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K,
                                   dynamic=False).to(device)
        all_results['v2-residual'] = run_experiment(
            "SepGRU-v2 (residual diffusion)", model,
            la_data, la_scaler, la_A_powers, la_local_feat,
            bay_data, bay_A_powers, bay_local_feat, args, device, horizons)

    elif args.variant == "sweep_K":
        for K in [1, 2, 3]:
            model = SepGRUv2(num_nodes=la_num_nodes, hidden=args.hidden, K=K,
                             dynamic=False).to(device)
            all_results[f'K={K}'] = run_experiment(
                f"SepGRU-v2 (K={K})", model,
                la_data, la_scaler, la_A_powers[:K], la_local_feat,
                bay_data, bay_A_powers[:K] if bay_A_powers else None,
                bay_local_feat, args, device, horizons)

    elif args.variant == "dynamic":
        # Compare static vs dynamic coefficients more carefully
        for dynamic in [False, True]:
            tag = "dynamic" if dynamic else "static"
            model = SepGRUv2(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K,
                             dynamic=dynamic).to(device)
            all_results[tag] = run_experiment(
                f"SepGRU-v2 ({tag} coeff)", model,
                la_data, la_scaler, la_A_powers, la_local_feat,
                bay_data, bay_A_powers, bay_local_feat, args, device, horizons)

        # Also without local features (uniform weights)
        model = SepGRUv2(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K,
                         dynamic=False).to(device)
        all_results['no-feat'] = run_experiment(
            "SepGRU-v2 (no local features)", model,
            la_data, la_scaler, la_A_powers, None,  # no local features
            bay_data, bay_A_powers, None, args, device, horizons)

    elif args.variant == "residual":
        for dynamic in [False, True]:
            tag = "dynamic" if dynamic else "static"
            model = SepGRUv2_Residual(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K,
                                       dynamic=dynamic).to(device)
            all_results[f'res-{tag}'] = run_experiment(
                f"Residual ({tag})", model,
                la_data, la_scaler, la_A_powers, la_local_feat,
                bay_data, bay_A_powers, bay_local_feat, args, device, horizons)

    elif args.variant == "best":
        # Run best model with more epochs and multiple seeds
        for seed in [42, 123, 456]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = SepGRUv2(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K,
                             dynamic=True).to(device)
            all_results[f'seed-{seed}'] = run_experiment(
                f"SepGRU-v2 best (seed={seed})", model,
                la_data, la_scaler, la_A_powers, la_local_feat,
                bay_data, bay_A_powers, bay_local_feat, args, device, horizons)

    elif args.variant == "robustness":
        # Multi-seed robustness for v2-static (most consistent model)
        for seed in [42, 123, 456]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = SepGRUv2(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K,
                             dynamic=False).to(device)
            all_results[f'static-s{seed}'] = run_experiment(
                f"v2-static (seed={seed})", model,
                la_data, la_scaler, la_A_powers, la_local_feat,
                bay_data, bay_A_powers, bay_local_feat, args, device, horizons)

        # Also test v2-residual with multiple seeds
        for seed in [42, 123, 456]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = SepGRUv2_Residual(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K,
                                       dynamic=False).to(device)
            all_results[f'resid-s{seed}'] = run_experiment(
                f"v2-residual (seed={seed})", model,
                la_data, la_scaler, la_A_powers, la_local_feat,
                bay_data, bay_A_powers, bay_local_feat, args, device, horizons)

    elif args.variant == "oracle":
        # Train v2 models directly on PEMS-BAY (oracle upper bound)
        if not os.path.exists(args.bay_npz):
            print("ERROR: PEMS-BAY data not found!")
            return

        print("\n  Building PEMS-BAY train/val/test splits...")
        bay_raw = np.load(args.bay_npz, allow_pickle=True)
        bay_vel = bay_raw['velocity']
        bay_adj_full = bay_raw['adj_knn']
        bay_num_nodes_full = bay_vel.shape[1]

        bay_x_all, bay_y_all = generate_dcrnn_data(bay_vel)
        n_total = bay_x_all.shape[0]
        n_train = int(n_total * 0.7)
        n_val = int(n_total * 0.1)

        bay_x_train = bay_x_all[:n_train]
        bay_y_train = bay_y_all[:n_train]
        bay_x_val = bay_x_all[n_train:n_train+n_val]
        bay_y_val = bay_y_all[n_train:n_train+n_val]
        bay_x_test = bay_x_all[n_train+n_val:]
        bay_y_test = bay_y_all[n_train+n_val:]

        # Build scaler from BAY training data
        bay_train_speeds = bay_x_train[..., 0]
        bay_scaler = StandardScaler(bay_train_speeds.mean(), bay_train_speeds.std())
        for arr in [bay_x_train, bay_x_val, bay_x_test, bay_y_train, bay_y_val, bay_y_test]:
            arr[..., 0] = bay_scaler.transform(arr[..., 0])

        bay_oracle_data = {
            'x_train': bay_x_train, 'y_train': bay_y_train,
            'x_val': bay_x_val, 'y_val': bay_y_val,
            'x_test': bay_x_test, 'y_test': bay_y_test,
            'scaler': bay_scaler,
        }

        bay_A_norm_full = row_normalize(bay_adj_full)
        bay_A_t_full = torch.tensor(bay_A_norm_full, dtype=torch.float32, device=device)
        bay_A_pw_full = [bay_A_t_full]
        Ak = bay_A_t_full
        for k in range(1, max(args.K, 3)):
            Ak = Ak @ bay_A_t_full
            bay_A_pw_full.append(Ak)

        bay_oracle_local_raw = compute_local_features(bay_x_train)
        bay_oracle_local, bay_mu, bay_sigma = normalize_local_features(bay_oracle_local_raw)
        bay_oracle_local_feat = torch.tensor(bay_oracle_local, dtype=torch.float32, device=device)

        print(f"  BAY oracle: {n_train} train, {n_val} val, {bay_x_test.shape[0]} test, {bay_num_nodes_full} sensors")

        # v2-static oracle
        model = SepGRUv2(num_nodes=bay_num_nodes_full, hidden=args.hidden, K=args.K,
                         dynamic=False).to(device)
        all_results['v2-static-oracle'] = run_experiment(
            "v2-static ORACLE (BAY)", model,
            bay_oracle_data, bay_scaler, bay_A_pw_full, bay_oracle_local_feat,
            None, None, None, args, device, horizons)

        # v2-residual oracle
        model = SepGRUv2_Residual(num_nodes=bay_num_nodes_full, hidden=args.hidden, K=args.K,
                                   dynamic=False).to(device)
        all_results['v2-resid-oracle'] = run_experiment(
            "v2-residual ORACLE (BAY)", model,
            bay_oracle_data, bay_scaler, bay_A_pw_full, bay_oracle_local_feat,
            None, None, None, args, device, horizons)

        # v1 oracle for reference
        model = SepGRU(num_nodes=bay_num_nodes_full, hidden=args.hidden, K=args.K).to(device)
        # Wrap to accept local_feat kwarg
        orig_forward = model.forward
        model.forward = lambda x, A_powers, local_feat=None, teacher=None, teacher_ratio=0.5: \
            orig_forward(x, A_powers, teacher=teacher, teacher_ratio=teacher_ratio)
        all_results['v1-oracle'] = run_experiment(
            "SepGRU v1 ORACLE (BAY)", model,
            bay_oracle_data, bay_scaler, bay_A_pw_full, None,
            None, None, None, args, device, horizons)

    elif args.variant == "sc_sweep":
        # Sweep SC weight to find optimal Jacobian regularization
        for sc_w in [0.0, 0.001, 0.01, 0.1, 1.0]:
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            model = SepGRUv2(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K,
                             dynamic=False).to(device)
            tag = f"sc={sc_w}" if sc_w > 0 else "no-sc"
            all_results[tag] = run_experiment(
                f"v2-static (SC={sc_w})", model,
                la_data, la_scaler, la_A_powers, la_local_feat,
                bay_data, bay_A_powers, bay_local_feat, args, device, horizons,
                sc_weight=sc_w)

    # =================================================================
    # Summary
    # =================================================================
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Model':<30} | {'Params':>7} | {'LA 30m':>7} | {'BAY 30m':>7} | {'Gap%':>6}")
    print(f"  {'-'*30}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*6}")
    for name, res in all_results.items():
        la30 = res['la'][6]['mae']
        bay30 = res['bay'][6]['mae'] if res['bay'] else float('nan')
        if res['bay']:
            gap = (bay30 / 1.87 - 1) * 100
            print(f"  {name:<30} | {res['params']:>7,} | {la30:>7.2f} | {bay30:>7.2f} | {gap:>+5.1f}%")
        else:
            # Oracle: source=BAY, no transfer
            print(f"  {name:<30} | {res['params']:>7,} | {la30:>7.2f} |     n/a | oracle")

    # Reference numbers
    print(f"\n  Reference:")
    print(f"  {'SepGRU (v1)':30} |  51,073 |    3.56 |    2.23 | +19.5%")
    print(f"  {'NodeEmbedGRU':30} |  57,457 |    3.25 |    2.91 | +55.9%")
    print(f"  {'SepGRU oracle (BAY)':30} |  51,073 |     n/a |    1.87 |   0.0%")
    print(f"  {'DCRNN (literature)':30} | 372,353 |    2.82 |     n/a |    n/a")


if __name__ == "__main__":
    main()

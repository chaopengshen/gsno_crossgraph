#!/usr/bin/env python3
"""
Traffic-GSNO: Separation-principle model for traffic speed prediction.

Core idea (from river GSNO): MLP maps local sensor attributes → propagation
coefficients. The road network adjacency enters only as a fixed operator A@v.
This enables cross-graph transfer: train on one set of sensors, deploy on new
sensors with different adjacency but similar local features.

Architecture (residual from persistence):
  δv_local = TemporalConv(v_history)             # per-sensor, no graph
  coeffs = MLP(local_features)                    # per-sensor, no graph
  δv_neighbor = coeffs.β * (A_norm @ δv_local)   # graph enters ONLY here
  v(t+1) = v(t) + coeffs.α * δv_local + δv_neighbor

Cross-graph experiment:
  - Split 207 sensors into East (~138) and West (~69) by longitude
  - Train on East with its sub-adjacency
  - Test on West (zero-shot transfer): new sensors, new adjacency
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model: Separation-Principle Traffic Predictor
# ---------------------------------------------------------------------------

class TrafficGSNO(nn.Module):
    """Separation-principle traffic predictor.

    Architecture enforces strict separation:
    1. TemporalConv processes each sensor's history INDEPENDENTLY (no graph)
    2. CoefficientMLP maps local features → weights (no graph)
    3. Graph adjacency A enters ONLY in the aggregation step: A @ δv

    This means the learned weights transfer to any graph with similar
    local sensor characteristics.
    """

    def __init__(self, n_local_feat, hist_len=12, hidden=64, K=2, time_dim=8):
        super().__init__()
        self.hist_len = hist_len
        self.K = K
        self.time_dim = time_dim

        # Temporal encoder: processes speed history per sensor (NO graph)
        self.temporal = nn.Sequential(
            nn.Linear(hist_len + time_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        # Coefficient MLP: local features → propagation weights (NO graph)
        self.coeff_mlp = nn.Sequential(
            nn.Linear(n_local_feat, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1 + K),  # alpha + K betas
        )

        # Output head: temporal features → speed residual (NO graph)
        self.output_head = nn.Linear(hidden, 1)

        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            # Start with small coefficients (near persistence)
            self.coeff_mlp[-1].weight.fill_(0)
            init = torch.zeros(1 + self.K)
            init[0] = 1.0   # sigmoid(1) ≈ 0.73 for alpha
            init[1:] = -1.0  # sigmoid(-1) ≈ 0.27 for betas
            self.coeff_mlp[-1].bias.copy_(init)
            # Small initial residual
            self.output_head.weight.mul_(0.01)
            self.output_head.bias.fill_(0)

    def forward(self, v_hist, A_norm, local_feat, time_enc):
        """
        v_hist: (N, hist_len) — speed history per sensor
        A_norm: (N, N) — row-normalized adjacency
        local_feat: (N, F) — local sensor features
        time_enc: (N, time_dim) — time-of-day encoding

        Returns: (N,) predicted speed residual δv
        """
        N = v_hist.shape[0]

        # 1. Temporal encoding (per sensor, NO graph)
        temp_input = torch.cat([v_hist, time_enc], dim=1)
        h = self.temporal(temp_input)  # (N, hidden)

        # 2. Local residual prediction (per sensor, NO graph)
        delta_local = self.output_head(h).squeeze(1)  # (N,)

        # 3. Coefficient prediction (per sensor, NO graph)
        raw = self.coeff_mlp(local_feat)  # (N, 1+K)
        alpha = torch.sigmoid(raw[:, 0])  # local weight
        betas = torch.sigmoid(raw[:, 1:]) * 0.5  # neighbor weights per hop

        # 4. Graph propagation — ONLY place adjacency enters
        delta_out = alpha * delta_local
        signal = delta_local
        for k in range(self.K):
            signal = A_norm @ signal  # graph diffusion
            delta_out = delta_out + betas[:, k] * signal

        return delta_out  # residual: v(t+1) = v(t) + delta_out


# ---------------------------------------------------------------------------
# Baseline: GCN (entangles local + topology)
# ---------------------------------------------------------------------------

class GCNBaseline(nn.Module):
    """Standard GCN that applies graph convolution to feature processing.
    Learned weights entangle local features with graph structure → cannot
    transfer to new graphs.
    """

    def __init__(self, n_local_feat, hist_len=12, hidden=64, time_dim=8):
        super().__init__()
        input_dim = hist_len + time_dim + n_local_feat

        # GCN layers: W applied AFTER A@X → weights learn A-specific patterns
        self.w1 = nn.Linear(input_dim, hidden)
        self.w2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

        with torch.no_grad():
            self.out.weight.mul_(0.01)
            self.out.bias.fill_(0)

    def forward(self, v_hist, A_norm, local_feat, time_enc):
        x = torch.cat([v_hist, time_enc, local_feat], dim=1)

        # GCN layer 1: ReLU(A @ X @ W)
        h = A_norm @ self.w1(x)  # graph conv — entangles everything
        h = F.relu(h)

        # GCN layer 2
        h = A_norm @ self.w2(h)
        h = F.relu(h)

        return self.out(h).squeeze(1)


# ---------------------------------------------------------------------------
# Shared MLP baseline (no graph at all)
# ---------------------------------------------------------------------------

class MLPBaseline(nn.Module):
    """Pure MLP: processes each sensor independently, ignoring the graph.
    Same as GSNO but with β=0 (no neighbor influence).
    Tests whether graph propagation adds value.
    """

    def __init__(self, n_local_feat, hist_len=12, hidden=64, time_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hist_len + time_dim + n_local_feat, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.fill_(0)

    def forward(self, v_hist, A_norm, local_feat, time_enc):
        x = torch.cat([v_hist, time_enc, local_feat], dim=1)
        return self.net(x).squeeze(1)


# ---------------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------------

def make_time_encoding(hours, dim=8):
    """Sinusoidal time-of-day encoding."""
    hours = np.asarray(hours, dtype=np.float32)
    freqs = np.arange(dim // 2, dtype=np.float32) + 1
    angles = hours[..., None] * freqs[None, :] * (2 * np.pi / 24.0)
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=-1)


def row_normalize(A):
    """Row-normalize adjacency (with self-loops)."""
    A = A + np.eye(A.shape[0])
    D = A.sum(axis=1, keepdims=True)
    return A / np.maximum(D, 1e-8)


def build_local_features(data):
    """Per-sensor local features (characterize the road segment, not its position)."""
    feats = np.stack([
        data['freeflow'],
        data['mean_speed'],
        data['std_speed'],
        data['congestion_frac'],
        data['peak_drop'],
    ], axis=1)
    mu = feats.mean(axis=0, keepdims=True)
    sigma = feats.std(axis=0, keepdims=True) + 1e-8
    return (feats - mu) / sigma, mu, sigma


def spatial_split(lat, lon, split_lon=-118.35):
    """Split sensors into East/West regions."""
    return lon >= split_lon, lon < split_lon


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def make_batches(velocity, hours, t_start, t_end, hist_len, horizon,
                 batch_size, time_dim=8):
    """Generate training samples: (v_history, time_enc, target_residuals)."""
    T = t_end - t_start - hist_len - horizon
    if T <= 0:
        return []

    starts = np.random.randint(0, T, size=batch_size) + t_start

    batches = []
    for s in starts:
        # History window: v(t-H:t) for each sensor
        v_hist = velocity[s:s + hist_len].T  # (N, hist_len)

        # For each horizon step, get target residual
        for h in range(1, horizon + 1):
            v_target = velocity[s + hist_len + h - 1]  # (N,)
            v_last = velocity[s + hist_len - 1]         # (N,)
            residual = v_target - v_last                 # (N,)

            hour = hours[s + hist_len + h - 1]
            t_enc = make_time_encoding(np.array([hour]), dim=time_dim)[0]

            batches.append((v_hist, t_enc, residual, h))

    return batches


def train_epoch(model, velocity, A_norm, local_feat, hours,
                t_start, t_end, hist_len=12, horizon=12,
                batch_size=128, optimizer=None, device='cpu', time_dim=8):
    """Train one epoch: predict residual from persistence."""
    model.train()
    N = velocity.shape[1]

    T = t_end - t_start - hist_len - horizon
    n_batches = max(T // 24, 64)  # enough batches to cover data
    starts = np.random.randint(0, T, size=n_batches) + t_start

    total_loss = 0.0
    n = 0

    for s in starts:
        v_hist = torch.tensor(velocity[s:s + hist_len].T,
                              dtype=torch.float32, device=device)  # (N, hist_len)
        v_last = velocity[s + hist_len - 1]  # (N,) — persistence anchor

        # Pick a random horizon step
        h = np.random.randint(1, horizon + 1)
        v_target = velocity[s + hist_len + h - 1]
        residual = torch.tensor(v_target - v_last,
                                dtype=torch.float32, device=device)

        hour = hours[s + hist_len + h - 1]
        t_enc = make_time_encoding(np.array([hour]), dim=time_dim)[0]
        t_enc = torch.tensor(t_enc, dtype=torch.float32, device=device)
        t_enc = t_enc.unsqueeze(0).expand(N, -1)  # (N, time_dim)

        # Model predicts residual
        delta_pred = model(v_hist, A_norm, local_feat, t_enc)

        loss = F.mse_loss(delta_pred, residual)

        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        total_loss += loss.item()
        n += 1

    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, velocity, A_norm, local_feat, hours,
             t_start, t_end, hist_len=12, horizons=[1, 3, 6, 12],
             device='cpu', n_eval=100, time_dim=8):
    """Evaluate: predict residual at each horizon, return MAE and R²."""
    model.eval()
    N = velocity.shape[1]
    max_h = max(horizons)
    T = t_end - t_start - hist_len - max_h

    starts = np.linspace(0, T - 1, min(n_eval, T), dtype=int) + t_start

    results = {}
    for h in horizons:
        all_pred = []
        all_true = []

        for s in starts:
            v_hist = torch.tensor(velocity[s:s + hist_len].T,
                                  dtype=torch.float32, device=device)
            v_last = velocity[s + hist_len - 1]
            v_target = velocity[s + hist_len + h - 1]

            hour = hours[s + hist_len + h - 1]
            t_enc = make_time_encoding(np.array([hour]), dim=time_dim)[0]
            t_enc = torch.tensor(t_enc, dtype=torch.float32, device=device)
            t_enc = t_enc.unsqueeze(0).expand(N, -1)

            delta_pred = model(v_hist, A_norm, local_feat, t_enc).cpu().numpy()
            v_pred = v_last + delta_pred

            all_pred.append(v_pred)
            all_true.append(v_target)

        pred = np.stack(all_pred)  # (n_eval, N)
        true = np.stack(all_true)

        mae_per_sensor = np.abs(pred - true).mean(axis=0)
        ss_res = ((pred - true) ** 2).sum(axis=0)
        ss_tot = ((true - true.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
        r2_per_sensor = 1 - ss_res / (ss_tot + 1e-8)

        results[h] = {
            'mae': mae_per_sensor.mean(),
            'r2_median': np.median(r2_per_sensor),
            'r2_mean': r2_per_sensor.mean(),
            'r2_per_sensor': r2_per_sensor,
            'mae_per_sensor': mae_per_sensor,
        }

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/metr-la/preprocessed.npz")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hist-len", type=int, default=12, help="History steps (12=1hr)")
    parser.add_argument("--horizon", type=int, default=12, help="Max prediction horizon")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--K", type=int, default=2, help="Graph diffusion hops")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-lon", type=float, default=-118.35)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device

    # Load data
    data = np.load(args.data, allow_pickle=True)
    velocity = data['velocity']  # (T, N) in mph
    adj_knn = data['adj_knn']
    lat, lon = data['lat'], data['lon']
    hours = data['hour']

    T, N_all = velocity.shape
    print(f"METR-LA: {T} timesteps ({T*5/60/24:.0f} days), {N_all} sensors")
    print(f"Speed: mean={velocity.mean():.1f}, std={velocity.std():.1f} mph")

    # Normalize velocity
    v_mean, v_std = velocity.mean(), velocity.std()
    vel_norm = (velocity - v_mean) / v_std

    # Local features
    local_feat_np, feat_mu, feat_sigma = build_local_features(data)

    # Spatial split
    east_mask, west_mask = spatial_split(lat, lon, args.split_lon)
    east_idx = np.where(east_mask)[0]
    west_idx = np.where(west_mask)[0]
    print(f"\nSpatial split at lon={args.split_lon}:")
    print(f"  East (train): {len(east_idx)} sensors")
    print(f"  West (test):  {len(west_idx)} sensors")

    # Temporal split: 70% train, 10% val, 20% test
    t_train = int(T * 0.7)
    t_val = int(T * 0.8)
    print(f"  Train: 0-{t_train} ({t_train*5/60/24:.0f} days)")
    print(f"  Val:   {t_train}-{t_val} ({(t_val-t_train)*5/60/24:.0f} days)")
    print(f"  Test:  {t_val}-{T} ({(T-t_val)*5/60/24:.0f} days)")

    # Build adjacencies per region
    def make_adj(idx):
        A = adj_knn[np.ix_(idx, idx)]
        return torch.tensor(row_normalize(A), dtype=torch.float32, device=device)

    A_east = make_adj(east_idx)
    A_west = make_adj(west_idx)
    A_all = make_adj(np.arange(N_all))

    # Local features per region
    feat_east = torch.tensor(local_feat_np[east_idx], dtype=torch.float32, device=device)
    feat_west = torch.tensor(local_feat_np[west_idx], dtype=torch.float32, device=device)
    feat_all = torch.tensor(local_feat_np, dtype=torch.float32, device=device)

    # Velocity subsets (normalized)
    vel_east = vel_norm[:, east_idx]
    vel_west = vel_norm[:, west_idx]

    n_feat = local_feat_np.shape[1]
    horizons = [1, 3, 6, 12]

    # ==================================================================
    # Run all three models
    # ==================================================================
    all_results = {}
    models_config = [
        ("GSNO (ours)", TrafficGSNO, dict(n_local_feat=n_feat, hist_len=args.hist_len,
                                           hidden=args.hidden, K=args.K)),
        ("GCN baseline", GCNBaseline, dict(n_local_feat=n_feat, hist_len=args.hist_len,
                                            hidden=args.hidden)),
        ("MLP (no graph)", MLPBaseline, dict(n_local_feat=n_feat, hist_len=args.hist_len,
                                              hidden=args.hidden)),
    ]

    for name, ModelClass, model_kwargs in models_config:
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")

        model = ModelClass(**model_kwargs).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {n_params:,}")

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val = float('inf')
        best_state = None

        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, vel_east, A_east, feat_east, hours,
                               0, t_train, hist_len=args.hist_len,
                               horizon=args.horizon, batch_size=256,
                               optimizer=optimizer, device=device)
            scheduler.step()

            if epoch % 10 == 0 or epoch == 1:
                res_e = evaluate(model, vel_east, A_east, feat_east, hours,
                                 t_train, t_val, hist_len=args.hist_len,
                                 horizons=[6], device=device, n_eval=50)
                res_w = evaluate(model, vel_west, A_west, feat_west, hours,
                                 t_train, t_val, hist_len=args.hist_len,
                                 horizons=[6], device=device, n_eval=50)

                mae_e = res_e[6]['mae'] * v_std
                mae_w = res_w[6]['mae'] * v_std
                r2_e = res_e[6]['r2_median']
                r2_w = res_w[6]['r2_median']
                print(f"  Ep {epoch:3d} | loss {loss:.5f} | "
                      f"East: MAE={mae_e:.2f} R²={r2_e:.3f} | "
                      f"West: MAE={mae_w:.2f} R²={r2_w:.3f}")

                if mae_e < best_val:
                    best_val = mae_e
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if best_state:
            model.load_state_dict(best_state)

        # Test evaluation
        print(f"\n  --- Test Results ({name}) ---")
        res_e = evaluate(model, vel_east, A_east, feat_east, hours,
                         t_val, T, hist_len=args.hist_len,
                         horizons=horizons, device=device, n_eval=100)
        res_w = evaluate(model, vel_west, A_west, feat_west, hours,
                         t_val, T, hist_len=args.hist_len,
                         horizons=horizons, device=device, n_eval=100)

        print(f"  {'Horizon':>8} | {'East MAE':>10} {'East R²':>10} | "
              f"{'West MAE':>10} {'West R²':>10} | {'Gap':>6}")
        for h in horizons:
            me = res_e[h]['mae'] * v_std
            re = res_e[h]['r2_median']
            mw = res_w[h]['mae'] * v_std
            rw = res_w[h]['r2_median']
            gap = re - rw
            print(f"  {h*5:>5}min | {me:>8.2f}   {re:>8.3f}   | "
                  f"{mw:>8.2f}   {rw:>8.3f}   | {gap:>+.3f}")

        all_results[name] = {'east': res_e, 'west': res_w}

    # ==================================================================
    # Persistence baseline
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  Persistence baseline (v(t+h) = v(t))")
    print(f"{'='*60}")
    print(f"  {'Horizon':>8} | {'East MAE':>10} {'East R²':>10} | "
          f"{'West MAE':>10} {'West R²':>10}")

    for h in horizons:
        for region, idx in [("east", east_idx), ("west", west_idx)]:
            v_reg = velocity[:, idx]
            starts = np.linspace(0, T - t_val - args.hist_len - h - 1, 100,
                                 dtype=int) + t_val
            preds, trues = [], []
            for s in starts:
                preds.append(v_reg[s + args.hist_len - 1])  # persistence
                trues.append(v_reg[s + args.hist_len + h - 1])
            p, t_ = np.array(preds), np.array(trues)
            mae = np.abs(p - t_).mean()
            ss_res = ((p - t_)**2).sum(axis=0)
            ss_tot = ((t_ - t_.mean(axis=0, keepdims=True))**2).sum(axis=0)
            r2 = np.median(1 - ss_res / (ss_tot + 1e-8))
            if region == "east":
                me, re = mae, r2
            else:
                mw, rw = mae, r2
        print(f"  {h*5:>5}min | {me:>8.2f}   {re:>8.3f}   | "
              f"{mw:>8.2f}   {rw:>8.3f}")

    # ==================================================================
    # Summary table
    # ==================================================================
    print(f"\n{'='*60}")
    print(f"  CROSS-GRAPH TRANSFER SUMMARY (30-min horizon)")
    print(f"{'='*60}")
    print(f"  {'Model':<20} | {'East R²':>8} {'West R²':>8} {'Gap':>8} | "
          f"{'East MAE':>9} {'West MAE':>9}")
    print(f"  {'-'*20}-+-{'-'*26}-+-{'-'*19}")

    for name in all_results:
        re = all_results[name]['east'][6]['r2_median']
        rw = all_results[name]['west'][6]['r2_median']
        me = all_results[name]['east'][6]['mae'] * v_std
        mw = all_results[name]['west'][6]['mae'] * v_std
        print(f"  {name:<20} | {re:>8.3f} {rw:>8.3f} {re-rw:>+8.3f} | "
              f"{me:>8.2f}  {mw:>8.2f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Reproduce standard METR-LA baselines to validate our data pipeline.

Standard protocol (from DCRNN paper):
  - Input: 12 past timesteps (1 hour) of traffic speed
  - Output: predict next 12 timesteps (horizons 3, 6, 12 = 15, 30, 60 min)
  - Train/val/test: 70/10/20% chronological split
  - All 207 sensors used
  - Metrics: MAE, RMSE, MAPE

Target numbers to match:
  HA:    MAE ~4.16 (constant across horizons)
  DCRNN: MAE ~2.67/3.12/3.54 at 15/30/60 min

We implement:
  1. Persistence: v(t+h) = v(t) — simplest baseline
  2. Historical Average (HA): v(t+h) = avg speed at that time-of-week
  3. GRU: per-sensor GRU on history → predict residual
  4. GRU+Graph: GRU + graph convolution (like simplified DCRNN)
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


def load_metr_la(path="data/metr-la/preprocessed.npz"):
    data = np.load(path)
    return {
        'velocity': data['velocity'],  # (T, N) in mph
        'adj': data['adj_knn'],
        'hours': data['hour'],
    }


def row_normalize(A):
    A = A + np.eye(A.shape[0])
    D = A.sum(axis=1, keepdims=True)
    return A / np.maximum(D, 1e-8)


def make_time_features(hours, day_of_week=None):
    """Time-of-day and day-of-week features."""
    h = np.asarray(hours, dtype=np.float32)
    tod = np.stack([np.sin(h * 2 * np.pi / 24),
                    np.cos(h * 2 * np.pi / 24)], axis=-1)
    return tod


# -----------------------------------------------------------------------
# Baselines
# -----------------------------------------------------------------------

def persistence_baseline(velocity, t_val, t_end, hist_len=12, horizons=[3, 6, 12]):
    """v(t+h) = v(t)"""
    results = {}
    for h in horizons:
        T = t_end - t_val - hist_len - h
        starts = np.linspace(0, T - 1, min(200, T), dtype=int) + t_val
        preds = np.array([velocity[s + hist_len - 1] for s in starts])
        trues = np.array([velocity[s + hist_len + h - 1] for s in starts])
        results[h] = compute_metrics(preds, trues)
    return results


def ha_baseline(velocity, hours, t_train, t_val, t_end,
                hist_len=12, horizons=[3, 6, 12]):
    """Historical Average: average speed at the same time-of-day from training data.

    We bin by hour-of-day (24 bins) and compute mean speed per sensor per hour.
    """
    # Build hourly averages from training data
    train_hours = hours[:t_train]
    train_vel = velocity[:t_train]

    # 24 bins x N sensors
    N = velocity.shape[1]
    hourly_avg = np.zeros((24, N))
    hourly_count = np.zeros((24, N))
    for t in range(t_train):
        h_bin = int(train_hours[t]) % 24
        hourly_avg[h_bin] += train_vel[t]
        hourly_count[h_bin] += 1
    hourly_avg /= np.maximum(hourly_count, 1)

    results = {}
    for h in horizons:
        T = t_end - t_val - hist_len - h
        starts = np.linspace(0, T - 1, min(200, T), dtype=int) + t_val
        preds = []
        trues = []
        for s in starts:
            target_hour = int(hours[s + hist_len + h - 1]) % 24
            preds.append(hourly_avg[target_hour])
            trues.append(velocity[s + hist_len + h - 1])
        results[h] = compute_metrics(np.array(preds), np.array(trues))
    return results


def compute_metrics(pred, true):
    """Compute MAE, RMSE, MAPE."""
    mae = np.abs(pred - true).mean()
    rmse = np.sqrt(((pred - true) ** 2).mean())
    # MAPE: exclude near-zero speeds to avoid division issues
    mask = true > 5.0
    if mask.sum() > 0:
        mape = (np.abs(pred[mask] - true[mask]) / true[mask]).mean() * 100
    else:
        mape = float('inf')
    return {'mae': mae, 'rmse': rmse, 'mape': mape}


# -----------------------------------------------------------------------
# GRU Model
# -----------------------------------------------------------------------

class GRUPredictor(nn.Module):
    """Per-sensor GRU: processes each sensor's history independently.

    This is a strong baseline that uses temporal patterns but no graph.
    Equivalent to applying the same GRU to each sensor.
    """

    def __init__(self, hidden=64, n_layers=2, time_dim=4):
        super().__init__()
        self.hidden = hidden
        self.time_dim = time_dim
        # Input: speed (1) + time features (time_dim)
        self.gru = nn.GRU(1 + time_dim, hidden, n_layers, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, v_hist, time_feats):
        """
        v_hist: (N, H) speed history per sensor
        time_feats: (N, H, time_dim) time features per step

        Returns: (N,) predicted speed at next step
        """
        N, H = v_hist.shape
        x = torch.cat([v_hist.unsqueeze(2), time_feats], dim=2)  # (N, H, 1+time_dim)
        _, h_n = self.gru(x)  # h_n: (n_layers, N, hidden)
        out = self.out(h_n[-1])  # (N, 1)
        return out.squeeze(1)


class GRUGraphPredictor(nn.Module):
    """GRU + Graph: processes history with GRU, then applies graph convolution.

    This entangles temporal and spatial processing (standard STGNN approach).
    """

    def __init__(self, hidden=64, n_layers=2, time_dim=4):
        super().__init__()
        self.hidden = hidden
        self.gru = nn.GRU(1 + time_dim, hidden, n_layers, batch_first=True)
        # Graph convolution layers
        self.gc1 = nn.Linear(hidden, hidden)
        self.gc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, v_hist, time_feats, A_norm=None):
        """
        v_hist: (N, H) speed history
        time_feats: (N, H, time_dim) time features
        A_norm: (N, N) row-normalized adjacency

        Returns: (N,) predicted speed
        """
        N, H = v_hist.shape
        x = torch.cat([v_hist.unsqueeze(2), time_feats], dim=2)
        _, h_n = self.gru(x)
        h = h_n[-1]  # (N, hidden)

        if A_norm is not None:
            # Graph convolution: A @ (h @ W)
            h = F.relu(A_norm @ self.gc1(h))
            h = F.relu(A_norm @ self.gc2(h))

        return self.out(h).squeeze(1)


# -----------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------

def train_gru(model, velocity, hours, A_norm, t_start, t_end,
              hist_len=12, horizon=12, epochs=50, lr=1e-3,
              device='cpu', use_graph=False):
    """Train GRU model to predict multi-horizon residuals."""
    N = velocity.shape[1]
    v_mean, v_std = velocity[:t_end].mean(), velocity[:t_end].std()
    vel_norm = (velocity - v_mean) / v_std

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    time_dim = 4  # sin/cos of hour

    best_loss = float('inf')
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        T = t_end - t_start - hist_len - horizon
        n_batch = max(T // 24, 128)
        starts = np.random.randint(0, T, size=n_batch) + t_start

        total_loss = 0
        for s in starts:
            # History
            v_hist = torch.tensor(vel_norm[s:s+hist_len].T,
                                  dtype=torch.float32, device=device)  # (N, H)

            # Time features for history window
            h_hours = hours[s:s+hist_len]
            tf = make_time_features(h_hours)  # (H, 2)
            # Add sin/cos of hour
            tf_full = np.zeros((hist_len, time_dim), dtype=np.float32)
            tf_full[:, :2] = tf
            # Add normalized hour position
            tf_full[:, 2] = np.linspace(0, 1, hist_len)
            tf_full[:, 3] = np.arange(hist_len, dtype=np.float32) / hist_len
            tf_tensor = torch.tensor(tf_full, dtype=torch.float32, device=device)
            tf_tensor = tf_tensor.unsqueeze(0).expand(N, -1, -1)  # (N, H, time_dim)

            # Random horizon
            h = np.random.randint(1, horizon + 1)
            v_target = vel_norm[s + hist_len + h - 1]
            v_last = vel_norm[s + hist_len - 1]
            residual = torch.tensor(v_target - v_last,
                                    dtype=torch.float32, device=device)

            if use_graph:
                delta = model(v_hist, tf_tensor, A_norm)
            else:
                delta = model(v_hist, tf_tensor)

            loss = F.mse_loss(delta, residual)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / n_batch
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Ep {epoch:3d} | loss {avg_loss:.5f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    return model, v_mean, v_std


@torch.no_grad()
def eval_gru(model, velocity, v_mean, v_std, hours, A_norm,
             t_start, t_end, hist_len=12, horizons=[3, 6, 12],
             device='cpu', use_graph=False, n_eval=200):
    """Evaluate GRU model."""
    model.eval()
    N = velocity.shape[1]
    vel_norm = (velocity - v_mean) / v_std
    time_dim = 4

    results = {}
    max_h = max(horizons)
    T = t_end - t_start - hist_len - max_h
    starts = np.linspace(0, T - 1, min(n_eval, T), dtype=int) + t_start

    for h in horizons:
        preds, trues = [], []
        for s in starts:
            v_hist = torch.tensor(vel_norm[s:s+hist_len].T,
                                  dtype=torch.float32, device=device)

            h_hours = hours[s:s+hist_len]
            tf = make_time_features(h_hours)
            tf_full = np.zeros((hist_len, time_dim), dtype=np.float32)
            tf_full[:, :2] = tf
            tf_full[:, 2] = np.linspace(0, 1, hist_len)
            tf_full[:, 3] = np.arange(hist_len, dtype=np.float32) / hist_len
            tf_tensor = torch.tensor(tf_full, dtype=torch.float32, device=device)
            tf_tensor = tf_tensor.unsqueeze(0).expand(N, -1, -1)

            v_last_norm = vel_norm[s + hist_len - 1]

            if use_graph:
                delta = model(v_hist, tf_tensor, A_norm).cpu().numpy()
            else:
                delta = model(v_hist, tf_tensor).cpu().numpy()

            v_pred = (v_last_norm + delta) * v_std + v_mean
            v_true = velocity[s + hist_len + h - 1]

            preds.append(v_pred)
            trues.append(v_true)

        results[h] = compute_metrics(np.array(preds), np.array(trues))

    return results


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/metr-la/preprocessed.npz")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = args.device

    data = load_metr_la(args.data)
    vel = data['velocity']
    hours = data['hours']
    adj = data['adj']
    T, N = vel.shape

    t_train = int(T * 0.7)
    t_val = int(T * 0.8)
    hist_len = 12
    horizons = [3, 6, 12]

    print(f"METR-LA: {T} timesteps, {N} sensors")
    print(f"Train: 0-{t_train}, Val: {t_train}-{t_val}, Test: {t_val}-{T}")
    print(f"Speed: mean={vel.mean():.1f}, std={vel.std():.1f} mph")

    A_norm = torch.tensor(row_normalize(adj), dtype=torch.float32, device=device)

    # ===================================================================
    # 1. Persistence
    # ===================================================================
    print(f"\n{'='*55}")
    print(f"  Persistence: v(t+h) = v(t)")
    print(f"{'='*55}")
    pers = persistence_baseline(vel, t_val, T, hist_len, horizons)
    for h in horizons:
        r = pers[h]
        print(f"  {h*5:>3}min: MAE={r['mae']:.2f}, RMSE={r['rmse']:.2f}, MAPE={r['mape']:.1f}%")

    # ===================================================================
    # 2. Historical Average
    # ===================================================================
    print(f"\n{'='*55}")
    print(f"  Historical Average (HA)")
    print(f"{'='*55}")
    ha = ha_baseline(vel, hours, t_train, t_val, T, hist_len, horizons)
    for h in horizons:
        r = ha[h]
        print(f"  {h*5:>3}min: MAE={r['mae']:.2f}, RMSE={r['rmse']:.2f}, MAPE={r['mape']:.1f}%")

    # ===================================================================
    # 3. GRU (no graph)
    # ===================================================================
    print(f"\n{'='*55}")
    print(f"  GRU (per-sensor, no graph)")
    print(f"{'='*55}")
    gru = GRUPredictor(hidden=args.hidden).to(device)
    n_params = sum(p.numel() for p in gru.parameters())
    print(f"  Parameters: {n_params:,}")

    gru, vm, vs = train_gru(gru, vel, hours, A_norm, 0, t_train,
                             hist_len=hist_len, horizon=max(horizons),
                             epochs=args.epochs, lr=args.lr,
                             device=device, use_graph=False)
    gru_res = eval_gru(gru, vel, vm, vs, hours, A_norm,
                       t_val, T, hist_len=hist_len, horizons=horizons,
                       device=device, use_graph=False)
    for h in horizons:
        r = gru_res[h]
        print(f"  {h*5:>3}min: MAE={r['mae']:.2f}, RMSE={r['rmse']:.2f}, MAPE={r['mape']:.1f}%")

    # ===================================================================
    # 4. GRU + Graph
    # ===================================================================
    print(f"\n{'='*55}")
    print(f"  GRU + Graph Convolution")
    print(f"{'='*55}")
    gru_g = GRUGraphPredictor(hidden=args.hidden).to(device)
    n_params = sum(p.numel() for p in gru_g.parameters())
    print(f"  Parameters: {n_params:,}")

    gru_g, vm2, vs2 = train_gru(gru_g, vel, hours, A_norm, 0, t_train,
                                 hist_len=hist_len, horizon=max(horizons),
                                 epochs=args.epochs, lr=args.lr,
                                 device=device, use_graph=True)
    gru_g_res = eval_gru(gru_g, vel, vm2, vs2, hours, A_norm,
                          t_val, T, hist_len=hist_len, horizons=horizons,
                          device=device, use_graph=True)
    for h in horizons:
        r = gru_g_res[h]
        print(f"  {h*5:>3}min: MAE={r['mae']:.2f}, RMSE={r['rmse']:.2f}, MAPE={r['mape']:.1f}%")

    # ===================================================================
    # Summary
    # ===================================================================
    print(f"\n{'='*55}")
    print(f"  SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Model':<25} | {'15min':>6} {'30min':>6} {'60min':>6} (MAE)")
    print(f"  {'-'*25}-+-{'-'*20}")

    for name, res in [("Persistence", pers), ("Historical Average", ha),
                      ("GRU (no graph)", gru_res), ("GRU + Graph", gru_g_res)]:
        vals = [f"{res[h]['mae']:>5.2f}" for h in horizons]
        print(f"  {name:<25} | {' '.join(vals)}")

    print(f"\n  Literature reference (DCRNN): 2.67  3.12  3.54")
    print(f"  Literature reference (GWNet): 2.69  3.08  3.51")


if __name__ == "__main__":
    main()

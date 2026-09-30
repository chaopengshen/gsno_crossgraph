#!/usr/bin/env python3
"""
Cross-city traffic transfer experiment.

Train on METR-LA (Los Angeles, 207 sensors), test on PEMS-BAY (Bay Area, 325 sensors).
The graphs are completely different — different cities, different road networks.

This is the traffic analogue of our Yangtze→Mississippi river routing transfer.

Key question: Does the separation principle (MLP sees only local features, never the
graph) enable zero-shot transfer to a new city?
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from traffic_gsno import (TrafficGSNO, GCNBaseline, MLPBaseline,
                           row_normalize, make_time_encoding)


def load_dataset(path, device='cpu'):
    """Load preprocessed dataset, compute normalized features."""
    data = np.load(path, allow_pickle=True)
    vel = data['velocity']

    # Local features (same 5 features for both cities)
    feats = np.stack([
        data['freeflow'],
        data['mean_speed'],
        data['std_speed'],
        data['congestion_frac'],
        data['peak_drop'],
    ], axis=1).astype(np.float32)

    # Adjacency
    adj = data['adj_knn']
    A_norm = torch.tensor(row_normalize(adj), dtype=torch.float32, device=device)

    return {
        'velocity': vel,
        'hours': data['hour'],
        'local_feat_raw': feats,
        'A_norm': A_norm,
        'n_sensors': vel.shape[1],
        'n_timesteps': vel.shape[0],
    }


def normalize_features(feats, mu=None, sigma=None):
    """Normalize features. If mu/sigma given, use those (for transfer)."""
    if mu is None:
        mu = feats.mean(axis=0, keepdims=True)
        sigma = feats.std(axis=0, keepdims=True) + 1e-8
    return (feats - mu) / sigma, mu, sigma


def train_model(model, vel_norm, A_norm, local_feat, hours,
                t_start, t_end, hist_len, horizon,
                epochs, lr, device):
    """Train a model on a dataset."""
    N = vel_norm.shape[1]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss = float('inf')
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        T = t_end - t_start - hist_len - horizon
        n_batches = max(T // 24, 64)
        starts = np.random.randint(0, T, size=n_batches) + t_start

        total_loss = 0
        for s in starts:
            v_hist = torch.tensor(vel_norm[s:s+hist_len].T,
                                  dtype=torch.float32, device=device)
            v_last = vel_norm[s + hist_len - 1]
            h = np.random.randint(1, horizon + 1)
            v_target = vel_norm[s + hist_len + h - 1]
            residual = torch.tensor(v_target - v_last,
                                    dtype=torch.float32, device=device)

            hour = hours[s + hist_len + h - 1]
            t_enc = make_time_encoding(np.array([hour]))
            t_enc = torch.tensor(t_enc, dtype=torch.float32, device=device).expand(N, -1)

            delta_pred = model(v_hist, A_norm, local_feat, t_enc)
            loss = F.mse_loss(delta_pred, residual)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / n_batches
        scheduler.step()

        if epoch % 20 == 0 or epoch == 1:
            print(f"    Ep {epoch:3d} | loss {avg_loss:.5f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate_model(model, vel_norm, v_mean, v_std, A_norm, local_feat,
                   hours, t_start, t_end, hist_len, horizons,
                   device, n_eval=100):
    """Evaluate model, return results dict."""
    model.eval()
    N = vel_norm.shape[1]
    max_h = max(horizons)

    # Also need raw velocity for MAE
    vel_raw = vel_norm * v_std + v_mean

    T = t_end - t_start - hist_len - max_h
    starts = np.linspace(0, T - 1, min(n_eval, T), dtype=int) + t_start

    results = {}
    for h in horizons:
        preds, trues = [], []
        for s in starts:
            v_hist = torch.tensor(vel_norm[s:s+hist_len].T,
                                  dtype=torch.float32, device=device)
            v_last_norm = vel_norm[s + hist_len - 1]

            hour = hours[s + hist_len + h - 1]
            t_enc = make_time_encoding(np.array([hour]))
            t_enc = torch.tensor(t_enc, dtype=torch.float32, device=device).expand(N, -1)

            delta = model(v_hist, A_norm, local_feat, t_enc).cpu().numpy()
            v_pred_norm = v_last_norm + delta
            v_pred = v_pred_norm * v_std + v_mean
            v_true = vel_raw[s + hist_len + h - 1]

            preds.append(v_pred)
            trues.append(v_true)

        pred = np.stack(preds)
        true = np.stack(trues)
        mae = np.abs(pred - true).mean(axis=0)
        ss_res = ((pred - true)**2).sum(axis=0)
        ss_tot = ((true - true.mean(axis=0, keepdims=True))**2).sum(axis=0)
        r2 = 1 - ss_res / (ss_tot + 1e-8)

        results[h] = {'mae': mae.mean(), 'r2_median': np.median(r2), 'r2_mean': r2.mean()}

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--la", default="data/metr-la/preprocessed.npz")
    parser.add_argument("--bay", default="data/pems-bay/preprocessed.npz")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hist-len", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--K", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device

    # Load both datasets
    print("Loading METR-LA (Los Angeles)...")
    la = load_dataset(args.la, device)
    print(f"  {la['n_sensors']} sensors, {la['n_timesteps']} timesteps")

    print("Loading PEMS-BAY (Bay Area)...")
    bay = load_dataset(args.bay, device)
    print(f"  {bay['n_sensors']} sensors, {bay['n_timesteps']} timesteps")

    # Normalize features using LA statistics (training distribution)
    la_feat_norm, feat_mu, feat_sigma = normalize_features(la['local_feat_raw'])
    bay_feat_norm, _, _ = normalize_features(bay['local_feat_raw'], feat_mu, feat_sigma)

    la_feat = torch.tensor(la_feat_norm, dtype=torch.float32, device=device)
    bay_feat = torch.tensor(bay_feat_norm, dtype=torch.float32, device=device)

    # Normalize velocity using LA statistics
    la_vmean, la_vstd = la['velocity'].mean(), la['velocity'].std()
    la_vnorm = (la['velocity'] - la_vmean) / la_vstd
    bay_vnorm = (bay['velocity'] - la_vmean) / la_vstd  # SAME normalization!

    # Temporal splits
    la_t_train = int(la['n_timesteps'] * 0.7)
    la_t_val = int(la['n_timesteps'] * 0.8)
    bay_t_test_start = int(bay['n_timesteps'] * 0.7)

    horizons = [1, 3, 6, 12]
    n_feat = 5

    print(f"\nExperiment: Train on LA, evaluate on both LA and Bay Area")
    print(f"Features normalized with LA statistics (training distribution)")

    # ==================================================================
    # Train and evaluate all three models
    # ==================================================================
    models_config = [
        ("GSNO (ours)", TrafficGSNO, dict(n_local_feat=n_feat, hist_len=args.hist_len,
                                           hidden=args.hidden, K=args.K)),
        ("GCN baseline", GCNBaseline, dict(n_local_feat=n_feat, hist_len=args.hist_len,
                                            hidden=args.hidden)),
        ("MLP (no graph)", MLPBaseline, dict(n_local_feat=n_feat, hist_len=args.hist_len,
                                              hidden=args.hidden)),
    ]

    all_results = {}
    for name, ModelClass, kwargs in models_config:
        print(f"\n{'='*65}")
        print(f"  {name}")
        print(f"{'='*65}")

        model = ModelClass(**kwargs).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {n_params:,}")

        # Train on METR-LA
        print(f"  Training on METR-LA ({la['n_sensors']} sensors)...")
        model = train_model(model, la_vnorm, la['A_norm'], la_feat,
                            la['hours'], 0, la_t_train,
                            args.hist_len, args.horizon,
                            args.epochs, args.lr, device)

        # Evaluate on METR-LA (in-distribution)
        print(f"  Evaluating on METR-LA (in-distribution)...")
        la_results = evaluate_model(model, la_vnorm, la_vmean, la_vstd,
                                    la['A_norm'], la_feat, la['hours'],
                                    la_t_val, la['n_timesteps'],
                                    args.hist_len, horizons, device)

        # Evaluate on PEMS-BAY (cross-city transfer!)
        print(f"  Evaluating on PEMS-BAY (cross-city transfer)...")
        bay_results = evaluate_model(model, bay_vnorm, la_vmean, la_vstd,
                                     bay['A_norm'], bay_feat, bay['hours'],
                                     bay_t_test_start, bay['n_timesteps'],
                                     args.hist_len, horizons, device)

        print(f"\n  {'Horizon':>8} | {'LA MAE':>8} {'LA R²':>8} | "
              f"{'BAY MAE':>8} {'BAY R²':>8} | {'Gap':>6}")
        for h in horizons:
            ml = la_results[h]['mae']
            rl = la_results[h]['r2_median']
            mb = bay_results[h]['mae']
            rb = bay_results[h]['r2_median']
            print(f"  {h*5:>5}min | {ml:>7.2f}  {rl:>7.3f}  | "
                  f"{mb:>7.2f}  {rb:>7.3f}  | {rl-rb:>+.3f}")

        all_results[name] = {'la': la_results, 'bay': bay_results}

    # ==================================================================
    # Persistence baseline
    # ==================================================================
    print(f"\n{'='*65}")
    print(f"  Persistence baseline")
    print(f"{'='*65}")
    for dname, vel, t_start, hours_d in [
        ("METR-LA", la['velocity'], la_t_val, la['hours']),
        ("PEMS-BAY", bay['velocity'], bay_t_test_start, bay['hours']),
    ]:
        T_d = vel.shape[0]
        print(f"\n  {dname}:")
        for h in horizons:
            starts = np.linspace(0, T_d - t_start - args.hist_len - h - 1, 100,
                                 dtype=int) + t_start
            preds = [vel[s + args.hist_len - 1] for s in starts]
            trues = [vel[s + args.hist_len + h - 1] for s in starts]
            p, t_ = np.array(preds), np.array(trues)
            mae = np.abs(p - t_).mean()
            ss_r = ((p - t_)**2).sum(axis=0)
            ss_t = ((t_ - t_.mean(axis=0, keepdims=True))**2).sum(axis=0)
            r2 = np.median(1 - ss_r / (ss_t + 1e-8))
            print(f"    {h*5:>5}min: MAE={mae:.2f} mph, R²={r2:.3f}")

    # ==================================================================
    # Summary
    # ==================================================================
    print(f"\n{'='*65}")
    print(f"  CROSS-CITY TRANSFER SUMMARY (30-min horizon)")
    print(f"{'='*65}")
    print(f"  {'Model':<20} | {'LA R²':>8} {'BAY R²':>8} {'Gap':>8} | "
          f"{'LA MAE':>8} {'BAY MAE':>8}")
    print(f"  {'-'*20}-+-{'-'*26}-+-{'-'*17}")
    for name in all_results:
        rl = all_results[name]['la'][6]['r2_median']
        rb = all_results[name]['bay'][6]['r2_median']
        ml = all_results[name]['la'][6]['mae']
        mb = all_results[name]['bay'][6]['mae']
        print(f"  {name:<20} | {rl:>8.3f} {rb:>8.3f} {rl-rb:>+8.3f} | "
              f"{ml:>7.2f}  {mb:>7.2f}")


if __name__ == "__main__":
    main()

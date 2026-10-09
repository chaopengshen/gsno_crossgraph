#!/usr/bin/env python3
"""
Cross-city transfer experiment for the separation principle.

Train SepGRU and EntangledGRU on METR-LA (207 sensors), then evaluate
zero-shot on PEMS-BAY (325 sensors, different city, different road network).

Uses DCRNN data format and masked evaluation metrics.
"""
from scripts.common.paths import DATA_ROOT, RESULTS_ROOT

from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import argparse
import numpy as np
import os
import pickle
import torch
import torch.nn as nn
from pathlib import Path


# -----------------------------------------------------------------------
# Import models and metrics from traffic_separation.py
# -----------------------------------------------------------------------
import sys
sys.path.insert(0, os.path.dirname(__file__))
from traffic_separation import (
    SepGRU, EntangledGRU, NodeEmbedGRU, StandardScaler,
    masked_mae_loss, masked_mae_np, masked_rmse_np, masked_mape_np,
    load_data, load_adj, row_normalize
)


def generate_dcrnn_data(velocity, seq_len=12, horizon=12):
    """Generate DCRNN-format sliding window data from raw velocity.

    Args:
        velocity: (T, N) array of speeds
        seq_len: input sequence length (12 = 1 hour)
        horizon: prediction horizon (12 = 1 hour)

    Returns:
        x: (num_samples, seq_len, N, 2) - [speed, time_of_day]
        y: (num_samples, horizon, N, 2)
    """
    T, N = velocity.shape

    # Generate time-of-day feature (fraction of day, 5-min intervals)
    # 288 intervals per day
    time_of_day = np.tile(np.arange(288) / 288.0, T // 288 + 1)[:T]

    xs, ys = [], []
    for t in range(T - seq_len - horizon + 1):
        x_speed = velocity[t:t+seq_len]  # (seq_len, N)
        y_speed = velocity[t+seq_len:t+seq_len+horizon]  # (horizon, N)

        x_tod = np.broadcast_to(time_of_day[t:t+seq_len, None], (seq_len, N))
        y_tod = np.broadcast_to(time_of_day[t+seq_len:t+seq_len+horizon, None], (horizon, N))

        x = np.stack([x_speed, x_tod], axis=-1)  # (seq_len, N, 2)
        y = np.stack([y_speed, y_tod], axis=-1)  # (horizon, N, 2)
        xs.append(x)
        ys.append(y)

    return np.array(xs), np.array(ys)


def train_epoch(model, x_train, y_train, A_powers, scaler,
                batch_size, optimizer, device, epoch, max_epochs):
    model.train()
    N = x_train.shape[0]
    perm = np.random.permutation(N)
    losses = []
    teacher_ratio = max(0.0, 1.0 - epoch / (max_epochs * 0.5))

    for start in range(0, N - batch_size, batch_size):
        idx = perm[start:start + batch_size]
        x = torch.tensor(x_train[idx], dtype=torch.float32, device=device)
        y = torch.tensor(y_train[idx], dtype=torch.float32, device=device)

        pred = model(x, A_powers, teacher=y[..., :1], teacher_ratio=teacher_ratio)
        pred_raw = scaler.inverse_transform(pred)
        y_raw = scaler.inverse_transform(y[..., 0])
        loss = masked_mae_loss(pred_raw, y_raw, null_val=0.)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(loss.item())

    return np.mean(losses)


@torch.no_grad()
def evaluate(model, x_data, y_data, A_powers, scaler,
             batch_size, device, horizons=[3, 6, 12]):
    model.eval()
    all_preds = []
    N = x_data.shape[0]

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x = torch.tensor(x_data[start:end], dtype=torch.float32, device=device)
        pred = model(x, A_powers)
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


def main():
    parser = argparse.ArgumentParser()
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
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device

    # ===================================================================
    # Load METR-LA (training data, DCRNN format)
    # ===================================================================
    print("Loading METR-LA (DCRNN format)...")
    la_data = load_data(args.la_data_dir, args.batch_size)
    la_scaler = la_data['scaler']
    la_adj = load_adj(args.la_adj_pkl)
    la_A_norm = row_normalize(la_adj)
    la_num_nodes = la_adj.shape[0]
    la_A_t = torch.tensor(la_A_norm, dtype=torch.float32, device=device)

    # Precompute A^k for LA
    la_A_powers = [la_A_t]
    Ak = la_A_t
    for k in range(1, args.K):
        Ak = Ak @ la_A_t
        la_A_powers.append(Ak)

    print(f"  LA: {la_data['x_train'].shape[0]} train, {la_num_nodes} sensors")

    # ===================================================================
    # Load PEMS-BAY and generate DCRNN-format data
    # ===================================================================
    print("\nLoading PEMS-BAY...")
    bay_raw = np.load(args.bay_npz, allow_pickle=True)
    bay_vel = bay_raw['velocity']  # (52116, 325)
    bay_adj = bay_raw['adj_knn']   # (325, 325)
    bay_num_nodes = bay_vel.shape[1]

    # Generate sliding windows
    print("  Generating DCRNN-format windows...")
    bay_x, bay_y = generate_dcrnn_data(bay_vel)
    print(f"  BAY: {bay_x.shape[0]} total windows, {bay_num_nodes} sensors")

    # Use same 70/10/20 split
    n_total = bay_x.shape[0]
    n_test = int(n_total * 0.2)
    bay_x_test = bay_x[-n_test:]
    bay_y_test = bay_y[-n_test:]
    print(f"  BAY test: {bay_x_test.shape}")

    # Normalize BAY with LA scaler (critical for zero-shot transfer!)
    bay_x_test_norm = bay_x_test.copy()
    bay_y_test_norm = bay_y_test.copy()
    bay_x_test_norm[..., 0] = la_scaler.transform(bay_x_test_norm[..., 0])
    bay_y_test_norm[..., 0] = la_scaler.transform(bay_y_test_norm[..., 0])

    # BAY adjacency
    bay_A_norm = row_normalize(bay_adj)
    bay_A_t = torch.tensor(bay_A_norm, dtype=torch.float32, device=device)
    bay_A_powers = [bay_A_t]
    Ak = bay_A_t
    for k in range(1, args.K):
        Ak = Ak @ bay_A_t
        bay_A_powers.append(Ak)

    print(f"  BAY adjacency: {bay_adj.shape}, non-zero: {(bay_adj > 0).sum()}")

    horizons = [3, 6, 12]

    # ===================================================================
    # Train and transfer each model
    # ===================================================================
    models_config = [
        ("SepGRU (ours)", SepGRU, dict(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K)),
        ("NodeEmbedGRU", NodeEmbedGRU, dict(num_nodes=la_num_nodes, hidden=args.hidden, K=args.K)),
        ("EntangledGRU", EntangledGRU, dict(num_nodes=la_num_nodes, hidden=args.hidden)),
    ]

    all_results = {}
    for name, ModelClass, mkwargs in models_config:
        print(f"\n{'='*65}")
        print(f"  {name}")
        print(f"{'='*65}")

        model = ModelClass(**mkwargs).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {n_params:,}")

        # --- Train on METR-LA ---
        print(f"  Training on METR-LA ({la_num_nodes} sensors)...")
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[20, 30, 40], gamma=0.1)

        best_val = float('inf')
        best_state = None

        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, la_data['x_train'], la_data['y_train'],
                               la_A_powers, la_scaler, args.batch_size,
                               optimizer, device, epoch, args.epochs)
            scheduler.step()

            if epoch % 5 == 0 or epoch == 1:
                val_res = evaluate(model, la_data['x_val'], la_data['y_val'],
                                   la_A_powers, la_scaler, args.batch_size,
                                   device, horizons=[6])
                val_mae = val_res[6]['mae']
                print(f"    Ep {epoch:3d} | loss {loss:.3f} | val MAE(30min) {val_mae:.2f}")

                if val_mae < best_val:
                    best_val = val_mae
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if best_state:
            model.load_state_dict(best_state)

        # --- Evaluate on METR-LA test (in-distribution) ---
        print(f"\n  --- METR-LA Test (in-distribution) ---")
        la_test = evaluate(model, la_data['x_test'], la_data['y_test'],
                           la_A_powers, la_scaler, args.batch_size, device, horizons)
        for h in horizons:
            r = la_test[h]
            print(f"    {h*5:>3}min: MAE={r['mae']:.2f}, RMSE={r['rmse']:.2f}, MAPE={r['mape']*100:.2f}%")

        # --- Transfer to PEMS-BAY (zero-shot) ---
        # For SepGRU: change num_nodes in decoder diffusion
        # For EntangledGRU: change graph conv dimensions
        print(f"\n  --- PEMS-BAY Test (zero-shot transfer) ---")

        # Create a copy of the model adapted for BAY's node count
        bay_mkwargs = mkwargs.copy()
        bay_mkwargs['num_nodes'] = bay_num_nodes
        bay_model = ModelClass(**bay_mkwargs).to(device)

        # Copy transferable weights
        src_state = model.state_dict()
        tgt_state = bay_model.state_dict()
        transferred = 0
        skipped = 0
        for key in src_state:
            if key in tgt_state and src_state[key].shape == tgt_state[key].shape:
                tgt_state[key] = src_state[key]
                transferred += 1
            else:
                skipped += 1
                print(f"    [skip] {key}: {src_state.get(key, 'N/A').shape} -> {tgt_state.get(key, 'N/A').shape}")
        bay_model.load_state_dict(tgt_state)
        print(f"    Transferred {transferred}/{transferred+skipped} parameter tensors")

        bay_test = evaluate(bay_model, bay_x_test_norm, bay_y_test_norm,
                            bay_A_powers, la_scaler, args.batch_size, device, horizons)
        for h in horizons:
            r = bay_test[h]
            print(f"    {h*5:>3}min: MAE={r['mae']:.2f}, RMSE={r['rmse']:.2f}, MAPE={r['mape']*100:.2f}%")

        all_results[name] = {'la': la_test, 'bay': bay_test}

    # ===================================================================
    # Oracle: Train SepGRU directly on PEMS-BAY
    # ===================================================================
    print(f"\n{'='*65}")
    print(f"  Oracle: SepGRU trained on PEMS-BAY")
    print(f"{'='*65}")

    # Generate BAY train/val data
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.1)
    bay_x_train = bay_x[:n_train]
    bay_y_train = bay_y[:n_train]
    bay_x_val = bay_x[n_train:n_train + n_val]
    bay_y_val = bay_y[n_train:n_train + n_val]

    # BAY's own scaler
    bay_scaler = StandardScaler(
        mean=bay_x_train[..., 0].mean(),
        std=bay_x_train[..., 0].std()
    )
    bay_x_train_norm = bay_x_train.copy()
    bay_y_train_norm = bay_y_train.copy()
    bay_x_val_norm = bay_x_val.copy()
    bay_y_val_norm = bay_y_val.copy()
    bay_x_test_own = bay_x_test.copy()
    bay_y_test_own = bay_y_test.copy()
    for arr in [bay_x_train_norm, bay_y_train_norm, bay_x_val_norm,
                bay_y_val_norm, bay_x_test_own, bay_y_test_own]:
        arr[..., 0] = bay_scaler.transform(arr[..., 0])

    oracle = SepGRU(num_nodes=bay_num_nodes, hidden=args.hidden, K=args.K).to(device)
    n_params = sum(p.numel() for p in oracle.parameters())
    print(f"  Parameters: {n_params:,}")
    print(f"  Training on PEMS-BAY ({bay_num_nodes} sensors)...")

    optimizer = torch.optim.Adam(oracle.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[20, 30, 40], gamma=0.1)
    best_val = float('inf')
    best_state = None

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(oracle, bay_x_train_norm, bay_y_train_norm,
                           bay_A_powers, bay_scaler, args.batch_size,
                           optimizer, device, epoch, args.epochs)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            val_res = evaluate(oracle, bay_x_val_norm, bay_y_val_norm,
                               bay_A_powers, bay_scaler, args.batch_size,
                               device, horizons=[6])
            val_mae = val_res[6]['mae']
            print(f"    Ep {epoch:3d} | loss {loss:.3f} | val MAE(30min) {val_mae:.2f}")

            if val_mae < best_val:
                best_val = val_mae
                best_state = {k: v.clone() for k, v in oracle.state_dict().items()}

    if best_state:
        oracle.load_state_dict(best_state)

    bay_oracle = evaluate(oracle, bay_x_test_own, bay_y_test_own,
                          bay_A_powers, bay_scaler, args.batch_size, device, horizons)
    print(f"\n  --- PEMS-BAY Oracle (trained on BAY) ---")
    for h in horizons:
        r = bay_oracle[h]
        print(f"    {h*5:>3}min: MAE={r['mae']:.2f}, RMSE={r['rmse']:.2f}, MAPE={r['mape']*100:.2f}%")

    all_results['SepGRU (oracle)'] = {'la': None, 'bay': bay_oracle}

    # ===================================================================
    # Summary
    # ===================================================================
    print(f"\n{'='*70}")
    print(f"  CROSS-CITY TRANSFER: METR-LA -> PEMS-BAY (MAE)")
    print(f"{'='*70}")
    print(f"  {'Model':<22} | {'15min':>8} | {'30min':>8} | {'60min':>8}")
    print(f"  {'-'*22}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
    for name, res in all_results.items():
        if res['la'] is not None:
            vals = [f"{res['bay'][h]['mae']:.2f}" for h in horizons]
        else:
            vals = [f"{res['bay'][h]['mae']:.2f}" for h in horizons]
        print(f"  {name:<22} | {'  |  '.join(vals)}")

    # Transfer quality: how close to oracle?
    if 'SepGRU (oracle)' in all_results:
        oracle_res = all_results['SepGRU (oracle)']
        print(f"\n  Transfer Efficiency (closer to 0% = better):")
        print(f"  {'Model':<22} | {'15min':>8} {'30min':>8} {'60min':>8}")
        print(f"  {'-'*22}-+-{'-'*26}")
        for name, res in all_results.items():
            if res['la'] is None:
                continue  # skip oracle
            effs = []
            for h in horizons:
                transfer_mae = res['bay'][h]['mae']
                oracle_mae = oracle_res['bay'][h]['mae']
                eff = (transfer_mae - oracle_mae) / oracle_mae * 100
                effs.append(f"{eff:>+7.1f}%")
            print(f"  {name:<22} | {'  '.join(effs)}")
        print(f"  (0% = matches oracle, lower = better transfer)")


if __name__ == "__main__":
    main()

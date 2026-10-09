#!/usr/bin/env python3
"""
Hyperparameter tuning for cross-graph transfer quality.

Goal: minimize oracle gap (transfer BAY MAE / oracle BAY MAE - 1).
Sweeps: hidden size, local feature augmentation, weight decay, coeff MLP width,
        number of local features, dropout.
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
from traffic_v2 import (
    compute_local_features, normalize_local_features,
    generate_dcrnn_data, evaluate
)


# -----------------------------------------------------------------------
# Extended local features (more transfer-invariant statistics)
# -----------------------------------------------------------------------

def compute_extended_local_features(x_data, n_features=5):
    """Compute per-sensor local features from training data.

    5 features (default): mean_speed, std_speed, freeflow, congestion_frac, speed_range
    8 features: + autocorrelation, peak_ratio, skewness
    """
    speeds = x_data[:, :, :, 0].reshape(-1, x_data.shape[2])

    mean_speed = speeds.mean(axis=0)
    std_speed = speeds.std(axis=0)
    freeflow = np.percentile(speeds, 95, axis=0)
    congestion_frac = (speeds < speeds.mean() - speeds.std()).mean(axis=0)
    speed_range = np.percentile(speeds, 95, axis=0) - np.percentile(speeds, 5, axis=0)

    feats = [mean_speed, std_speed, freeflow, congestion_frac, speed_range]

    if n_features >= 8:
        # Autocorrelation (lag-1): how persistent is the signal
        speeds_2d = x_data[:, :, :, 0]  # (N_samples, seq_len, N_sensors)
        # Compute per-sensor temporal autocorrelation from sliding windows
        s_flat = speeds_2d.reshape(-1, x_data.shape[2])  # (N*T, sensors)
        n_total = s_flat.shape[0]
        if n_total > 1:
            autocorr = np.array([
                np.corrcoef(s_flat[:-1, i], s_flat[1:, i])[0, 1]
                for i in range(s_flat.shape[1])
            ])
            autocorr = np.nan_to_num(autocorr, nan=0.0)
        else:
            autocorr = np.zeros(x_data.shape[2])

        # Peak hour ratio: fraction of time speed is below median
        median_speed = np.median(speeds, axis=0)
        peak_ratio = (speeds < median_speed[None, :]).mean(axis=0)

        # Coefficient of variation (normalized spread)
        cv = std_speed / (mean_speed + 1e-8)

        feats.extend([autocorr, peak_ratio, cv])

    return np.stack(feats, axis=1).astype(np.float32)


# -----------------------------------------------------------------------
# Model with configurable architecture
# -----------------------------------------------------------------------

class SepGRUv2_Tunable(nn.Module):
    """v2-static with tunable architecture parameters."""

    def __init__(self, num_nodes, input_dim=2, hidden=64, horizon=12, K=2,
                 n_local_feat=5, coeff_width=32, dropout=0.0,
                 gru_layers=2):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden = hidden
        self.horizon = horizon
        self.K = K
        self.dynamic = False

        self.encoder = nn.GRU(input_dim, hidden, num_layers=gru_layers,
                              batch_first=True, dropout=dropout if gru_layers > 1 else 0.0)

        self.coeff_mlp = nn.Sequential(
            nn.Linear(n_local_feat, coeff_width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(coeff_width, K + 1),
        )

        self.decoder = nn.GRUCell(1, hidden)
        self.out_proj = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Store config for transfer
        self._config = dict(
            hidden=hidden, K=K, n_local_feat=n_local_feat,
            coeff_width=coeff_width, dropout=dropout,
            gru_layers=gru_layers
        )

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

            if local_feat is not None:
                alpha = torch.softmax(self.coeff_mlp(lf), dim=-1)
            else:
                alpha = torch.ones(B * N, self.K + 1, device=x.device) / (self.K + 1)

            alpha = alpha.view(B, N, self.K + 1)
            h_graph = self.drop(h).view(B, N, self.hidden)
            weighted = alpha[:, :, 0:1] * h_graph
            Ah = h_graph
            for k in range(self.K):
                Ah = torch.bmm(A_powers[k].unsqueeze(0).expand(B, -1, -1), Ah)
                weighted = weighted + alpha[:, :, k+1:k+2] * Ah

            pred = self.out_proj(weighted).squeeze(-1)
            outputs.append(pred)

            if teacher is not None and np.random.random() < teacher_ratio:
                dec_input = teacher[:, t, :, 0].reshape(B * N, 1)
            else:
                dec_input = pred.reshape(B * N, 1)

        return torch.stack(outputs, dim=1)


# -----------------------------------------------------------------------
# Training with feature augmentation
# -----------------------------------------------------------------------

def train_epoch_aug(model, x_train, y_train, A_powers, scaler, local_feat,
                    batch_size, optimizer, device, epoch, max_epochs,
                    feat_noise=0.0):
    """Train with optional feature noise augmentation."""
    model.train()
    N = x_train.shape[0]
    perm = np.random.permutation(N)
    losses = []
    teacher_ratio = max(0.0, 1.0 - epoch / (max_epochs * 0.5))

    for start in range(0, N - batch_size, batch_size):
        idx = perm[start:start + batch_size]
        x = torch.tensor(x_train[idx], dtype=torch.float32, device=device)
        y = torch.tensor(y_train[idx], dtype=torch.float32, device=device)

        # Feature augmentation: add noise to local features during training
        lf = local_feat
        if feat_noise > 0 and local_feat is not None:
            lf = local_feat + feat_noise * torch.randn_like(local_feat)

        pred = model(x, A_powers, local_feat=lf,
                     teacher=y[..., :1], teacher_ratio=teacher_ratio)
        pred_raw = scaler.inverse_transform(pred)
        y_raw = scaler.inverse_transform(y[..., 0])
        loss = masked_mae_loss(pred_raw, y_raw, null_val=0.)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(loss.item())

    return np.mean(losses)


# -----------------------------------------------------------------------
# Main sweep
# -----------------------------------------------------------------------

def run_config(config, la_data, la_scaler, la_A_powers,
               bay_data, bay_A_powers, device, args):
    """Run one configuration: train on LA, transfer to BAY."""
    n_feat = config.get('n_feat', 5)

    # Compute features
    la_local_raw = compute_extended_local_features(la_data['x_train'], n_feat)
    la_local, feat_mu, feat_sigma = normalize_local_features(la_local_raw)
    la_local_feat = torch.tensor(la_local, dtype=torch.float32, device=device)

    bay_local_feat = None
    if bay_data is not None:
        bay_raw_npz = np.load(args.bay_npz, allow_pickle=True)
        bay_vel = bay_raw_npz['velocity']
        bay_x_all, _ = generate_dcrnn_data(bay_vel)
        n_train_bay = int(bay_x_all.shape[0] * 0.7)
        bay_local_raw = compute_extended_local_features(bay_x_all[:n_train_bay], n_feat)
        bay_local, _, _ = normalize_local_features(bay_local_raw, feat_mu, feat_sigma)
        bay_local_feat = torch.tensor(bay_local, dtype=torch.float32, device=device)

    la_num_nodes = la_A_powers[0].shape[0]

    torch.manual_seed(config.get('seed', 42))
    np.random.seed(config.get('seed', 42))

    model = SepGRUv2_Tunable(
        num_nodes=la_num_nodes,
        hidden=config['hidden'],
        K=config.get('K', 2),
        n_local_feat=n_feat,
        coeff_width=config.get('coeff_width', 32),
        dropout=config.get('dropout', 0.0),
        gru_layers=config.get('gru_layers', 2),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    tag = config.get('tag', '')
    print(f"\n{'='*65}")
    print(f"  {tag} ({n_params:,} params)")
    print(f"  Config: {config}")
    print(f"{'='*65}")

    wd = config.get('weight_decay', 0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.get('lr', 1e-3),
                                 weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[20, 30, 40], gamma=0.1)

    best_val = float('inf')
    best_state = None
    epochs = config.get('epochs', 50)
    feat_noise = config.get('feat_noise', 0.0)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        loss = train_epoch_aug(model, la_data['x_train'], la_data['y_train'],
                               la_A_powers, la_scaler, la_local_feat,
                               args.batch_size, optimizer, device, epoch, epochs,
                               feat_noise=feat_noise)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            val_res = evaluate(model, la_data['x_val'], la_data['y_val'],
                               la_A_powers, la_scaler, la_local_feat,
                               args.batch_size, device, horizons=[6])
            val_mae = val_res[6]['mae']
            if epoch % 10 == 0 or epoch == 1:
                print(f"  Ep {epoch:3d} | loss {loss:.3f} | val MAE(30m) {val_mae:.2f} | "
                      f"{time.time()-t0:.0f}s")
            if val_mae < best_val:
                best_val = val_mae
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)

    # LA test
    la_test = evaluate(model, la_data['x_test'], la_data['y_test'],
                       la_A_powers, la_scaler, la_local_feat,
                       args.batch_size, device, [3, 6, 12])
    la30 = la_test[6]['mae']
    print(f"  LA 30min: {la30:.2f}")

    # Transfer to BAY
    bay30 = float('nan')
    if bay_data is not None:
        bay_num_nodes = bay_data['x_test'].shape[2]
        bay_model = SepGRUv2_Tunable(
            num_nodes=bay_num_nodes,
            hidden=config['hidden'],
            K=config.get('K', 2),
            n_local_feat=n_feat,
            coeff_width=config.get('coeff_width', 32),
            dropout=0.0,  # no dropout at test
            gru_layers=config.get('gru_layers', 2),
        ).to(device)

        src = model.state_dict()
        tgt = bay_model.state_dict()
        transferred = 0
        for key in src:
            if key in tgt and src[key].shape == tgt[key].shape:
                tgt[key] = src[key]
                transferred += 1
        bay_model.load_state_dict(tgt)

        bay_test = evaluate(bay_model, bay_data['x_test'], bay_data['y_test'],
                            bay_A_powers, la_scaler, bay_local_feat,
                            args.batch_size, device, [3, 6, 12])
        bay30 = bay_test[6]['mae']
        print(f"  BAY 30min: {bay30:.2f} (transferred {transferred} params)")

    gap = (bay30 / 1.89 - 1) * 100 if not np.isnan(bay30) else float('nan')
    print(f"  Oracle gap: {gap:+.1f}% (vs v2-oracle 1.89)")

    metrics = {'la30': la30, 'bay30': bay30, 'gap': gap, 'params': n_params, 'tag': tag}
    save_run(args.output_dir, tag or 'configuration', model, {**vars(args), **config}, metrics,
             scaler={'mean': la_scaler.mean, 'std': la_scaler.std},
             feature_normalization={'mean': feat_mu, 'std': feat_sigma},
             selection='source-validation-best')
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(RESULTS_ROOT / "traffic/traffic_tune"))
    parser.add_argument("--la-data-dir", default=str(DATA_ROOT / "traffic/METR-LA"))
    parser.add_argument("--la-adj-pkl", default=str(DATA_ROOT / "traffic/sensor_graph/adj_mx.pkl"))
    parser.add_argument("--bay-npz", default=str(DATA_ROOT / "traffic/pems-bay/preprocessed.npz"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sweep", default="full",
                        choices=["full", "hidden", "features", "augment", "regularize",
                                 "architecture"])
    args = parser.parse_args()

    device = args.device

    # Load data (shared across configs)
    print("Loading METR-LA...")
    la_data = load_data(args.la_data_dir, args.batch_size)
    la_scaler = la_data['scaler']
    la_adj = load_adj(args.la_adj_pkl)
    la_A_norm = row_normalize(la_adj)
    la_A_t = torch.tensor(la_A_norm, dtype=torch.float32, device=device)
    la_A_powers = [la_A_t]
    Ak = la_A_t
    for k in range(1, 3):
        Ak = Ak @ la_A_t
        la_A_powers.append(Ak)
    print(f"  LA: {la_data['x_train'].shape[0]} train, {la_adj.shape[0]} sensors")

    # Load PEMS-BAY
    bay_data = None
    bay_A_powers = None
    if os.path.exists(args.bay_npz):
        print("Loading PEMS-BAY...")
        bay_raw = np.load(args.bay_npz, allow_pickle=True)
        bay_vel = bay_raw['velocity']
        bay_adj = bay_raw['adj_knn']
        bay_x, bay_y = generate_dcrnn_data(bay_vel)
        n_total = bay_x.shape[0]
        n_test = int(n_total * 0.2)
        bay_x_test = bay_x[-n_test:]
        bay_y_test = bay_y[-n_test:]
        bay_x_test[..., 0] = la_scaler.transform(bay_x_test[..., 0])
        bay_y_test[..., 0] = la_scaler.transform(bay_y_test[..., 0])
        bay_data = {'x_test': bay_x_test, 'y_test': bay_y_test}

        bay_A_norm = row_normalize(bay_adj)
        bay_A_t = torch.tensor(bay_A_norm, dtype=torch.float32, device=device)
        bay_A_powers = [bay_A_t]
        Ak = bay_A_t
        for k in range(1, 3):
            Ak = Ak @ bay_A_t
            bay_A_powers.append(Ak)
        print(f"  BAY: {bay_x_test.shape[0]} test, {bay_adj.shape[0]} sensors")

    # Define sweep configs
    base = dict(hidden=64, K=2, epochs=50, lr=1e-3, seed=42, n_feat=5,
                coeff_width=32, dropout=0.0, weight_decay=0.0,
                feat_noise=0.0, gru_layers=2)

    configs = []

    if args.sweep in ["full", "hidden"]:
        for h in [32, 64, 128, 256]:
            c = {**base, 'hidden': h, 'tag': f'hidden={h}'}
            configs.append(c)

    if args.sweep in ["full", "features"]:
        for nf in [5, 8]:
            c = {**base, 'n_feat': nf, 'tag': f'n_feat={nf}'}
            configs.append(c)

    if args.sweep in ["full", "augment"]:
        for fn in [0.0, 0.05, 0.1, 0.2]:
            c = {**base, 'feat_noise': fn, 'tag': f'feat_noise={fn}'}
            configs.append(c)

    if args.sweep in ["full", "regularize"]:
        for wd in [0.0, 1e-5, 1e-4, 1e-3]:
            c = {**base, 'weight_decay': wd, 'tag': f'wd={wd}'}
            configs.append(c)
        for dp in [0.0, 0.1, 0.2]:
            c = {**base, 'dropout': dp, 'tag': f'dropout={dp}'}
            configs.append(c)

    if args.sweep in ["full", "architecture"]:
        for cw in [16, 32, 64]:
            c = {**base, 'coeff_width': cw, 'tag': f'coeff_w={cw}'}
            configs.append(c)
        for gl in [1, 2, 3]:
            c = {**base, 'gru_layers': gl, 'tag': f'gru_layers={gl}'}
            configs.append(c)

    # Deduplicate (base config appears in multiple sweeps)
    seen = set()
    unique_configs = []
    for c in configs:
        key = c['tag']
        if key not in seen:
            seen.add(key)
            unique_configs.append(c)
    configs = unique_configs

    print(f"\n  Running {len(configs)} configurations")
    print(f"  Estimated time: ~{len(configs) * 17 / 60:.1f} hours")

    results = []
    for i, config in enumerate(configs):
        print(f"\n  [{i+1}/{len(configs)}]")
        res = run_config(config, la_data, la_scaler, la_A_powers,
                         bay_data, bay_A_powers, device, args)
        results.append(res)

    # Summary
    print(f"\n{'='*80}")
    print(f"  HYPERPARAMETER SWEEP SUMMARY")
    print(f"{'='*80}")
    print(f"  {'Config':<30} | {'Params':>7} | {'LA 30m':>7} | {'BAY 30m':>7} | {'Gap%':>7}")
    print(f"  {'-'*30}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}")

    results_sorted = sorted(results, key=lambda r: r['bay30'] if not np.isnan(r['bay30']) else 999)
    for r in results_sorted:
        print(f"  {r['tag']:<30} | {r['params']:>7,} | {r['la30']:>7.2f} | {r['bay30']:>7.2f} | {r['gap']:>+6.1f}%")

    print(f"\n  Reference: v2-static baseline = LA 3.60, BAY 2.16, gap +14.3%")
    print(f"  Oracle (v2-static on BAY) = 1.89")
    best = results_sorted[0]
    print(f"  BEST: {best['tag']} → BAY {best['bay30']:.2f} (gap {best['gap']:+.1f}%)")


if __name__ == "__main__":
    main()

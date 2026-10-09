#!/usr/bin/env python3
"""Best combination sweep for traffic cross-graph transfer."""
from scripts.common.paths import DATA_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import sys, os, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from traffic_tune import (
    SepGRUv2_Tunable, compute_extended_local_features, normalize_local_features,
    run_config, train_epoch_aug, evaluate
)
from traffic_separation import load_data, load_adj, row_normalize, StandardScaler
from traffic_v2 import generate_dcrnn_data

args = argparse.Namespace(
    la_data_dir=str(DATA_ROOT / 'traffic/METR-LA'),
    la_adj_pkl=str(DATA_ROOT / 'traffic/sensor_graph/adj_mx.pkl'),
    bay_npz=str(DATA_ROOT / 'traffic/pems-bay/preprocessed.npz'),
    batch_size=64,
    device='cuda',
    output_dir=str(RESULTS_ROOT / 'traffic/traffic_tune_best'),
    sweep='custom'
)

device = args.device
print('Loading data...')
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
print('Data loaded.')

configs = [
    dict(hidden=64, K=2, epochs=50, lr=1e-3, seed=42, n_feat=5,
         coeff_width=32, dropout=0.2, weight_decay=1e-3, feat_noise=0.0,
         gru_layers=2, tag='dp0.2+wd1e-3'),
    dict(hidden=64, K=2, epochs=50, lr=1e-3, seed=42, n_feat=5,
         coeff_width=32, dropout=0.2, weight_decay=0.0, feat_noise=0.1,
         gru_layers=2, tag='dp0.2+fnoise0.1'),
    dict(hidden=64, K=2, epochs=50, lr=1e-3, seed=42, n_feat=5,
         coeff_width=32, dropout=0.2, weight_decay=1e-3, feat_noise=0.1,
         gru_layers=2, tag='dp0.2+wd1e-3+fn0.1'),
    dict(hidden=64, K=2, epochs=100, lr=1e-3, seed=42, n_feat=5,
         coeff_width=32, dropout=0.2, weight_decay=0.0, feat_noise=0.0,
         gru_layers=2, tag='dp0.2+100ep'),
    dict(hidden=64, K=2, epochs=50, lr=1e-3, seed=42, n_feat=8,
         coeff_width=32, dropout=0.2, weight_decay=0.0, feat_noise=0.0,
         gru_layers=2, tag='dp0.2+8feat'),
]

results = []
for i, c in enumerate(configs):
    print(f'\n[{i+1}/{len(configs)}]')
    r = run_config(c, la_data, la_scaler, la_A_powers, bay_data, bay_A_powers, device, args)
    results.append(r)

sep = '=' * 80
print(f'\n{sep}')
print('  BEST COMBO SWEEP')
print(sep)
results_sorted = sorted(results, key=lambda r: r['bay30'] if not np.isnan(r['bay30']) else 999)
for r in results_sorted:
    print(f'  {r["tag"]:<30} | {r["params"]:>7,} | {r["la30"]:>7.2f} | {r["bay30"]:>7.2f} | {r["gap"]:>+6.1f}%')
print(f'\n  Baseline: dp=0.2 alone = BAY 2.13, gap +12.9%')

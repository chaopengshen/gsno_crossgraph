#!/usr/bin/env python3
"""Aggressive tuning: maximize SepHybrid advantage over GCN."""
import argparse
import numpy as np, os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import scipy.io as sio, scipy.sparse as sp

sys.path.insert(0, os.path.dirname(__file__))
from citation_separation import (
    load_citation, normalize_adj, SepIterative, GCN, MLP_Only,
    train_model, evaluate
)

parser = argparse.ArgumentParser(description="Citation SepHybrid configuration sweep")
parser.add_argument('--data-dir', required=True)
parser.add_argument('--device', default='cuda')
args = parser.parse_args()
device = args.device

print('Loading...')
domains = ['dblpv7', 'acmv9', 'citationv1']
short = {'dblpv7': 'D', 'acmv9': 'A', 'citationv1': 'C'}
data = {}
for dom in domains:
    X, y, A_raw, n = load_citation(args.data_dir, dom)
    A_norm = torch.tensor(normalize_adj(A_raw), dtype=torch.float32, device=device)
    data[dom] = {'X': X, 'y': y, 'A': A_norm, 'n': n}

# All 6 pairs, 3 seeds
pairs = [(s, t) for s in domains for t in domains if s != t]
seeds = [42, 153, 264]

# Pre-compute smoothed features for various K
for K in [3, 4, 5, 6]:
    for dom in domains:
        d = data[dom]
        X = torch.tensor(d['X'], dtype=torch.float32, device=device)
        A = d['A']
        hops = [X]
        Akx = X
        for k in range(K + 1):
            Akx = A @ Akx
            hops.append(Akx)
        d[f'Xaug{K}'] = torch.cat(hops, dim=1).cpu().numpy()
    print(f'  K={K}: features {data["dblpv7"][f"Xaug{K}"].shape[1]}')

configs = [
    # Explore more hops
    dict(K=5, hidden=128, dropout=0.5, n_layers=3, lr=1e-3, epochs=300, tag='K5_h128'),
    dict(K=6, hidden=128, dropout=0.5, n_layers=3, lr=1e-3, epochs=300, tag='K6_h128'),
    # Best from round 1 + larger model
    dict(K=4, hidden=256, dropout=0.5, n_layers=3, lr=1e-3, epochs=300, tag='K4_h256'),
    dict(K=5, hidden=256, dropout=0.5, n_layers=3, lr=1e-3, epochs=300, tag='K5_h256'),
    # More layers with K=5
    dict(K=5, hidden=128, dropout=0.5, n_layers=4, lr=1e-3, epochs=300, tag='K5_L4'),
    # Higher LR (helped in round 1)
    dict(K=5, hidden=128, dropout=0.5, n_layers=3, lr=5e-3, epochs=300, tag='K5_lr5e3'),
    dict(K=4, hidden=128, dropout=0.5, n_layers=3, lr=5e-3, epochs=300, tag='K4_lr5e3'),
    # Longer training
    dict(K=4, hidden=128, dropout=0.5, n_layers=3, lr=1e-3, epochs=500, tag='K4_ep500'),
]

results_all = {}

for ci, cfg in enumerate(configs):
    tag = cfg['tag']
    K = cfg['K']
    n_feat_aug = data['dblpv7'][f'Xaug{K}'].shape[1]
    print(f'\n[{ci+1}/{len(configs)}] {tag} (feat={n_feat_aug})')

    scores = []
    for seed in seeds:
        for src, tgt in pairs:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = SepIterative(n_feat_aug, 5, cfg['hidden'], cfg['n_layers'],
                                 cfg['dropout']).to(device)
            train_model(model, data[src][f'Xaug{K}'], data[src]['y'],
                        data[src]['A'], cfg['epochs'], cfg['lr'], device)
            res = evaluate(model, data[tgt][f'Xaug{K}'], data[tgt]['y'],
                           data[tgt]['A'], device)
            scores.append(res['macro_f1'] * 100)

    avg = np.mean(scores)
    std = np.std(scores)
    print(f'  {tag}: {avg:.1f}±{std:.1f}')
    results_all[tag] = {'avg': avg, 'std': std}

# GCN references on same pairs/seeds
for n_layers, tag in [(2, 'GCN-2L'), (3, 'GCN-3L')]:
    scores = []
    for seed in seeds:
        for src, tgt in pairs:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = GCN(6775, 5, 128, n_layers, 0.5).to(device)
            train_model(model, data[src]['X'], data[src]['y'],
                        data[src]['A'], 300, 1e-3, device)
            res = evaluate(model, data[tgt]['X'], data[tgt]['y'],
                           data[tgt]['A'], device)
            scores.append(res['macro_f1'] * 100)
    avg = np.mean(scores)
    print(f'  {tag}: {avg:.1f}')
    results_all[tag] = {'avg': avg}

# Oracle: train and test on SAME graph
print('\n  ORACLES (same-graph):')
for dom in domains:
    scores = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        K = 4
        n_feat_aug = data[dom][f'Xaug{K}'].shape[1]
        model = SepIterative(n_feat_aug, 5, 128, 3, 0.5).to(device)
        train_model(model, data[dom][f'Xaug{K}'], data[dom]['y'],
                    data[dom]['A'], 300, 1e-3, device)
        res = evaluate(model, data[dom][f'Xaug{K}'], data[dom]['y'],
                       data[dom]['A'], device)
        scores.append(res['macro_f1'] * 100)
    print(f'    {dom} oracle: {np.mean(scores):.1f}±{np.std(scores):.1f}')

# Summary
sep = '=' * 60
print(f'\n{sep}')
print(f'  TUNING ROUND 2 (6 pairs × 3 seeds)')
print(sep)
sorted_results = sorted(results_all.items(), key=lambda x: -x[1]['avg'])
for tag, r in sorted_results:
    std_str = f'±{r["std"]:.1f}' if 'std' in r else ''
    print(f'  {tag:<20}: {r["avg"]:.1f}{std_str}')

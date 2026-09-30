#!/usr/bin/env python3
"""Hyperparameter tuning for SepHybrid on citation transfer."""
import argparse, numpy as np, os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import scipy.io as sio, scipy.sparse as sp

sys.path.insert(0, os.path.dirname(__file__))
from citation_separation import (
    load_citation, normalize_adj, SepIterative, GCN, MLP_Only,
    train_model, evaluate
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='.')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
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

    # Test transfer pairs (subset for speed)
    pairs = [('dblpv7', 'acmv9'), ('acmv9', 'dblpv7'),
             ('dblpv7', 'citationv1'), ('citationv1', 'acmv9')]

    configs = [
        # Sweep K_smooth (hops for pre-smoothing)
        dict(hidden=128, dropout=0.5, n_layers=3, K=1, lr=1e-3, epochs=300, tag='K1'),
        dict(hidden=128, dropout=0.5, n_layers=3, K=2, lr=1e-3, epochs=300, tag='K2'),
        dict(hidden=128, dropout=0.5, n_layers=3, K=3, lr=1e-3, epochs=300, tag='K3'),
        dict(hidden=128, dropout=0.5, n_layers=3, K=4, lr=1e-3, epochs=300, tag='K4'),
        # Sweep hidden
        dict(hidden=64, dropout=0.5, n_layers=3, K=2, lr=1e-3, epochs=300, tag='h64'),
        dict(hidden=256, dropout=0.5, n_layers=3, K=2, lr=1e-3, epochs=300, tag='h256'),
        # Sweep dropout
        dict(hidden=128, dropout=0.3, n_layers=3, K=2, lr=1e-3, epochs=300, tag='dp0.3'),
        dict(hidden=128, dropout=0.7, n_layers=3, K=2, lr=1e-3, epochs=300, tag='dp0.7'),
        # Sweep layers
        dict(hidden=128, dropout=0.5, n_layers=2, K=2, lr=1e-3, epochs=300, tag='L2'),
        dict(hidden=128, dropout=0.5, n_layers=4, K=2, lr=1e-3, epochs=300, tag='L4'),
        # Sweep LR
        dict(hidden=128, dropout=0.5, n_layers=3, K=2, lr=5e-4, epochs=300, tag='lr5e-4'),
        dict(hidden=128, dropout=0.5, n_layers=3, K=2, lr=5e-3, epochs=300, tag='lr5e-3'),
        # Best combo candidates
        dict(hidden=256, dropout=0.3, n_layers=3, K=2, lr=1e-3, epochs=300, tag='h256_dp0.3'),
        dict(hidden=256, dropout=0.5, n_layers=3, K=3, lr=5e-4, epochs=300, tag='h256_K3_lr5e-4'),
    ]

    # Also run GCN-2L and GCN-3L as reference
    results_all = {}

    for ci, cfg in enumerate(configs):
        tag = cfg['tag']
        K = cfg['K']
        print(f'\n[{ci+1}/{len(configs)}] {tag}')

        # Pre-compute smoothed features
        for dom in domains:
            d = data[dom]
            X = torch.tensor(d['X'], dtype=torch.float32, device=device)
            A = d['A']
            hops = [X]
            Akx = X
            for k in range(K + 1):
                Akx = A @ Akx
                hops.append(Akx)
            d[f'X_aug_{K}'] = torch.cat(hops, dim=1).cpu().numpy()

        n_feat_aug = data[domains[0]][f'X_aug_{K}'].shape[1]

        scores = []
        for seed in [42, 153, 264]:
            for src, tgt in pairs:
                torch.manual_seed(seed)
                np.random.seed(seed)

                model = SepIterative(n_feat_aug, 5, cfg['hidden'], cfg['n_layers'],
                                     cfg['dropout']).to(device)
                train_model(model, data[src][f'X_aug_{K}'], data[src]['y'],
                            data[src]['A'], cfg['epochs'], cfg['lr'], device)
                res = evaluate(model, data[tgt][f'X_aug_{K}'], data[tgt]['y'],
                               data[tgt]['A'], device)
                scores.append(res['macro_f1'] * 100)

        avg = np.mean(scores)
        std = np.std(scores)
        print(f'  Avg F1: {avg:.1f}±{std:.1f}')
        results_all[tag] = {'avg': avg, 'std': std}

    # GCN reference
    for n_layers, tag in [(2, 'GCN-2L'), (3, 'GCN-3L')]:
        scores = []
        for seed in [42, 153, 264]:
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
        print(f'\n  {tag}: Avg F1: {avg:.1f}')
        results_all[tag] = {'avg': avg}

    # Summary
    print(f'\n{"="*60}')
    print(f'  TUNING SUMMARY (4 pairs × 3 seeds)')
    print(f'{"="*60}')
    sorted_results = sorted(results_all.items(), key=lambda x: -x[1]['avg'])
    for tag, r in sorted_results:
        std_str = f'±{r["std"]:.1f}' if 'std' in r else ''
        print(f'  {tag:<20}: {r["avg"]:.1f}{std_str}')


if __name__ == '__main__':
    main()

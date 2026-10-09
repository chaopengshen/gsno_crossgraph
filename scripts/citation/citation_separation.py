#!/usr/bin/env python3
"""
Cross-graph transfer on ArnetMiner citation networks (GDABench).

3 citation networks (DBLP, ACM, Citation) with 6775-dim text features.
Node classification: research area (5 classes).
Text features are INDEPENDENT of citation graph — ideal for separation principle.
"""

from scripts.common.paths import RESULTS_ROOT
from scripts.common.experiment_io import save_run
import argparse
import numpy as np
import os
import scipy.io as sio
import scipy.sparse as sp
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_citation(data_dir, name):
    d = sio.loadmat(os.path.join(data_dir, f'{name}.mat'))
    X = d['attrb'].astype(np.float32)       # (N, 6775) bag-of-words
    y = d['group'].argmax(axis=1).astype(int) # one-hot → class index
    A = d['network'].astype(np.float32)       # (N, N) adjacency

    n = X.shape[0]
    n_edges = int(A.sum())
    print(f'  {name}: {n} nodes, {n_edges} edges, '
          f'class dist {np.bincount(y)}, feat nnz {(X > 0).sum(axis=1).mean():.0f}/6775')
    return X, y, A, n


def normalize_adj(A):
    if sp.issparse(A):
        A = A.toarray().astype(np.float32)
    A = A + np.eye(A.shape[0], dtype=np.float32)
    d = np.array(A.sum(axis=1)).flatten()
    d_inv_sqrt = 1.0 / np.sqrt(d + 1e-8)
    # D^{-1/2} A D^{-1/2}
    return (A * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]


# -----------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------

class SepGNN(nn.Module):
    """Separation: MLP on text features, graph only through A@h."""

    def __init__(self, n_feat, n_classes=5, hidden=128, n_hops=2, dropout=0.5):
        super().__init__()
        self.n_hops = n_hops
        self.encoder = nn.Sequential(
            nn.Linear(n_feat, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.coeff_mlp = nn.Sequential(
            nn.Linear(n_feat, 64), nn.ReLU(),
            nn.Linear(64, n_hops + 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x, A):
        h = self.encoder(x)
        alpha = torch.softmax(self.coeff_mlp(x), dim=-1)
        weighted = alpha[:, 0:1] * h
        Ah = h
        for k in range(self.n_hops):
            Ah = A @ Ah
            weighted = weighted + alpha[:, k+1:k+2] * Ah
        return self.classifier(weighted)


class GCN(nn.Module):
    """Standard GCN (graph entangled)."""

    def __init__(self, n_feat, n_classes=5, hidden=128, n_layers=2, dropout=0.5):
        super().__init__()
        self.layers = nn.ModuleList()
        in_dim = n_feat
        for _ in range(n_layers):
            self.layers.append(nn.Linear(in_dim, hidden))
            in_dim = hidden
        self.out = nn.Linear(hidden, n_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A):
        h = x
        for layer in self.layers:
            h = A @ h
            h = F.relu(layer(h))
            h = self.dropout(h)
        return self.out(h)


class MLP_Only(nn.Module):
    """MLP — no graph at all."""

    def __init__(self, n_feat, n_classes=5, hidden=128, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x, A):
        return self.net(x)


class SepSIGN_PerHop(nn.Module):
    """SIGN-style: per-hop MLPs on pre-smoothed features.

    Each hop gets its OWN learned transform (like GCN layers),
    but graph enters only through fixed A^k@x preprocessing.
    All learned params are graph-independent.
    """

    def __init__(self, n_feat, n_classes=5, hidden=128, n_hops=2, dropout=0.5):
        super().__init__()
        self.n_hops = n_hops
        # Separate MLP per hop — different transforms at each scale
        self.hop_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_feat, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.ReLU(),
            )
            for _ in range(n_hops + 1)
        ])
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x_hops):
        """x_hops: list of (N, n_feat) — [x, A@x, A²@x, ...]"""
        h = sum(mlp(xk) for mlp, xk in zip(self.hop_mlps, x_hops))
        return self.classifier(h)


class SepIterative(nn.Module):
    """Iterative refinement with separation.

    Like GCN but the graph never enters the learned parameters:
    h = h + MLP_k([h, A@h])  for k layers.
    Each layer sees self + neighbor info, applies a DIFFERENT learned transform.
    Graph enters ONLY through fixed A@ operator — all MLPs are graph-free.
    """

    def __init__(self, n_feat, n_classes=5, hidden=128, n_layers=2, dropout=0.5):
        super().__init__()
        self.init_mlp = nn.Sequential(
            nn.Linear(n_feat, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout),
            )
            for _ in range(n_layers)
        ])
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, x, A):
        h = self.init_mlp(x)
        for layer in self.layers:
            Ah = A @ h  # fixed graph op — no learned params
            h = h + layer(torch.cat([h, Ah], dim=-1))  # residual + learned combine
        return self.out(h)


class SepMsgPass(nn.Module):
    """Learned message passing with separation.

    Each layer: learn what to SEND, graph propagates it, combine with self.
    msg = MLP_msg(h)        # learn the message to broadcast
    received = A @ msg      # graph delivers it
    h = h + MLP_update([h, received])  # update with residual

    Graph enters ONLY through fixed A@ — message and update MLPs are graph-free.
    """

    def __init__(self, n_feat, n_classes=5, hidden=128, n_layers=2, dropout=0.5):
        super().__init__()
        self.init_mlp = nn.Sequential(
            nn.Linear(n_feat, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.msg_mlps = nn.ModuleList([
            nn.Linear(hidden, hidden) for _ in range(n_layers)
        ])
        self.update_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout),
            )
            for _ in range(n_layers)
        ])
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, x, A):
        h = self.init_mlp(x)
        for msg_mlp, update_mlp in zip(self.msg_mlps, self.update_mlps):
            msg = F.relu(msg_mlp(h))  # learn WHAT to send
            received = A @ msg         # graph delivers (fixed, no learned params)
            h = h + update_mlp(torch.cat([h, received], dim=-1))
        return self.out(h)


# -----------------------------------------------------------------------
# Training & Evaluation
# -----------------------------------------------------------------------

def train_model(model, X, y, A, epochs, lr, device, weight_decay=5e-4):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.long, device=device)

    best_acc = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        logits = model(X_t, A)
        loss = F.cross_entropy(logits, y_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 50 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                acc = (model(X_t, A).argmax(1) == y_t).float().mean().item()
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    return best_acc


@torch.no_grad()
def evaluate(model, X, y, A, device):
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.long, device=device)
    preds = model(X_t, A).argmax(1)
    acc = (preds == y_t).float().mean().item()

    # Macro F1
    n_classes = max(y) + 1
    f1s = []
    for c in range(n_classes):
        tp = ((preds == c) & (y_t == c)).sum().item()
        fp = ((preds == c) & (y_t != c)).sum().item()
        fn = ((preds != c) & (y_t == c)).sum().item()
        p = tp / (tp + fp) if tp + fp > 0 else 0
        r = tp / (tp + fn) if tp + fn > 0 else 0
        f1s.append(2*p*r/(p+r) if p+r > 0 else 0)

    return {'acc': acc, 'macro_f1': np.mean(f1s)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(RESULTS_ROOT / "citation"))
    parser.add_argument('--data-dir', default='.')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--n-hops', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-runs', type=int, default=5)
    args = parser.parse_args()
    device = args.device

    print('Loading Citation datasets...')
    domains = ['dblpv7', 'acmv9', 'citationv1']
    short = {'dblpv7': 'D', 'acmv9': 'A', 'citationv1': 'C'}
    data = {}
    for dom in domains:
        X, y, A_raw, n = load_citation(args.data_dir, dom)
        A_norm = torch.tensor(normalize_adj(A_raw), dtype=torch.float32, device=device)
        data[dom] = {'X': X, 'y': y, 'A': A_norm, 'n': n}

    n_feat = 6775
    n_classes = 5

    pairs = [(s, t) for s in domains for t in domains if s != t]

    # Pre-compute multi-hop smoothed features for SIGN-style models
    K_smooth = args.n_hops + 1  # number of hops for pre-smoothing
    for dom in domains:
        d = data[dom]
        X = torch.tensor(d['X'], dtype=torch.float32, device=device)
        A = d['A']
        # x_aug = [x, A@x, A^2@x, ...] — fixed preprocessing, no learned params
        hops = [X]
        Akx = X
        for k in range(K_smooth):
            Akx = A @ Akx
            hops.append(Akx)
        d['X_aug'] = torch.cat(hops, dim=1).cpu().numpy()
        print(f'  {dom}: augmented features {d["X_aug"].shape} ({K_smooth+1} hops)')

    n_feat_aug = data[domains[0]]['X_aug'].shape[1]

    # Also store per-hop features as list for SepSIGN_PerHop
    for dom in domains:
        d = data[dom]
        X = torch.tensor(d['X'], dtype=torch.float32, device=device)
        A = d['A']
        hop_list = [d['X']]  # hop 0 = raw features (numpy)
        Akx = X
        for k in range(K_smooth):
            Akx = A @ Akx
            hop_list.append(Akx.cpu().numpy())
        d['X_hops'] = hop_list  # list of (N, 6775) numpy arrays

    models_to_test = [
        # Best tuned: K=4 pre-smoothing + 3-layer iterative
        ('SepHybr3', lambda: SepIterative(n_feat_aug, n_classes, args.hidden, 3, args.dropout)),
        # Baselines
        ('GCN', lambda: GCN(n_feat, n_classes, args.hidden, 2, args.dropout)),
        ('GCN-3L', lambda: GCN(n_feat, n_classes, args.hidden, 3, args.dropout)),
        ('MLP', lambda: MLP_Only(n_feat, n_classes, args.hidden, args.dropout)),
    ]

    all_results = {name: {pair: [] for pair in pairs} for name, _ in models_to_test}

    for run in range(args.n_runs):
        seed = args.seed + run * 111
        print(f'\n--- Run {run+1}/{args.n_runs} (seed={seed}) ---')

        for src, tgt in pairs:
            for model_name, model_fn in models_to_test:
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = model_fn().to(device)

                # Models with 'SIGN' or 'Hybr' in name use augmented features
                if 'SIGN' in model_name or 'Hybr' in model_name:
                    src_X, tgt_X = data[src]['X_aug'], data[tgt]['X_aug']
                else:
                    src_X, tgt_X = data[src]['X'], data[tgt]['X']

                train_acc = train_model(model, src_X, data[src]['y'],
                                        data[src]['A'], args.epochs, args.lr, device)
                tgt_res = evaluate(model, tgt_X, data[tgt]['y'],
                                   data[tgt]['A'], device)

                all_results[model_name][(src, tgt)].append(tgt_res['macro_f1'] * 100)
                save_run(args.output_dir, f'{model_name}_{src}_to_{tgt}_seed{seed}',
                         model, {**vars(args), 'actual_seed': seed}, tgt_res,
                         source=src, target=tgt, selection='source-training-accuracy-best')

                if run == 0:
                    print(f'  {short[src]}→{short[tgt]} {model_name:<8}: '
                          f'train {train_acc:.3f}, transfer F1={tgt_res["macro_f1"]*100:.1f}%')

    # Summary
    sep = '=' * 80
    print(f'\n{sep}')
    print(f'  CITATION CROSS-GRAPH TRANSFER (Macro-F1 %, {args.n_runs} runs)')
    print(sep)

    pair_names = [f'{short[s]}→{short[t]}' for s, t in pairs]
    header = f'  {"Model":<8} |' + '|'.join(f' {p:>7} ' for p in pair_names) + f'| {"Avg":>7}'
    print(header)
    print(f'  {"-"*8}-+' + '+'.join(f'-{"-"*7}-' for _ in pairs) + f'+-{"-"*7}')

    for model_name, _ in models_to_test:
        vals = []
        row = f'  {model_name:<8} |'
        for pair in pairs:
            scores = all_results[model_name][pair]
            mean = np.mean(scores)
            std = np.std(scores)
            row += f' {mean:>5.1f}±{std:>3.1f}|'
            vals.append(mean)
        avg = np.mean(vals)
        row += f' {avg:>5.1f}'
        print(row)

    print(f'\n  GDABench refs: UDAGCN ~70-75%, A2GNN ~65-72% (D↔A pairs)')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Traffic prediction with the separation principle.

Uses the SAME data format and evaluation protocol as DCRNN:
  - Input: 12 past timesteps (1 hour)
  - Output: 12 future timesteps (1 hour)
  - Standard 70/10/20 train/val/test split
  - Masked metrics (exclude zero-speed readings)
  - x shape: (num_samples, 12, 207, 2)  [speed + time_of_day]
  - y shape: (num_samples, 12, 207, 2)

Models:
  1. SepGRU (separation principle): GRU processes per-sensor history (no graph),
     graph enters only through A@h aggregation for the output.
  2. GCN-GRU (entangled): GRU with graph convolution at each step.
  3. MLP (no graph): Per-sensor MLP on history.
"""

from scripts.common.paths import DATA_ROOT, RESULTS_ROOT
from scripts.common.experiment_io import save_run

import argparse
import numpy as np
import os
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


# -----------------------------------------------------------------------
# Masked metrics (from DCRNN, exactly)
# -----------------------------------------------------------------------

def masked_mae_np(preds, labels, null_val=0.):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mae = np.abs(np.subtract(preds, labels)).astype('float32')
        mae = np.nan_to_num(mae * mask)
        return np.mean(mae)

def masked_rmse_np(preds, labels, null_val=0.):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mse = np.square(np.subtract(preds, labels)).astype('float32')
        mse = np.nan_to_num(mse * mask)
        return np.sqrt(np.mean(mse))

def masked_mape_np(preds, labels, null_val=0.):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mape = np.abs(np.divide(np.subtract(preds, labels).astype('float32'), labels))
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape)

def masked_mae_loss(preds, labels, null_val=0.):
    """PyTorch masked MAE loss for training."""
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(preds - labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


# -----------------------------------------------------------------------
# Data loading (DCRNN format)
# -----------------------------------------------------------------------

class StandardScaler:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std
    def transform(self, data):
        return (data - self.mean) / self.std
    def inverse_transform(self, data):
        if isinstance(data, torch.Tensor):
            return data * self.std + self.mean
        return data * self.std + self.mean


def load_data(dataset_dir, batch_size=64):
    """Load preprocessed DCRNN data."""
    data = {}
    for cat in ['train', 'val', 'test']:
        d = np.load(os.path.join(dataset_dir, f'{cat}.npz'))
        data[f'x_{cat}'] = d['x']  # (N, 12, 207, 2) [speed, time_of_day]
        data[f'y_{cat}'] = d['y']  # (N, 12, 207, 2)

    # Scaler from training data (speed only, channel 0)
    scaler = StandardScaler(
        mean=data['x_train'][..., 0].mean(),
        std=data['x_train'][..., 0].std()
    )

    # Normalize speed channel
    for cat in ['train', 'val', 'test']:
        data[f'x_{cat}'][..., 0] = scaler.transform(data[f'x_{cat}'][..., 0])
        data[f'y_{cat}'][..., 0] = scaler.transform(data[f'y_{cat}'][..., 0])

    data['scaler'] = scaler
    return data


def load_adj(pkl_path):
    """Load adjacency matrix from pickle."""
    with open(pkl_path, 'rb') as f:
        sensor_ids, sensor_id_to_ind, adj_mx = pickle.load(f)
    return adj_mx


def row_normalize(A):
    """Row-normalize with self-loops."""
    A = A + np.eye(A.shape[0])
    D = A.sum(axis=1, keepdims=True)
    return (A / np.maximum(D, 1e-8)).astype(np.float32)


# -----------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------

class SepGRU(nn.Module):
    """Separation-principle traffic predictor.

    Architecture:
      1. GRU encoder: processes per-sensor history INDEPENDENTLY (no graph)
      2. Decoder: predicts future steps using encoded state
      3. Graph propagation: A@h applied ONLY in the output combination

    The GRU weights are shared across sensors (like a channel-wise conv),
    so they learn temporal patterns without knowing the graph structure.
    This enables zero-shot transfer to new graphs.
    """

    def __init__(self, num_nodes, input_dim=2, hidden=64, horizon=12, K=2):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden = hidden
        self.horizon = horizon
        self.K = K

        # Encoder GRU: per-sensor temporal processing (NO GRAPH)
        self.encoder = nn.GRU(input_dim, hidden, num_layers=2, batch_first=True)

        # Decoder: predict each future step from hidden state
        self.decoder = nn.GRUCell(1, hidden)  # input: previous prediction
        self.out_proj = nn.Linear(hidden * (1 + K), 1)

    def forward(self, x, A_powers, teacher=None, teacher_ratio=0.5):
        """
        x: (B, seq_len, N, input_dim) — input history
        A_powers: list of (N, N) matrices [A, A², ...] for K-hop diffusion
        teacher: (B, horizon, N, 1) — ground truth for teacher forcing
        teacher_ratio: probability of using teacher signal

        Returns: (B, horizon, N) predictions (normalized scale)
        """
        B, T, N, D = x.shape

        # Reshape to process each sensor independently: (B*N, T, D)
        x_flat = x.permute(0, 2, 1, 3).reshape(B * N, T, D)

        # Encode (NO GRAPH in encoder)
        _, h_n = self.encoder(x_flat)  # h_n: (2, B*N, hidden)
        h = h_n[-1]  # (B*N, hidden) — last layer hidden state

        # Decode with graph diffusion
        outputs = []
        # Initial decoder input: last observed speed
        dec_input = x_flat[:, -1, 0:1]  # (B*N, 1)

        for t in range(self.horizon):
            h = self.decoder(dec_input, h)  # (B*N, hidden)

            # Reshape for graph operations: (B, N, hidden)
            h_graph = h.view(B, N, self.hidden)

            # Graph diffusion: concatenate multi-hop features
            features = [h_graph]
            Ah = h_graph
            for k in range(self.K):
                Ah = torch.bmm(
                    A_powers[k].unsqueeze(0).expand(B, -1, -1),
                    Ah
                )  # (B, N, hidden)
                features.append(Ah)

            # Combine: (B, N, hidden * (1+K))
            combined = torch.cat(features, dim=-1)
            pred = self.out_proj(combined).squeeze(-1)  # (B, N)
            outputs.append(pred)

            # Decoder input for next step
            if teacher is not None and np.random.random() < teacher_ratio:
                dec_input = teacher[:, t, :, 0].reshape(B * N, 1)
            else:
                dec_input = pred.reshape(B * N, 1)

        return torch.stack(outputs, dim=1)  # (B, horizon, N)


class NodeEmbedGRU(nn.Module):
    """GRU with learned per-node spatial embeddings.

    Has N-dependent parameters (node_embed: N x embed_dim) that cannot
    transfer to graphs with different numbers of nodes.
    Common in STGNN literature (AGCRN, STID, etc.).
    """

    def __init__(self, num_nodes, input_dim=2, hidden=64, horizon=12, K=2, embed_dim=16):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden = hidden
        self.horizon = horizon
        self.K = K

        # LEARNED per-node embeddings — N-dependent, NON-TRANSFERABLE
        self.node_embed = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.1)

        # Encoder GRU: processes per-sensor history + node embedding
        self.encoder = nn.GRU(input_dim + embed_dim, hidden, num_layers=2, batch_first=True)

        # Decoder with graph diffusion (same as SepGRU)
        self.decoder = nn.GRUCell(1, hidden)
        self.out_proj = nn.Linear(hidden * (1 + K), 1)

    def forward(self, x, A_powers, teacher=None, teacher_ratio=0.5):
        B, T, N, D = x.shape

        # Append node embeddings to each timestep
        # node_embed: (N, embed_dim) -> (1, 1, N, embed_dim) -> (B, T, N, embed_dim)
        ne = self.node_embed.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1)
        x_aug = torch.cat([x, ne], dim=-1)  # (B, T, N, D+embed_dim)

        x_flat = x_aug.permute(0, 2, 1, 3).reshape(B * N, T, D + self.node_embed.shape[1])

        _, h_n = self.encoder(x_flat)
        h = h_n[-1]

        outputs = []
        dec_input = x.permute(0, 2, 1, 3).reshape(B * N, T, D)[:, -1, 0:1]

        for t in range(self.horizon):
            h = self.decoder(dec_input, h)
            h_graph = h.view(B, N, self.hidden)

            features = [h_graph]
            Ah = h_graph
            for k in range(self.K):
                Ah = torch.bmm(A_powers[k].unsqueeze(0).expand(B, -1, -1), Ah)
                features.append(Ah)

            combined = torch.cat(features, dim=-1)
            pred = self.out_proj(combined).squeeze(-1)
            outputs.append(pred)

            if teacher is not None and np.random.random() < teacher_ratio:
                dec_input = teacher[:, t, :, 0].reshape(B * N, 1)
            else:
                dec_input = pred.reshape(B * N, 1)

        return torch.stack(outputs, dim=1)


class EntangledGRU(nn.Module):
    """Entangled GRU: graph convolution inside the GRU.

    Unlike SepGRU, graph structure enters the encoder directly,
    so the weights learn A-specific patterns.
    """

    def __init__(self, num_nodes, input_dim=2, hidden=64, horizon=12):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden = hidden
        self.horizon = horizon

        # Graph-aware encoder: applies A@x before GRU processing
        self.input_proj = nn.Linear(input_dim * 3, input_dim)  # x, Ax, A²x → x
        self.encoder = nn.GRU(input_dim, hidden, num_layers=2, batch_first=True)
        self.decoder = nn.GRUCell(1, hidden)
        self.out_proj = nn.Linear(hidden, 1)

    def forward(self, x, A_powers, teacher=None, teacher_ratio=0.5):
        B, T, N, D = x.shape

        # Graph convolution on input (entangles graph structure)
        x_graph = []
        for t in range(T):
            xt = x[:, t]  # (B, N, D)
            Ax = torch.bmm(A_powers[0].unsqueeze(0).expand(B, -1, -1), xt)
            A2x = torch.bmm(A_powers[1].unsqueeze(0).expand(B, -1, -1), xt)
            combined = torch.cat([xt, Ax, A2x], dim=-1)  # (B, N, 3D)
            x_graph.append(self.input_proj(combined))  # (B, N, D)
        x_proc = torch.stack(x_graph, dim=1)  # (B, T, N, D)

        # Process per-sensor (but input is already graph-contaminated)
        x_flat = x_proc.permute(0, 2, 1, 3).reshape(B * N, T, D)
        _, h_n = self.encoder(x_flat)
        h = h_n[-1]

        outputs = []
        dec_input = x_flat[:, -1, 0:1]

        for t in range(self.horizon):
            h = self.decoder(dec_input, h)
            h_2d = h.view(B, N, self.hidden)
            pred = self.out_proj(h_2d).squeeze(-1)
            outputs.append(pred)

            if teacher is not None and np.random.random() < teacher_ratio:
                dec_input = teacher[:, t, :, 0].reshape(B * N, 1)
            else:
                dec_input = pred.reshape(B * N, 1)

        return torch.stack(outputs, dim=1)


# -----------------------------------------------------------------------
# Training & Evaluation
# -----------------------------------------------------------------------

def train_epoch(model, x_train, y_train, A_powers, scaler,
                batch_size, optimizer, device, epoch, max_epochs):
    model.train()
    N = x_train.shape[0]
    perm = np.random.permutation(N)

    losses = []
    teacher_ratio = max(0.0, 1.0 - epoch / (max_epochs * 0.5))  # curriculum

    for start in range(0, N - batch_size, batch_size):
        idx = perm[start:start + batch_size]
        x = torch.tensor(x_train[idx], dtype=torch.float32, device=device)
        y = torch.tensor(y_train[idx], dtype=torch.float32, device=device)

        # Predict (normalized scale)
        pred = model(x, A_powers, teacher=y[..., :1], teacher_ratio=teacher_ratio)

        # Loss on speed channel (inverse-transform for masked MAE)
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
    N = x_data.shape[0]
    num_nodes = x_data.shape[2]
    horizon = y_data.shape[1]

    all_preds = []
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x = torch.tensor(x_data[start:end], dtype=torch.float32, device=device)
        pred = model(x, A_powers)  # (B, horizon, num_nodes)
        all_preds.append(pred.cpu().numpy())

    preds = np.concatenate(all_preds, axis=0)  # (N, horizon, num_nodes)
    preds_raw = scaler.inverse_transform(preds)
    trues_raw = scaler.inverse_transform(y_data[..., 0])

    results = {}
    for h in horizons:
        h_idx = h - 1  # horizon 3 → index 2
        p = preds_raw[:, h_idx, :]
        t = trues_raw[:, h_idx, :]
        mae = masked_mae_np(p, t, null_val=0.)
        rmse = masked_rmse_np(p, t, null_val=0.)
        mape = masked_mape_np(p, t, null_val=0.)
        results[h] = {'mae': mae, 'rmse': rmse, 'mape': mape}

    return results


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(RESULTS_ROOT / "traffic/traffic_separation"))
    parser.add_argument("--data-dir", default=str(DATA_ROOT / "traffic/METR-LA"))
    parser.add_argument("--adj-pkl", default=str(DATA_ROOT / "traffic/sensor_graph/adj_mx.pkl"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--K", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-node-embed", action="store_true", help="Also train the supplied node-identity control on METR-LA")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device

    # Load data
    print("Loading DCRNN-format data...")
    data = load_data(args.data_dir, args.batch_size)
    scaler = data['scaler']
    print(f"  Train: {data['x_train'].shape}, Val: {data['x_val'].shape}, Test: {data['x_test'].shape}")
    print(f"  Scaler: mean={scaler.mean:.2f}, std={scaler.std:.2f}")

    # Load adjacency
    adj = load_adj(args.adj_pkl)
    A_norm = row_normalize(adj)
    num_nodes = adj.shape[0]
    print(f"  Adjacency: {adj.shape}, non-zero: {(adj > 0).sum()}")

    # Precompute A^k for diffusion
    A_t = torch.tensor(A_norm, dtype=torch.float32, device=device)
    A_powers = [A_t]
    Ak = A_t
    for k in range(1, args.K):
        Ak = Ak @ A_t
        A_powers.append(Ak)

    horizons = [3, 6, 12]

    # ===================================================================
    # Train models
    # ===================================================================
    models_config = [
        ("SepGRU (ours)", SepGRU, dict(num_nodes=num_nodes, hidden=args.hidden, K=args.K)),
        ("EntangledGRU", EntangledGRU, dict(num_nodes=num_nodes, hidden=args.hidden)),
    ]

    if args.include_node_embed:
        models_config.append(("NodeEmbedGRU", NodeEmbedGRU, dict(num_nodes=num_nodes, hidden=args.hidden, K=args.K)))
    all_results = {}
    for name, ModelClass, kwargs in models_config:
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")

        model = ModelClass(**kwargs).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {n_params:,}")

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[20, 30, 40], gamma=0.1)

        best_val = float('inf')
        best_state = None

        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, data['x_train'], data['y_train'],
                               A_powers, scaler, args.batch_size,
                               optimizer, device, epoch, args.epochs)
            scheduler.step()

            if epoch % 5 == 0 or epoch == 1:
                val_res = evaluate(model, data['x_val'], data['y_val'],
                                   A_powers, scaler, args.batch_size,
                                   device, horizons=[6])
                val_mae = val_res[6]['mae']
                print(f"  Ep {epoch:3d} | loss {loss:.3f} | val MAE(30min) {val_mae:.2f}")

                if val_mae < best_val:
                    best_val = val_mae
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if best_state:
            model.load_state_dict(best_state)

        # Test evaluation
        print(f"\n  --- Test Results ({name}) ---")
        test_res = evaluate(model, data['x_test'], data['y_test'],
                            A_powers, scaler, args.batch_size, device, horizons)
        for h in horizons:
            r = test_res[h]
            print(f"  {h*5:>3}min: MAE={r['mae']:.2f}, RMSE={r['rmse']:.2f}, MAPE={r['mape']*100:.2f}%")

        all_results[name] = test_res
        save_run(args.output_dir, name, model, vars(args), test_res,
                 constructor=kwargs, scaler={'mean': scaler.mean, 'std': scaler.std},
                 selection='source-validation-best')

    # ===================================================================
    # Summary
    # ===================================================================
    print(f"\n{'='*60}")
    print(f"  SUMMARY (MAE)")
    print(f"{'='*60}")
    print(f"  {'Model':<25} | {'15min':>6} {'30min':>6} {'60min':>6}")
    print(f"  {'-'*25}-+-{'-'*20}")
    for name, res in all_results.items():
        vals = [f"{res[h]['mae']:>5.2f}" for h in horizons]
        print(f"  {name:<25} | {' '.join(vals)}")
    print(f"  {'Persistence':<25} |  4.02  5.09  6.79")
    print(f"  {'HA':<25} |  4.15  4.15  4.15")
    print(f"  {'DCRNN (literature)':<25} |  2.56  2.82  3.12")


if __name__ == "__main__":
    main()

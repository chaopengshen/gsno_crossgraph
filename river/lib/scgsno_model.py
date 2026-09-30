"""FloodAwareSCGSNO_WS: K-regime SCGSNO with warm start.

Dense (training) and sparse (full-graph inference) variants.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from .config import N_FEAT as _DEFAULT_N_FEAT

# dMC physical constants
_DT = 3600.0       # timestep [s]
_X_STORAGE = 0.3   # storage coefficient


def compute_mc_anchors(qp, N, slope, length, n_man, q_sp, p_sp,
                       n_regimes=3, n_prop=10):
    """Compute physics-anchored MC coefficients for K flow regimes.

    Accumulates upstream qp through N to approximate Q at each node,
    then pushes flow percentiles through Manning's equation (matching dMC)
    to get reference c1-c4 for each regime.

    Args:
        qp:     [m, T] lateral inflow (already on device)
        N:      [m, m] connectivity matrix (N[i,j]=1 means j upstream of i)
        slope:  [m] channel slope (physical units, NOT normalized)
        length: [m] reach length in meters
        n_man:  [m] Manning's n
        q_sp:   [m] hydraulic geometry exponent
        p_sp:   [m] width coefficient
        n_regimes: number of flow regimes (K)
        n_prop: iterations to propagate upstream flow

    Returns:
        dict with c1, c2, c3, c4 each [K, m] tensor
    """
    m, T = qp.shape

    # Accumulate upstream qp (no routing delay, just spatial summation)
    Q_approx = qp.clone()  # [m, T]
    for _ in range(n_prop):
        Q_approx = qp + N @ Q_approx

    # Percentiles across time for K regimes (evenly spaced)
    # K=3: p25, p50, p75 → low/medium/high flow
    pctls = torch.linspace(1.0 / (n_regimes + 1), n_regimes / (n_regimes + 1),
                           n_regimes, device=qp.device)  # e.g., [0.25, 0.5, 0.75]
    Q_pctl = torch.quantile(Q_approx, pctls, dim=1)  # [K, m]
    Q_pctl = Q_pctl.clamp(min=1e-4)

    # Manning's equation (matching dMC exactly)
    # depth = (Q * n * (q_sp+1) / (p_sp * sqrt(slope)))^(3/(5+3*q_sp))
    # velocity = (1/n) * depth^(2/3) * sqrt(slope)
    # celerity = clip(velocity, 0.3, 15.0) * 5/3
    slope_sqrt = slope.clamp(min=1e-6).sqrt()  # [m]

    c1_list, c2_list, c3_list, c4_list = [], [], [], []
    for k in range(n_regimes):
        Qk = Q_pctl[k]  # [m]
        exponent = 3.0 / (5.0 + 3.0 * q_sp)
        depth = torch.pow(
            Qk * n_man * (q_sp + 1) / (p_sp * slope_sqrt),
            exponent
        ).clamp(min=1e-6)
        velocity = (1.0 / n_man) * torch.pow(depth, 2.0/3.0) * slope_sqrt
        celerity = velocity.clamp(0.3, 15.0) * (5.0 / 3.0)

        K_wave = length / celerity  # wave travel time [s]
        denom = 2.0 * K_wave * (1.0 - _X_STORAGE) + _DT

        c1_list.append(((_DT - 2.0 * K_wave * _X_STORAGE) / denom))
        c2_list.append(((_DT + 2.0 * K_wave * _X_STORAGE) / denom))
        c3_list.append(((2.0 * K_wave * (1.0 - _X_STORAGE) - _DT) / denom))
        # Note: standard MC c4 = 2*DT/denom, but here we use DT/denom.
        # This is only a physics *anchor*; the MLP learns a multiplicative
        # correction c4 = anchor * sigmoid(MLP) * 2.0 (see get_all_coeffs),
        # so the factor-of-2 difference is absorbed by the learned multiplier.
        c4_list.append((_DT / denom))

    return {
        'c1': torch.stack(c1_list),  # [K, m]
        'c2': torch.stack(c2_list),
        'c3': torch.stack(c3_list),
        'c4': torch.stack(c4_list),
    }


class GNNPreEncoder(nn.Module):
    """1-2 rounds of message passing to make node features topology-aware.

    Each layer: h' = GELU(W_self @ h + W_up @ (N @ h) + W_down @ (N^T @ h))
    After this, each node's features encode its local neighborhood structure.
    """

    def __init__(self, in_dim, out_dim, n_layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            d_in = in_dim if i == 0 else out_dim
            self.layers.append(nn.Linear(d_in * 3, out_dim))

    def forward(self, x, N):
        h = x
        N_T = N.T
        for layer in self.layers:
            up = N @ h      # aggregate from upstream neighbors
            down = N_T @ h  # aggregate from downstream neighbors
            h = F.gelu(layer(torch.cat([h, up, down], dim=-1)))
        return h


class GNN_Routing(nn.Module):
    """GNN baseline for river routing — learns dynamics from data via message passing.

    No hardcoded Muskingum-Cunge physics. Uses GRU for temporal dynamics
    and multi-hop message passing for spatial propagation. All weights shared
    across nodes (satisfies Level 1) but spatial mixing is learned, not fixed.

    Interface matches FloodAwareSCGSNO_WS: model(qp, a, Q_init) → Q.
    """

    def __init__(self, hidden_dim=64, n_regimes=3, n_feat=_DEFAULT_N_FEAT,
                 gnn_layers=0, anchored=False, smooth_w=0, cnn_dilation_max=8,
                 cnn_attr_channels=0, cnn_embed_dim=32,
                 n_mp_steps=4):
        super().__init__()
        self.hidden = hidden_dim
        self.K = n_regimes  # compatibility with training script
        self.n_mp_steps = n_mp_steps

        # Node encoder: static attributes → hidden
        self.enc = nn.Sequential(
            nn.Linear(n_feat, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )

        # GRU for temporal dynamics (per-node, no graph)
        self.gru = nn.GRUCell(1 + hidden_dim, hidden_dim)  # input: qp(t) + attr_embed

        # Message passing layers (shared across steps)
        self.msg_mlps = nn.ModuleList([nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        ) for _ in range(n_mp_steps)])

        # Output projection
        self.out_proj = nn.Linear(hidden_dim, 1)

        # Store N for spatial propagation
        self.N = None
        self._w_smooth_loss = torch.tensor(0.0)  # compatibility with training script

    def register_graph(self, N):
        """Store connectivity matrix (called once per subgraph)."""
        self.N = N

    def forward(self, qp, a, Q_init=None, anchors=None, node_indices=None):
        """
        qp: [m, T] lateral inflow
        a:  [m, N_FEAT] node attributes
        Q_init: [m] initial discharge (ignored for now)
        anchors: ignored (no MC physics)
        Returns: Q [m, T]
        """
        m, T = qp.shape
        device = qp.device

        # Encode static attributes
        attr_h = self.enc(a)  # [m, hidden]

        # Initialize hidden state
        h = torch.zeros(m, self.hidden, device=device)

        outputs = []
        for t in range(T):
            # GRU input: [qp(t), attr_embed]
            gru_in = torch.cat([qp[:, t:t+1], attr_h], dim=-1)  # [m, 1+hidden]
            h = self.gru(gru_in, h)  # [m, hidden]

            # Message passing for spatial propagation
            if self.N is not None:
                N = self.N
                N_T = N.T
                h_mp = h
                for msg_mlp in self.msg_mlps:
                    up = N @ h_mp      # upstream neighbors
                    down = N_T @ h_mp  # downstream neighbors
                    msg = msg_mlp(torch.cat([h_mp, up, down], dim=-1))
                    h_mp = h_mp + msg  # residual

                h = h_mp

            # Predict discharge
            Q_t = F.relu(self.out_proj(h).squeeze(-1))  # [m]
            outputs.append(Q_t)

        return torch.stack(outputs, dim=-1)  # [m, T]


class GraphSAGE_Routing(nn.Module):
    """GraphSAGE baseline for river routing [Hamilton et al., NeurIPS 2017].

    Implements the GraphSAGE-mean aggregation with GRU temporal dynamics.
    This is a well-established SOTA inductive GNN that was designed for
    cross-graph generalization (demonstrated on PPI cross-graph task).

    All weights shared → satisfies Level 1. No per-node parameters.
    Graph enters through N(v) neighborhood — fixed connectivity.

    Interface matches FloodAwareSCGSNO_WS: model(qp, a, Q_init) → Q.
    """

    def __init__(self, hidden_dim=64, n_regimes=3, n_feat=_DEFAULT_N_FEAT,
                 gnn_layers=0, anchored=False, smooth_w=0, cnn_dilation_max=8,
                 cnn_attr_channels=0, cnn_embed_dim=32,
                 n_sage_layers=2):
        super().__init__()
        self.hidden = hidden_dim
        self.K = n_regimes  # compatibility with training script
        self.n_sage_layers = n_sage_layers

        # Node encoder
        self.enc = nn.Sequential(
            nn.Linear(n_feat, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )

        # GRU for temporal dynamics
        self.gru = nn.GRUCell(1 + hidden_dim, hidden_dim)

        # GraphSAGE layers: W · [h_self ∥ h_neigh] → h_new
        # Using both upstream (N) and downstream (N^T) aggregation
        self.sage_layers = nn.ModuleList([
            nn.Linear(hidden_dim * 3, hidden_dim)  # [self, upstream_mean, downstream_mean]
            for _ in range(n_sage_layers)
        ])

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self.N = None
        self._w_smooth_loss = torch.tensor(0.0)

    def register_graph(self, N):
        self.N = N

    def forward(self, qp, a, Q_init=None, anchors=None, node_indices=None):
        m, T = qp.shape
        device = qp.device

        attr_h = self.enc(a)
        h = torch.zeros(m, self.hidden, device=device)

        outputs = []
        for t in range(T):
            gru_in = torch.cat([qp[:, t:t+1], attr_h], dim=-1)
            h = self.gru(gru_in, h)

            # GraphSAGE aggregation (mean over neighbors)
            if self.N is not None:
                N = self.N
                N_T = N.T
                for sage_layer in self.sage_layers:
                    h_up = N @ h    # mean upstream neighbors (N is row-normalized)
                    h_down = N_T @ h  # mean downstream neighbors
                    h = F.gelu(sage_layer(torch.cat([h, h_up, h_down], dim=-1)))

            Q_t = F.relu(self.out_proj(h).squeeze(-1))
            outputs.append(Q_t)

        return torch.stack(outputs, dim=-1)


class FloodAwareSCGSNO_WS(nn.Module):
    """K-regime SCGSNO with warm start support.

    All K regimes computed in parallel via batched FFT.
    Gradient checkpointing used during training to save memory.
    """

    def __init__(self, hidden_dim=64, n_regimes=3, n_feat=_DEFAULT_N_FEAT,
                 gnn_layers=0, anchored=False, smooth_w=0, cnn_dilation_max=8,
                 cnn_attr_channels=0, cnn_embed_dim=32,
                 n_node_embed=0):
        super().__init__()
        self.n_iter = 10
        self.K = n_regimes
        self.anchored = anchored
        self.smooth_w = smooth_w  # kernel size for regime weight smoothing (0=off)
        self.cnn_attr_channels = cnn_attr_channels  # 0=Q only, 1=Q+uparea, 2=Q+uparea+slope
        self.n_node_embed = n_node_embed

        # Per-node learnable embeddings (violates separation principle Level 1)
        # Set n_node_embed > 0 to enable. Used as ablation baseline.
        self.node_embed = None
        if n_node_embed > 0:
            self.node_embed = nn.Embedding(n_node_embed, hidden_dim)

        self.gnn_pre = None
        enc_in = n_feat
        if gnn_layers > 0:
            self.gnn_pre = GNNPreEncoder(n_feat, hidden_dim, n_layers=gnn_layers)
            enc_in = hidden_dim

        self.enc = nn.Sequential(
            nn.Linear(enc_in, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )

        self.c2_head = nn.Linear(hidden_dim, n_regimes)
        self.c3_head = nn.Linear(hidden_dim, n_regimes)
        self.c4_head = nn.Linear(hidden_dim, n_regimes)

        # When anchored, init heads so sigmoid(output)=0.5 → multiplier=1.0 (identity)
        # Default Xavier init is fine: sigmoid(~0) ≈ 0.5

        # Dilated temporal CNN for regime weight estimation
        embed_dim = cnn_embed_dim
        cnn_in_channels = 1 + cnn_attr_channels  # 1=Q_norm, +2 for uparea+slope
        dilations = [1, 2, 4, cnn_dilation_max]
        layers = []
        for i, d in enumerate(dilations):
            in_c = cnn_in_channels if i == 0 else embed_dim
            pad = (7 - 1) * d // 2  # causal-like padding
            layers.extend([
                nn.Conv1d(in_c, embed_dim, kernel_size=7, padding=pad, dilation=d),
                nn.GELU(),
            ])
        self.temporal_embed = nn.Sequential(*layers)
        self.regime_head = nn.Conv1d(embed_dim, n_regimes, kernel_size=1)

        self._N_dense = None
        self._N_coo = None  # cached sparse COO version of N
        self._SPARSE_THRESHOLD = 200  # use sparse matmul when m > this

    @property
    def N(self):
        return self._N_dense

    @N.setter
    def N(self, value):
        self._N_dense = value
        self._N_coo = None  # invalidate cache

    def _get_N_matmul(self, Q_flat):
        """N @ Q_flat using sparse COO when beneficial, dense otherwise."""
        m = Q_flat.shape[0]
        if m > self._SPARSE_THRESHOLD:
            if self._N_coo is None:
                self._N_coo = self._N_dense.to_sparse_coo().coalesce()
            # Sparse CUDA has no fp16 kernel; disable autocast for this op
            with torch.amp.autocast('cuda', enabled=False):
                return torch.sparse.mm(self._N_coo, Q_flat.float())
        return self._N_dense @ Q_flat

    def get_all_coeffs(self, h, anchors=None):
        if anchors is not None and self.anchored:
            # Multiplicative perturbation: c = c_anchor * sigmoid(MLP) * 2
            # When MLP output=0 → sigmoid=0.5 → multiplier=1.0 (no change)
            # Range: [0, 2*c_anchor] — preserves positivity, scale-invariant
            mult_c2 = torch.sigmoid(self.c2_head(h)).T * 2.0
            mult_c3 = torch.sigmoid(self.c3_head(h)).T * 2.0
            mult_c4 = torch.sigmoid(self.c4_head(h)).T * 2.0
            c2 = (anchors['c2'] * mult_c2).clamp(0.0, 1.5)
            c3 = (anchors['c3'] * mult_c3).clamp(-1.0, 0.99)
            c4 = (anchors['c4'] * mult_c4).clamp(0.1, 2.0)
        else:
            # Original learned-from-scratch mode
            c2 = torch.sigmoid(self.c2_head(h)).T * 1.5
            c3 = torch.sigmoid(self.c3_head(h)).T * 0.98 + 0.01
            c4 = torch.sigmoid(self.c4_head(h)).T * 1.9 + 0.1
        c1 = 1.0 - c2 - c3
        return c1, c2, c3, c4

    def _batched_iter(self, Q_all, H_all, c1, c2, c4, qp, Q_homo, n_fft, Tw):
        """One iteration for all K regimes in parallel with warm start."""
        K, m, _ = Q_all.shape
        # Single matmul: reshape [K,m,Tw]->[m,K*Tw], one mm, reshape back
        Q_flat = Q_all.permute(1, 0, 2).reshape(m, K * Tw)
        up_flat = self._get_N_matmul(Q_flat)
        upstream = up_flat.reshape(m, K, Tw).permute(1, 0, 2)

        # Time-shifted upstream: upstream_prev[t] = upstream[t-1], with upstream_prev[0] = 0
        upstream_prev = F.pad(upstream[:, :, :-1], (1, 0))

        u = c1[:, :, None] * upstream + c2[:, :, None] * upstream_prev + c4[:, :, None] * qp.unsqueeze(0)

        Q_new = torch.fft.irfft(
            torch.fft.rfft(u, n=n_fft, dim=-1) * H_all,
            n=n_fft, dim=-1)[:, :, :Tw]

        Q_new = Q_new + Q_homo

        return Q_new.clamp(min=0, max=1e6)

    def forward(self, qp, a, Q_init=None, anchors=None, node_indices=None):
        """
        qp: [m, T] lateral inflow
        a:  [m, N_FEAT] node attributes
        Q_init: [m] warm start initial condition (Q at t=-1 relative to window)
        anchors: dict with c1,c2,c3,c4 [K,m] from compute_mc_anchors (optional)
        node_indices: [m] global node IDs (for NodeEmbed ablation only)
        """
        m, Tw = qp.shape
        K = self.K
        # Sparse COO matmul used automatically for m > _SPARSE_THRESHOLD
        if self.gnn_pre is not None:
            a = self.gnn_pre(a, self.N)
        h = self.enc(a)

        # Add per-node learnable embeddings (ablation: violates Level 1)
        if self.node_embed is not None and node_indices is not None:
            h = h + self.node_embed(node_indices.clamp(max=self.n_node_embed - 1))

        c1, c2, c3, c4 = self.get_all_coeffs(h, anchors=anchors)

        # IIR kernel: h_t[t] = c3^t
        # n_fft must be >= Tw. Cap at 4096 for memory (c3^1696 < 1e-15).
        n_fft = min(2 * Tw, 4096)
        t_idx = torch.arange(Tw, device=qp.device, dtype=qp.dtype)
        h_t = torch.exp(t_idx[None, None, :] * torch.log(c3.clamp(1e-8))[:, :, None])
        H_all = torch.fft.rfft(h_t, n=n_fft, dim=-1)

        # Warm start homogeneous solution: c3^(t+1) * Q_init = c3 * h_t * Q_init
        if Q_init is not None:
            Q_homo = Q_init[None, :, None] * c3[:, :, None] * h_t  # [K, m, T]
        else:
            Q_homo = torch.zeros(K, m, Tw, device=qp.device)

        # Initial routing (headwater-only)
        qp_K = qp.unsqueeze(0).expand(K, -1, -1)
        Q_all = torch.fft.irfft(
            torch.fft.rfft(c4[:, :, None] * qp_K, n=n_fft, dim=-1) * H_all,
            n=n_fft, dim=-1)[:, :, :Tw]
        Q_all = (Q_all + Q_homo).clamp(min=0)

        # Iterative spatial propagation
        for _ in range(self.n_iter):
            if self.training:
                Q_all = cp.checkpoint(self._batched_iter, Q_all, H_all,
                                      c1, c2, c4, qp, Q_homo, n_fft, Tw,
                                      use_reentrant=False)
            else:
                Q_all = self._batched_iter(Q_all, H_all, c1, c2, c4, qp, Q_homo, n_fft, Tw)

        # Temporal regime weights — use post-iteration Q_all as CNN input
        # so downstream nodes see actual routed flow with wave dynamics,
        # not just local q' or instantaneous accumulation
        Q_cnn = Q_all.mean(dim=0).detach()  # [m, Tw] average across K regimes
        Q_cnn_mean = Q_cnn.mean(dim=1, keepdim=True).clamp(1e-6)
        Q_cnn_norm = Q_cnn / Q_cnn_mean
        if self.cnn_attr_channels >= 2:
            # Q + uparea + slope
            uparea_ch = a[:, 6:7].unsqueeze(-1).expand(-1, -1, Tw)  # [m, 1, Tw]
            slope_ch = a[:, 0:1].unsqueeze(-1).expand(-1, -1, Tw)   # [m, 1, Tw]
            cnn_input = torch.cat([Q_cnn_norm.unsqueeze(1), uparea_ch, slope_ch], dim=1)
        elif self.cnn_attr_channels == 1:
            # Q + uparea only
            uparea_ch = a[:, 6:7].unsqueeze(-1).expand(-1, -1, Tw)  # [m, 1, Tw]
            cnn_input = torch.cat([Q_cnn_norm.unsqueeze(1), uparea_ch], dim=1)
        else:
            cnn_input = Q_cnn_norm.unsqueeze(1)  # [m, 1, Tw]
        embed = self.temporal_embed(cnn_input)
        w = F.softmax(self.regime_head(embed), dim=1)

        # Optional temporal smoothing of regime weights to suppress oscillations
        if self.smooth_w > 0:
            ks = self.smooth_w
            pad = ks // 2
            # Smooth along time dim: w is [m, K, Tw]
            m_w, K_w, Tw_w = w.shape
            w_flat = w.reshape(m_w * K_w, 1, Tw_w)
            w_flat = F.avg_pool1d(w_flat, kernel_size=ks, stride=1, padding=pad)
            w = w_flat[:, 0, :Tw_w].reshape(m_w, K_w, Tw_w)
            # Re-normalize after smoothing
            w = w / w.sum(dim=1, keepdim=True).clamp(1e-8)

        # Store regime weight temporal derivative for optional smoothness loss
        self._w_smooth_loss = torch.diff(w, dim=-1).pow(2).mean()

        w_perm = w.permute(1, 0, 2)
        Q = (w_perm * Q_all).sum(dim=0)

        return F.relu(Q)


class FloodAwareSCGSNO_WS_Sparse(FloodAwareSCGSNO_WS):
    """Sparse-N variant for full-graph inference (50k+ nodes).

    Uses sparse matmul instead of dense bmm, and chunked temporal
    embedding to fit in GPU memory.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.N_sparse = None

    def _sparse_matmul(self, Q_all):
        """Sparse N @ Q_all for each regime, replacing dense bmm."""
        K = Q_all.shape[0]
        return torch.stack([
            torch.sparse.mm(self.N_sparse, Q_all[k]) for k in range(K)
        ])

    def forward(self, qp, a, Q_init=None, progress_interval=50, outlet_idx=None):
        """
        Full forward pass with sparse N and chunked temporal embedding.

        qp: [m, T] lateral inflow
        a:  [m, N_FEAT] node attributes
        Q_init: [m] warm start initial condition
        progress_interval: print progress every N iterations (0 to disable)
        outlet_idx: node index for progress reporting
        """
        m, Tw = qp.shape
        K = self.K
        h = self.enc(a)

        c1, c2, c3, c4 = self.get_all_coeffs(h)

        # IIR kernel: h_t[t] = c3^t
        # n_fft must be >= Tw. Cap at 4096 for memory (c3^1696 < 1e-15).
        n_fft = min(2 * Tw, 4096)
        t_idx = torch.arange(Tw, device=qp.device, dtype=qp.dtype)
        h_t = torch.exp(t_idx[None, None, :] * torch.log(c3.clamp(1e-8))[:, :, None])
        H_all = torch.fft.rfft(h_t, n=n_fft, dim=-1)

        # Warm start homogeneous solution
        if Q_init is not None:
            Q_homo = Q_init[None, :, None] * c3[:, :, None] * h_t
        else:
            Q_homo = torch.zeros(K, m, Tw, device=qp.device)

        del h_t  # free memory

        # Initial routing (per-node, no spatial coupling)
        qp_K = qp.unsqueeze(0).expand(K, -1, -1)
        Q_all = torch.fft.irfft(
            torch.fft.rfft(c4[:, :, None] * qp_K, n=n_fft, dim=-1) * H_all,
            n=n_fft, dim=-1)[:, :, :Tw]
        Q_all = (Q_all + Q_homo).clamp(min=0)

        # Iterative spatial propagation with sparse N
        for it in range(self.n_iter):
            upstream = self._sparse_matmul(Q_all)
            upstream_prev = torch.zeros_like(upstream)
            upstream_prev[:, :, 1:] = upstream[:, :, :-1]

            u = (c1[:, :, None] * upstream
                 + c2[:, :, None] * upstream_prev
                 + c4[:, :, None] * qp.unsqueeze(0))

            del upstream, upstream_prev

            Q_all = torch.fft.irfft(
                torch.fft.rfft(u, n=n_fft, dim=-1) * H_all,
                n=n_fft, dim=-1)[:, :, :Tw]

            del u

            Q_all = (Q_all + Q_homo).clamp(min=0, max=1e6)

            if progress_interval and (it + 1) % progress_interval == 0:
                device = qp.device
                mem_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else 0
                q_info = ""
                if outlet_idx is not None:
                    q_info = f"  Q_outlet={Q_all[0, outlet_idx, -1]:.2f}"
                print(f"    iter {it+1}/{self.n_iter}{q_info}  mem={mem_gb:.1f}GB")

        del H_all, Q_homo  # free before temporal embedding

        # Post-iteration Q_all as CNN input (sparse variant)
        Q_cnn = Q_all.mean(dim=0).detach()  # [m, Tw]
        Q_cnn_mean = Q_cnn.mean(dim=1, keepdim=True).clamp(1e-6)
        qp_norm = Q_cnn / Q_cnn_mean

        chunk_size = 10000
        w_full = torch.zeros(m, K, Tw, device=qp.device)
        for i in range(0, m, chunk_size):
            j = min(i + chunk_size, m)
            embed_chunk = self.temporal_embed(qp_norm[i:j].unsqueeze(1))
            w_full[i:j] = F.softmax(self.regime_head(embed_chunk), dim=1)

        del qp_norm

        # Weighted sum across regimes
        w_perm = w_full.permute(1, 0, 2)  # [K, m, T]
        Q = (w_perm * Q_all).sum(dim=0)   # [m, T]

        return F.relu(Q)

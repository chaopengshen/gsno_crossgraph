"""FloodAwareSCGSNO_WS_QB: Option B — use post-iteration Q_all as CNN input.

Instead of estimating regime weights from raw lateral inflow qp (which is tiny
for downstream nodes), this variant feeds the model's own routed Q_all (averaged
across K regimes, detached) into the temporal CNN.  This lets the CNN see actual
flow magnitude at every node, enabling correct regime estimation for large rivers.

The .detach() on Q_mean prevents gradient from flowing back through the iteration
loop via the CNN path, keeping training stable.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from .config import N_FEAT as _DEFAULT_N_FEAT

# dMC physical constants
_DT = 3600.0       # timestep [s]
_X_STORAGE = 0.3   # storage coefficient


# Re-export compute_mc_anchors from the base module so callers can import it here too
from .scgsno_model import compute_mc_anchors, GNNPreEncoder


class FloodAwareSCGSNO_WS_QB(nn.Module):
    """K-regime SCGSNO with warm start — Option B (Q_all-based regime weights).

    Identical to FloodAwareSCGSNO_WS except the temporal CNN input:
    instead of raw qp, it uses Q_all.mean(dim=0).detach() after the
    iteration loop, so the CNN sees actual routed flow magnitude.

    All K regimes computed in parallel via batched FFT.
    Gradient checkpointing used during training to save memory.
    """

    def __init__(self, hidden_dim=64, n_regimes=3, n_feat=_DEFAULT_N_FEAT,
                 gnn_layers=0, anchored=False):
        super().__init__()
        self.n_iter = 10
        self.K = n_regimes
        self.anchored = anchored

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

        # Dilated temporal CNN for regime weight estimation
        embed_dim = 32
        self.temporal_embed = nn.Sequential(
            nn.Conv1d(1, embed_dim, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=7, padding=6, dilation=2),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=7, padding=12, dilation=4),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=7, padding=24, dilation=8),
            nn.GELU(),
        )
        self.regime_head = nn.Conv1d(embed_dim, n_regimes, kernel_size=1)

        self.N = None

    def get_all_coeffs(self, h, anchors=None):
        if anchors is not None and self.anchored:
            mult_c2 = torch.sigmoid(self.c2_head(h)).T * 2.0
            mult_c3 = torch.sigmoid(self.c3_head(h)).T * 2.0
            mult_c4 = torch.sigmoid(self.c4_head(h)).T * 2.0
            c2 = (anchors['c2'] * mult_c2).clamp(0.0, 1.5)
            c3 = (anchors['c3'] * mult_c3).clamp(-1.0, 0.99)
            c4 = (anchors['c4'] * mult_c4).clamp(0.1, 2.0)
        else:
            c2 = torch.sigmoid(self.c2_head(h)).T * 1.5
            c3 = torch.sigmoid(self.c3_head(h)).T * 0.98 + 0.01
            c4 = torch.sigmoid(self.c4_head(h)).T * 1.9 + 0.1
        c1 = 1.0 - c2 - c3
        return c1, c2, c3, c4

    def _batched_iter(self, Q_all, H_all, c1, c2, c4, qp, Q_homo, n_fft, Tw):
        """One iteration for all K regimes in parallel with warm start."""
        K, m, _ = Q_all.shape
        upstream = torch.bmm(self.N.unsqueeze(0).expand(K, -1, -1), Q_all)
        upstream_prev = torch.zeros_like(upstream)
        upstream_prev[:, :, 1:] = upstream[:, :, :-1]

        u = c1[:, :, None] * upstream + c2[:, :, None] * upstream_prev + c4[:, :, None] * qp.unsqueeze(0)

        Q_new = torch.fft.irfft(
            torch.fft.rfft(u, n=n_fft, dim=-1) * H_all,
            n=n_fft, dim=-1)[:, :, :Tw]

        # Add warm start homogeneous solution: c3^(t+1) * Q_init
        Q_new = Q_new + Q_homo

        return Q_new.clamp(min=0, max=1e6)

    def forward(self, qp, a, Q_init=None, anchors=None):
        """
        qp: [m, T] lateral inflow
        a:  [m, N_FEAT] node attributes
        Q_init: [m] warm start initial condition (Q at t=-1 relative to window)
        anchors: dict with c1,c2,c3,c4 [K,m] from compute_mc_anchors (optional)
        """
        m, Tw = qp.shape
        K = self.K
        if self.gnn_pre is not None:
            a = self.gnn_pre(a, self.N)
        h = self.enc(a)

        c1, c2, c3, c4 = self.get_all_coeffs(h, anchors=anchors)

        # IIR kernel: h_t[t] = c3^t
        t_idx = torch.arange(Tw, device=qp.device, dtype=qp.dtype)
        h_t = torch.exp(t_idx[None, None, :] * torch.log(c3.clamp(1e-8))[:, :, None])
        n_fft = 2 * Tw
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

        # ── Option B: Temporal regime weights from post-iteration Q_all ──
        # Average across K regimes, detach to prevent gradient flowing back
        # through the iteration loop via the CNN path.
        Q_mean = Q_all.mean(dim=0).detach()       # [m, Tw]
        Q_mean_norm = Q_mean / Q_mean.mean(dim=1, keepdim=True).clamp(1e-6)
        embed = self.temporal_embed(Q_mean_norm.unsqueeze(1))  # [m, 1, Tw] -> [m, D, Tw]
        w = F.softmax(self.regime_head(embed), dim=1)          # [m, K, Tw]

        w_perm = w.permute(1, 0, 2)  # [K, m, Tw]
        Q = (w_perm * Q_all).sum(dim=0)

        return F.relu(Q)

"""PhysicsSCGSNO_WS: K-regime SCGSNO with physics-grounded coefficients.

c1/c2/c3/c4 are precomputed from Muskingum-Cunge at K discharge
percentiles.  Only the temporal CNN (regime blending weights) is learned.
The routing engine is identical to FloodAwareSCGSNO_WS.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp


class PhysicsSCGSNO_WS(nn.Module):
    """Physics-grounded K-regime SCGSNO with warm start.

    Differences from FloodAwareSCGSNO_WS:
      - No encoder MLP or coefficient heads
      - c1/c2/c3/c4 are passed in as forward() arguments
      - Only the temporal CNN for regime blending is learned (~22K params)
    """

    def __init__(self, n_regimes=3):
        super().__init__()
        self.n_iter = 10
        self.K = n_regimes

        # Temporal CNN for regime weights (same as FloodAwareSCGSNO_WS)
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

    def _batched_iter(self, Q_all, H_all, c1, c2, c4, qp, Q_homo, n_fft, Tw):
        """One spatial propagation iteration for all K regimes."""
        K, m, _ = Q_all.shape
        upstream = torch.bmm(self.N.unsqueeze(0).expand(K, -1, -1), Q_all)
        upstream_prev = torch.zeros_like(upstream)
        upstream_prev[:, :, 1:] = upstream[:, :, :-1]

        u = c1[:, :, None] * upstream + c2[:, :, None] * upstream_prev + c4[:, :, None] * qp.unsqueeze(0)

        Q_new = torch.fft.irfft(
            torch.fft.rfft(u, n=n_fft, dim=-1) * H_all,
            n=n_fft, dim=-1)[:, :, :Tw]

        Q_new = Q_new + Q_homo
        return Q_new.clamp(min=0, max=1e6)

    def forward(self, qp, c1, c2, c3, c4, Q_init=None):
        """
        qp:   [m, T] lateral inflow
        c1-4: [K, m] precomputed MC coefficients at K percentile levels
        Q_init: [m] warm start initial condition
        """
        m, Tw = qp.shape
        K = self.K

        # IIR kernel: h_t[t] = c3^t
        t_idx = torch.arange(Tw, device=qp.device, dtype=qp.dtype)
        h_t = torch.exp(t_idx[None, None, :] * torch.log(c3.clamp(1e-8))[:, :, None])
        n_fft = 2 * Tw
        H_all = torch.fft.rfft(h_t, n=n_fft, dim=-1)

        # Warm start homogeneous solution: c3^(t+1) * Q_init
        if Q_init is not None:
            Q_homo = Q_init[None, :, None] * c3[:, :, None] * h_t  # [K, m, T]
        else:
            Q_homo = torch.zeros(K, m, Tw, device=qp.device)

        # Initial routing (per-node, no spatial coupling)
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

        # Temporal regime weights (same CNN as FloodAwareSCGSNO_WS)
        qp_mean = qp.mean(dim=1, keepdim=True).clamp(1e-6)
        qp_norm = qp / qp_mean
        embed = self.temporal_embed(qp_norm.unsqueeze(1))
        w = F.softmax(self.regime_head(embed), dim=1)

        w_perm = w.permute(1, 0, 2)
        Q = (w_perm * Q_all).sum(dim=0)

        return F.relu(Q)

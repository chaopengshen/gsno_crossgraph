#!/usr/bin/env python3
"""SepGFNO-Sequential model variant for river routing.

This class is checkpoint-compatible with ``scripts.river.models.scgsno_model.FloodAwareSCGSNO_WS``.
It preserves the coefficient heads, K regimes, sparse spatial propagation,
propagation rounds, and regime-blending CNN. The only changed operation is the
FFT-based IIR recurrence evaluation, which is replaced by an explicit time loop.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import sys


from scripts.river.models.scgsno_model import FloodAwareSCGSNO_WS


class SepGFNOSequential(FloodAwareSCGSNO_WS):
    """FloodAwareSCGSNO_WS with explicit sequential recurrence evaluation."""

    def _sequential_iir(self, u: torch.Tensor, c3: torch.Tensor, q_init: torch.Tensor | None) -> torch.Tensor:
        """Evaluate Q[t] = u[t] + c3 * Q[t-1] for all regimes and nodes.

        Args:
            u: [K, m, T] forcing term.
            c3: [K, m] recurrence coefficient.
            q_init: [K, m] initial Q at t=-1, or None for zero initialization.

        Returns:
            [K, m, T] recurrent response.
        """
        K, m, Tw = u.shape
        if q_init is None:
            prev = u.new_zeros(K, m)
        else:
            prev = q_init

        out = []
        for t in range(Tw):
            prev = u[:, :, t] + c3 * prev
            out.append(prev)
        return torch.stack(out, dim=-1)

    def _batched_iter(self, Q_all, H_all, c1, c2, c4, qp, Q_homo, n_fft, Tw):
        """One spatial propagation iteration with sequential IIR evaluation."""
        del H_all, Q_homo, n_fft
        K, m, _ = Q_all.shape

        Q_flat = Q_all.permute(1, 0, 2).reshape(m, K * Tw)
        up_flat = self._get_N_matmul(Q_flat)
        upstream = up_flat.reshape(m, K, Tw).permute(1, 0, 2)
        upstream_prev = F.pad(upstream[:, :, :-1], (1, 0))

        u = c1[:, :, None] * upstream + c2[:, :, None] * upstream_prev + c4[:, :, None] * qp.unsqueeze(0)
        q_init = None
        if getattr(self, "_seq_q_init", None) is not None:
            q_init = self._seq_q_init
        Q_new = self._sequential_iir(u, self._seq_c3, q_init)
        return Q_new.clamp(min=0, max=1e6)

    def forward(self, qp, a, Q_init=None, anchors=None, node_indices=None):
        """
        Same interface and behavior as FloodAwareSCGSNO_WS.forward, except the
        temporal recurrence is evaluated with an explicit loop instead of FFT.
        """
        m, Tw = qp.shape
        K = self.K

        if self.gnn_pre is not None:
            a = self.gnn_pre(a, self.N)
        h = self.enc(a)

        if self.node_embed is not None and node_indices is not None:
            h = h + self.node_embed(node_indices.clamp(max=self.n_node_embed - 1))

        c1, c2, c3, c4 = self.get_all_coeffs(h, anchors=anchors)
        self._seq_c3 = c3

        if Q_init is not None:
            q_init = Q_init[None, :].expand(K, -1)
        else:
            q_init = None
        self._seq_q_init = q_init

        qp_K = qp.unsqueeze(0).expand(K, -1, -1)
        Q_all = self._sequential_iir(c4[:, :, None] * qp_K, c3, q_init).clamp(min=0)

        for _ in range(self.n_iter):
            Q_all = self._batched_iter(Q_all, None, c1, c2, c4, qp, None, None, Tw)

        Q_cnn = Q_all.mean(dim=0).detach()
        Q_cnn_mean = Q_cnn.mean(dim=1, keepdim=True).clamp(1e-6)
        Q_cnn_norm = Q_cnn / Q_cnn_mean
        if self.cnn_attr_channels >= 2:
            uparea_ch = a[:, 6:7].unsqueeze(-1).expand(-1, -1, Tw)
            slope_ch = a[:, 0:1].unsqueeze(-1).expand(-1, -1, Tw)
            cnn_input = torch.cat([Q_cnn_norm.unsqueeze(1), uparea_ch, slope_ch], dim=1)
        elif self.cnn_attr_channels == 1:
            uparea_ch = a[:, 6:7].unsqueeze(-1).expand(-1, -1, Tw)
            cnn_input = torch.cat([Q_cnn_norm.unsqueeze(1), uparea_ch], dim=1)
        else:
            cnn_input = Q_cnn_norm.unsqueeze(1)

        embed = self.temporal_embed(cnn_input)
        w = F.softmax(self.regime_head(embed), dim=1)

        if self.smooth_w > 0:
            ks = self.smooth_w
            pad = ks // 2
            m_w, K_w, Tw_w = w.shape
            w_flat = w.reshape(m_w * K_w, 1, Tw_w)
            w_flat = F.avg_pool1d(w_flat, kernel_size=ks, stride=1, padding=pad)
            w = w_flat[:, 0, :Tw_w].reshape(m_w, K_w, Tw_w)
            w = w / w.sum(dim=1, keepdim=True).clamp(1e-8)

        self._w_smooth_loss = torch.diff(w, dim=-1).pow(2).mean()
        Q = (w.permute(1, 0, 2) * Q_all).sum(dim=0)
        return F.relu(Q)

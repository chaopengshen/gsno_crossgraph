"""GraphSAGE+GRU baseline for river routing experiments."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphSAGERiverGRU(nn.Module):
    """Direct graph-temporal baseline using GraphSAGE-style message passing and a GRU."""

    supports_anchors = False

    def __init__(
        self,
        hidden_dim=64,
        n_regimes=1,
        n_feat=11,
        gnn_layers=0,
        anchored=False,
        smooth_w=0,
        cnn_dilation_max=8,
        cnn_attr_channels=0,
        cnn_embed_dim=32,
        q_logit_cap=20.0,
        q_max=1e6,
    ):
        super().__init__()
        del anchored, smooth_w, cnn_dilation_max, cnn_attr_channels, cnn_embed_dim
        self.K = n_regimes
        self.n_iter = 1
        self.hidden_dim = hidden_dim
        self.sage_layers = max(1, gnn_layers if gnn_layers > 0 else 2)
        self.q_logit_cap = float(q_logit_cap)
        self.q_max = float(q_max)

        self.attr_encoder = nn.Sequential(
            nn.Linear(n_feat, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.input_encoder = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.sage_mlps = nn.ModuleList(
            nn.Sequential(
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(self.sage_layers)
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.base_mix = nn.Linear(hidden_dim * 2, 2)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.init_q_proj = nn.Linear(1, hidden_dim)

        # Start from a stable residual routing baseline:
        # base_mix -> 0.5*prev_q + 0.5*qp, readout delta -> 0.
        nn.init.zeros_(self.base_mix.weight)
        nn.init.zeros_(self.base_mix.bias)
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

        self._N_dense = None
        self._N_coo = None
        self._N_t_dense = None
        self._N_t_coo = None
        self._up_deg = None
        self._down_deg = None
        self._SPARSE_THRESHOLD = 200

    @property
    def N(self):
        return self._N_dense

    @N.setter
    def N(self, value):
        if isinstance(value, dict):
            self._N_dense = value.get("dense")
            self._N_coo = value.get("sparse")
            self._N_t_dense = value.get("dense_t")
            self._N_t_coo = value.get("sparse_t")
            self._up_deg = value.get("up_deg")
            self._down_deg = value.get("down_deg")
            return

        self._N_dense = value
        self._N_coo = None
        self._N_t_dense = None
        self._N_t_coo = None
        if value is None:
            self._up_deg = None
            self._down_deg = None
        else:
            self._up_deg = value.sum(dim=1, keepdim=True).clamp(min=1.0)
            self._down_deg = value.sum(dim=0, keepdim=True).T.clamp(min=1.0)

    def _matmul(self, mat, mat_coo, x):
        if x.shape[0] > self._SPARSE_THRESHOLD:
            if mat_coo is None:
                mat_coo = mat.to_sparse_coo().coalesce()
            if x.is_cuda:
                with torch.amp.autocast("cuda", enabled=False):
                    y = torch.sparse.mm(mat_coo, x.float())
            else:
                y = torch.sparse.mm(mat_coo, x.float())
            return y.to(x.dtype), mat_coo
        return mat @ x, mat_coo

    def _graph_sage_step(self, hidden, static_emb):
        up, self._N_coo = self._matmul(self._N_dense, self._N_coo, hidden)
        if self._N_t_dense is None and self._N_dense is not None:
            self._N_t_dense = self._N_dense.T
        down, self._N_t_coo = self._matmul(self._N_t_dense, self._N_t_coo, hidden)
        up = up / self._up_deg
        down = down / self._down_deg

        h = hidden
        for mlp in self.sage_mlps:
            h = h + mlp(torch.cat([h, up, down, static_emb], dim=-1))
        return h

    def forward(self, qp, a, Q_init=None, anchors=None, flow_scale=None):
        del anchors
        m, tw = qp.shape
        static_emb = self.attr_encoder(a)
        if flow_scale is None:
            flow_scale = qp.new_ones(m)
        flow_scale = flow_scale.reshape(m).clamp(min=1e-3)

        if Q_init is None:
            prev_q = qp.new_zeros(m)
        else:
            prev_q = Q_init.clamp(min=0)

        prev_q_norm = prev_q / flow_scale
        h = static_emb + self.init_q_proj(torch.log1p(prev_q_norm).unsqueeze(-1))
        outputs = []
        self._w_smooth_loss = qp.new_zeros(())

        for t in range(tw):
            qp_t = qp[:, t].clamp(min=0)
            qp_t_norm = qp_t / flow_scale
            prev_q_norm = prev_q / flow_scale
            dyn = torch.cat(
                [
                    static_emb,
                    torch.log1p(qp_t_norm).unsqueeze(-1),
                    torch.log1p(prev_q_norm).unsqueeze(-1),
                ],
                dim=-1,
            )
            x_t = self.input_encoder(dyn)
            msg = self._graph_sage_step(h, static_emb)
            h = self.gru(msg + x_t, h)
            hx = torch.cat([h, x_t], dim=-1)
            base_w = torch.sigmoid(self.base_mix(hx))
            base_q_norm = base_w[:, 0] * prev_q_norm + base_w[:, 1] * qp_t_norm
            delta_q = self.readout(hx).squeeze(-1)
            q_logits = (base_q_norm + delta_q).clamp(
                min=-self.q_logit_cap, max=self.q_logit_cap
            )
            q_t_norm = F.softplus(q_logits)
            q_t = (q_t_norm * flow_scale).clamp(min=0.0, max=self.q_max)
            outputs.append(q_t)
            prev_q = q_t

        return torch.stack(outputs, dim=1)

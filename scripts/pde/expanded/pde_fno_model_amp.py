#!/usr/bin/env python3
"""
Cross-geometry PDE solver with temporal FFT (like river GFNO).

Architecture:
  1. Encode: MLP([x, y, boundary_feats]) → per-node embedding h (graph-free)
  2. Lift input field: ω(N, T_in) → hidden (N, T_in, d)
  3. Temporal FFT: hidden → frequency domain (N, k_t, d)
  4. Learned kernel in time-frequency: MLP per frequency (graph-free)
  5. Spatial message passing: A@h at each frequency (fixed graph operator)
  6. Inverse FFT → spatial domain (N, T_out, d)
  7. Decode: MLP → ω_predicted (N, T_out)

Graph enters ONLY through fixed A@ operator.
Temporal FFT processes all timesteps at once — no autoregression.
All learned parameters are graph-independent → cross-geometry transfer.

Comparison:
  - GSNO: spatial Φ (graph Laplacian) + temporal FFT → spectral kernel R_ϕ
    → Φ is geometry-specific, R_ϕ doesn't transfer across geometries
  - Ours: spatial A@ (message passing) + temporal FFT → learned kernel
    → A@ is fixed operator, kernel is graph-free → transfers across geometries
"""
from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path

from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import argparse
import math
import numpy as np
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict


# ----------------------------------------------------------------------
# PDE-Refiner: minimal DDPM v-prediction scheduler.
# Port of diffusers DDPMScheduler with prediction_type=v_prediction.
# Lippe et al., NeurIPS 2023 (arXiv:2308.05732).
# ----------------------------------------------------------------------
class RefinerScheduler:
    def __init__(self, num_refinement_steps=3, min_noise_std=4e-7, device='cpu'):
        K = num_refinement_steps
        self.K = K
        self.num_train_timesteps = K + 1
        betas = [float(min_noise_std) ** (k / K) for k in reversed(range(K + 1))]
        self.betas = torch.tensor(betas, dtype=torch.float32, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.timesteps = torch.arange(K, -1, -1, dtype=torch.long, device=device)
    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.timesteps = self.timesteps.to(device)
        return self
    def add_noise(self, y, noise, k):
        ac = self.alphas_cumprod.to(y.device)[k]
        while ac.ndim < y.ndim:
            ac = ac.unsqueeze(-1)
        return ac.sqrt() * y + (1 - ac).sqrt() * noise
    def step(self, v_pred, k, y_noised):
        device = y_noised.device
        ac = self.alphas_cumprod.to(device)
        k = int(k)
        ac_k = ac[k]
        x0_pred = ac_k.sqrt() * y_noised - (1 - ac_k).sqrt() * v_pred
        if k == 0:
            return type('S', (), {'prev_sample': x0_pred})()
        ac_prev = ac[k - 1]
        eps_pred = (1 - ac_k).sqrt() * y_noised + ac_k.sqrt() * v_pred
        beta_k = self.betas.to(device)[k]
        var = beta_k * (1 - ac_prev) / (1 - ac_k)
        var = var.clamp_min(1e-20)
        mean = ac_prev.sqrt() * x0_pred + (1 - ac_prev - var).clamp_min(0.0).sqrt() * eps_pred
        noise = torch.randn_like(y_noised)
        prev_sample = mean + var.sqrt() * noise
        return type('S', (), {'prev_sample': prev_sample})()


def _sinusoidal_embed(t, dim):
    device = t.device
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=device) / half)
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


# -----------------------------------------------------------------------
# Data (reuse from pde_separation_model)
# -----------------------------------------------------------------------

def load_nse_data(path):
    d = torch.load(path, weights_only=False)
    return {
        'omega': d['omega_history'],
        'vertices': d['vertices'],
        'triangles': d['triangles'],
        'metadata': d['metadata'],
    }


def build_adjacency(triangles, n_nodes):
    A = torch.zeros(n_nodes, n_nodes)
    for tri in triangles:
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i+1) % 3])
            A[a, b] = 1.0
            A[b, a] = 1.0
    A = A + torch.eye(n_nodes)
    d = A.sum(dim=1)
    d_inv_sqrt = 1.0 / torch.sqrt(d + 1e-8)
    return A * d_inv_sqrt.unsqueeze(1) * d_inv_sqrt.unsqueeze(0)


def build_derivative_operators(vertices, k_neighbors=16):
    """Build spatial derivative operators from mesh node positions.

    Same method as the NSE solver's RobustDerivativeCalculator:
    RBF-weighted least squares on k nearest neighbors.

    Returns Wx, Wy, Laplacian (Wxx+Wyy) as (N, N) sparse-ish matrices.
    All are fixed, non-learned operators — computable on any mesh.
    """
    from scipy.spatial import KDTree
    vertices_np = vertices.numpy() if torch.is_tensor(vertices) else vertices
    n = len(vertices_np)
    tree = KDTree(vertices_np)

    Wx = torch.zeros(n, n)
    Wy = torch.zeros(n, n)
    Lap = torch.zeros(n, n)  # Wxx + Wyy

    for i in range(n):
        dists, indices = tree.query(vertices_np[i], k=k_neighbors)
        Xi = torch.tensor(vertices_np[indices] - vertices_np[i], dtype=torch.float32)
        xi, yi = Xi[:, 0], Xi[:, 1]
        hi = 0.5 * torch.norm(Xi, dim=1).max()
        wi = torch.exp(-(xi**2 + yi**2) / (0.5 * hi)**2)

        A_mat = torch.stack([torch.ones_like(xi), xi, yi, xi**2, xi*yi, yi**2], dim=1)
        W_mat = torch.diag(wi)
        M = A_mat.T @ W_mat @ A_mat
        B = A_mat.T @ W_mat

        try:
            C = torch.linalg.solve(M, B)
            idx = torch.tensor(indices, dtype=torch.long)
            Wx[i, idx] = C[1]
            Wy[i, idx] = C[2]
            Lap[i, idx] = 2 * C[3] + 2 * C[5]  # Wxx + Wyy
        except:
            pass  # singular — skip (boundary corner cases)

    return Wx, Wy, Lap


def compute_boundary_features(vertices, triangles, n_nodes):
    edge_count = defaultdict(int)
    for tri in triangles.numpy():
        for i in range(3):
            edge = tuple(sorted((int(tri[i]), int(tri[(i+1) % 3]))))
            edge_count[edge] += 1
    boundary_edges = [(a, b) for (a, b), c in edge_count.items() if c == 1]
    boundary_nodes = set(idx for e in boundary_edges for idx in e)

    is_boundary = torch.zeros(n_nodes)
    is_boundary[list(boundary_nodes)] = 1.0

    normal = torch.zeros(n_nodes, 2)
    for a, b in boundary_edges:
        edge_vec = vertices[b] - vertices[a]
        n = torch.tensor([-edge_vec[1].item(), edge_vec[0].item()])
        n = n / (n.norm() + 1e-8)
        normal[a] += n
        normal[b] += n
    norms = normal.norm(dim=1, keepdim=True) + 1e-8
    normal = normal / norms
    normal[is_boundary == 0] = 0.0

    boundary_pos = vertices[list(boundary_nodes)]
    dist_to_boundary = torch.cdist(vertices, boundary_pos).min(dim=1).values
    dist_to_boundary = dist_to_boundary / (dist_to_boundary.max() + 1e-8)

    # Local curvature at boundary nodes: how much the normal changes
    # High curvature = corner/notch tip, zero = flat wall
    curvature = torch.zeros(n_nodes)
    bn_list = list(boundary_nodes)
    for a, b in boundary_edges:
        # Curvature ≈ |n_a - n_b| / edge_length
        edge_len = (vertices[a] - vertices[b]).norm() + 1e-8
        dn = (normal[a] - normal[b]).norm()
        curvature[a] += dn / edge_len
        curvature[b] += dn / edge_len
    # Normalize
    if curvature.max() > 0:
        curvature = curvature / (curvature.max() + 1e-8)

    # Boundary density: fraction of neighbors that are boundary nodes
    # Build raw adjacency for neighbor counting
    adj_raw = torch.zeros(n_nodes, n_nodes)
    for tri in triangles.numpy():
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i+1) % 3])
            adj_raw[a, b] = 1.0
            adj_raw[b, a] = 1.0
    degree = adj_raw.sum(dim=1) + 1e-8
    boundary_neighbor_count = adj_raw[:, bn_list].sum(dim=1) if bn_list else torch.zeros(n_nodes)
    boundary_density = boundary_neighbor_count / degree

    return torch.stack([
        is_boundary,        # 0: am I on the boundary?
        dist_to_boundary,   # 1: how far from boundary?
        normal[:, 0],       # 2: boundary normal x (0 for interior)
        normal[:, 1],       # 3: boundary normal y
        curvature,          # 4: boundary curvature (sharp corners = high)
        boundary_density,   # 5: fraction of neighbors on boundary
    ], dim=1)


# -----------------------------------------------------------------------
# Shared derivative computation
# -----------------------------------------------------------------------

def _compute_deriv_channels(omega_seq, B, N, T, deriv_ops, deriv_stats=None):
    """Compute normalized derivative channels from omega field.

    deriv_stats: tuple (dx_std, dy_std, lap_std) — global normalization stats.
    If None, raw (unnormalized) derivatives are returned.
    """
    if deriv_ops is not None:
        Wx, Wy, Lap = deriv_ops
        dw_dx = torch.bmm(Wx.unsqueeze(0).expand(B,-1,-1), omega_seq)
        dw_dy = torch.bmm(Wy.unsqueeze(0).expand(B,-1,-1), omega_seq)
        lap_w = torch.bmm(Lap.unsqueeze(0).expand(B,-1,-1), omega_seq)
        # Normalize by GLOBAL stats (computed once from training data)
        if deriv_stats is not None:
            dx_std, dy_std, lap_std = deriv_stats
            dw_dx = dw_dx / (dx_std + 1e-8)
            dw_dy = dw_dy / (dy_std + 1e-8)
            lap_w = lap_w / (lap_std + 1e-8)
        return dw_dx.unsqueeze(-1), dw_dy.unsqueeze(-1), lap_w.unsqueeze(-1)
    else:
        z = torch.zeros(B, N, T, 1, device=omega_seq.device)
        return z, z, z


def solve_poisson_exact(omega_seq, L_ii, interior_mask, boundary_mask, Wx, Wy, N):
    """Exact differentiable Poisson solve: ∇²ψ = -ω, ψ=0 on boundary.

    Uses torch.linalg.solve (differentiable) on the interior Laplacian.
    This gives the EXACT stream function and velocity — same as the numerical solver.
    The solve is a FIXED operator (precomputed L_ii); all learned params are in the FNO.

    Args:
        omega_seq: (B, N, T) vorticity
        L_ii: (N_interior, N_interior) — interior block of Laplacian
        interior_mask: (N,) bool
        boundary_mask: (N,) bool
        Wx, Wy: (N, N) derivative operators
        N: total number of nodes

    Returns: (B, N, T, 3) — [ψ, u, v]
    """
    B, N_full, T = omega_seq.shape
    device = omega_seq.device

    # Extract interior ω
    omega_interior = omega_seq[:, interior_mask, :]  # (B, N_int, T)

    # Reshape for batched solve: (B*T, N_int)
    BT = B * T
    rhs = -omega_interior.permute(0, 2, 1).reshape(BT, -1)  # (B*T, N_int)

    # Solve L_ii @ ψ_interior = -ω_interior
    # torch.linalg.solve handles batched RHS and is differentiable
    # Cast both to fp32 to avoid dtype mismatch under bf16 autocast (V100/RTX6000 + torch 2.7).
    psi_interior = torch.linalg.solve(L_ii.float(), rhs.T.float()).T.to(rhs.dtype)  # (B*T, N_int)

    # Reconstruct full ψ (boundary = 0)
    psi = torch.zeros(BT, N_full, device=device)
    psi[:, interior_mask] = psi_interior.to(psi.dtype)
    psi = psi.reshape(B, T, N_full).permute(0, 2, 1)  # (B, N, T)

    # Velocity from ψ
    Wx_exp = Wx.unsqueeze(0).expand(B, -1, -1)
    Wy_exp = Wy.unsqueeze(0).expand(B, -1, -1)
    u = torch.bmm(Wy_exp, psi)    # ∂ψ/∂y
    v = -torch.bmm(Wx_exp, psi)   # -∂ψ/∂x

    return torch.stack([psi, u, v], dim=-1)  # (B, N, T, 3)


def compute_multiscale_and_stream(omega_seq, A, Lap, Wx, Wy, boundary_mask,
                                    n_scales=6, n_jacobi=50, jacobi_alpha=0.67):
    """Pre-compute multi-scale spatial features + approximate stream function.

    All operations are FIXED (non-learned) graph operators.

    Args:
        omega_seq: (B, N, T) vorticity
        A: (N, N) normalized adjacency
        Lap: (N, N) Laplacian operator
        Wx, Wy: (N, N) derivative operators
        boundary_mask: (N,) bool — boundary nodes
        n_scales: number of A^(2^k) scales
        n_jacobi: Jacobi iterations for stream function

    Returns:
        extra_channels: (B, N, T, n_extra) — multi-scale ω + velocity from ψ
    """
    B, N, T = omega_seq.shape
    device = omega_seq.device
    A_exp = A.unsqueeze(0).expand(B, -1, -1)
    channels = []

    # 1. Multi-scale A^(2^k) @ ω — exponentially increasing spatial range
    Ak_w = omega_seq  # A^0 = identity
    for k in range(n_scales):
        Ak_w = torch.bmm(A_exp, Ak_w)  # A^1, then A^2@(A^1@ω) = A^2, etc.
        if k > 0:  # skip A^1 (already captured by spatial iters in FNO)
            Ak_w = torch.bmm(A_exp, Ak_w)  # double the hops
        channels.append(Ak_w.unsqueeze(-1))  # (B, N, T, 1)

    # 2. Approximate stream function via Jacobi: ∇²ψ = -ω, ψ=0 on boundary
    # Jacobi iteration: ψ_(k+1) = ψ_k + α * (Lap @ ψ_k + ω)
    # But Lap already encodes the Laplacian, so: ψ_(k+1) = ψ_k - α * (Lap @ ψ_k + ω)
    # Actually for ∇²ψ = -ω: residual = Lap@ψ + ω, update ψ -= α * diag(Lap)^{-1} * residual
    # Simplified Jacobi: ψ += α * (A@ψ - ψ + ω/scale)
    # Proper Jacobi iteration for ∇²ψ = -ω using actual Laplacian operator
    # Jacobi: ψ_new = ψ - D^{-1} * (Lap@ψ + ω)
    # where D = diag(Lap)
    Lap_exp = Lap.unsqueeze(0).expand(B, -1, -1)
    diag_Lap = Lap.diag()  # (N,)
    D_inv = 1.0 / (diag_Lap.abs() + 1e-6)  # inverse diagonal, safe division
    D_inv[boundary_mask] = 0.0  # boundary: don't update

    psi = torch.zeros_like(omega_seq)  # (B, N, T)
    for _ in range(n_jacobi):
        residual = torch.bmm(Lap_exp, psi) + omega_seq  # Lap@ψ + ω → should converge to 0
        # Weighted Jacobi: ψ -= ω_relax * D^{-1} * residual
        psi = psi - jacobi_alpha * D_inv.unsqueeze(0).unsqueeze(-1) * residual
        psi[:, boundary_mask, :] = 0.0  # enforce ψ=0 on boundary
        psi = psi.clamp(-100, 100)  # safety clamp

    # 3. Velocity from ψ: u = ∂ψ/∂y, v = -∂ψ/∂x
    Wx_exp = Wx.unsqueeze(0).expand(B, -1, -1)
    Wy_exp = Wy.unsqueeze(0).expand(B, -1, -1)
    u_approx = torch.bmm(Wy_exp, psi)   # ∂ψ/∂y
    v_approx = -torch.bmm(Wx_exp, psi)   # -∂ψ/∂x

    channels.append(psi.unsqueeze(-1))
    channels.append(u_approx.unsqueeze(-1))
    channels.append(v_approx.unsqueeze(-1))

    result = torch.cat(channels, dim=-1)  # (B, N, T, n_scales + 3)

    # Normalize each channel by its std
    for c in range(result.shape[-1]):
        std = result[:, :, :, c].std() + 1e-8
        result[:, :, :, c] = result[:, :, :, c] / std

    return result


# -----------------------------------------------------------------------
# Learned Global Channel: MLP → Poisson solve → velocity
# -----------------------------------------------------------------------

class LearnedGlobalChannel(nn.Module):
    """Learned RHS for Poisson solve: MLP generates what to propagate globally.

    Like neural ODE: MLP generates the source term, fixed PDE operator integrates it.
    MLP(ω, node_feat) → h → solve(L, -h) → global fields → derivatives

    All learned weights (MLP) are graph-free → transferable across geometries.
    The Poisson solve is a fixed operator (precomputed L_ii per geometry).
    """

    def __init__(self, n_node_feat=8, n_channels=3, hidden=32):
        super().__init__()
        self.n_channels = n_channels
        # MLP: [ω(1), node_feat(8)] → n_channels RHS fields
        self.rhs_net = nn.Sequential(
            nn.Linear(1 + n_node_feat, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_channels),
        )

    def forward(self, omega_seq, node_feat, L_ii, interior_mask, boundary_mask, Wx, Wy):
        """
        omega_seq: (B, N, T)
        node_feat: (B, N, n_feat)
        Returns: (B, N, T, 3 + 3*n_channels) — [ψ_phys, u_phys, v_phys, ψ_1, u_1, v_1, ...]
        """
        B, N, T = omega_seq.shape
        device = omega_seq.device
        N_int = interior_mask.sum().item()

        # Physical Poisson solve: ψ from ω
        phys_channels = solve_poisson_exact(
            omega_seq, L_ii, interior_mask, boundary_mask, Wx, Wy, N)  # (B,N,T,3)

        # Learned channels: MLP generates RHS, Poisson propagates globally
        # Expand node_feat to per-timestep
        nf_exp = node_feat.unsqueeze(2).expand(B, N, T, -1)  # (B,N,T,feat)
        omega_exp = omega_seq.unsqueeze(-1)  # (B,N,T,1)
        mlp_input = torch.cat([omega_exp, nf_exp], dim=-1)  # (B,N,T,1+feat)

        rhs_fields = self.rhs_net(mlp_input)  # (B, N, T, n_channels)

        learned_channels = []
        for c in range(self.n_channels):
            rhs_c = rhs_fields[:, :, :, c]  # (B, N, T)
            ch = solve_poisson_exact(
                rhs_c, L_ii, interior_mask, boundary_mask, Wx, Wy, N)  # (B,N,T,3)
            learned_channels.append(ch)

        all_channels = torch.cat([phys_channels] + learned_channels, dim=-1)

        # Normalize each channel (out-of-place to keep autograd happy)
        stds = torch.stack([
            all_channels[:, :, :, c].std() + 1e-8
            for c in range(all_channels.shape[-1])
        ])
        all_channels = all_channels / stds.view(1, 1, 1, -1)

        return all_channels  # (B, N, T, 3 + 3*n_channels)


# -----------------------------------------------------------------------
# Learned Poisson Pre-Solver
# -----------------------------------------------------------------------

class LearnedPoissonSolver(nn.Module):
    """Learned iterative solver for ∇²ψ = -ω.

    Physics-structured: each iteration computes the Poisson residual
    (Lap@ψ + ω) and applies a LEARNED per-node correction.
    The graph enters through fixed Lap@, Wx@, Wy@ operators.
    All learned weights (correction MLPs) are graph-independent → transferable.

    Output: [ψ, u, v] channels per node per timestep.
    """

    def __init__(self, n_node_feat=8, hidden=32, n_iters=20):
        super().__init__()
        self.n_iters = n_iters
        # Learned correction: takes [residual, ψ, ω, node_feat] → correction
        # Shared across iterations (like recurrent) to save params
        self.correction_net = nn.Sequential(
            nn.Linear(3 + n_node_feat, hidden),  # residual + ψ + ω + node_feat
            nn.GELU(),
            nn.Linear(hidden, 1),  # per-node scalar correction
        )

    def forward(self, omega, Lap, Wx, Wy, boundary_mask, node_feat):
        """
        omega: (B, N, T) — vorticity field
        Lap: (N, N) — Laplacian operator (fixed, precomputed)
        Wx, Wy: (N, N) — derivative operators
        boundary_mask: (N,) bool
        node_feat: (B, N, n_feat) — position + boundary features

        Returns: (B, N, T, 3) — [ψ, u, v] channels
        """
        B, N, T = omega.shape
        device = omega.device
        Lap_exp = Lap.unsqueeze(0).expand(B, -1, -1)

        # Diagonal preconditioner
        D_inv = 1.0 / (Lap.diag().abs() + 1e-6)
        D_inv[boundary_mask] = 0.0

        psi = torch.zeros_like(omega)  # (B, N, T)

        # Expand node features for concatenation: (B, N, feat) → (B, N, T, feat)
        nf_exp = node_feat.unsqueeze(2).expand(B, N, T, -1)

        for k in range(self.n_iters):
            # Physics residual: should converge to 0
            residual = torch.bmm(Lap_exp, psi) + omega  # (B, N, T)

            # Learned correction: MLP([residual, ψ, ω, node_feat]) → α per node
            inp = torch.cat([
                residual.unsqueeze(-1),  # (B, N, T, 1)
                psi.unsqueeze(-1),       # (B, N, T, 1)
                omega.unsqueeze(-1),     # (B, N, T, 1)
                nf_exp,                  # (B, N, T, n_feat)
            ], dim=-1)  # (B, N, T, 3 + n_feat)

            correction = self.correction_net(inp).squeeze(-1)  # (B, N, T)

            # Apply correction with preconditioner
            psi = psi - correction * D_inv.unsqueeze(0).unsqueeze(-1) * residual
            psi[:, boundary_mask, :] = 0.0
            psi = psi.clamp(-50, 50)

        # Velocity from ψ
        Wx_exp = Wx.unsqueeze(0).expand(B, -1, -1)
        Wy_exp = Wy.unsqueeze(0).expand(B, -1, -1)
        u = torch.bmm(Wy_exp, psi)    # ∂ψ/∂y
        v = -torch.bmm(Wx_exp, psi)   # -∂ψ/∂x

        return torch.stack([psi, u, v], dim=-1)  # (B, N, T, 3)


# -----------------------------------------------------------------------
# Model: Spatial Message Passing + Temporal FFT
# -----------------------------------------------------------------------

def _compute_regime_features(omega_seq):
    """Cheap per-sample regime descriptors for MoE gating.

    omega_seq: (B, N, T)
    Returns: (B, 4) tensor with [vx_std, max_abs, mean_sq_dt, dom_freq_norm].
    All quantities are scalar per-sample (mesh- and time-aggregated).
    """
    B, N, T = omega_seq.shape
    x = omega_seq.float()
    vx_std = x.reshape(B, -1).std(dim=1)                            # (B,)
    max_abs = x.abs().reshape(B, -1).amax(dim=1)                    # (B,)
    dt = x[:, :, 1:] - x[:, :, :-1] if T > 1 else x
    mean_sq_dt = (dt ** 2).reshape(B, -1).mean(dim=1)               # (B,)
    # Dominant temporal freq peak (excluding DC). Normalized to [0, 1].
    if T >= 4:
        Xf = torch.fft.rfft(x, dim=2).abs()                         # (B, N, k_t)
        Xf = Xf.mean(dim=1)                                         # (B, k_t)
        if Xf.shape[1] > 1:
            Xf[:, 0] = 0.0
            dom = Xf.argmax(dim=1).float() / max(1, Xf.shape[1] - 1)
        else:
            dom = torch.zeros(B, device=x.device)
    else:
        dom = torch.zeros(B, device=x.device)
    feats = torch.stack([vx_std, max_abs, mean_sq_dt, dom], dim=-1)  # (B, 4)
    # Robust scale: log1p compresses tail variation across regimes (vx_std~0..1,
    # mean_sq_dt~0..large, dom in [0,1]). Avoids batch-size-1 std=NaN issues.
    feats = torch.log1p(feats.abs()) * torch.sign(feats)
    return feats


class MoESpectralConv(nn.Module):
    """Mixture-of-Experts replacement for the per-layer spectral Linear.

    K parallel Linear(hidden*2, hidden*2) experts that map h_freq_ri to itself.
    Gating weights come from a shared regime-feature MLP and are passed in by
    the caller (SepFNO.forward computes them once per sample).
    """
    def __init__(self, in_out_dim, n_experts):
        super().__init__()
        self.n_experts = n_experts
        self.experts = nn.ModuleList([nn.Linear(in_out_dim, in_out_dim) for _ in range(n_experts)])

    def forward(self, x, gate):
        # x: (B, N, k_t, in_out_dim);  gate: (B, K)
        outs = torch.stack([e(x) for e in self.experts], dim=0)  # (K, B, N, k_t, D)
        w = gate.transpose(0, 1).contiguous()                    # (K, B)
        w = w[:, :, None, None, None]                            # broadcast
        return (outs * w).sum(dim=0)                             # (B, N, k_t, D)



# -----------------------------------------------------------------------
# U-FNO-style parallel spatial residual branch (no FFT)
# -----------------------------------------------------------------------
class SpatialResidual(nn.Module):
    """Parallel high-frequency spatial branch: bypasses FFT, uses Cheb adjacency only.

    Captures high-frequency content the temporal FFT mode-truncation drops.
    Combined as: h_combined = FNO_path(x) + alpha * spatial_residual_path(x).
    alpha is a learnable scalar, init=0.1 (small contribution at start).
    """
    def __init__(self, hidden, n_node_feat):
        super().__init__()
        self.hidden = hidden
        # Input: omega + node_feat -> hidden
        self.in_proj = nn.Linear(1 + n_node_feat, hidden)
        # 2 Cheb spatial mixing layers (K=3 -> 4 stack channels)
        self.cheb1 = nn.Linear(hidden * 4, hidden)
        self.cheb2 = nn.Linear(hidden * 4, hidden)
        self.act = nn.GELU()
        # Per-step output projection
        self.out_proj = nn.Linear(hidden, hidden)
        # Learnable mixing weight (small init)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, omega, node_feat, A):
        # omega: (B, N, T); node_feat: (B, N, F); A: (N, N)
        B, N, T = omega.shape
        nf = node_feat.unsqueeze(2).expand(-1, -1, T, -1)            # (B, N, T, F)
        x = torch.cat([omega.unsqueeze(-1), nf], dim=-1)             # (B, N, T, 1+F)
        h = self.in_proj(x)                                           # (B, N, T, H)
        # Treat (B*T) as batch; mix across N via Cheb K=3.
        h_flat = h.permute(0, 2, 1, 3).reshape(B * T, N, -1)          # (B*T, N, H)
        A_bt = A.unsqueeze(0).expand(B * T, -1, -1)
        # First Cheb block
        T0 = h_flat
        T1 = torch.bmm(A_bt, h_flat)
        T2 = 2 * torch.bmm(A_bt, T1) - T0
        T3 = 2 * torch.bmm(A_bt, T2) - T1
        cheb_stack = torch.cat([T0, T1, T2, T3], dim=-1)
        h_flat = self.act(self.cheb1(cheb_stack))
        # Second Cheb block
        T0 = h_flat
        T1 = torch.bmm(A_bt, h_flat)
        T2 = 2 * torch.bmm(A_bt, T1) - T0
        T3 = 2 * torch.bmm(A_bt, T2) - T1
        cheb_stack = torch.cat([T0, T1, T2, T3], dim=-1)
        h_flat = self.act(self.cheb2(cheb_stack))
        h = h_flat.reshape(B, T, N, -1).permute(0, 2, 1, 3)           # (B, N, T, H)
        return self.alpha * self.out_proj(h)


class SepFNO(nn.Module):
    """Separation-principle neural operator with temporal FFT.

    Like GSNO but replaces graph Laplacian eigenspace (Φ) with
    fixed message passing (A@). All learned params are graph-free.

    Forward:
      1. Lift: per-node MLP encodes [position, boundary, ω(t)] → h(N, T, d)
      2. N_layers of:
         a. Temporal FFT → h_freq(N, k_t, d)
         b. Spectral kernel: MLP per frequency (graph-free)
         c. Spatial: h_freq += A @ h_freq (fixed graph operator, per frequency)
         d. Inverse FFT → h(N, T, d)
         e. Residual: h += W(h_prev)
      3. Project: MLP → ω_out(N, T_out)
    """

    def __init__(self, n_node_feat=8, hidden=64, n_fno_layers=4,
                 k_t=None, n_spatial_iters=2, dropout=0.1, n_global_channels=2,
                 use_global_channel=True, cheb_order=0,
                 use_layernorm=False, spat_bottleneck=0,
                 freq_dropout=0.0, stoch_depth=0.0,
                 hidden_dropout=0.0, ln_init_scale=1.0,
                 film_conditioning=False, lora_rank=0,
                 moe_experts=0, moe_balance_weight=0.0,
                 ufno_spatial=False, refiner_steps=0):
        super().__init__()
        self.hidden = hidden
        self.n_fno_layers = n_fno_layers
        self.lora_rank = lora_rank
        self.moe_experts = int(moe_experts) if moe_experts else 0
        self.moe_balance_weight = float(moe_balance_weight)
        # Populated each forward pass when MoE is active so the train loop can
        # add the auxiliary load-balancing/entropy term.
        self.last_aux_loss = None
        self.last_gate_mean = None
        # Per-task LoRA adapters (populated later via register_lora_tasks()).
        # A: (rank, in_dim), B: (out_dim, rank). Output delta = (x @ A.T) @ B.T.
        self.lora_lift_A = nn.ParameterDict()
        self.lora_lift_B = nn.ParameterDict()
        self.lora_proj_A = nn.ParameterDict()
        self.lora_proj_B = nn.ParameterDict()
        self.k_t = k_t
        self.n_spatial_iters = n_spatial_iters
        self.cheb_order = cheb_order
        self.use_layernorm = use_layernorm
        self.spat_bottleneck = spat_bottleneck
        self.freq_dropout = freq_dropout
        self.stoch_depth = stoch_depth
        self.hidden_dropout_p = hidden_dropout
        self.h_dropout = nn.Dropout(hidden_dropout) if hidden_dropout > 0 else nn.Identity()
        self.film_conditioning = film_conditioning
        self.refiner_steps = int(refiner_steps) if refiner_steps else 0
        if self.refiner_steps > 0:
            k_emb_dim = max(64, hidden)
            self._k_emb_dim = k_emb_dim
            self.k_embed = nn.Sequential(
                nn.Linear(k_emb_dim, k_emb_dim),
                nn.SiLU(),
                nn.Linear(k_emb_dim, hidden * 2),
            )
        else:
            self.k_embed = None
            self._k_emb_dim = 0

        # Learned global channel: MLP → Poisson solve → [ψ, u, v] per channel
        self.use_global_channel = use_global_channel
        self.n_global_channels = n_global_channels
        if use_global_channel:
            self.global_channel = LearnedGlobalChannel(
                n_node_feat=n_node_feat, n_channels=n_global_channels, hidden=32)
            n_poisson = 3 + 3 * n_global_channels
            self.n_extra = 1 + n_poisson  # ω + poisson channels
        else:
            self.global_channel = None
            self.n_extra = 1  # ω only (clean baseline)

        if film_conditioning:
            # FiLM: lift ω only, then modulate with boundary features
            self.lift = nn.Linear(self.n_extra, hidden)
            # FiLM generator: node_feat → (γ, β) per hidden dim
            self.film_gen = nn.Sequential(
                nn.Linear(n_node_feat, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden * 2),  # γ and β
            )
        else:
            self.lift = nn.Linear(n_node_feat + self.n_extra, hidden)

        # FNO layers: spectral kernel + spatial message passing
        self.spectral_convs = nn.ModuleList()
        self.spatial_blocks = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.layer_norms = nn.ModuleList() if use_layernorm else None
        # Spatial block input dim depends on mode:
        #  - cheb: (K+1) * hidden channels [T_0, T_1, ..., T_K]
        #  - legacy: 2 * hidden [h, A@h]
        spat_in_dim = (cheb_order + 1) * hidden if cheb_order > 0 else hidden * 2
        for _ in range(n_fno_layers):
            if self.moe_experts > 0:
                self.spectral_convs.append(MoESpectralConv(hidden * 2, self.moe_experts))
            else:
                self.spectral_convs.append(nn.Linear(hidden * 2, hidden * 2))  # real+imag
            # Spatial block: optionally use a bottleneck (input → bottleneck_dim → hidden)
            if spat_bottleneck > 0:
                self.spatial_blocks.append(nn.Sequential(
                    nn.Linear(spat_in_dim, spat_bottleneck),
                    nn.GELU(),
                    nn.Linear(spat_bottleneck, hidden),
                    nn.GELU(),
                ))
            else:
                self.spatial_blocks.append(nn.Sequential(
                    nn.Linear(spat_in_dim, hidden),
                    nn.GELU(),
                ))
            self.residual_convs.append(nn.Linear(hidden, hidden))
            if use_layernorm:
                ln = nn.LayerNorm(hidden)
                with torch.no_grad():
                    ln.weight.fill_(ln_init_scale)  # γ_init (default 1.0, soft init = 0.1)
                self.layer_norms.append(ln)

        # Project to output
        self.project = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

        # MoE gating net: maps 4-dim regime features to expert weights.
        if self.moe_experts > 0:
            self.moe_gate = nn.Sequential(
                nn.Linear(4, 32), nn.GELU(), nn.Linear(32, self.moe_experts),
            )
        else:
            self.moe_gate = None

        # U-FNO-style parallel high-freq spatial residual branch (off by default).
        self.ufno_spatial = bool(ufno_spatial)
        if self.ufno_spatial:
            self.spatial_residual = SpatialResidual(hidden=hidden, n_node_feat=n_node_feat)
        else:
            self.spatial_residual = None

    def register_lora_tasks(self, task_names):
        """Create per-task LoRA adapters for the lift and final projection layers.

        Idempotent: skips tasks already registered. A initialized with kaiming_uniform,
        B initialized to zero (so LoRA contributes 0 at start).
        """
        if self.lora_rank <= 0:
            return
        r = self.lora_rank
        # Determine lift in/out dims (handles film vs non-film paths).
        lift_in = self.lift.in_features
        lift_out = self.lift.out_features
        # Final projection's last Linear is project[-1] (hidden -> 1).
        last_proj = self.project[-1]
        proj_in = last_proj.in_features
        proj_out = last_proj.out_features
        # Build a reference parameter to know dtype/device for new params.
        ref = self.lift.weight
        for name in task_names:
            key = self._lora_key(name)
            if key in self.lora_lift_A:
                continue
            A_lift = nn.Parameter(torch.empty(r, lift_in, dtype=ref.dtype, device=ref.device))
            B_lift = nn.Parameter(torch.zeros(lift_out, r, dtype=ref.dtype, device=ref.device))
            A_proj = nn.Parameter(torch.empty(r, proj_in, dtype=ref.dtype, device=ref.device))
            B_proj = nn.Parameter(torch.zeros(proj_out, r, dtype=ref.dtype, device=ref.device))
            nn.init.kaiming_uniform_(A_lift, a=math.sqrt(5))
            nn.init.kaiming_uniform_(A_proj, a=math.sqrt(5))
            self.lora_lift_A[key] = A_lift
            self.lora_lift_B[key] = B_lift
            self.lora_proj_A[key] = A_proj
            self.lora_proj_B[key] = B_proj

    @staticmethod
    def _lora_key(name):
        # ParameterDict keys can't contain '.' — sanitize defensively.
        return str(name).replace('.', '_')

    def _lora_delta(self, x, A, B):
        # x: (..., in_dim); A: (r, in_dim); B: (out_dim, r). Returns (..., out_dim).
        return F.linear(F.linear(x, A), B)

    def forward(self, node_feat, omega_seq, A, deriv_ops=None, deriv_stats=None,
                boundary_mask=None, L_ii=None, interior_mask=None,
                task_name=None, target_noised=None, k_idx=None, **kwargs):
        """
        node_feat: (B, N, 8) — position + boundary features
        omega_seq: (B, N, T_in) — input vorticity time series
        A: (N, N) — normalized adjacency
        deriv_ops: tuple (Wx, Wy, Lap)
        boundary_mask: (N,) bool
        L_ii: (N_int, N_int) — interior Laplacian for exact Poisson solve
        interior_mask: (N,) bool

        Returns: (B, N, T_in) — predicted vorticity
        """
        B, N, T = omega_seq.shape
        T_in = T
        if target_noised is not None:
            assert target_noised.shape[0] == B and target_noised.shape[1] == N
            omega_seq = torch.cat([omega_seq, target_noised], dim=2)
            T = omega_seq.shape[2]

        # MoE: compute regime features and per-sample gate once per forward.
        moe_gate = None
        if self.moe_experts > 0 and self.moe_gate is not None:
            with torch.amp.autocast(device_type='cuda', enabled=False):
                regime = _compute_regime_features(omega_seq.detach())  # (B, 4) fp32
                regime = torch.nan_to_num(regime, nan=0.0, posinf=0.0, neginf=0.0)
                logits = self.moe_gate(regime)                          # (B, K)
                moe_gate = F.softmax(logits, dim=-1)
            self.last_gate_mean = moe_gate.mean(dim=0).detach()
            # Aux: per-sample entropy. With batch_size=1 the old KL-to-uniform forced
            # gates to [1/K, ..., 1/K], training a uniform ensemble instead of regime
            # separation. We now MINIMIZE per-sample entropy (with small positive weight
            # in the train loop) to encourage sharp routing per sample. Batch-balance
            # term skipped here (meaningless at B=1; could be added via running average).
            g = moe_gate.clamp_min(1e-8)
            ent = -(g * g.log()).sum(dim=-1).mean()
            self.last_aux_loss = ent
        else:
            self.last_aux_loss = None
            self.last_gate_mean = None

        # Learned global channels: physical ψ + learned MLP→Poisson channels
        nf_exp = node_feat.unsqueeze(2).expand(B, N, T, -1)
        omega_exp = omega_seq.unsqueeze(-1)
        if self.use_global_channel:
            if deriv_ops is not None and L_ii is not None:
                Wx, Wy, Lap = deriv_ops
                extra = self.global_channel(
                    omega_seq, node_feat, L_ii, interior_mask, boundary_mask, Wx, Wy)
            else:
                n_ch = 3 + 3 * self.n_global_channels
                extra = torch.zeros(B, N, T, n_ch, device=omega_seq.device)

        if self.film_conditioning:
            # FiLM: lift ω-only features, then modulate with boundary features
            if self.use_global_channel:
                x = torch.cat([omega_exp, extra], dim=-1)
            else:
                x = omega_exp
            h = self.lift(x)  # (B, N, T, hidden)
            # Per-task LoRA adapter on lift (FiLM path).
            if self.lora_rank > 0 and task_name is not None:
                k = self._lora_key(task_name)
                if k in self.lora_lift_A:
                    h = h + self._lora_delta(x, self.lora_lift_A[k], self.lora_lift_B[k])
            # Generate per-node scale (γ) and shift (β) from boundary features
            film_params = self.film_gen(node_feat)  # (B, N, 2*hidden)
            gamma = film_params[..., :self.hidden].unsqueeze(2)  # (B, N, 1, hidden)
            beta = film_params[..., self.hidden:].unsqueeze(2)   # (B, N, 1, hidden)
            h = (1 + gamma) * h + beta  # FiLM modulation (γ centered at 1)
        else:
            if self.use_global_channel:
                x = torch.cat([nf_exp, omega_exp, extra], dim=-1)
            else:
                x = torch.cat([nf_exp, omega_exp], dim=-1)
            h = self.lift(x)
            # Per-task LoRA adapter on lift.
            if self.lora_rank > 0 and task_name is not None:
                k = self._lora_key(task_name)
                if k in self.lora_lift_A:
                    h = h + self._lora_delta(x, self.lora_lift_A[k], self.lora_lift_B[k])

        if self.k_embed is not None and k_idx is not None:
            if not torch.is_tensor(k_idx):
                k_idx = torch.full((B,), int(k_idx), device=h.device, dtype=torch.long)
            k_emb = _sinusoidal_embed(k_idx.to(h.device), self._k_emb_dim)
            k_gb = self.k_embed(k_emb)
            kg = k_gb[..., :self.hidden].view(B, 1, 1, self.hidden)
            kb = k_gb[..., self.hidden:].view(B, 1, 1, self.hidden)
            h = (1 + kg) * h + kb
        # FNO layers
        A_exp = A.unsqueeze(0).expand(B, -1, -1)  # (B, N, N)

        for layer_i, (spec_conv, spat_block, res_conv) in enumerate(zip(
                self.spectral_convs, self.spatial_blocks, self.residual_convs)):

            # Stochastic depth: randomly skip this entire layer during training
            if self.training and self.stoch_depth > 0:
                if torch.rand(1).item() < self.stoch_depth:
                    continue

            h_prev = h

            # LayerNorm on h before this FNO layer
            if self.use_layernorm:
                h = self.layer_norms[layer_i](h)

            # Temporal FFT (fp32 fallback for GPUs without bf16 cuFFT support, e.g. V100/RTX6000).
            _h_dtype = h.dtype
            h_freq = torch.fft.rfft(h.float(), dim=2)  # (B, N, k_t, hidden) complex
            k_t = h_freq.shape[2]

            # Frequency dropout: randomly zero high-frequency Fourier modes
            if self.training and self.freq_dropout > 0:
                # Drop modes with probability freq_dropout, but always keep mode 0 (DC)
                mask = (torch.rand(k_t, device=h_freq.device) > self.freq_dropout).float()
                mask[0] = 1.0  # Always keep DC
                h_freq = h_freq * mask[None, None, :, None]

            # Spectral kernel: learned transform per frequency (graph-free)
            h_freq_ri = torch.cat([h_freq.real, h_freq.imag], dim=-1)
            if self.moe_experts > 0 and moe_gate is not None:
                h_freq_ri = spec_conv(h_freq_ri, moe_gate)
            else:
                h_freq_ri = spec_conv(h_freq_ri)
            h_freq = torch.complex(
                h_freq_ri[..., :self.hidden].float(),
                h_freq_ri[..., self.hidden:].float()
            )

            # Spatial message passing in frequency domain
            if self.cheb_order > 0:
                # Chebyshev polynomial T_0..T_K of normalized adjacency A
                # T_0 = I, T_1 = A, T_k = 2 A T_{k-1} - T_{k-2}
                # Applied to h_freq (real/imag) in parallel.
                def _chebyshev_stack(x):
                    # x: (B, N, k_t, hidden)
                    T0 = x
                    T1 = torch.bmm(A_exp, x.reshape(B, N, -1)).reshape(B, N, k_t, self.hidden)
                    stack = [T0, T1]
                    prev2, prev1 = T0, T1
                    for _k in range(2, self.cheb_order + 1):
                        A_prev1 = torch.bmm(A_exp, prev1.reshape(B, N, -1)).reshape(B, N, k_t, self.hidden)
                        Tk = 2 * A_prev1 - prev2
                        stack.append(Tk)
                        prev2, prev1 = prev1, Tk
                    return torch.cat(stack, dim=-1)  # (B, N, k_t, (K+1)*hidden)

                combined_real = _chebyshev_stack(h_freq.real)
                combined_imag = _chebyshev_stack(h_freq.imag)

                h_freq = torch.complex(
                    h_freq.real + spat_block(combined_real),
                    h_freq.imag + spat_block(combined_imag),
                )
            else:
                for _ in range(self.n_spatial_iters):
                    Ah_real = torch.bmm(A_exp, h_freq.real.reshape(B, N, -1)).reshape(B, N, k_t, self.hidden)
                    Ah_imag = torch.bmm(A_exp, h_freq.imag.reshape(B, N, -1)).reshape(B, N, k_t, self.hidden)

                    combined_real = torch.cat([h_freq.real, Ah_real], dim=-1)
                    combined_imag = torch.cat([h_freq.imag, Ah_imag], dim=-1)

                    h_freq = torch.complex(
                        h_freq.real + spat_block(combined_real),
                        h_freq.imag + spat_block(combined_imag),
                    )

            # Inverse FFT (back to original dtype after fp32 FFT).
            h = torch.fft.irfft(h_freq, n=T, dim=2).to(_h_dtype)

            # Residual
            h = F.gelu(h + res_conv(h_prev))

            # Hidden channel dropout (applied between FNO layers)
            h = self.h_dropout(h)

        # U-FNO-style parallel spatial residual branch (bypasses FFT).
        if self.spatial_residual is not None:
            h = h + self.spatial_residual(omega_seq, node_feat, A)

        # Project to output. With LoRA, apply per-task delta on the FINAL Linear only.
        if self.lora_rank > 0 and task_name is not None and \
                self._lora_key(task_name) in self.lora_proj_A:
            # Run all but the last layer of self.project, then add LoRA delta on last linear.
            h_pre = h
            for sublayer in list(self.project)[:-1]:
                h_pre = sublayer(h_pre)
            last = self.project[-1]
            k = self._lora_key(task_name)
            out = last(h_pre) + self._lora_delta(h_pre, self.lora_proj_A[k], self.lora_proj_B[k])
            out = out.squeeze(-1)
        else:
            out = self.project(h).squeeze(-1)  # (B, N, T)
        if target_noised is not None:
            out = out[:, :, T_in:]
        return out


class GCN_FNO(nn.Module):
    """GCN baseline with temporal FFT — graph entangled."""

    def __init__(self, n_node_feat=8, hidden=64, n_fno_layers=4,
                 k_t=None, n_spatial_iters=2, dropout=0.1):
        super().__init__()
        self.hidden = hidden
        self.n_fno_layers = n_fno_layers
        self.lift = nn.Linear(n_node_feat + 4, hidden)  # +4: ω, dω/dx, dω/dy, ∇²ω
        self.layers = nn.ModuleList([
            nn.Linear(hidden, hidden) for _ in range(n_fno_layers)
        ])
        self.project = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_feat, omega_seq, A, deriv_ops=None, deriv_stats=None,
                boundary_mask=None, L_ii=None, interior_mask=None):
        B, N, T = omega_seq.shape
        # Same derivative channels as SepFNO for fair comparison
        dw_dx, dw_dy, lap_w = _compute_deriv_channels(omega_seq, B, N, T, deriv_ops, deriv_stats)
        nf_exp = node_feat.unsqueeze(2).expand(B, N, T, -1)
        omega_exp = omega_seq.unsqueeze(-1)
        x = torch.cat([nf_exp, omega_exp, dw_dx, dw_dy, lap_w], dim=-1)
        h = F.gelu(self.lift(x))

        A_exp = A.unsqueeze(0).expand(B, -1, -1)
        for layer in self.layers:
            h_flat = h.reshape(B, N, -1)
            Ah_flat = torch.bmm(A_exp, h_flat).reshape(B, N, T, self.hidden)
            h = F.gelu(layer(Ah_flat))
            h = self.dropout(h)

        return self.project(h).squeeze(-1)


class MLP_FNO(nn.Module):
    """MLP with temporal FFT — no graph."""

    def __init__(self, n_node_feat=8, hidden=64, n_fno_layers=4,
                 k_t=None, n_spatial_iters=2, dropout=0.1):
        super().__init__()
        self.hidden = hidden
        self.lift = nn.Linear(n_node_feat + 4, hidden)  # +4: ω, dω/dx, dω/dy, ∇²ω
        self.spec_convs = nn.ModuleList([
            nn.Linear(hidden * 2, hidden * 2) for _ in range(n_fno_layers)
        ])
        self.res_convs = nn.ModuleList([
            nn.Linear(hidden, hidden) for _ in range(n_fno_layers)
        ])
        self.project = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, node_feat, omega_seq, A, deriv_ops=None, deriv_stats=None,
                boundary_mask=None, L_ii=None, interior_mask=None):
        B, N, T = omega_seq.shape
        dw_dx, dw_dy, lap_w = _compute_deriv_channels(omega_seq, B, N, T, deriv_ops, deriv_stats)
        nf_exp = node_feat.unsqueeze(2).expand(B, N, T, -1)
        omega_exp = omega_seq.unsqueeze(-1)
        x = torch.cat([nf_exp, omega_exp, dw_dx, dw_dy, lap_w], dim=-1)
        h = F.gelu(self.lift(x))

        for spec_conv, res_conv in zip(self.spec_convs, self.res_convs):
            h_prev = h
            h_freq = torch.fft.rfft(h, dim=2)
            h_freq_ri = torch.cat([h_freq.real, h_freq.imag], dim=-1)
            h_freq_ri = spec_conv(h_freq_ri)
            h_freq = torch.complex(h_freq_ri[..., :self.hidden], h_freq_ri[..., self.hidden:])
            h = torch.fft.irfft(h_freq, n=T, dim=2)
            h = F.gelu(h + res_conv(h_prev))

        return self.project(h).squeeze(-1)


class MeshGraphNet(nn.Module):
    """MeshGraphNets baseline (Pfaff et al., 2020) adapted for temporal PDE.

    Uses relative-position edge features and message passing.
    Processes each timestep independently, then temporal MLP for rollout.
    All weights shared across nodes/edges — satisfies Level 1 (graph-free weights)
    but uses absolute position in edge features.
    """

    def __init__(self, n_node_feat=8, hidden=64, n_fno_layers=4,
                 k_t=None, n_spatial_iters=2, dropout=0.1,
                 n_mp_steps=6, use_edge_pos=True):
        super().__init__()
        self.hidden = hidden
        self.n_mp_steps = n_mp_steps
        self.use_edge_pos = use_edge_pos
        # Edge feature dim: relative position (2) + distance (1) = 3
        edge_feat_dim = 3 if use_edge_pos else 1  # at least distance

        # Node encoder: [node_feat, ω(T)] → hidden
        self.node_enc = nn.Sequential(
            nn.Linear(n_node_feat + 1, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # Edge encoder: relative position features → hidden
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_feat_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        # Message passing layers
        self.edge_mlps = nn.ModuleList([nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        ) for _ in range(n_mp_steps)])
        self.node_mlps = nn.ModuleList([nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        ) for _ in range(n_mp_steps)])
        # Temporal: process all timesteps via per-node MLP
        self.temporal = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_feat, omega_seq, A, deriv_ops=None, deriv_stats=None,
                boundary_mask=None, L_ii=None, interior_mask=None,
                vertices=None, edge_index=None):
        """
        node_feat: (B, N, n_feat)
        omega_seq: (B, N, T)
        A: (N, N) adjacency (used to extract edges if edge_index not given)
        vertices: (N, 2) — node positions for edge features
        """
        B, N, T = omega_seq.shape
        device = omega_seq.device

        # Build edge index from adjacency if not provided
        if edge_index is None:
            ei = (A > 0).nonzero(as_tuple=False)  # (E, 2)
            src_idx, dst_idx = ei[:, 0], ei[:, 1]
        else:
            src_idx, dst_idx = edge_index[0], edge_index[1]

        # Edge features: relative position + distance
        if vertices is not None and self.use_edge_pos:
            rel_pos = vertices[dst_idx] - vertices[src_idx]  # (E, 2)
            dist = rel_pos.norm(dim=-1, keepdim=True)  # (E, 1)
            edge_feat = torch.cat([rel_pos, dist], dim=-1).to(device)  # (E, 3)
        else:
            # Fallback: zeros matching expected edge_feat_dim
            edge_feat = torch.zeros(src_idx.shape[0], 3 if self.use_edge_pos else 1, device=device)

        edge_h = self.edge_enc(edge_feat)  # (E, hidden)

        # Process each timestep
        outputs = []
        for t in range(T):
            omega_t = omega_seq[:, :, t:t+1]  # (B, N, 1)
            nf_exp = node_feat  # (B, N, feat)
            x = torch.cat([nf_exp, omega_t], dim=-1)  # (B, N, feat+1)

            # For simplicity, process batch dimension sequentially for variable-size graphs
            batch_out = []
            for b in range(B):
                node_h = self.node_enc(x[b])  # (N, hidden)

                # Message passing
                for edge_mlp, node_mlp in zip(self.edge_mlps, self.node_mlps):
                    # Edge update
                    edge_input = torch.cat([node_h[src_idx], node_h[dst_idx], edge_h], dim=-1)
                    edge_msg = edge_mlp(edge_input)  # (E, hidden)

                    # Aggregate messages per node
                    agg = torch.zeros(N, self.hidden, device=device)
                    agg.index_add_(0, dst_idx, edge_msg)

                    # Node update
                    node_input = torch.cat([node_h, agg], dim=-1)
                    node_h = node_h + node_mlp(node_input)  # residual

                batch_out.append(node_h)

            node_h_all = torch.stack(batch_out)  # (B, N, hidden)
            out_t = self.temporal(node_h_all).squeeze(-1)  # (B, N)
            outputs.append(out_t)

        return torch.stack(outputs, dim=-1)  # (B, N, T)


class GraphSAGE_FNO(nn.Module):
    """GraphSAGE-style baseline with temporal FFT.

    Uses mean aggregation over neighbors (no sampling — full neighborhood).
    Shared weights across nodes — satisfies Level 1. Uses node features only,
    no absolute position requirement.
    """

    def __init__(self, n_node_feat=8, hidden=64, n_fno_layers=4,
                 k_t=None, n_spatial_iters=2, dropout=0.1):
        super().__init__()
        self.hidden = hidden
        self.n_fno_layers = n_fno_layers

        # Lift: [node_feat, ω] → hidden
        self.lift = nn.Linear(n_node_feat + 1, hidden)

        # SAGE layers: concat [self, mean_neighbor] → MLP → new hidden
        self.sage_layers = nn.ModuleList([nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.GELU(),
            nn.Linear(hidden, hidden),
        ) for _ in range(n_fno_layers)])

        # Temporal: FFT-based spectral convolution (same as SepFNO but spatial is SAGE)
        self.spec_convs = nn.ModuleList([
            nn.Linear(hidden * 2, hidden * 2) for _ in range(n_fno_layers)
        ])
        self.res_convs = nn.ModuleList([
            nn.Linear(hidden, hidden) for _ in range(n_fno_layers)
        ])

        self.project = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, node_feat, omega_seq, A, deriv_ops=None, deriv_stats=None,
                boundary_mask=None, L_ii=None, interior_mask=None):
        B, N, T = omega_seq.shape
        nf_exp = node_feat.unsqueeze(2).expand(B, N, T, -1)
        omega_exp = omega_seq.unsqueeze(-1)
        x = torch.cat([nf_exp, omega_exp], dim=-1)
        h = F.gelu(self.lift(x))  # (B, N, T, hidden)

        A_exp = A.unsqueeze(0).expand(B, -1, -1)

        for sage_layer, spec_conv, res_conv in zip(
                self.sage_layers, self.spec_convs, self.res_convs):
            h_prev = h

            # Temporal FFT
            h_freq = torch.fft.rfft(h, dim=2)
            k_t = h_freq.shape[2]

            # Spectral kernel (graph-free)
            h_freq_ri = torch.cat([h_freq.real, h_freq.imag], dim=-1)
            h_freq_ri = spec_conv(h_freq_ri)
            h_freq = torch.complex(h_freq_ri[..., :self.hidden],
                                    h_freq_ri[..., self.hidden:])
            h_t = torch.fft.irfft(h_freq, n=T, dim=2)  # (B, N, T, hidden)

            # GraphSAGE spatial: mean aggregation + concat + MLP
            h_flat = h_t.reshape(B, N, -1)  # (B, N, T*hidden)
            Ah_flat = torch.bmm(A_exp, h_flat)  # (B, N, T*hidden) — mean neighbor
            Ah = Ah_flat.reshape(B, N, T, self.hidden)

            combined = torch.cat([h_t, Ah], dim=-1)  # (B, N, T, 2*hidden)
            h_sage = sage_layer(combined)  # (B, N, T, hidden)

            # Residual
            h = F.gelu(h_sage + res_conv(h_prev))

        return self.project(h).squeeze(-1)


# -----------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------

def apply_rotation_augmentation(nf, deriv_ops, device):
    """Rotate geometry: positions (if present), normals, derivative operators.

    NSE is rotationally invariant: rotating everything preserves physics.
    ω is a pseudoscalar (flips under reflection, handled in caller).
    Laplacian, A, L_ii are rotation-invariant.

    Feature layout:
      - 8-dim (with position):    [x, y, is_bdy, dist_bdy, n_x, n_y, curv, bdy_dens]
      - 6-dim (position-free):    [is_bdy, dist_bdy, n_x, n_y, curv, bdy_dens]
    Only (x,y) and (n_x,n_y) need rotation; all other cols are scalar.
    """
    theta = torch.rand(1, device=device).item() * 2 * np.pi
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    flip = torch.rand(1).item() > 0.5

    nf = nf.clone()
    D = nf.shape[-1]
    has_position = (D == 8)
    # Offset to boundary feature columns
    bf_off = 2 if has_position else 0
    n_x_col = bf_off + 2  # normal_x index
    n_y_col = bf_off + 3  # normal_y index

    if has_position:
        x, y = nf[:, :, 0:1].clone(), nf[:, :, 1:2].clone()
        nf[:, :, 0:1] = cos_t * x - sin_t * y
        nf[:, :, 1:2] = sin_t * x + cos_t * y

    # Rotate boundary normals
    nx, ny = nf[:, :, n_x_col:n_x_col+1].clone(), nf[:, :, n_y_col:n_y_col+1].clone()
    nf[:, :, n_x_col:n_x_col+1] = cos_t * nx - sin_t * ny
    nf[:, :, n_y_col:n_y_col+1] = sin_t * nx + cos_t * ny

    # Rotate derivative operators
    new_deriv_ops = None
    if deriv_ops is not None:
        Wx, Wy, Lap = deriv_ops
        Wx_new = cos_t * Wx + sin_t * Wy
        Wy_new = -sin_t * Wx + cos_t * Wy
        new_deriv_ops = (Wx_new, Wy_new, Lap)

    if flip:
        # Reflect across x-axis: y → -y, n_y → -n_y, ω → -ω (in caller)
        if has_position:
            nf[:, :, 1:2] = -nf[:, :, 1:2]
        nf[:, :, n_y_col:n_y_col+1] = -nf[:, :, n_y_col:n_y_col+1]
        if new_deriv_ops is not None:
            Wx_n, Wy_n, Lap_n = new_deriv_ops
            new_deriv_ops = (Wx_n, -Wy_n, Lap_n)

    return nf, new_deriv_ops, flip


def train_epoch(model, node_feat, omega_in, omega_out, A, bs, opt,
                deriv_ops=None, deriv_stats=None, boundary_mask=None,
                L_ii=None, interior_mask=None,
                rotation_aug=False, bf_dropout=0.0, bf_noise=0.0,
                drop_node=0.0, omega_noise=0.0, omega_scale=0.0,
                omega_scale_mode='sample', task_name=None, task_weight=1.0,
                per_window_norm=False, fft_loss_weight=0.0,
                refiner_scheduler=None, predict_difference=False,
                difference_weight=0.3):
    model.train()
    n = omega_in.shape[0]
    perm = torch.randperm(n)
    losses = []
    device = omega_in.device

    for start in range(0, n - bs + 1, bs):
        idx = perm[start:start + bs]
        nf = node_feat[:1].expand(len(idx), -1, -1)
        oi = omega_in[idx]
        oo = omega_out[idx]
        cur_deriv = deriv_ops
        cur_A = A

        # Rotation augmentation
        if rotation_aug:
            nf, cur_deriv, flipped = apply_rotation_augmentation(nf, deriv_ops, device)
            if flipped:
                oi = -oi
                oo = -oo

        # Boundary feature dropout: randomly zero entire feature columns
        if bf_dropout > 0 and nf.shape[-1] > 0:
            mask = (torch.rand(1, 1, nf.shape[-1], device=device) > bf_dropout).float()
            nf = nf * mask

        # Boundary feature noise: add Gaussian noise to features
        if bf_noise > 0 and nf.shape[-1] > 0:
            nf = nf + bf_noise * torch.randn_like(nf)

        # DropNode: randomly zero out nodes' ω values (keep graph structure intact)
        if drop_node > 0:
            N = oi.shape[1]
            node_mask = (torch.rand(N, device=device) > drop_node).float()
            nm3 = node_mask[None, :, None]  # (1, N, 1) — broadcasts with (B, N, T) and (B, N, F)
            nf = nf * nm3
            oi = oi * nm3

        # ω-noise: Gaussian noise on input ω (denoising regularization)
        if omega_noise > 0:
            oi = oi + omega_noise * oi.std() * torch.randn_like(oi)

        # ω-scale: randomly scale ω magnitude (break scale memorization)
        # mode: 'sample' = same scale per sample, 'node' = per-node scale
        if omega_scale > 0:
            if omega_scale_mode == 'node':
                # Per-node scaling: different random scale at each node
                log_scale = omega_scale * torch.randn(1, oi.shape[1], 1, device=device)
            else:
                # Per-sample scaling (default): same scale for all nodes in a sample
                log_scale = omega_scale * torch.randn(oi.shape[0], 1, 1, device=device)
            scale = torch.exp(log_scale)
            oi = oi * scale
            oo = oo * scale

        # Per-window normalization: compute mu/sig from input window, normalize input+target
        if per_window_norm:
            mu = oi.mean(dim=(1, 2), keepdim=True)
            sig = oi.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            oi_in = (oi - mu) / sig
            oo_tgt = (oo - mu) / sig
        else:
            oi_in = oi
            oo_tgt = oo
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            if refiner_scheduler is not None:
                y = oo_tgt
                if predict_difference:
                    y = (y - oi_in[:, :, -1:]) / difference_weight
                K_total = refiner_scheduler.num_train_timesteps
                k = torch.randint(0, K_total, (y.shape[0],), device=y.device)
                ac = refiner_scheduler.alphas_cumprod.to(y.device)[k]
                ac_b = ac.view(-1, 1, 1)
                noise = torch.randn_like(y)
                y_noised = (ac_b.sqrt()) * y + ((1 - ac_b).sqrt()) * noise
                v_target = (ac_b.sqrt()) * noise - ((1 - ac_b).sqrt()) * y
                pred = model(nf, oi_in, cur_A, deriv_ops=cur_deriv, deriv_stats=deriv_stats,
                             boundary_mask=boundary_mask, L_ii=L_ii, interior_mask=interior_mask,
                             vertices=getattr(model, '_vertices', None),
                             task_name=task_name, target_noised=y_noised, k_idx=k)
                loss = F.mse_loss(pred, v_target)
            else:
                pred = model(nf, oi_in, cur_A, deriv_ops=cur_deriv, deriv_stats=deriv_stats,
                             boundary_mask=boundary_mask, L_ii=L_ii, interior_mask=interior_mask,
                             vertices=getattr(model, '_vertices', None),
                             task_name=task_name)
                loss = F.mse_loss(pred, oo_tgt)
            if fft_loss_weight > 0.0:
                # Temporal FFT magnitude auxiliary loss (penalize spectrum mismatch on time axis).
                # FFT in fp32 to avoid bfloat16 numerical issues inside autocast.
                with torch.amp.autocast(device_type='cuda', enabled=False):
                    pred_fft = torch.fft.rfft(pred.float(), dim=-1)
                    tgt_fft = torch.fft.rfft(oo_tgt.float(), dim=-1)
                    fft_mag_loss = F.mse_loss(pred_fft.abs(), tgt_fft.abs())
                loss = loss + fft_loss_weight * fft_mag_loss
            if task_weight != 1.0:
                loss = loss * task_weight
            # MoE aux loss (load-balance + entropy). Read attribute set by SepFNO.forward.
            _aux = getattr(model, 'last_aux_loss', None)
            _aw = float(getattr(model, 'moe_balance_weight', 0.0) or 0.0)
            if _aux is not None and _aw > 0.0:
                loss = loss + _aw * _aux
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(loss.item())
    return np.mean(losses)


def coral_alignment_step(model, geo_prepared, train_geos, bs, optimizer):
    """CORAL alignment: penalize distribution mismatch of lift features across geometries."""
    model.train()
    features = []
    for name in train_geos:
        gd = geo_prepared[name]
        n = gd['train_in'].shape[0]
        idx = torch.randperm(n)[:bs]
        nf = gd['node_feat'][:1].expand(len(idx), -1, -1)
        oi = gd['train_in'][idx]
        B, N, T = oi.shape
        nf_exp = nf.unsqueeze(2).expand(B, N, T, -1)
        omega_exp = oi.unsqueeze(-1)
        if hasattr(model, 'use_global_channel') and model.use_global_channel:
            # For phys-poisson path: include extra channels in lift input
            Wx, Wy, Lap = gd['deriv_ops']
            extra = model.global_channel(
                oi, nf, gd['L_ii'], gd['interior_mask'], gd['boundary_mask'], Wx, Wy)
            x = torch.cat([nf_exp, omega_exp, extra], dim=-1)
        else:
            x = torch.cat([nf_exp, omega_exp], dim=-1)
        h = model.lift(x)  # (B, N, T, hidden)
        features.append(h.reshape(-1, h.shape[-1]))  # (B*N*T, hidden)

    loss = torch.tensor(0.0, device=features[0].device)
    n_pairs = 0
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            fi, fj = features[i], features[j]
            loss = loss + torch.sum((fi.mean(0) - fj.mean(0)) ** 2)
            ci = (fi - fi.mean(0)).T @ (fi - fi.mean(0)) / (fi.shape[0] - 1)
            cj = (fj - fj.mean(0)).T @ (fj - fj.mean(0)) / (fj.shape[0] - 1)
            d = fi.shape[-1]
            loss = loss + torch.sum((ci - cj) ** 2) / (d * d)
            n_pairs += 1
    loss = loss / max(n_pairs, 1)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, node_feat, omega_in, omega_out, A, bs, deriv_ops=None, deriv_stats=None,
             boundary_mask=None, L_ii=None, interior_mask=None, task_name=None,
             per_window_norm=False, refiner_scheduler=None,
             predict_difference=False, difference_weight=0.3):
    model.eval()
    preds, trues = [], []
    n = omega_in.shape[0]
    for start in range(0, n, bs):
        end = min(start + bs, n)
        nf = node_feat[:1].expand(end - start, -1, -1)
        oi_b = omega_in[start:end]
        oo_b = omega_out[start:end]
        if per_window_norm:
            mu = oi_b.mean(dim=(1, 2), keepdim=True)
            sig = oi_b.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            oi_in = (oi_b - mu) / sig
        else:
            oi_in = oi_b
        if refiner_scheduler is not None:
            T_out = oo_b.shape[-1]
            y_noised = torch.randn(oi_in.shape[0], oi_in.shape[1], T_out,
                                   device=oi_in.device, dtype=oi_in.dtype)
            for k_step in refiner_scheduler.timesteps.tolist():
                v_pred = model(nf, oi_in, A, deriv_ops=deriv_ops, deriv_stats=deriv_stats,
                               vertices=getattr(model, '_vertices', None),
                               boundary_mask=boundary_mask, L_ii=L_ii,
                               interior_mask=interior_mask, task_name=task_name,
                               target_noised=y_noised, k_idx=k_step)
                y_noised = refiner_scheduler.step(v_pred, k_step, y_noised).prev_sample
            pred = y_noised
            if predict_difference:
                pred = pred * difference_weight + oi_in[:, :, -1:]
        else:
            pred = model(nf, oi_in, A, deriv_ops=deriv_ops, deriv_stats=deriv_stats, vertices=getattr(model, '_vertices', None),
                         boundary_mask=boundary_mask, L_ii=L_ii, interior_mask=interior_mask,
                         task_name=task_name)
        if per_window_norm:
            pred = pred * sig + mu
        preds.append(pred)
        trues.append(oo_b)
    preds = torch.cat(preds)
    trues = torch.cat(trues)

    # Relative L2 error (per sample, then averaged)
    rel_l2 = torch.norm(preds - trues, dim=(1, 2)) / (torch.norm(trues, dim=(1, 2)) + 1e-8)

    # R² (per sample)
    ss_res = ((preds - trues) ** 2).sum(dim=(1, 2))
    ss_tot = ((trues - trues.mean()) ** 2).sum(dim=(1, 2))
    r2 = 1 - ss_res / (ss_tot + 1e-8)

    return {
        'rel_l2': rel_l2.mean().item(),
        'r2_mean': r2.mean().item(),
        'mse': F.mse_loss(preds, trues).item(),
    }


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default=str(PDE_ROOT / 'NSE_data_qp'))
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--n-layers', type=int, default=4)
    parser.add_argument('--n-spatial', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--t-window', type=int, default=20, help='Window size (input=output length)')
    parser.add_argument('--t-start', type=int, default=20, help='Start timestep (skip early IC)')
    parser.add_argument('--feat-noise', type=float, default=0.0, help='Gaussian noise on (x,y) features')
    parser.add_argument('--boundary-aug', action='store_true', help='Random rotation of boundary normals')
    parser.add_argument('--rotation-aug', action='store_true', help='Full rotation+flip augmentation')
    parser.add_argument('--no-global-channel', action='store_true',
                        help='Disable learned Poisson global channel (clean SepFNO baseline)')
    parser.add_argument('--no-position', action='store_true',
                        help='Drop (x,y) from node features to prevent position memorization')
    parser.add_argument('--normalize-position', action='store_true',
                        help='Center + unit-scale (x,y) per-geometry (block absolute but keep relative)')
    parser.add_argument('--no-nodefeat', action='store_true',
                        help='Drop ALL node features (ω + topology only, strictest separation)')
    parser.add_argument('--cheb-order', type=int, default=0,
                        help='Chebyshev polynomial order for spatial op (T_0..T_K of A). 0 = legacy A@h iteration')
    parser.add_argument('--coral-weight', type=float, default=0.0,
                        help='CORAL alignment loss weight across training geometries')
    parser.add_argument('--bf-dropout', type=float, default=0.0,
                        help='Boundary feature dropout probability during training')
    parser.add_argument('--bf-noise', type=float, default=0.0,
                        help='Gaussian noise std on boundary features during training')
    parser.add_argument('--drop-node', type=float, default=0.0,
                        help='Randomly zero out nodes omega+features during training')
    parser.add_argument('--omega-noise', type=float, default=0.0,
                        help='Gaussian noise scale on input omega (relative to std)')
    parser.add_argument('--omega-scale', type=float, default=0.0,
                        help='Log-normal scale augmentation on omega (e.g. 0.3 = ±30%% variation)')
    parser.add_argument('--omega-scale-mode', default='sample', choices=['sample', 'node'],
                        help='Scale mode: sample=same per sample, node=per-node independent')
    parser.add_argument('--geos-per-epoch', type=int, default=0,
                        help='Sample K geometries per epoch (0 = use all). Speeds up multi-geo training')
    parser.add_argument('--phys-poisson', action='store_true',
                        help='Add fixed physical Poisson ψ/u/v channels (no learned MLP)')
    parser.add_argument('--ckpt-dir', default=str(RESULTS_ROOT / 'pde/expanded/checkpoints'),
                        help='Directory for saving/loading checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint file (e.g. checkpoints/SepFNO_ep200.pt)')
    parser.add_argument('--finetune-lr', type=float, default=0.0,
                        help='Override LR with constant value after resume (0 = use saved scheduler)')
    parser.add_argument('--use-layernorm', action='store_true',
                        help='Add LayerNorm before each FNO layer')
    parser.add_argument('--spat-bottleneck', type=int, default=0,
                        help='Bottleneck dim for spatial block (0 = no bottleneck)')
    parser.add_argument('--freq-dropout', type=float, default=0.0,
                        help='Random Fourier mode dropout (preserves DC)')
    parser.add_argument('--stoch-depth', type=float, default=0.0,
                        help='Stochastic depth probability (random layer skip)')
    parser.add_argument('--hidden-dropout', type=float, default=0.0,
                        help='Dropout on hidden features between FNO layers')
    parser.add_argument('--ln-init-scale', type=float, default=1.0,
                        help='Initial gamma for LayerNorm (soft init = 0.1 starts as ~identity)')
    parser.add_argument('--test-geo', type=str, default=None, help='Specific test geometry name')
    parser.add_argument('--test-time-split', type=float, default=0.0,
                        help='If >0, include test_geo in training using its first FRAC of time-window starts; '
                             'evaluate on the remaining late-time windows. 0 = standard cross-geo (default).')
    parser.add_argument('--include-test-geo', action='store_true',
                        help='Include test_geo in training using standard random 80/20 window split '
                             '(full time range). Compares against test-only oracle to test data-multiplier '
                             'when test-geo data is available.')
    parser.add_argument('--train-geos', type=str, default=None,
                        help='Comma-separated list of training geometry names (subset selection)')
    parser.add_argument('--film', action='store_true',
                        help='Use FiLM conditioning: boundary features modulate ω via scale+shift')
    parser.add_argument('--run-meshgraphnet', action='store_true',
                        help='Include MeshGraphNet baseline (slow, per-timestep message passing)')
    parser.add_argument('--lora-rank', type=int, default=0,
                        help='If >0, enable per-task LoRA adapters of given rank on lift+project layers (SepFNO only)')
    parser.add_argument('--only-model', type=str, default=None,
                        help='Run ONLY this model (e.g. GraphSAGE_FNO, MeshGraphNet)')
    parser.add_argument('--loss-weight-by-vxstd', action='store_true',
                        help='Weight per-task loss by vx_std / mean(vx_std) (high-flow tasks contribute more)')
    parser.add_argument('--oversample-high-flow', type=int, default=0,
                        help='Replicate tasks with vx_std>0.4 N times per epoch (0=off)')
    parser.add_argument('--moe-experts', type=int, default=0,
                        help='Number of MoE experts in temporal spectral conv (0=off)')
    parser.add_argument('--moe-balance-weight', type=float, default=0.001,
                        help='Weight on MoE per-sample entropy aux loss (minimized; '
                             'sharpens gates). Was load-balance+entropy, see fix notes.')
    parser.add_argument('--per-window-norm', action='store_true',
                        help='Per-window mean/std normalization of input/target before MSE loss. '
                             'Applied at train and eval; raw RMSE recovered via inverse-transform.')
    parser.add_argument('--t-input', type=int, default=0,
                        help='[BLOCKED/NO-OP] Decoupled input window length. SepFNO project layer '
                             'is per-timestep so output T == input T; supporting T_in != T_out '
                             'requires architectural change. Currently a no-op.')
    parser.add_argument('--fft-loss-weight', type=float, default=0.0,
                        help='Weight for temporal FFT magnitude auxiliary loss. '
                             'When >0, adds W * MSE(|rFFT_t(pred)|, |rFFT_t(target)|).')
    parser.add_argument('--ufno-spatial', action='store_true',
                        help='Add U-FNO-style parallel high-freq spatial residual branch '
                             '(per-node Cheb mixing, no FFT) to SepFNO. Off by default.')
    parser.add_argument('--use-refiner', action='store_true',
                        help='Enable PDE-Refiner refinement-based denoising (v-prediction DDPM).')
    parser.add_argument('--num-refinement-steps', type=int, default=3,
                        help='K refinement steps for PDE-Refiner (default 3).')
    parser.add_argument('--min-noise-std', type=float, default=4e-7,
                        help='Minimum noise std for PDE-Refiner (default 4e-7).')
    parser.add_argument('--predict-difference', action='store_true',
                        help='PDE-Refiner predict_difference: model fits y diff.')
    parser.add_argument('--difference-weight', type=float, default=0.3,
                        help='Difference weight for predict_difference (default 0.3).')
    args = parser.parse_args()

    refiner_scheduler = None
    if args.use_refiner:
        refiner_scheduler = RefinerScheduler(
            num_refinement_steps=args.num_refinement_steps,
            min_noise_std=args.min_noise_std,
            device=args.device,
        )
        print(f'[PDE-Refiner] enabled: K={args.num_refinement_steps}, '
              f'min_noise_std={args.min_noise_std}, predict_difference={args.predict_difference}')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device

    T_w = args.t_window  # window size: input T_w steps → predict next T_w steps
    T_total = T_w * 2

    # Load geometries
    geo_files = sorted([f for f in os.listdir(args.data_dir) if f.endswith('.pt')])
    all_geo = {}
    for f in geo_files:
        name = f.replace('nse_', '').replace('.pt', '')
        data = load_nse_data(os.path.join(args.data_dir, f))
        if data['omega'][:, :, :args.t_start + T_total + 50].isnan().any():
            print(f'  SKIP {name}: NaN')
            continue
        all_geo[name] = data
        print(f'  {name}: {data["vertices"].shape[0]} nodes')

    geo_names = list(all_geo.keys())
    print(f'Usable: {geo_names}')
    print(f'Task: {T_w} input steps → {T_w} output steps (window={T_w})')

    # Determine test_geo up front so the data prep loop can apply time-split if requested
    if args.test_geo and args.test_geo in geo_names:
        test_geo = args.test_geo
    else:
        test_geo = geo_names[-1]
    if args.test_time_split > 0:
        print(f'TIME-SPLIT MODE: test_geo {test_geo} will use first {args.test_time_split:.0%} of starts for training, '
              f'remainder for evaluation.')

    # Prepare data: sliding windows of (T_in → T_out) from each geometry
    geo_prepared = {}
    for name in geo_names:
        data = all_geo[name]
        verts = data['vertices']
        tris = data['triangles']
        n_nodes = verts.shape[0]
        omega = data['omega']  # (n_sample, n_nodes, n_t)

        A = build_adjacency(tris, n_nodes).to(device)
        bf = compute_boundary_features(verts, tris, n_nodes)
        if args.no_nodefeat:
            nf = torch.zeros(n_nodes, 0, device=device)  # (N, 0) — ω + topology only
        elif args.no_position:
            nf = bf.to(device)  # (N, 6) — drop (x, y), keep only boundary features
        else:
            verts_in = verts
            if args.normalize_position:
                # Center + unit-scale per-geometry: blocks absolute-position memorization
                v_min = verts.min(dim=0, keepdim=True).values
                v_max = verts.max(dim=0, keepdim=True).values
                v_center = 0.5 * (v_min + v_max)
                v_scale = 0.5 * (v_max - v_min).max() + 1e-8
                verts_in = (verts - v_center) / v_scale  # now in roughly [-1, 1]
            nf = torch.cat([verts_in, bf], dim=1).to(device)  # (N, 8)

        # Precompute derivative operators (fixed, not learned)
        print(f'    Building derivative operators for {name} ({n_nodes} nodes)...')
        Wx, Wy, Lap = build_derivative_operators(verts)
        deriv_ops = (Wx.to(device), Wy.to(device), Lap.to(device))

        # Create sliding window pairs
        n_sample, _, n_t = omega.shape
        max_start = min(200, n_t - T_total)  # stay before NaN region
        starts = list(range(args.t_start, max_start, T_w // 2))  # stride half-window

        omega_ins, omega_outs = [], []
        for s in starts:
            omega_ins.append(omega[:, :, s:s + T_w])
            omega_outs.append(omega[:, :, s + T_w:s + T_total])

        omega_ins = torch.cat(omega_ins, dim=0).to(device)   # (N_pairs, n_nodes, T_in)
        omega_outs = torch.cat(omega_outs, dim=0).to(device)  # (N_pairs, n_nodes, T_out)

        n_pairs = omega_ins.shape[0]
        n_per_start = omega.shape[0]  # n_sample (windows per start time)
        if name == test_geo and args.test_time_split > 0:
            # Time-based split: early start times -> training, late -> evaluation. No shuffling.
            n_starts_early = max(1, int(round(len(starts) * args.test_time_split)))
            n_train = n_starts_early * n_per_start
            train_idx = torch.arange(n_train)
            val_idx = torch.arange(n_train, n_pairs)
            print(f'    TIME-SPLIT: {len(starts)} starts -> {n_starts_early} train ({n_train} windows) | '
                  f'{len(starts) - n_starts_early} test ({n_pairs - n_train} windows)')
        else:
            n_train = int(n_pairs * 0.8)
            perm = torch.randperm(n_pairs)
            train_idx = perm[:n_train]
            val_idx = perm[n_train:]

        # Compute global derivative stats from training windows
        with torch.no_grad():
            sample_omega = omega_ins[:100]  # first 100 windows
            dx = torch.bmm(Wx.to(device).unsqueeze(0).expand(min(100,sample_omega.shape[0]),-1,-1), sample_omega.to(device))
            dy = torch.bmm(Wy.to(device).unsqueeze(0).expand(min(100,sample_omega.shape[0]),-1,-1), sample_omega.to(device))
            lp = torch.bmm(Lap.to(device).unsqueeze(0).expand(min(100,sample_omega.shape[0]),-1,-1), sample_omega.to(device))
            deriv_stats = (dx.std().item(), dy.std().item(), lp.std().item())
        print(f'    Deriv stats: dx_std={deriv_stats[0]:.2f}, dy_std={deriv_stats[1]:.2f}, lap_std={deriv_stats[2]:.2f}')

        # Boundary mask for Jacobi BC in stream function solve
        from collections import defaultdict as _dd
        _ec = _dd(int)
        for _tri in tris.numpy():
            for _i in range(3):
                _e = tuple(sorted((int(_tri[_i]), int(_tri[(_i+1)%3]))))
                _ec[_e] += 1
        _bn = set(idx for e, c in _ec.items() if c == 1 for idx in e)
        bmask = torch.zeros(n_nodes, dtype=torch.bool, device=device)
        bmask[list(_bn)] = True
        imask = ~bmask

        # Precompute interior Laplacian block for exact Poisson solve
        Lap_cpu = Lap.cpu()
        L_ii = Lap_cpu[imask.cpu()][:, imask.cpu()].to(device)  # (N_int, N_int)
        print(f'    L_ii shape: {L_ii.shape} (interior Laplacian for Poisson solve)')

        geo_prepared[name] = {
            'vx_std': float(omega.std().item()),
            'node_feat': nf.unsqueeze(0),
            'vertices': data['vertices'].to(device),  # for MeshGraphNet edge features
            'A': A,
            'deriv_ops': deriv_ops,
            'deriv_stats': deriv_stats,
            'boundary_mask': bmask,
            'interior_mask': imask,
            'L_ii': L_ii,
            'train_in': omega_ins[train_idx],
            'train_out': omega_outs[train_idx],
            'val_in': omega_ins[val_idx],
            'val_out': omega_outs[val_idx],
        }
        print(f'  {name}: {n_train} train, {n_pairs - n_train} val windows')

    # Split geometries (test_geo already determined above)
    train_geos = [g for g in geo_names if g != test_geo]
    if args.train_geos:
        selected = [g.strip() for g in args.train_geos.split(',')]
        train_geos = [g for g in selected if g in geo_prepared and g != test_geo]
    if args.test_time_split > 0 or args.include_test_geo:
        # Test geometry participates in training (early-time only or random 80%, depending on mode)
        train_geos = train_geos + [test_geo]
    if args.test_time_split > 0:
        eval_label = 'late-time held-out'
    elif args.include_test_geo:
        eval_label = 'random 20% of test-geo windows (test-geo also in train)'
    else:
        eval_label = 'all test-geo windows (cross-geo)'
    print(f'\nTrain: {train_geos}, Test: {test_geo} (eval: {eval_label})')

    # Persistence baseline
    gd = geo_prepared[test_geo]
    persist_pred = gd['val_in'][:, :, -1:].expand(-1, -1, T_w)
    persist_true = gd['val_out']
    persist_l2 = (torch.norm(persist_pred - persist_true, dim=(1, 2)) /
                  (torch.norm(persist_true, dim=(1, 2)) + 1e-8)).mean().item()
    print(f'Persistence baseline (test): rel_L2 = {persist_l2:.4f}')

    results = {}

    all_models = [
        ('SepFNO', SepFNO),
        ('GCN_FNO', GCN_FNO),
        ('MLP_FNO', MLP_FNO),
        ('GraphSAGE_FNO', GraphSAGE_FNO),
    ]
    # MeshGraphNet is expensive (per-timestep MP), only run if requested
    if getattr(args, 'run_meshgraphnet', False):
        all_models.append(('MeshGraphNet', MeshGraphNet))

    if args.only_model:
        all_models = [(n, c) for n, c in all_models if n == args.only_model]
        if not all_models:
            print(f"ERROR: --only-model={args.only_model} not found")
            sys.exit(1)

    for model_name, ModelClass in all_models:
        print(f'\n  --- {model_name} ---')
        torch.manual_seed(args.seed)
        n_nf = 0 if args.no_nodefeat else geo_prepared[list(geo_prepared.keys())[0]]['node_feat'].shape[-1]
        model_kwargs = dict(n_node_feat=n_nf, hidden=args.hidden,
                            n_fno_layers=args.n_layers,
                            n_spatial_iters=args.n_spatial,
                            dropout=args.dropout)
        if ModelClass is SepFNO:
            if args.phys_poisson:
                model_kwargs['use_global_channel'] = True
                model_kwargs['n_global_channels'] = 0  # physical ψ/u/v only, no learned
            else:
                model_kwargs['use_global_channel'] = not args.no_global_channel
            model_kwargs['cheb_order'] = args.cheb_order
            model_kwargs['use_layernorm'] = args.use_layernorm
            model_kwargs['spat_bottleneck'] = args.spat_bottleneck
            model_kwargs['freq_dropout'] = args.freq_dropout
            model_kwargs['stoch_depth'] = args.stoch_depth
            model_kwargs['hidden_dropout'] = args.hidden_dropout
            model_kwargs['ln_init_scale'] = args.ln_init_scale
            model_kwargs['lora_rank'] = args.lora_rank
            model_kwargs['moe_experts'] = args.moe_experts
            model_kwargs['moe_balance_weight'] = args.moe_balance_weight
            model_kwargs['ufno_spatial'] = args.ufno_spatial
        model = ModelClass(**model_kwargs).to(device)
        # Register per-task LoRA adapters for all training geometries (and the test geo,
        # so resume/eval round-trips work). Done after .to(device) so adapters live on GPU.
        if ModelClass is SepFNO and args.lora_rank > 0:
            model.register_lora_tasks(list(geo_prepared.keys()))
            print(f'  LoRA: rank={args.lora_rank}, registered {len(geo_prepared)} task adapters')
        n_params = sum(p.numel() for p in model.parameters())
        print(f'  Params: {n_params:,}')

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val = float('inf')
        best_state = None
        start_epoch = 1
        t0 = time.time()

        # Resume from checkpoint if specified
        if args.resume and model_name == 'SepFNO':
            ckpt = torch.load(args.resume, weights_only=False)
            model.load_state_dict(ckpt['model'])
            optimizer.load_state_dict(ckpt['optimizer'])
            scheduler.load_state_dict(ckpt['scheduler'])
            start_epoch = ckpt['epoch'] + 1
            best_val = ckpt.get('best_val', float('inf'))
            print(f'  Resumed from {args.resume}, starting at epoch {start_epoch}')
            if args.finetune_lr > 0:
                for pg in optimizer.param_groups:
                    pg['lr'] = args.finetune_lr
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=args.epochs - start_epoch + 1)
                print(f'  Fine-tune mode: constant LR={args.finetune_lr} (new cosine over remaining {args.epochs - start_epoch + 1} epochs)')

        os.makedirs(args.ckpt_dir, exist_ok=True)

        for epoch in range(start_epoch, args.epochs + 1):
            ep_losses = []
            # Optionally sample K geometries per epoch for faster multi-geo training
            if args.geos_per_epoch > 0 and len(train_geos) > args.geos_per_epoch:
                import random
                epoch_geos = random.sample(train_geos, args.geos_per_epoch)
            else:
                epoch_geos = list(train_geos)
            # Oversample high-flow tasks (vx_std>0.4) N times per epoch
            if args.oversample_high_flow > 0:
                extra = []
                for _n in epoch_geos:
                    if geo_prepared[_n].get('vx_std', 0.0) > 0.4:
                        extra.extend([_n] * (args.oversample_high_flow - 1))
                epoch_geos = epoch_geos + extra
                if epoch == start_epoch:
                    print(f'  oversample-high-flow={args.oversample_high_flow}: epoch_geos len {len(train_geos)} -> {len(epoch_geos)}')
            # Per-task loss weights from vx_std
            if args.loss_weight_by_vxstd:
                _vs = [geo_prepared[n].get('vx_std', 0.0) for n in train_geos]
                _mvs = float(np.mean(_vs)) if len(_vs) > 0 and np.mean(_vs) > 0 else 1.0
                _task_w = {n: (geo_prepared[n].get('vx_std', 0.0) / _mvs) for n in train_geos}
                if epoch == start_epoch:
                    _wmin = min(_task_w.values()); _wmax = max(_task_w.values())
                    print(f'  loss-weight-by-vxstd: mean_vx_std={_mvs:.4f}, weight range [{_wmin:.3f}, {_wmax:.3f}]')
            else:
                _task_w = None
            for name in epoch_geos:
                gd = geo_prepared[name]
                model._vertices = gd.get('vertices', None)  # for MeshGraphNet
                _w = _task_w[name] if _task_w is not None else 1.0
                loss = train_epoch(model, gd['node_feat'], gd['train_in'],
                                   gd['train_out'], gd['A'], args.batch_size, optimizer,
                                   deriv_ops=gd['deriv_ops'],
                                   rotation_aug=args.rotation_aug,
                                   bf_dropout=args.bf_dropout,
                                   bf_noise=args.bf_noise,
                                   drop_node=args.drop_node,
                                   omega_noise=args.omega_noise,
                                   omega_scale=args.omega_scale,
                                   omega_scale_mode=args.omega_scale_mode,
                                   task_name=name, task_weight=_w, per_window_norm=args.per_window_norm, fft_loss_weight=args.fft_loss_weight,
                                   refiner_scheduler=refiner_scheduler,
                                   predict_difference=args.predict_difference,
                                   difference_weight=args.difference_weight)
                ep_losses.append(loss)

            # CORAL alignment step (SepFNO only — other models have different lift dims)
            if args.coral_weight > 0 and ModelClass is SepFNO:
                coral_l = coral_alignment_step(
                    model, geo_prepared, train_geos, args.batch_size, optimizer)
            scheduler.step()

            if epoch % 10 == 0 or epoch == 1:
                val_l2s = []
                gate_logs = []
                for name in train_geos:
                    gd = geo_prepared[name]
                    res = evaluate(model, gd['node_feat'], gd['val_in'],
                                   gd['val_out'], gd['A'], args.batch_size, deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],
                                   boundary_mask=gd['boundary_mask'],
                                   L_ii=gd['L_ii'], interior_mask=gd['interior_mask'],
                                   task_name=name, per_window_norm=args.per_window_norm)
                    val_l2s.append(res['rel_l2'])
                    gm = getattr(model, 'last_gate_mean', None)
                    if gm is not None:
                        gate_logs.append((name, float(gd.get('vx_std', -1)), [float(x) for x in gm.detach().cpu().numpy().flatten()]))
                if gate_logs:
                    print(f'    [GATE@ep{epoch}] ' + ' | '.join(f'{n}:vx={v:.2f},g={g}' for n,v,g in gate_logs[:8]), flush=True)
                    # Save full CSV for later analysis
                    import csv
                    csv_path = os.path.join(args.ckpt_dir, 'gate_log.csv')
                    write_header = not os.path.exists(csv_path)
                    with open(csv_path, 'a') as f:
                        w = csv.writer(f)
                        if write_header: w.writerow(['epoch','task','vx_std','gates','val_l2'])
                        for (n,v,g), l2 in zip(gate_logs, val_l2s):
                            w.writerow([epoch, n, v, str(g), l2])

                gd = geo_prepared[test_geo]
                test_res = evaluate(model, gd['node_feat'], gd['val_in'],
                                    gd['val_out'], gd['A'], args.batch_size, deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],
                                   boundary_mask=gd['boundary_mask'],
                                   L_ii=gd['L_ii'], interior_mask=gd['interior_mask'],
                                   task_name=test_geo, per_window_norm=args.per_window_norm)

                avg_val = np.mean(val_l2s)
                if avg_val < best_val:
                    best_val = avg_val
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

                print(f'    Ep {epoch:3d} | loss {np.mean(ep_losses):.4f} | '
                      f'src L2={avg_val:.4f} | tgt L2={test_res["rel_l2"]:.4f} '
                      f'R²={test_res["r2_mean"]:.4f} | {time.time()-t0:.0f}s')

            # Save checkpoint every 50 epochs (SepFNO only)
            if ModelClass is SepFNO and epoch % 5 == 0:
                ckpt_path = os.path.join(args.ckpt_dir, f'{model_name}_ep{epoch}.pt')
                torch.save({
                    'epoch': epoch, 'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_val': best_val,
                }, ckpt_path)
                print(f'    Saved checkpoint: {ckpt_path}')

        if best_state:
            model.load_state_dict(best_state)

        gd = geo_prepared[test_geo]
        final = evaluate(model, gd['node_feat'], gd['val_in'],
                         gd['val_out'], gd['A'], args.batch_size, deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],
                                   boundary_mask=gd['boundary_mask'],
                                   L_ii=gd['L_ii'], interior_mask=gd['interior_mask'],
                                   task_name=test_geo, per_window_norm=args.per_window_norm)

        gd_src = geo_prepared[train_geos[0]]
        src_res = evaluate(model, gd_src['node_feat'], gd_src['val_in'],
                           gd_src['val_out'], gd_src['A'], args.batch_size, deriv_ops=gd_src['deriv_ops'], deriv_stats=gd_src['deriv_stats'],
                           boundary_mask=gd_src['boundary_mask'],
                           L_ii=gd_src['L_ii'], interior_mask=gd_src['interior_mask'],
                           task_name=train_geos[0])

        results[model_name] = {'test': final, 'src': src_res, 'params': n_params}
        print(f'    Final: src L2={src_res["rel_l2"]:.4f} | tgt L2={final["rel_l2"]:.4f}')

    # Oracle
    print(f'\n  --- Oracle (SepFNO on {test_geo}) ---')
    torch.manual_seed(args.seed)
    n_nf = 0 if args.no_nodefeat else (6 if args.no_position else 8)
    oracle_gc = True if args.phys_poisson else (not args.no_global_channel)
    oracle_ngc = 0 if args.phys_poisson else 2
    model = SepFNO(n_node_feat=n_nf, hidden=args.hidden, n_fno_layers=args.n_layers,
                   n_spatial_iters=args.n_spatial, dropout=args.dropout,
                   use_global_channel=oracle_gc, n_global_channels=oracle_ngc,
                   cheb_order=args.cheb_order,
                   use_layernorm=args.use_layernorm,
                   spat_bottleneck=args.spat_bottleneck,
                   freq_dropout=args.freq_dropout,
                   stoch_depth=args.stoch_depth,
                   hidden_dropout=args.hidden_dropout,
                   ln_init_scale=args.ln_init_scale,
                   film_conditioning=args.film,
                   refiner_steps=(args.num_refinement_steps if args.use_refiner else 0)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    gd = geo_prepared[test_geo]
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, gd['node_feat'], gd['train_in'],
                           gd['train_out'], gd['A'], args.batch_size, optimizer,
                           deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],
                                   boundary_mask=gd['boundary_mask'],
                                   L_ii=gd['L_ii'], interior_mask=gd['interior_mask'], fft_loss_weight=args.fft_loss_weight,
                                   refiner_scheduler=refiner_scheduler,
                                   predict_difference=args.predict_difference,
                                   difference_weight=args.difference_weight)
        scheduler.step()
        if epoch % 10 == 0:
            res = evaluate(model, gd['node_feat'], gd['val_in'],
                           gd['val_out'], gd['A'], args.batch_size, deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],
                                   boundary_mask=gd['boundary_mask'],
                                   L_ii=gd['L_ii'], interior_mask=gd['interior_mask'],
                                   refiner_scheduler=refiner_scheduler,
                                   predict_difference=args.predict_difference,
                                   difference_weight=args.difference_weight)
            print(f'    Ep {epoch:3d} | loss {loss:.4f} | L2={res["rel_l2"]:.4f} '
                  f'R²={res["r2_mean"]:.4f} | {time.time()-t0:.0f}s')

    oracle = evaluate(model, gd['node_feat'], gd['val_in'],
                      gd['val_out'], gd['A'], args.batch_size, deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],
                                   boundary_mask=gd['boundary_mask'],
                                   L_ii=gd['L_ii'], interior_mask=gd['interior_mask'],
                                   refiner_scheduler=refiner_scheduler,
                                   predict_difference=args.predict_difference,
                                   difference_weight=args.difference_weight)

    # Summary
    sep = '=' * 70
    print(f'\n{sep}')
    print(f'  PDE-FNO: {T_w}→{T_w} steps, train {train_geos} → test {test_geo}')
    print(sep)
    print(f'  {"Model":<12} | {"Params":>7} | {"Src L2":>7} | {"Tgt L2":>7} | {"Tgt R²":>7}')
    print(f'  {"-"*12}-+-{"-"*7}-+-{"-"*7}-+-{"-"*7}-+-{"-"*7}')
    for name, r in results.items():
        print(f'  {name:<12} | {r["params"]:>7,} | {r["src"]["rel_l2"]:>7.4f} | '
              f'{r["test"]["rel_l2"]:>7.4f} | {r["test"]["r2_mean"]:>7.4f}')
    print(f'  {"Oracle":<12} | {"":>7} | {"":>7} | '
          f'{oracle["rel_l2"]:>7.4f} | {oracle["r2_mean"]:>7.4f}')
    print(f'  {"Persistence":<12} | {"":>7} | {"":>7} | {persist_l2:>7.4f} | {"":>7}')


if __name__ == '__main__':
    main()

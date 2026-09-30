"""Compute Muskingum-Cunge coefficients from physical properties.

Instead of learning c1/c2/c3/c4 with an MLP, compute them directly from
the known MC formula at representative discharge levels (percentiles of
Q_repro).  This gives K physically-grounded regimes that the temporal CNN
can blend.

Key challenge: physical MC c3 = (2K(1-x) - dt) / (2K(1-x) + dt) goes
negative when the wave passes through in < 1 timestep (high Q, short
reaches).  The SCGSNO FFT-IIR kernel requires c3 in (0,1).

We solve this by computing the physical travel time K_travel and mapping
it to a stable IIR c3 = exp(-dt / K_eff), which is always in (0,1) and
captures the correct timescale.
"""

import numpy as np
import torch

SLOPE_MIN = 1e-4
DT = 3600.0
X_STORAGE = 0.3


def compute_celerity(Q, n_manning, q_sp, p_sp, slope):
    """Compute wave celerity from discharge (identical to dMC).

    Args:
        Q, n_manning, q_sp, p_sp, slope: [m] numpy arrays

    Returns:
        celerity: [m] numpy array (m/s)
    """
    slope = np.maximum(slope, SLOPE_MIN)
    Q_abs = np.maximum(np.abs(Q), 1e-4)

    depth = np.power(
        Q_abs * n_manning * (q_sp + 1) / (p_sp * np.power(slope, 0.5)),
        3.0 / (5.0 + 3.0 * q_sp),
    )
    v = (1.0 / n_manning) * np.power(depth, 2.0 / 3.0) * np.power(slope, 0.5)
    return np.clip(v, 0.3, 15.0) * 5.0 / 3.0


def compute_mc_coefficients(Q, n_manning, q_sp, p_sp, slope, length,
                            dt=DT, x_storage=X_STORAGE):
    """Compute exact MC c1/c2/c3/c4 (may have c3 < 0).

    All inputs are 1-D numpy arrays of shape [m].

    Returns:
        c1, c2, c3, c4: numpy arrays [m]
    """
    celerity = compute_celerity(Q, n_manning, q_sp, p_sp, slope)
    K = length / (celerity + 1e-10)

    denom = 2.0 * K * (1.0 - x_storage) + dt
    c1 = (dt - 2.0 * K * x_storage) / denom
    c2 = (dt + 2.0 * K * x_storage) / denom
    c3 = (2.0 * K * (1.0 - x_storage) - dt) / denom
    c4 = 2.0 * dt / denom

    return c1.astype(np.float32), c2.astype(np.float32), \
           c3.astype(np.float32), c4.astype(np.float32)


def compute_stable_coefficients(Q, n_manning, q_sp, p_sp, slope, length,
                                dt=DT, x_storage=X_STORAGE):
    """Compute IIR-stable coefficients from physical travel time.

    Uses K_travel from MC physics but maps to stable IIR coefficients:
      c3 = exp(-dt / K_eff)           always in (0, 1)
      c1 + c2 = 1 - c3               mass conservation
      c1/c2 ratio from MC formula     preserves upstream weighting
      c4 = 1 - c3                     lateral inflow (= c1 + c2)

    Args:
        Q, n_manning, q_sp, p_sp, slope, length: [m] numpy arrays

    Returns:
        c1, c2, c3, c4: numpy arrays [m], all well-conditioned
    """
    celerity = compute_celerity(Q, n_manning, q_sp, p_sp, slope)
    K_travel = length / (celerity + 1e-10)

    # Map travel time to stable IIR decay.
    # K_eff = max(K_travel, 0.5*dt) avoids c3 -> 0 for very fast reaches.
    K_eff = np.maximum(K_travel, 0.5 * dt)
    c3 = np.exp(-dt / K_eff)
    c3 = np.clip(c3, 0.01, 0.99)

    # c1 + c2 = 1 - c3 (mass balance)
    sum_c12 = 1.0 - c3

    # Preserve the MC upstream weighting ratio: c1/c2 = (dt-2Kx)/(dt+2Kx)
    # This stays well-defined for all K >= 0.
    num = dt - 2.0 * K_travel * x_storage
    den = dt + 2.0 * K_travel * x_storage
    ratio = np.clip(num / (den + 1e-10), -0.5, 1.0)

    # c1 = sum_c12 * ratio / (1 + ratio), c2 = sum_c12 / (1 + ratio)
    frac = 1.0 / (1.0 + ratio + 1e-10)
    c2 = sum_c12 * frac
    c1 = sum_c12 - c2

    # c4 = c1 + c2 = 1 - c3  (same as MC: lateral inflow weight)
    c4 = sum_c12

    return c1.astype(np.float32), c2.astype(np.float32), \
           c3.astype(np.float32), c4.astype(np.float32)


def compute_regime_coefficients(Q_repro, node_idx, sa, n_m, qsp, psp,
                                percentiles=(2, 50, 99.5)):
    """Compute stable IIR coefficients at K discharge percentiles.

    Args:
        Q_repro:     [T, m_full] full reproduced discharge (numpy)
        node_idx:    list of global node indices in this subgraph
        sa:          [N, 7] spatial_attributes tensor (full graph)
        n_m:         [N] Manning's n tensor
        qsp:         [N] q_spatial tensor
        psp:         [N] p_spatial tensor
        percentiles: tuple of K percentile levels

    Returns:
        dict with 'c1','c2','c3','c4' each torch.Tensor [K, m_local],
        and 'Q_percentiles' [K, m_local] numpy array.
    """
    K = len(percentiles)
    m = len(node_idx)

    # Extract raw physical properties for this subgraph
    n_np = n_m[node_idx].numpy() if isinstance(n_m, torch.Tensor) else n_m[node_idx]
    q_np = qsp[node_idx].numpy() if isinstance(qsp, torch.Tensor) else qsp[node_idx]
    p_np = psp[node_idx].numpy() if isinstance(psp, torch.Tensor) else psp[node_idx]

    sa_local = sa[node_idx]
    slope_np = sa_local[:, 3].numpy() if isinstance(sa_local, torch.Tensor) else sa_local[:, 3]
    length_np = sa_local[:, 0].numpy() if isinstance(sa_local, torch.Tensor) else sa_local[:, 0]

    # Discharge percentiles at each node
    Q_node = Q_repro[:, node_idx]  # [T, m]
    Q_pcts = np.percentile(Q_node, percentiles, axis=0)  # [K, m]

    c1_all = np.zeros((K, m), dtype=np.float32)
    c2_all = np.zeros((K, m), dtype=np.float32)
    c3_all = np.zeros((K, m), dtype=np.float32)
    c4_all = np.zeros((K, m), dtype=np.float32)

    for k in range(K):
        c1_all[k], c2_all[k], c3_all[k], c4_all[k] = compute_stable_coefficients(
            Q_pcts[k], n_np, q_np, p_np, slope_np, length_np,
        )

    return {
        'c1': torch.from_numpy(c1_all),
        'c2': torch.from_numpy(c2_all),
        'c3': torch.from_numpy(c3_all),
        'c4': torch.from_numpy(c4_all),
        'Q_percentiles': Q_pcts,
    }

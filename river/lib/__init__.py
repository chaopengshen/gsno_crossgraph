"""SCGSNO core library: model, graph utilities, and shared constants."""

from .config import (
    DMC_DATA, DMC_OUT, GSNO_DATA,
    MISSI_RAW, MISSI_DATA,
    BASIN_PATHS, get_basin_paths, register_basin, list_basins,
    N_FEAT, HIDDEN_DIM, N_REGIMES,
    T0, TW, MAX_M, MAX_NITER, D_MAX,
)

from .scgsno_model import (
    FloodAwareSCGSNO_WS,
    FloodAwareSCGSNO_WS_Sparse,
    compute_mc_anchors,
)

from .graph_utils import (
    compute_strahler,
    compute_flow_distance,
    compute_in_degree,
    graph_diameter_bfs,
    normalize_attributes,
    build_subgraph,
    cumul_upstream_qp,
    r2_log, r2_lin,
    r2_linear, r2_log_norm,
)

from .trunk_utils import (
    compute_subtree_depth,
    identify_trunk_nodes,
    partition_trunk,
    partition_trunk_overlapping,
    build_trunk_subgraph,
)

from .scgsno_physics import PhysicsSCGSNO_WS

from .physics_coeffs import (
    compute_mc_coefficients,
    compute_regime_coefficients,
)

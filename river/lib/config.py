# Shared constants for SCGSNO training and inference.

# ── Yangtze (default) data paths ────────────────────────────────────────────
DMC_DATA  = "/storage/group/cxs1024/default/pde_crossgraph/river_data/data/dmc/data_folder"
DMC_OUT   = "/storage/group/cxs1024/default/pde_crossgraph/river_data/data/dmc"
GSNO_DATA = "/storage/group/cxs1024/default/pde_crossgraph/river_data/river_GSNO/data"

# ── Mississippi data paths ──────────────────────────────────────────────────
MISSI_RAW   = "/storage/group/cxs1024/default/pde_crossgraph/river_data/missi_river"
MISSI_DATA  = "/storage/group/cxs1024/default/pde_crossgraph/river_data/river_GSNO/missi_data"

# ── Basin path registry ─────────────────────────────────────────────────────
BASIN_PATHS = {
    'yangtze': {
        'dmc_data':  DMC_DATA,
        'dmc_out':   DMC_OUT,
        'gsno_data': GSNO_DATA,
        'n_nodes':   50859,
        'n_timesteps': 1416,
        'dt': 3600,
    },
    'mississippi': {
        'dmc_data':  MISSI_DATA,
        'dmc_out':   MISSI_DATA,
        'gsno_data': MISSI_DATA,
        'n_nodes':   91830,
        'n_timesteps': 8736,
        'dt': 3600,
    },
}


def register_basin(name, dmc_data, n_nodes, n_timesteps, dt=3600,
                   dmc_out=None, gsno_data=None):
    """Register a new basin at runtime.

    Args:
        name: basin identifier (lowercase)
        dmc_data: path to directory with spatial_attributes.pt, n_manning.npy, etc.
        n_nodes: total number of reaches
        n_timesteps: total timesteps in forcing data
        dt: timestep in seconds (default 3600)
        dmc_out: path to dMC output (defaults to dmc_data)
        gsno_data: path to GSNO subgraphs/checkpoints (defaults to dmc_data)
    """
    name = name.lower()
    BASIN_PATHS[name] = {
        'dmc_data':  dmc_data,
        'dmc_out':   dmc_out or dmc_data,
        'gsno_data': gsno_data or dmc_data,
        'n_nodes':   n_nodes,
        'n_timesteps': n_timesteps,
        'dt': dt,
    }


def get_basin_paths(basin):
    """Return path dict for a basin name.

    Args:
        basin: any registered basin name

    Returns:
        dict with keys: dmc_data, dmc_out, gsno_data, n_nodes, n_timesteps, dt
    """
    basin = basin.lower()
    if basin not in BASIN_PATHS:
        raise ValueError(f"Unknown basin '{basin}'. Choose from: {list(BASIN_PATHS.keys())}")
    return BASIN_PATHS[basin]


def list_basins():
    """Return list of registered basin names."""
    return list(BASIN_PATHS.keys())


# Model architecture
N_FEAT     = 11
HIDDEN_DIM = 64
N_REGIMES  = 3

# Training window
T0         = 200      # warm start offset: skip first 200 steps
TW         = 1200     # effective window length

# Subgraph limits
MAX_M      = 2000     # skip graphs with more nodes
MAX_NITER  = 200      # cap n_iter for very deep graphs
D_MAX      = 200      # max diameter for trunk segments

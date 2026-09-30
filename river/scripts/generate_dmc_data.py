"""
Script to generate training data from dMC (differentiable Muskingum-Cunge).

This script should be run in the dMC environment to generate target data
for training GSNO models.

WHAT WE NEED:
-------------
1. q_prime: [m, T] lateral inflow to each reach (HAVE THIS)
2. Q_routed: [m, T] routed discharge at each reach (NEED TO GENERATE)

The Q_routed is what dMC computes internally during routing. We need to
save this as training targets for the GSNO models.

HOW TO RUN:
-----------
1. Activate the dMC environment
2. Run this script from the dMC project directory
3. The script will save Q_routed to the data folder

The GSNO models will then learn to predict Q_routed from q_prime.
"""

import sys
import torch
import numpy as np
from pathlib import Path

# Configuration - modify these paths as needed
DMC_PROJECT_PATH = Path('/home/hjj5218/travel/project/dmc_travel')
DATA_SAVE_PATH = Path('G:/Work/Claude/river_GSNO/data')


def generate_dmc_data():
    """
    Run dMC model and save routed discharge for all reaches.

    This is a template - you'll need to adapt it to your dMC setup.
    """
    # Add dMC to path
    sys.path.append(str(DMC_PROJECT_PATH))

    # Import dMC modules
    from dMC.physics_models.dMC import dMC
    from dMC.physics_models.saved_streamflow import MeritReader
    from dMC.neural_networks.multimodal import Multimodal
    from dMC.neural_networks.kan import KANNetwork
    from dMC.conf.config import Config
    from omegaconf import OmegaConf
    import hydra

    # Load config
    conf_dir = str(DMC_PROJECT_PATH / 'dMC/conf')
    with hydra.initialize_config_dir(version_base="1.3", config_dir=conf_dir):
        config = hydra.compose(config_name="config")

    config_dict = OmegaConf.to_object(config)
    config_dict["local_rank"] = 0
    config_dict["world_size"] = 1
    cfg = Config(**config_dict)

    # Initialize dMC
    device = 0
    dmc = dMC(cfg=cfg)

    # Load trained model
    checkpoint_path = 'path/to/your/checkpoint.pt'
    networks = {
        "leakance": KANNetwork(cfg=cfg.leakance_mlp, device=device),
        "spatial": KANNetwork(cfg=cfg.spatial_mlp, device=device),
    }
    multimodal = Multimodal(**networks)
    state = torch.load(checkpoint_path)
    multimodal.load_state_dict(state["model_state_dict"])
    multimodal = multimodal.to(device)

    # Load hydrofabric data
    data_path = DMC_PROJECT_PATH / 'notebooks/data_folder'
    connectivity_matrix = torch.load(data_path / 'connectivity_matrix.pt')
    spatial_attributes = torch.load(data_path / 'spatial_attributes.pt')
    transfer_matrix = np.load(data_path / 'transfer_matrix.npy')
    streamflow = np.load(data_path / 'streamflow.npy')
    normalized_leakance = torch.load(data_path / 'normalized_leakance_attributes.pt')
    normalized_spatial = torch.load(data_path / 'normalized_spatial_attributes.pt')

    # Create hydrofabric object (as in notebook)
    class HydroFabric:
        pass

    from types import SimpleNamespace
    hydrofabric = HydroFabric()
    hydrofabric.network = SimpleNamespace()
    hydrofabric.network.matrix = connectivity_matrix
    hydrofabric.spatial_attributes = spatial_attributes
    hydrofabric.normalized_spatial_attributes = normalized_spatial
    hydrofabric.normalized_leakance_attributes = normalized_leakance

    # Compute q_prime
    transfer_matrix_ts = torch.tensor(transfer_matrix, dtype=torch.float64).to(device)
    streamflow_ts = torch.tensor(streamflow).to(device)
    q_prime = streamflow_ts @ transfer_matrix_ts

    # Get neural network parameters
    nn_output = multimodal(
        leakance_inputs=normalized_leakance.to(device),
        spatial_inputs=normalized_spatial.to(device),
    )

    # Run dMC routing
    # IMPORTANT: We need to modify dMC to return the full Q_routed tensor
    # Currently dMC only returns aggregated outputs at gage locations
    dmc_output = dmc(
        hydrofabric=hydrofabric,
        leakance_parameters=nn_output["leakance"],
        spatial_parameters=nn_output["spatial"],
        streamflow=q_prime,
    )

    # The q_prime output is available
    print(f"q_prime shape: {dmc_output['q_prime'].shape}")

    # TODO: Get the routed discharge at all reaches
    # This requires modifying dMC to save intermediate results
    # Or reconstructing from the routing equations

    # For now, save what we have
    np.save(DATA_SAVE_PATH / 'q_prime_dmc.npy', q_prime.cpu().numpy())

    print(f"Data saved to {DATA_SAVE_PATH}")


def alternative_physics_routing():
    """
    Alternative: Use the physics-based routing as target.

    This implements Muskingum-Cunge routing to generate targets
    without needing to run the full dMC model.

    Pros: Simple, doesn't require dMC
    Cons: May not capture learned dMC behavior exactly
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from src import load_river_data, PhysicsConstrainedRouting

    # Load data
    data = load_river_data()
    N = data['N']
    q_prime = data['q_prime']

    # Run physics routing with different coefficient sets
    # to create diverse training data
    results = []

    for c1, c2, c3, c4 in [
        (0.2, 0.2, 0.5, 0.1),   # Default
        (0.3, 0.2, 0.4, 0.1),   # More responsive
        (0.1, 0.2, 0.6, 0.1),   # More storage
        (0.2, 0.3, 0.4, 0.1),   # Different timing
    ]:
        physics = PhysicsConstrainedRouting(N, c1=c1, c2=c2, c3=c3, c4=c4)
        with torch.no_grad():
            Q = physics(q_prime)
        results.append({
            'coeffs': (c1, c2, c3, c4),
            'q_prime': q_prime.numpy(),
            'Q_routed': Q.numpy(),
        })

    # Save
    import pickle
    with open(DATA_SAVE_PATH / 'physics_routing_data.pkl', 'wb') as f:
        pickle.dump(results, f)

    print(f"Generated {len(results)} routing scenarios")
    print(f"Saved to {DATA_SAVE_PATH / 'physics_routing_data.pkl'}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['dmc', 'physics'], default='physics',
                       help='dmc: run full dMC model, physics: use simplified physics')
    args = parser.parse_args()

    if args.mode == 'dmc':
        generate_dmc_data()
    else:
        alternative_physics_routing()

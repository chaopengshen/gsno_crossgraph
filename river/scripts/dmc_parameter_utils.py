"""
dMC Parameter Utilities

This module provides:
1. Parameter bounds for normalization/denormalization
2. On-the-fly NN parameter extraction for coupled learning
3. Helper functions for GSNO integration
"""

import numpy as np
import torch
from pathlib import Path

# Parameter bounds (from dMC/conf/config.py)
PARAMETER_BOUNDS = {
    'n': [0.01, 0.3],              # Manning's roughness
    'q_spatial': [0.0, 3.0],        # Hydraulic geometry exponent
    'p_spatial': [0.0, 42.0],       # Width coefficient
    'K_D': [1e-8, 1e-6],            # Hydraulic conductivity (m/s)
    'd_gw': [-2.0, 2.0],            # Groundwater depth (m)
    'leakance_factor': [0.0, 1.0],  # Leakance scaling factor
}

def denormalize(value, param_name):
    """
    Denormalize from [0,1] to physical range

    Args:
        value: Normalized value(s) in [0,1]
        param_name: One of ['n', 'q_spatial', 'p_spatial', 'K_D', 'd_gw', 'leakance_factor']

    Returns:
        Physical value(s) in appropriate range
    """
    bounds = PARAMETER_BOUNDS[param_name]
    return (value * (bounds[1] - bounds[0])) + bounds[0]

def normalize(value, param_name):
    """
    Normalize from physical range to [0,1]

    Args:
        value: Physical value(s)
        param_name: One of ['n', 'q_spatial', 'p_spatial', 'K_D', 'd_gw', 'leakance_factor']

    Returns:
        Normalized value(s) in [0,1]
    """
    bounds = PARAMETER_BOUNDS[param_name]
    return (value - bounds[0]) / (bounds[1] - bounds[0])


class dMCParameterExtractor:
    """
    Wrapper for on-the-fly parameter extraction from dMC neural networks

    Usage for coupled learning:
        extractor = dMCParameterExtractor(checkpoint_path, device='cuda')
        params = extractor.get_parameters(spatial_attrs, leakance_attrs)
        n, q, p = params['n'], params['q_spatial'], params['p_spatial']
    """

    def __init__(self, checkpoint_path, dmc_path=None, device='cpu'):
        """
        Initialize parameter extractor

        Args:
            checkpoint_path: Path to trained dMC checkpoint
            dmc_path: Path to dMC code directory (auto-detected if None)
            device: 'cpu' or 'cuda'
        """
        self.device = device
        self.checkpoint_path = Path(checkpoint_path)

        # Add dMC to path if needed
        if dmc_path is not None:
            import sys
            sys.path.insert(0, str(dmc_path))

        # Load neural networks
        self._load_networks()

    def _load_networks(self):
        """Load and initialize dMC neural networks"""
        from dMC.neural_networks.kan import KANNetwork
        from dMC.neural_networks.multimodal import Multimodal
        from omegaconf import OmegaConf
        import hydra
        from dMC.conf.config import Config

        # Load config
        dmc_conf_dir = str(Path(__file__).parent.parent / "dmc_travel" / "dMC" / "conf")
        with hydra.initialize_config_dir(version_base="1.3", config_dir=dmc_conf_dir):
            config = hydra.compose(config_name="config")

        config_dict = OmegaConf.to_object(config)
        config_dict["local_rank"] = 0
        config_dict["world_size"] = 1
        cfg = Config(**config_dict)

        # Create networks
        torch.set_default_dtype(torch.float32)
        networks = {
            "leakance": KANNetwork(cfg=cfg.leakance_mlp, device=self.device),
            "spatial": KANNetwork(cfg=cfg.spatial_mlp, device=self.device),
        }
        self.multimodal = Multimodal(**networks)

        # Load checkpoint
        state = torch.load(self.checkpoint_path, map_location=self.device)
        self.multimodal.load_state_dict(state["model_state_dict"])

    def get_parameters(self, spatial_attrs, leakance_attrs, denormalize_output=True):
        """
        Extract parameters from normalized attributes

        Args:
            spatial_attrs: Normalized spatial attributes (m, d_spatial)
            leakance_attrs: Normalized leakance attributes (m, d_leakance)
            denormalize_output: If True, return physical values; if False, return [0,1]

        Returns:
            Dictionary with keys: 'n', 'q_spatial', 'p_spatial', 'K_D', 'd_gw', 'leakance_factor'
        """
        with torch.no_grad():
            nn_output = self.multimodal(
                leakance_inputs=torch.tensor(leakance_attrs, device=self.device),
                spatial_inputs=torch.tensor(spatial_attrs, device=self.device),
            )

        # Extract outputs
        spatial = nn_output["spatial"]
        leakance = nn_output["leakance"]

        params = {
            'n': spatial['n'].cpu().numpy(),
            'q_spatial': spatial['q_spatial'].cpu().numpy(),
            'p_spatial': spatial['p_spatial'].cpu().numpy(),
            'K_D': leakance['K_D'].cpu().numpy(),
            'd_gw': leakance['d_gw'].cpu().numpy(),
            'leakance_factor': leakance['leakance_factor'].cpu().numpy(),
        }

        # Denormalize if requested
        if denormalize_output:
            params = {k: denormalize(v, k) for k, v in params.items()}

        return params


def save_parameter_bounds(output_path):
    """
    Save parameter bounds to file for GSNO normalization

    Args:
        output_path: Where to save bounds (e.g., 'parameter_bounds.npz')
    """
    np.savez(
        output_path,
        bounds=PARAMETER_BOUNDS,
        n_min=PARAMETER_BOUNDS['n'][0],
        n_max=PARAMETER_BOUNDS['n'][1],
        q_spatial_min=PARAMETER_BOUNDS['q_spatial'][0],
        q_spatial_max=PARAMETER_BOUNDS['q_spatial'][1],
        p_spatial_min=PARAMETER_BOUNDS['p_spatial'][0],
        p_spatial_max=PARAMETER_BOUNDS['p_spatial'][1],
        K_D_min=PARAMETER_BOUNDS['K_D'][0],
        K_D_max=PARAMETER_BOUNDS['K_D'][1],
        d_gw_min=PARAMETER_BOUNDS['d_gw'][0],
        d_gw_max=PARAMETER_BOUNDS['d_gw'][1],
        leakance_factor_min=PARAMETER_BOUNDS['leakance_factor'][0],
        leakance_factor_max=PARAMETER_BOUNDS['leakance_factor'][1],
    )


if __name__ == "__main__":
    # Save bounds
    save_parameter_bounds("parameter_bounds.npz")
    print("Parameter bounds saved to parameter_bounds.npz")

    # Print bounds
    print("\nParameter bounds (for GSNO normalization):")
    for param, bounds in PARAMETER_BOUNDS.items():
        print(f"  {param:20s}: [{bounds[0]}, {bounds[1]}]")

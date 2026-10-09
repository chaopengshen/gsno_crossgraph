#!/usr/bin/env python3
"""Plot PDE model predictions vs ground truth on the test geometry.

This is a runnable copy of scripts/figures/plot_pde_predictions.py with:
  - fixed imports from scripts/pde/pde_fno_model.py
  - explicit dataset and output directories
  - compatibility with older PyTorch versions that do not support weights_only
"""

from __future__ import annotations

import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
PDE_SCRIPT_DIR = os.path.join(REPO_ROOT, "scripts", "pde")
if PDE_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, PDE_SCRIPT_DIR)

from scripts.pde.four_geometry.pde_fno_model import (  # noqa: E402
    GCN_FNO,
    GraphSAGE_FNO,
    MLP_FNO,
    SepFNO,
    MeshGraphNet,
    build_adjacency,
    build_derivative_operators,
    compute_boundary_features,
)


from scripts.common.paths import PDE_ROOT, PDE_CHECKPOINTS, RESULTS_ROOT
DATA_DIR = str(PDE_ROOT / "NSE_data_qp")
OUTPUT_DIR = str(RESULTS_ROOT / "figures")
CKPT_DIR = str(PDE_CHECKPOINTS)
TEST_NAME = "nse_triangular_with_a_notch_inc"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def torch_load_compat(path: str):
    """Load a torch file across newer and older torch versions."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_nse_data_compat(path: str):
    d = torch_load_compat(path)
    omega = d["omega_history"] if "omega_history" in d else d["omega"]
    return {
        "omega": omega,
        "vertices": d["vertices"],
        "triangles": d["triangles"],
        "metadata": d["metadata"],
    }


def maybe_load_checkpoint(model: torch.nn.Module, ckpt_path: str) -> bool:
    if not os.path.exists(ckpt_path):
        return False

    payload = torch_load_compat(ckpt_path)
    if isinstance(payload, dict) and "model" in payload:
        state_dict = payload["model"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    else:
        state_dict = payload

    model.load_state_dict(state_dict)
    return True


def find_checkpoint_path(model_name: str) -> str | None:
    from pathlib import Path
    from scripts.pde.evaluate_heldout import find_checkpoint
    path = find_checkpoint(Path(CKPT_DIR), model_name)
    return str(path) if path else None


def main() -> None:
    import argparse
    global DATA_DIR, CKPT_DIR, OUTPUT_DIR, TEST_NAME, DEVICE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default=DATA_DIR)
    parser.add_argument('--ckpt-dir', default=CKPT_DIR)
    parser.add_argument('--out-dir', default=OUTPUT_DIR)
    parser.add_argument('--geometry', default=TEST_NAME)
    parser.add_argument('--device', default=DEVICE)
    args = parser.parse_args()
    DATA_DIR, CKPT_DIR, OUTPUT_DIR = args.data_dir, args.ckpt_dir, args.out_dir
    TEST_NAME, DEVICE = args.geometry, args.device
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    data_path = os.path.join(DATA_DIR, f"{TEST_NAME}.pt")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing dataset: {data_path}")

    data = load_nse_data_compat(data_path)
    verts = data["vertices"].cpu().numpy()
    tris = data["triangles"].cpu().numpy()
    omega = data["omega"]
    n_nodes = verts.shape[0]

    if omega.ndim != 3:
        raise ValueError(f"Expected omega to have shape (samples, nodes, time), got {tuple(omega.shape)}")
    if omega.shape[1] != n_nodes:
        raise ValueError(f"Node count mismatch: omega has {omega.shape[1]} nodes, mesh has {n_nodes}")

    A = build_adjacency(data["triangles"], n_nodes).to(DEVICE)
    bf = compute_boundary_features(data["vertices"], data["triangles"], n_nodes)
    # Match the HPC training runs: `--no-position`, so node features are boundary-only.
    nf = bf.to(DEVICE).unsqueeze(0)
    deriv_ops = tuple(op.to(DEVICE) for op in build_derivative_operators(data["vertices"]))

    triang = mtri.Triangulation(verts[:, 0], verts[:, 1], tris)

    t_window = 20
    sample_idx = 0
    window_start = 60
    total_needed = window_start + 2 * t_window
    if omega.shape[0] <= sample_idx:
        raise ValueError(f"Sample index {sample_idx} out of range for {omega.shape[0]} samples")
    if omega.shape[2] < total_needed:
        raise ValueError(
            f"Need at least {total_needed} timesteps for window_start={window_start} and t_window={t_window}, "
            f"but dataset only has {omega.shape[2]}"
        )

    omega_in = omega[sample_idx:sample_idx + 1, :, window_start:window_start + t_window].to(DEVICE)
    omega_true = omega[sample_idx, :, window_start + t_window:window_start + 2 * t_window].cpu().numpy()

    out_steps = [0, 6, 12, 18]
    vmin, vmax = np.percentile(omega_true, [2, 98])

    models_info = [
        (
            "SepFNO",
            SepFNO,
            {
                "n_node_feat": 6,
                "use_global_channel": False,
                "cheb_order": 6,
            },
        ),
        ("MLP_FNO", MLP_FNO, {"n_node_feat": 6}),
        ("GCN_FNO", GCN_FNO, {"n_node_feat": 6}),
        ("GraphSAGE_FNO", GraphSAGE_FNO, {"n_node_feat": 6}),
        ("MeshGraphNet", MeshGraphNet, {"n_node_feat": 6}),
    ]

    plot_series = [("Ground Truth", omega_true)]

    for name, model_class, extra_kwargs in models_info:
        torch.manual_seed(42)
        model = model_class(
            hidden=96,
            n_fno_layers=4,
            n_spatial_iters=2,
            dropout=0.0,
            **extra_kwargs,
        ).to(DEVICE)
        model.eval()

        loaded_from = None
        ckpt_path = find_checkpoint_path(name)
        if ckpt_path and maybe_load_checkpoint(model, ckpt_path):
            loaded_from = ckpt_path

        if loaded_from:
            print(f"Loaded {loaded_from}")
        else:
            raise FileNotFoundError(f"No checkpoint for {name} under {CKPT_DIR}")

        with torch.no_grad():
            pred = model(nf, omega_in, A, deriv_ops=deriv_ops,
                         vertices=data["vertices"].to(DEVICE)).cpu().numpy()[0]
        plot_series.append((name, pred))

    n_rows = len(out_steps)
    n_cols = len(plot_series)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    dt_per_step = 9.0 / 250

    for row, t_idx in enumerate(out_steps):
        for col, (name, field) in enumerate(plot_series):
            ax = axes[row, col]
            w = field[:, t_idx]
            ax.tripcolor(triang, w, shading="flat", cmap="RdBu_r", vmin=vmin, vmax=vmax)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])

            if row == 0:
                ax.set_title(name, fontsize=25)
            if col == 0:
                ax.set_ylabel(f"t+{(t_idx + 1) * dt_per_step * 4:.1f}s", fontsize=25)
            if name != "Ground Truth":
                err = np.abs(field[:, t_idx] - omega_true[:, t_idx]).mean()
                ax.text(
                    0.02,
                    0.02,
                    f"MAE={err:.3f}",
                    transform=ax.transAxes,
                    fontsize=18,
                    color="white",
                    backgroundcolor="black",
                )

    plt.suptitle(
        f"Cross-Geometry PDE: Predictions on Unseen Triangle+Notch Geometry",
        fontsize=31,
        y=1.01,
    )
    plt.tight_layout()
    pred_path = os.path.join(OUTPUT_DIR, "pde_prediction_comparison.png")
    plt.savefig(pred_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pred_path}")

    in_steps = [0, 6, 12, 18]
    fig2, axes2 = plt.subplots(1, len(in_steps), figsize=(4 * len(in_steps), 4))
    omega_in_np = omega_in.cpu().numpy()[0]
    for col, t_idx in enumerate(in_steps):
        ax = axes2[col]
        w = omega_in_np[:, t_idx]
        ax.tripcolor(triang, w, shading="flat", cmap="RdBu_r")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Input t={t_idx}", fontsize=20)
    plt.suptitle("Input Window (20 steps)", fontsize=25)
    plt.tight_layout()
    input_path = os.path.join(OUTPUT_DIR, "pde_input_window.png")
    plt.savefig(input_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved {input_path}")


if __name__ == "__main__":
    main()

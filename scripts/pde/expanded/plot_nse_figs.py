"""Generate two appendix figures:
  (1) nse_forced_verification.png: vorticity rollouts on 5 geometries x 5 time instants
  (2) nse_geometry_gallery.png: outlines/meshes of all 15 training geometries
"""
from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import torch, numpy as np
_FIGURES = _Path(_os.environ.get("CROSSGRAPH_RESULTS_ROOT", _DATA / "results")) / "figures"
_FIGURES.mkdir(parents=True, exist_ok=True)
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import os

DATA_DIR = str(_PDE / 'NSE_data_15g')

# ---- Figure S3: vorticity rollouts on 5 geometries x 5 time instants ----
S3_GEOS = [
    ("ellipse_triangle_hole", "Ellipse + tri-hole"),
    ("six_petal_flower_circular_hole", "Six-petal flower"),
    ("triangular_with_a_notch_inc", "Triangle + notch (test)"),
    ("hourglass", "Hourglass"),
    ("sinusoidal_channel", "Sinusoidal channel"),
]
S3_TIMES = [50, 100, 150, 200, 250]  # five time snapshots

fig, axes = plt.subplots(len(S3_GEOS), len(S3_TIMES),
                          figsize=(2.3 * len(S3_TIMES), 2.0 * len(S3_GEOS)),
                          squeeze=False)
vmax = None
for r, (geo_key, geo_name) in enumerate(S3_GEOS):
    d = torch.load(f"{DATA_DIR}/nse_{geo_key}.pt", map_location="cpu", weights_only=False)
    verts = d["vertices"].numpy()
    tris = d["triangles"].numpy()
    omega = d["omega_history"].float()  # (n_sample, N, T)
    triang = Triangulation(verts[:, 0], verts[:, 1], tris)
    # Use sample 0
    om = omega[0].numpy()  # (N, T)
    if vmax is None:
        vmax = float(np.percentile(np.abs(om), 99))
    for c, t in enumerate(S3_TIMES):
        ax = axes[r, c]
        ax.tripcolor(triang, om[:, t], shading="gouraud", cmap="RdBu_r",
                     vmin=-vmax, vmax=vmax)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(f"$t={t*0.01:.2f}$s", fontsize=10)
        if c == 0:
            ax.set_ylabel(geo_name, fontsize=9)

plt.tight_layout()
plt.savefig(str(_FIGURES / "nse_forced_verification.png"), dpi=140, bbox_inches="tight")
print("Saved nse_forced_verification.png  shape:", len(S3_GEOS), "x", len(S3_TIMES))

# ---- All-shapes gallery: 15 train geos + 1 test (= 16 panels), 4x4 grid, no fields ----
plt.close("all")
ALL_GEOS = sorted([f.replace("nse_", "").replace(".pt", "")
                   for f in os.listdir(DATA_DIR) if f.endswith(".pt")])
print(f"Found {len(ALL_GEOS)} geometries")

ncols = 4
nrows = (len(ALL_GEOS) + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(2.0 * ncols, 2.0 * nrows), squeeze=False)
for i, geo_key in enumerate(ALL_GEOS):
    ax = axes[i // ncols, i % ncols]
    d = torch.load(f"{DATA_DIR}/nse_{geo_key}.pt", map_location="cpu", weights_only=False)
    verts = d["vertices"].numpy()
    tris = d["triangles"].numpy()
    triang = Triangulation(verts[:, 0], verts[:, 1], tris)
    is_test = "triangular_with_a_notch" in geo_key
    color = "#c0392b" if is_test else "#2c3e50"
    ax.triplot(triang, color=color, linewidth=0.25, alpha=0.7)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    label = geo_key.replace("_", " ")
    if is_test:
        label += " (test)"
    ax.set_title(label, fontsize=8.5, color=color)
# Hide unused panels
for j in range(len(ALL_GEOS), nrows * ncols):
    axes[j // ncols, j % ncols].axis("off")

plt.tight_layout()
plt.savefig(str(_FIGURES / "nse_geometry_gallery.png"), dpi=140, bbox_inches="tight")
print(f"Saved nse_geometry_gallery.png  panels: {len(ALL_GEOS)}")

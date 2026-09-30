#!/usr/bin/env python3
"""Plot NSE and Burgers solution maps with quasi-periodic forcing."""
import torch, numpy as np, matplotlib, os
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

outdir = "/storage/group/cxs1024/default/cxs1024/pde_crossgraph"

# NSE
geos = ["nse_ellipse_triangle_hole", "nse_six_petal_flower_circular_hole", "nse_triangular_with_a_notch_inc"]
labels = ["Ellipse+Tri Hole", "Flower+Circle", "Triangle+Notch"]
timesteps = [0, 25, 75, 150, 230]

fig, axes = plt.subplots(len(geos), len(timesteps), figsize=(4*len(timesteps), 4*len(geos)))
for row, (name, label) in enumerate(zip(geos, labels)):
    path = f"{outdir}/NSE_data_qp/{name}.pt"
    if not os.path.exists(path):
        print(f"SKIP {name}"); continue
    d = torch.load(path, weights_only=False)
    omega = d["omega_history"].numpy()
    verts = d["vertices"].numpy()
    tris = d["triangles"].numpy()
    triang = mtri.Triangulation(verts[:,0], verts[:,1], tris)
    sample = 0
    vals = omega[sample, :, timesteps]
    vmin, vmax = np.percentile(vals, 2), np.percentile(vals, 98)
    for col, ti in enumerate(timesteps):
        ax = axes[row, col]
        ax.tripcolor(triang, omega[sample, :, ti], shading="flat", cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            dt = 9.0 / 250
            ax.set_title(f"t={ti*dt:.1f}s", fontsize=10)
        if col == 0:
            ax.set_ylabel(label, fontsize=11)

fig.suptitle("NSE Quasi-Periodic Forcing (amp=5.0, nu=0.01)", fontsize=14, y=1.01)
plt.tight_layout()
fig.savefig(f"{outdir}/nse_qp_maps.png", dpi=150, bbox_inches="tight")
print("Saved nse_qp_maps.png")

# Burgers
geos_b = ["burger_ellipse_triangle_hole", "burger_rectangle_triangle_circle_holes", "burger_triangular_with_a_notch_inc"]
labels_b = ["Ellipse+Tri", "Rect+Holes", "Triangle+Notch"]
timesteps_b = [0, 10, 30, 60, 90]

fig2, axes2 = plt.subplots(len(geos_b), len(timesteps_b), figsize=(4*len(timesteps_b), 4*len(geos_b)))
for row, (name, label) in enumerate(zip(geos_b, labels_b)):
    path = f"{outdir}/Burger_data_qp/{name}.pt"
    if not os.path.exists(path):
        print(f"SKIP {name}"); continue
    d = torch.load(path, weights_only=False)
    sol = d["solution"].numpy()
    speed = np.sqrt(sol[...,0]**2 + sol[...,1]**2)
    verts = d["vertices"].numpy()
    tris = d["triangles"].numpy()
    triang = mtri.Triangulation(verts[:,0], verts[:,1], tris)
    sample = 0
    vals = speed[sample, :, timesteps_b]
    vmin, vmax = np.percentile(vals, 2), np.percentile(vals, 98)
    for col, ti in enumerate(timesteps_b):
        ax = axes2[row, col]
        ax.tripcolor(triang, speed[sample, :, ti], shading="flat", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(f"t_idx={ti}", fontsize=10)
        if col == 0:
            ax.set_ylabel(label, fontsize=11)

fig2.suptitle("Burgers Quasi-Periodic (amp=5.0, nu=0.1) - Speed", fontsize=14, y=1.01)
plt.tight_layout()
fig2.savefig(f"{outdir}/burger_qp_maps.png", dpi=150, bbox_inches="tight")
print("Saved burger_qp_maps.png")

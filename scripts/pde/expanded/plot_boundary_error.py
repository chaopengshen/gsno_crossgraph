"""Generate the boundary-error figure for the appendix.

Two-panel plot showing SepFNO (Chebyshev mixer) vs SepTransolver (Physics-Attention)
boundary-vs-interior error distribution at the matched 4g protocol.

Finding: SepFNO's polynomial mixing concentrates error at the boundary (2.7x drop
boundary->interior); SepTransolver's slice-token attention spreads error
uniformly across the mesh (1.4x drop).
"""
from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
_FIGURES = _Path(_os.environ.get("CROSSGRAPH_RESULTS_ROOT", _DATA / "results")) / "figures"
_FIGURES.mkdir(parents=True, exist_ok=True)
import matplotlib.pyplot as plt
import numpy as np

zone_labels = ['Boundary\n(n=133)', 'Near-boundary\n(n=636)', 'Interior\n(n=418)']

# SepFNO 4g checkpoint
sepfno_zone_median = [0.3249, 0.2513, 0.1230]
sepfno_zone_p75    = [0.5837, 0.4146, 0.2454]

# SepTransolver 4g (lr=3e-5, no aug) checkpoint
septrans_zone_median = [0.2961, 0.2925, 0.2062]
septrans_zone_p75    = [0.6349, 0.6352, 0.5667]

dist_centers = [0.01, 0.035, 0.075, 0.15]
dist_labels  = ['[0.00,0.02)', '[0.02,0.05)', '[0.05,0.10)', '[0.10,0.20)']
dist_n       = [237, 284, 393, 273]
sepfno_dist_median   = [0.3166, 0.2864, 0.1935, 0.1044]
septrans_dist_median = [0.3144, 0.3185, 0.2329, 0.2068]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.2))

# Panel (a): grouped bar chart by zone
xs = np.arange(len(zone_labels))
width = 0.36
b1 = ax1.bar(xs - width/2, sepfno_zone_median,   width,
             color='#2c3e50', edgecolor='black', linewidth=0.5,
             label='SepFNO (Chebyshev)')
b2 = ax1.bar(xs + width/2, septrans_zone_median, width,
             color='#e67e22', edgecolor='black', linewidth=0.5,
             label='SepTransolver (Physics-Attn)')

# error bars to p75
ax1.errorbar(xs - width/2, sepfno_zone_median,
             yerr=[[0]*3, [p - m for p, m in zip(sepfno_zone_p75, sepfno_zone_median)]],
             fmt='none', color='black', capsize=3, linewidth=1)
ax1.errorbar(xs + width/2, septrans_zone_median,
             yerr=[[0]*3, [p - m for p, m in zip(septrans_zone_p75, septrans_zone_median)]],
             fmt='none', color='black', capsize=3, linewidth=1)

ax1.set_xticks(xs)
ax1.set_xticklabels(zone_labels, fontsize=9)
ax1.set_ylabel('Median per-node relative $L_2$', fontsize=10)
ax1.set_title('(a) Error by zone', fontsize=10)
ax1.set_ylim(0, 0.7)
ax1.grid(axis='y', alpha=0.3)
ax1.legend(fontsize=8, loc='upper right')

# Panel (b): error vs distance
ax2.plot(dist_centers, sepfno_dist_median, 'o-', color='#2c3e50',
         markersize=7, linewidth=1.8, label='SepFNO (Chebyshev)')
ax2.plot(dist_centers, septrans_dist_median, 's-', color='#e67e22',
         markersize=7, linewidth=1.8, label='SepTransolver (Physics-Attn)')

ax2.set_xlabel('Distance to boundary (normalized)', fontsize=10)
ax2.set_ylabel('Median per-node relative $L_2$', fontsize=10)
ax2.set_title('(b) Error vs.\\ distance to boundary', fontsize=10)
ax2.set_ylim(0, 0.4)
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8, loc='upper right')

plt.tight_layout()
out = str(_FIGURES / 'boundary_error.png')
plt.savefig(out, dpi=160, bbox_inches='tight')
print(f'Saved {out}')

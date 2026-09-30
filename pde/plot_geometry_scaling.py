"""Generate the geometry-scaling curve for §4.2 / Fig. 4 in the paper.

Updated 2026-05-03 with full SepTransolver no-aug sweep + bigger-variant comparisons.

Key story:
- SepFNO and SepTransolver matched-aug both train stably under our protocol
- SepTransolver no-aug consistently outperforms SepTransolver matched-aug
  (architecture-tuned: ω-scale aug helps SepFNO but hurts Physics-Attention's softmax)
- Both architectures accumulate knowledge with N (training geometry count) AND
  with relatedness of training geos to the test geometry
- 7g→9g and 9g→15g use a different training set (NSE_data_10geo_clean,
  NSE_data_15g) than 4g/6g/7g (NSE_data_qp_all subset). Diagnostic jobs running
  to disentangle quantity vs relatedness effects.
"""
import matplotlib.pyplot as plt

# ============================================================================
# DATA
# ============================================================================

# SepFNO base (h=96, 4 layers, ~454K params)
sepfno_x  = [4,      5,      6,      7,      9,      15]
sepfno_l2 = [0.0410, 0.0398, 0.0412, 0.0376, 0.0312, 0.0303]

# SepFNO bigger (h=128, 6 layers, ~720K params): only 15g
sepfno_big_x  = [15]
sepfno_big_l2 = [0.0280]

# SepTransolver matched-aug (h=128, 5L, lr=3e-5, ~630K params)
septrans_aug_x  = [4,      6,      7,      9,      15]
septrans_aug_l2 = [0.0518, 0.0507, 0.0481, 0.0340, 0.0314]

# SepTransolver matched-aug bigger (h=128, 6L, ~1M params): 15g only
septrans_aug_big_x  = [15]
septrans_aug_big_l2 = [0.0306]

# SepTransolver no-aug (h=128, 5L, lr=3e-5)
septrans_noaug_x  = [4,      6,      7,      9]
septrans_noaug_l2 = [0.0464, 0.0451, 0.0428, 0.0221]

# SepTransolver no-aug bigger (h=128, 6L): 15g only
septrans_noaug_big_x  = [15]
septrans_noaug_big_l2 = [0.0206]

# Reference oracle (test-only training; SepFNO protocol, ~3 seeds avg)
oracle_l2 = 0.019

# ============================================================================
# PLOT
# ============================================================================
fig, ax = plt.subplots(figsize=(5.6, 3.8))

# SepFNO base — solid line
ax.plot(sepfno_x, sepfno_l2, 'o-', color='#2c3e50', markersize=7, linewidth=2,
        label='SepFNO (h=96, 4L)', zorder=4)

# SepFNO bigger marker
ax.plot(sepfno_big_x, sepfno_big_l2, '^', color='#1f6390', markersize=11,
        zorder=4, label='SepFNO bigger (h=128, 6L)')

# SepTransolver matched-aug — solid line
ax.plot(septrans_aug_x, septrans_aug_l2, 's-', color='#c0392b', markersize=7,
        linewidth=1.7, alpha=0.85, label='SepTransolver matched-aug', zorder=3)

ax.plot(septrans_aug_big_x, septrans_aug_big_l2, 'D', color='#992a1c',
        markersize=9, zorder=3, label='SepTransolver matched-aug bigger')

# SepTransolver no-aug — dashed line (architecture-tuned)
ax.plot(septrans_noaug_x, septrans_noaug_l2, 's--', color='#e67e22',
        markersize=7, linewidth=1.7, alpha=0.95,
        label='SepTransolver no-aug', zorder=3)

ax.plot(septrans_noaug_big_x, septrans_noaug_big_l2, 'D', color='#a85a14',
        markersize=10, zorder=3, label='SepTransolver no-aug bigger')

# Oracle reference
ax.axhline(oracle_l2, ls=':', color='#27ae60', linewidth=1.4,
           label=f'Oracle (test-only) $L_2{{=}}{oracle_l2:.3f}$')

# Annotate the dataset-shift band (4g–7g use NSE_data_qp_all subsets;
# 9g/15g use NSE_data_10geo_clean / NSE_data_15g which include
# notch-similar geos like hourglass, sinusoidal, crescent)
ax.axvspan(7.5, 8.5, color='#bbb', alpha=0.15, zorder=0)
ax.text(8, 0.060, 'training set\nincludes notch-\nsimilar geos →',
        fontsize=7, color='#444', ha='center', va='top')

ax.set_xlabel('Number of training geometries', fontsize=10)
ax.set_ylabel('Cross-geometry rel. $L_2$', fontsize=10)
ax.set_xticks([4, 6, 7, 9, 15])
ax.set_ylim(0.015, 0.062)
ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.18),
          ncol=2, frameon=True, fancybox=False)

plt.tight_layout()
out = 'figs/geometry_scaling_curve.png'
plt.savefig(out, dpi=160, bbox_inches='tight')
print(f'Saved {out}')

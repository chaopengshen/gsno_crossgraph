#!/usr/bin/env python3
"""
Dual-basin transfer figure: Yangtze (source) + Mississippi (target).

Panel layout (2x2):
  (a) Yangtze R² spatial map      (b) Mississippi R² spatial map
  (c) R² CDF comparison           (d) Summary bar chart

Requires MERIT flowline feather files on ICDS.
"""

import os, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.collections as mcoll
from matplotlib.colors import Normalize

warnings.filterwarnings('ignore', category=FutureWarning)

# ── Paths ──────────────────────────────────────────────────────────────────
WORK = '/storage/group/cxs1024/default/pde_crossgraph/river_data/river_GSNO'
FLOWLINE_DIR = '/storage/group/cxs1024/default/pde_crossgraph/river_data/merit_flowline'
OUT_PATH = os.path.join(WORK, 'results/paper_figs/fig_dual_basin_transfer.png')
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

try:
    from shapely import wkb as shapely_wkb
    from shapely.geometry import LineString, MultiLineString
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'shapely', '--quiet'])
    from shapely import wkb as shapely_wkb
    from shapely.geometry import LineString, MultiLineString

# ── Helper: load basin geometry + R² ───────────────────────────────────────

def load_basin(name, lookup_path, r2_data, cv_data, uparea_data, zones, cv_thresh=0.05):
    """Load geometry and per-node R² for a basin.

    Args:
        name: basin name for printing
        lookup_path: path to lookup_table_comid.csv
        r2_data: array of per-node R² values
        cv_data: array of per-node CV values (or None)
        uparea_data: array of upstream area per node
        zones: list of MERIT zone IDs to scan
        cv_thresh: minimum CV to consider a node "active"

    Returns:
        segments, seg_r2, seg_lw: lists for LineCollection
        stats: dict with summary statistics
    """
    print(f"\n{'='*60}")
    print(f"Loading {name}")
    print(f"{'='*60}")

    lookup = pd.read_csv(lookup_path)
    # Standardize column name
    comid_col = [c for c in lookup.columns if 'comid' in c.lower()][0]
    lookup['base_comid'] = lookup[comid_col].astype(str).str.replace(r'_\d+$', '', regex=True).astype(int)

    needed_comids = set(lookup['base_comid'].unique())
    print(f"  {len(lookup)} nodes, {len(needed_comids)} unique COMIDs, zones: {zones}")

    # Load MERIT flowline geometries
    geom_dict = {}
    t0 = time.time()
    for zone_id in zones:
        fp = os.path.join(FLOWLINE_DIR, f'zone_{zone_id}.feather')
        if not os.path.exists(fp):
            print(f"  zone_{zone_id}: not found")
            continue
        try:
            df = pd.read_feather(fp, columns=['COMID', 'geometry'])
        except Exception:
            df = pd.read_feather(fp)
        mask = df['COMID'].isin(needed_comids)
        df_filt = df[mask]
        print(f"  zone_{zone_id}: {len(df)} total, {len(df_filt)} matched")

        for _, row in df_filt.iterrows():
            comid = int(row['COMID'])
            try:
                geom = shapely_wkb.loads(row['geometry'])
                if isinstance(geom, LineString):
                    geom_dict[comid] = [np.array(geom.coords)]
                elif isinstance(geom, MultiLineString):
                    geom_dict[comid] = [np.array(p.coords) for p in geom.geoms]
                else:
                    geom_dict[comid] = [np.array(geom.coords)]
            except Exception:
                continue
        del df, df_filt

    print(f"  Loaded {len(geom_dict)} geometries in {time.time()-t0:.1f}s")

    # Build segments
    segments, seg_r2, seg_lw = [], [], []
    comid_to_idx = dict(zip(lookup['base_comid'], lookup['idx']))

    for _, row in lookup.iterrows():
        base_comid = row['base_comid']
        idx = int(row['idx'])
        if base_comid not in geom_dict or idx >= len(r2_data):
            continue

        r2_val = r2_data[idx]
        ua = uparea_data[idx]

        # Filter low-CV nodes
        if cv_data is not None and idx < len(cv_data):
            if cv_data[idx] < cv_thresh:
                r2_val = np.nan

        for coords in geom_dict[base_comid]:
            segments.append(coords[:, :2])
            seg_r2.append(r2_val if not np.isnan(r2_val) else -999)
            lw = np.clip(0.1 + 0.3 * np.log10(max(ua, 1)), 0.1, 3.0)
            seg_lw.append(lw)

    seg_r2 = np.array(seg_r2)
    seg_lw = np.array(seg_lw)

    # Stats
    if cv_data is not None:
        active = (~np.isnan(r2_data)) & (cv_data >= cv_thresh)
    else:
        active = ~np.isnan(r2_data)

    r2_active = r2_data[active]
    stats = {
        'n_total': len(r2_data),
        'n_active': int(active.sum()),
        'median_r2': float(np.median(r2_active)),
        'mean_r2': float(np.mean(r2_active)),
        'pct_above_09': float(100 * (r2_active > 0.9).mean()),
        'pct_above_095': float(100 * (r2_active > 0.95).mean()),
        'r2_active': r2_active,
    }
    print(f"  Active: {stats['n_active']}/{stats['n_total']}, "
          f"median R²={stats['median_r2']:.4f}, >0.9: {stats['pct_above_09']:.1f}%")
    print(f"  Segments: {len(segments)}")

    return segments, seg_r2, seg_lw, stats


def plot_basin_map(ax, segments, seg_r2, seg_lw, title, stats, cmap, norm):
    """Plot a single basin R² map."""
    valid = seg_r2 > -900
    invalid = ~valid

    # Gray for inactive/low-CV
    if invalid.sum() > 0:
        inv_segs = [segments[i] for i in range(len(segments)) if invalid[i]]
        inv_lw = seg_lw[invalid]
        lc_inv = mcoll.LineCollection(inv_segs, linewidths=inv_lw * 0.4,
                                      colors='lightgray', alpha=0.3, zorder=1)
        ax.add_collection(lc_inv)

    # Colored by R²
    if valid.sum() > 0:
        val_segs = [segments[i] for i in range(len(segments)) if valid[i]]
        val_r2 = np.clip(seg_r2[valid], 0.85, 1.0)
        val_lw = seg_lw[valid]

        sort_idx = np.argsort(val_r2)
        sorted_segs = [val_segs[i] for i in sort_idx]
        sorted_r2 = val_r2[sort_idx]
        sorted_lw = val_lw[sort_idx]

        lc = mcoll.LineCollection(sorted_segs, cmap=cmap, norm=norm,
                                   linewidths=sorted_lw, zorder=2)
        lc.set_array(sorted_r2)
        ax.add_collection(lc)

    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Longitude', fontsize=8)
    ax.set_ylabel('Latitude', fontsize=8)
    ax.tick_params(labelsize=7)

    # Stats annotation
    ax.text(0.02, 0.02,
            f"Median R² = {stats['median_r2']:.3f}\n"
            f"R² > 0.9: {stats['pct_above_09']:.0f}%\n"
            f"Active nodes: {stats['n_active']:,}",
            transform=ax.transAxes, ha='left', va='bottom',
            fontsize=7, color='#333333',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      alpha=0.85, edgecolor='#cccccc'))


# ── Main ───────────────────────────────────────────────────────────────────

print("=" * 60)
print("Dual-Basin Transfer Figure")
print("=" * 60)

# ── Load Yangtze data ──────────────────────────────────────────────────────
import torch

yangtze_lookup = os.path.join(WORK, 'data/lookup_table_yangtze.csv')
# Try D50 operational first (correct), fall back to old diagnostics
yangtze_r2_path = os.path.join(WORK, 'data/node_r2_operational_d50.npy')
yangtze_cv_path = os.path.join(WORK, 'data/node_cv_operational_d50.npy')
n_yangtze = 50859
if os.path.exists(yangtze_r2_path):
    print("Using Yangtze operational D50 results")
    yangtze_r2_full = np.load(yangtze_r2_path)
    yangtze_cv_full = np.load(yangtze_cv_path)
else:
    print("WARNING: Using old Yangtze diagnostics (not D50 operational)")
    yangtze_diag = np.load(os.path.join(WORK, 'data/node_diagnostics_yangtze.npz'))
    yangtze_r2_full = np.full(n_yangtze, np.nan, dtype=np.float32)
    yangtze_cv_full = np.full(n_yangtze, 0.0, dtype=np.float32)
    gids = yangtze_diag['global_ids']
    yangtze_r2_full[gids] = yangtze_diag['r2'].astype(np.float32)
    yangtze_cv_full[gids] = yangtze_diag['cv'].astype(np.float32)
sa_yangtze = torch.load(f"{os.path.join(WORK, 'data')}/../../data/dmc/data_folder/spatial_attributes.pt",
                         map_location='cpu').float()
yangtze_uparea_full = np.exp(sa_yangtze[:, 6].numpy())

# ── Load Mississippi data ──────────────────────────────────────────────────
MISSI_DATA = os.path.join(WORK, 'missi_data')
missi_lookup = os.path.join(MISSI_DATA, 'lookup_table_comid.csv')
missi_r2 = np.load(os.path.join(MISSI_DATA, 'node_r2_operational_d50_2010.npy'))
missi_cv = np.load(os.path.join(MISSI_DATA, 'node_cv_operational_d50_2010.npy'))
sa_missi = torch.load(os.path.join(MISSI_DATA, 'spatial_attributes.pt'), map_location='cpu').float()
missi_uparea = np.exp(sa_missi[:, 6].numpy())

# ── Load geometries ────────────────────────────────────────────────────────
y_segs, y_r2, y_lw, y_stats = load_basin(
    'Yangtze (source)', yangtze_lookup,
    yangtze_r2_full, yangtze_cv_full, yangtze_uparea_full,
    zones=[43, 44, 45])

m_segs, m_r2, m_lw, m_stats = load_basin(
    'Mississippi (target)', missi_lookup,
    missi_r2, missi_cv, missi_uparea,
    zones=[71, 72, 73, 74, 75, 76, 77, 78])

# ── Create figure: left column (Yangtze + table), right column (Mississippi) ─
print("\nCreating figure ...")

fig = plt.figure(figsize=(13, 7.5))
gs = fig.add_gridspec(2, 2, height_ratios=[2.5, 1], width_ratios=[1, 1],
                      hspace=0.25, wspace=0.25)

cmap = plt.cm.RdYlBu
norm = Normalize(vmin=0.85, vmax=1.0)

# (a) Yangtze map — top left
ax_y = fig.add_subplot(gs[0, 0])
plot_basin_map(ax_y, y_segs, y_r2, y_lw,
               '(a) Yangtze (source, trained)', y_stats, cmap, norm)

# (b) Mississippi map — top right
ax_m = fig.add_subplot(gs[0, 1])
plot_basin_map(ax_m, m_segs, m_r2, m_lw,
               '(b) Mississippi (target, zero-shot)', m_stats, cmap, norm)

# Shared horizontal colorbar between maps
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar_ax = fig.add_axes([0.15, 0.39, 0.35, 0.02])
cb = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal', label='R²')
cb.set_ticks([0.85, 0.90, 0.95, 1.0])

# (c) Comparison table — bottom, spanning both columns
ax_tab = fig.add_subplot(gs[1, :])
ax_tab.axis('off')
ax_tab.set_title('(c) Cross-basin transfer comparison', fontsize=11,
                 fontweight='bold', pad=10)

col_labels = ['Within-basin R²', 'Cross-basin R²', 'Time/ep']
row_labels = ['SepGFNO (ours, 27K)',
              'SepGFNO+NodeEmbed',
              'GraphSAGE+GRU']
cell_text = [
    [f"{y_stats['median_r2']:.3f}  ({y_stats['pct_above_09']:.0f}% > 0.9)",
     f"{m_stats['median_r2']:.3f}  ({m_stats['pct_above_09']:.0f}% > 0.9)",
     '82 s'],
    ['0.977', 'N/A (embeds not transferable)', '83 s'],
    ['0.41, then NaN', 'N/A (diverges)', '38 min'],
]
cell_colors = [
    ['#d4edda', '#d4edda', '#d4edda'],
    ['#fff3cd', '#f8d7da', '#fff3cd'],
    ['#f8d7da', '#f8d7da', '#f8d7da'],
]

table = ax_tab.table(cellText=cell_text, rowLabels=row_labels,
                     colLabels=col_labels, cellColours=cell_colors,
                     loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.0, 1.8)

# Style header
for j in range(len(col_labels)):
    table[0, j].set_facecolor('#e0e0e0')
    table[0, j].set_text_props(fontweight='bold')
for i in range(len(row_labels)):
    table[i+1, -1].set_text_props(fontweight='bold', fontsize=9)

ax_tab.text(0.5, 0.02,
            'Same Yangtze-trained weights evaluated on both basins. '
            'NodeEmbed adds per-node parameters (violates Level 1). '
            'GraphSAGE+GRU cannot learn IIR routing over 1,200 steps.',
            transform=ax_tab.transAxes, ha='center', va='top',
            fontsize=8, color='#555555', style='italic')

plt.savefig(OUT_PATH, dpi=250, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {OUT_PATH}")

# Also save a copy for the paper
paper_fig = os.path.join(WORK, 'results/paper_figs/fig_river_transfer.png')
plt.savefig(paper_fig, dpi=250, bbox_inches='tight', facecolor='white')
print(f"Saved: {paper_fig}")
print("Done!")

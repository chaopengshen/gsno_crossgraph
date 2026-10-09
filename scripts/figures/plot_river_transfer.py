#!/usr/bin/env python3
"""
Plot Yangtze and Mississippi reach-scale R² in a single-column layout.

Panels (a) and (b): Yangtze and Mississippi reach-scale R² maps.
Panels (d) and (e): Basin-specific CDFs of reach R² by upstream-area class.
"""

from __future__ import annotations

import os
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.collections as mcoll
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import Normalize

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from shapely import wkb as shapely_wkb
    from shapely.geometry import LineString, MultiLineString
except ImportError as exc:
    raise SystemExit("shapely is required to read MERIT flowline geometries") from exc


from scripts.common.paths import RIVER_ROOT, FLOWLINE_ROOT, RESULTS_ROOT
WORK = str(RIVER_ROOT)
YANGTZE_METRICS = str(RIVER_ROOT / "data")
MISSISSIPPI_METRICS = str(RIVER_ROOT / "missi_data")
FLOWLINE_DIR = str(FLOWLINE_ROOT)
MISSI_DATA = os.path.join(WORK, "missi_data")
YANGTZE_DATA = os.path.join(WORK, "data")
YANGTZE_SPATIAL_ATTR = os.path.join(WORK, "data_folder/spatial_attributes.pt")
OUT_PATH = os.environ.get(
    "FIG_RIVER2_OUT",
    str(RESULTS_ROOT / "figures/river_transfer.png"),
)

R2_NORM = Normalize(vmin=0.85, vmax=1.0)
R2_CMAP = plt.cm.viridis
AREA_GROUPS = [
    (1.0, 100.0, "1-100 km²"),
    (100.0, 5_000.0, "100-5k km²"),
    (5_000.0, 100_000.0, "5k-100k km²"),
    (100_000.0, np.inf, ">100k km²"),
]
AREA_COLORS = ["#355f8d", "#2a9d8f", "#f4a261", "#d1495b"]


def load_lookup(path: str) -> pd.DataFrame:
    lookup = pd.read_csv(path)
    comid_col = "comid_id" if "comid_id" in lookup.columns else next(
        col for col in lookup.columns if "comid" in col.lower()
    )
    lookup["base_comid"] = (
        lookup[comid_col].astype(str).str.replace(r"_\d+$", "", regex=True).astype(int)
    )
    return lookup


def load_geometries(needed_comids: np.ndarray, zones: list[int]) -> dict[int, list[np.ndarray]]:
    geom_dict: dict[int, list[np.ndarray]] = {}
    needed = set(int(v) for v in needed_comids)

    for zone_id in zones:
        feather_path = os.path.join(FLOWLINE_DIR, f"zone_{zone_id}.feather")
        if not os.path.exists(feather_path):
            continue

        df = pd.read_feather(feather_path, columns=["COMID", "geometry"])
        df = df[df["COMID"].isin(needed)]
        if df.empty:
            continue

        for row in df.itertuples(index=False):
            geom_bytes = row.geometry
            if geom_bytes is None:
                continue
            try:
                geom = shapely_wkb.loads(geom_bytes)
            except Exception:
                continue

            if isinstance(geom, LineString):
                geom_dict[int(row.COMID)] = [np.asarray(geom.coords)]
            elif isinstance(geom, MultiLineString):
                geom_dict[int(row.COMID)] = [np.asarray(part.coords) for part in geom.geoms]

    return geom_dict


def build_segments(
        lookup: pd.DataFrame,
        geom_dict: dict[int, list[np.ndarray]],
        node_r2: np.ndarray,
        node_uparea: np.ndarray,
        node_cv: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    segments: list[np.ndarray] = []
    seg_r2: list[float] = []
    seg_lw: list[float] = []

    for row in lookup.itertuples(index=False):
        idx = int(row.idx)
        base_comid = int(row.base_comid)
        if idx >= len(node_r2) or idx >= len(node_uparea) or idx >= len(node_cv):
            continue
        if base_comid not in geom_dict:
            continue

        r2_val = node_r2[idx]
        if node_cv[idx] < 0.05 or not np.isfinite(r2_val):
            r2_val = np.nan

        uparea_val = float(node_uparea[idx])
        line_width = np.clip(0.15 + 0.35 * np.log10(max(uparea_val, 1.0)), 0.15, 4.0)

        for coords in geom_dict[base_comid]:
            segments.append(coords[:, :2])
            seg_r2.append(r2_val if np.isfinite(r2_val) else -999.0)
            seg_lw.append(line_width)

    return segments, np.asarray(seg_r2), np.asarray(seg_lw)


def plot_map(
        fig,
        ax,
        cax,
        segments: list[np.ndarray],
        seg_r2: np.ndarray,
        seg_lw: np.ndarray,
        node_r2_masked: np.ndarray,
        title: str,
) -> None:
    valid_mask = seg_r2 > -900
    invalid_mask = ~valid_mask

    if invalid_mask.any():
        invalid_segs = [segments[i] for i in np.flatnonzero(invalid_mask)]
        lc_invalid = mcoll.LineCollection(
            invalid_segs,
            linewidths=seg_lw[invalid_mask] * 0.5,
            colors="lightgray",
            alpha=0.3,
            zorder=1,
        )
        ax.add_collection(lc_invalid)

    if valid_mask.any():
        valid_segs = [segments[i] for i in np.flatnonzero(valid_mask)]
        valid_r2 = seg_r2[valid_mask]
        valid_lw = seg_lw[valid_mask]
        r2_clamped = np.clip(valid_r2, 0.85, 1.0)
        sort_idx = np.argsort(r2_clamped)

        lc = mcoll.LineCollection(
            [valid_segs[i] for i in sort_idx],
            cmap=R2_CMAP,
            norm=R2_NORM,
            linewidths=valid_lw[sort_idx],
            zorder=2,
        )
        lc.set_array(r2_clamped[sort_idx])
        ax.add_collection(lc)
        cb = fig.colorbar(lc, cax=cax, orientation="vertical")
        cb.set_label("R2")
        cb.set_ticks([0.85, 0.90, 0.95, 1.00])

    valid_nodes = np.isfinite(node_r2_masked)
    med_r2 = float(np.nanmedian(node_r2_masked)) if valid_nodes.any() else np.nan
    pct_above_09 = (
        100.0 * np.mean(node_r2_masked[valid_nodes] > 0.9) if valid_nodes.any() else np.nan
    )

    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_anchor("C")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.text(
        0.02,
        0.02,
        f"Median R² = {med_r2:.3f}\n"
        f"R² > 0.9: {pct_above_09:.0f}%",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="#cccccc"),
    )


def get_segment_bounds(segments: list[np.ndarray]) -> tuple[float, float, float, float]:
    xmins = [np.min(seg[:, 0]) for seg in segments if seg.size]
    xmaxs = [np.max(seg[:, 0]) for seg in segments if seg.size]
    ymins = [np.min(seg[:, 1]) for seg in segments if seg.size]
    ymaxs = [np.max(seg[:, 1]) for seg in segments if seg.size]
    return min(xmins), max(xmaxs), min(ymins), max(ymaxs)


def set_common_map_extent(
        ax,
        bounds: tuple[float, float, float, float],
        target_xspan: float,
        target_yspan: float,
) -> None:
    xmin, xmax, ymin, ymax = bounds
    xcenter = 0.5 * (xmin + xmax)
    ycenter = 0.5 * (ymin + ymax)
    ax.set_xlim(xcenter - 0.5 * target_xspan, xcenter + 0.5 * target_xspan)
    ax.set_ylim(ycenter - 0.5 * target_yspan, ycenter + 0.5 * target_yspan)


def build_area_group_values(
        node_r2: np.ndarray,
        node_uparea: np.ndarray,
        node_cv: np.ndarray,
) -> list[tuple[str, str, np.ndarray]]:
    valid_mask = (
        np.isfinite(node_r2)
        & np.isfinite(node_uparea)
        & (node_uparea >= 1.0)
        & (node_cv >= 0.05)
    )

    grouped_values: list[tuple[str, str, np.ndarray]] = []
    for (lo, hi, label), color in zip(AREA_GROUPS, AREA_COLORS):
        if np.isinf(hi):
            cls_mask = valid_mask & (node_uparea > lo)
        else:
            cls_mask = valid_mask & (node_uparea >= lo) & (node_uparea < hi)
        grouped_values.append((label, color, np.sort(node_r2[cls_mask])))
    return grouped_values


def plot_area_cdfs(
        ax,
        node_r2: np.ndarray,
        node_uparea: np.ndarray,
        node_cv: np.ndarray,
        title: str,
) -> None:
    grouped_values = build_area_group_values(node_r2, node_uparea, node_cv)

    legend_rows: list[tuple[str, str]] = []
    for label, color, values in grouped_values:
        if values.size == 0:
            legend_rows.append((color, f"{label} (n=0): median=n/a"))
            continue
        cdf = np.arange(1, values.size + 1, dtype=float) / values.size
        ax.plot(values, cdf, color=color, linewidth=2.2)
        legend_rows.append((color, f"{label} (n={values.size:,}): median={np.median(values):.3f}"))

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Reach R²")
    ax.set_ylabel("CDF")
    ax.set_xlim(0.85, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.82, edgecolor="#cccccc"),
    )
    y0 = 0.95
    dy = 0.085
    for i, (color, row_text) in enumerate(legend_rows):
        y = y0 - i * dy
        ax.plot(
            [0.04, 0.13],
            [y, y],
            transform=ax.transAxes,
            color=color,
            linewidth=2.6,
            solid_capstyle="round",
            clip_on=False,
            zorder=5,
        )
        ax.text(
            0.15,
            y,
            row_text,
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=8.8,
            color="#333333",
            zorder=6,
        )


def load_yangtze_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    lookup = load_lookup(os.path.join(YANGTZE_DATA, "lookup_table_yangtze.csv"))
    r2_path = os.path.join(YANGTZE_METRICS, "node_r2_operational_d50.npy")
    cv_path = os.path.join(YANGTZE_METRICS, "node_cv_operational_d50.npy")
    if os.path.exists(r2_path) and os.path.exists(cv_path):
        node_r2 = np.load(r2_path)
        node_cv = np.load(cv_path)
    else:
        raise FileNotFoundError(f"Required D50 map metrics missing: {r2_path}, {cv_path}")

    spatial_attributes = torch.load(YANGTZE_SPATIAL_ATTR, map_location="cpu").float()
    node_uparea = np.exp(spatial_attributes[:, 6].numpy())
    zones = [43, 44, 45]
    return lookup, node_r2, node_uparea, node_cv, zones


def load_mississippi_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    lookup = load_lookup(os.path.join(MISSI_DATA, "lookup_table_comid.csv"))
    node_r2 = np.load(os.path.join(MISSISSIPPI_METRICS, "node_r2_operational_d50_2010.npy"))
    node_uparea = np.load(os.path.join(MISSI_DATA, "node_uparea.npy"))
    node_cv = np.load(os.path.join(MISSISSIPPI_METRICS, "node_cv_operational_d50_2010.npy"))
    zones = [71, 72, 73, 74, 75, 76, 77, 78]
    return lookup, node_r2, node_uparea, node_cv, zones


def main() -> None:
    import argparse
    global YANGTZE_METRICS, MISSISSIPPI_METRICS, FLOWLINE_DIR, OUT_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yangtze-metrics-dir', default=YANGTZE_METRICS)
    parser.add_argument('--mississippi-metrics-dir', default=MISSISSIPPI_METRICS)
    parser.add_argument('--flowline-dir', default=FLOWLINE_DIR)
    parser.add_argument('--output', default=OUT_PATH)
    args = parser.parse_args()
    YANGTZE_METRICS, MISSISSIPPI_METRICS = args.yangtze_metrics_dir, args.mississippi_metrics_dir
    FLOWLINE_DIR, OUT_PATH = args.flowline_dir, args.output
    print("=" * 70)
    print("Yangtze + Mississippi River Basin R² Figure")
    print("=" * 70)

    basin_specs = [
        {"name": "Yangtze River Basin", "loader": load_yangtze_data},
        {"name": "Mississippi River Basin", "loader": load_mississippi_data},
    ]

    basin_data = []
    for spec in basin_specs:
        lookup, node_r2, node_uparea, node_cv, zones = spec["loader"]()
        print(
            f"Loaded {spec['name']}: "
            f"lookup={len(lookup):,}, r2={node_r2.shape}, uparea={node_uparea.shape}, cv={node_cv.shape}"
        )
        geom_dict = load_geometries(lookup["base_comid"].unique(), zones)
        print(f"Loaded geometries for {spec['name']}: {len(geom_dict):,} COMIDs")
        segments, seg_r2, seg_lw = build_segments(lookup, geom_dict, node_r2, node_uparea, node_cv)
        print(f"Built {len(segments):,} plotted flowline segments for {spec['name']}")
        basin_data.append(
            {
                "spec": spec,
                "node_r2": node_r2,
                "node_uparea": node_uparea,
                "node_cv": node_cv,
                "segments": segments,
                "seg_r2": seg_r2,
                "seg_lw": seg_lw,
            }
        )

    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)

    fig = plt.figure(figsize=(9.12, 11.8))
    outer_gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 2.2, 1.35], hspace=0.26)
    map_top_gs = outer_gs[0].subgridspec(1, 2, width_ratios=[1.0, 0.022], wspace=0.04)
    map_bottom_gs = outer_gs[1].subgridspec(1, 2, width_ratios=[1.0, 0.022], wspace=0.04)
    cdf_gs = outer_gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.16)

    ax_yangtze = fig.add_subplot(map_top_gs[0, 0])
    ax_yangtze_cbar = fig.add_subplot(map_top_gs[0, 1])
    ax_missi = fig.add_subplot(map_bottom_gs[0, 0])
    ax_missi_cbar = fig.add_subplot(map_bottom_gs[0, 1])
    ax_yangtze_cdf = fig.add_subplot(cdf_gs[0, 0])
    ax_missi_cdf = fig.add_subplot(cdf_gs[0, 1])

    masked_yangtze = np.where(basin_data[0]["node_cv"] >= 0.05, basin_data[0]["node_r2"], np.nan)
    masked_missi = np.where(basin_data[1]["node_cv"] >= 0.05, basin_data[1]["node_r2"], np.nan)

    plot_map(
        fig,
        ax_yangtze,
        ax_yangtze_cbar,
        basin_data[0]["segments"],
        basin_data[0]["seg_r2"],
        basin_data[0]["seg_lw"],
        masked_yangtze,
        "(a) Yangtze (within-basin) Per Reach R² Map",
    )
    plot_map(
        fig,
        ax_missi,
        ax_missi_cbar,
        basin_data[1]["segments"],
        basin_data[1]["seg_r2"],
        basin_data[1]["seg_lw"],
        masked_missi,
        "(b) Mississippi (cross-basin) Per Reach  R² Map",
    )

    yangtze_bounds = get_segment_bounds(basin_data[0]["segments"])
    missi_bounds = get_segment_bounds(basin_data[1]["segments"])
    common_xspan = max(yangtze_bounds[1] - yangtze_bounds[0], missi_bounds[1] - missi_bounds[0]) * 1.03
    common_yspan = max(yangtze_bounds[3] - yangtze_bounds[2], missi_bounds[3] - missi_bounds[2]) * 1.03
    set_common_map_extent(ax_yangtze, yangtze_bounds, common_xspan, common_yspan)
    set_common_map_extent(ax_missi, missi_bounds, common_xspan, common_yspan)

    plot_area_cdfs(
        ax_yangtze_cdf,
        basin_data[0]["node_r2"],
        basin_data[0]["node_uparea"],
        basin_data[0]["node_cv"],
        "(c) Yangtze Reach R² CDF",
    )
    plot_area_cdfs(
        ax_missi_cdf,
        basin_data[1]["node_r2"],
        basin_data[1]["node_uparea"],
        basin_data[1]["node_cv"],
        "(d) Mississippi Reach R² CDF",
    )

    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved figure to {OUT_PATH}")


if __name__ == "__main__":
    main()

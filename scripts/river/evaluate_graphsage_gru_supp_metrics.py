#!/usr/bin/env python3
"""Supplemental Mississippi metrics for the trained GraphSAGE+GRU baseline.

This mirrors ``evaluate_scgsno_supp_metrics.py`` for the trained epoch-150
GraphSAGE+GRU checkpoint. It reruns the Mississippi 2010 D50 full-basin
inference path, keeps the same unique-node selection policy as
``test_graphsage_gru_basin.py``, and computes:

  - R2 / NSE
  - KGE
  - relative L2 error
  - relative L2 error during high flow (top 2% of target discharge)
  - annual maximum peak absolute percent error
  - annual maximum peak timing error in hours

The Mississippi test window is one year, so each reach contributes the target
annual maximum as one event. The predicted peak is searched only within +/-24
hours of the target peak.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)

from scripts.river.evaluate_graphsage_gru_basin import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_MISSISSIPPI_QPRIME,
    DEFAULT_RESULTS_DIR,
    configure_local_basin_paths,
    load_basin_payload,
    load_checkpoint_model,
    prepare_static_inference_fields,
    rebuild_trunk_segments,
    build_leaf_subgraphs,
    run_subgraph,
)


DEFAULT_CHECKPOINT = os.path.join(
    DEFAULT_RESULTS_DIR, "graphsage_gru_batched_yangtze_d50_ep150.pt"
)


def choose_device(gpu_index: int) -> torch.device:
    if gpu_index < 0 or not torch.cuda.is_available():
        return torch.device("cpu")
    if gpu_index >= torch.cuda.device_count():
        raise ValueError(f"Requested GPU {gpu_index}, visible GPUs={torch.cuda.device_count()}")
    torch.cuda.set_device(gpu_index)
    return torch.device(f"cuda:{gpu_index}")


def nse_r2(obs: np.ndarray, pred: np.ndarray) -> float:
    denom = float(np.sum((obs - obs.mean()) ** 2))
    if denom <= 1e-8:
        return np.nan
    return 1.0 - float(np.sum((obs - pred) ** 2)) / denom


def kge(obs: np.ndarray, pred: np.ndarray) -> float:
    obs_std = float(np.std(obs))
    pred_std = float(np.std(pred))
    obs_mean = float(np.mean(obs))
    pred_mean = float(np.mean(pred))
    if obs_std <= 1e-8 or pred_std <= 1e-8 or abs(obs_mean) <= 1e-8:
        return np.nan
    r = float(np.corrcoef(obs, pred)[0, 1])
    alpha = pred_std / obs_std
    beta = pred_mean / obs_mean
    return 1.0 - float(np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def relative_l2(obs: np.ndarray, pred: np.ndarray) -> float:
    if obs.size == 0 or pred.size != obs.size:
        return np.nan
    valid = np.isfinite(obs) & np.isfinite(pred)
    if not np.any(valid):
        return np.nan
    obs_valid = obs[valid]
    pred_valid = pred[valid]
    denom = float(np.linalg.norm(obs_valid))
    if denom <= 1e-8:
        return np.nan
    return float(np.linalg.norm(pred_valid - obs_valid) / denom)


def high_flow_relative_l2(
    obs: np.ndarray,
    pred: np.ndarray,
    top_fraction: float = 0.02,
) -> float:
    if obs.size == 0 or pred.size != obs.size or not 0.0 < top_fraction <= 1.0:
        return np.nan
    valid = np.isfinite(obs) & np.isfinite(pred)
    if not np.any(valid):
        return np.nan
    obs_valid = obs[valid]
    pred_valid = pred[valid]
    threshold = float(np.quantile(obs_valid, 1.0 - top_fraction))
    high_flow = obs_valid >= threshold
    return relative_l2(obs_valid[high_flow], pred_valid[high_flow])


def peak_metrics(
    obs: np.ndarray,
    pred: np.ndarray,
    dt_hours: float,
    search_hours: float,
) -> tuple[float, float, int]:
    if obs.size == 0 or pred.size == 0 or not np.isfinite(obs).all() or not np.isfinite(pred).all():
        return np.nan, np.nan, 0
    obs_idx = int(np.argmax(obs))
    search_radius = max(0, int(round(search_hours / dt_hours)))
    lo = max(0, obs_idx - search_radius)
    hi = min(pred.size, obs_idx + search_radius + 1)
    pred_idx = lo + int(np.argmax(pred[lo:hi]))
    obs_peak = max(float(obs[obs_idx]), 1e-8)
    abs_pct_error = abs(float(pred[pred_idx]) - obs_peak) / obs_peak * 100.0
    abs_timing_error = abs(pred_idx - obs_idx) * dt_hours
    return float(abs_pct_error), float(abs_timing_error), 1


def compute_reach_metrics(
    obs: np.ndarray,
    pred: np.ndarray,
    dt_hours: float,
    peak_search_hours: float,
) -> dict[str, float | int]:
    cv = float(np.std(obs) / max(np.mean(obs), 1e-10))
    peak_pct_err, peak_time_err, n_peaks = peak_metrics(
        obs, pred, dt_hours, peak_search_hours
    )
    nse = nse_r2(obs, pred)
    return {
        "cv": cv,
        "r2": nse,
        "nse": nse,
        "kge": kge(obs, pred),
        "l2_error": relative_l2(obs, pred),
        "high_flow_top2pct_l2_error": high_flow_relative_l2(obs, pred),
        "annual_max_peak_abs_pct_error": peak_pct_err,
        "annual_max_peak_timing_error_h": peak_time_err,
        "n_annual_max_peaks": n_peaks,
    }


def summarize_rows(rows: list[dict[str, Any]], min_cv: float) -> dict[str, Any]:
    active = [row for row in rows if row["cv"] >= min_cv and np.isfinite(row["nse"])]
    summary: dict[str, Any] = {
        "covered_nodes": len(rows),
        "active_nodes": len(active),
        "min_cv": min_cv,
    }
    for key in (
        "r2",
        "nse",
        "kge",
        "l2_error",
        "high_flow_top2pct_l2_error",
        "annual_max_peak_abs_pct_error",
        "annual_max_peak_timing_error_h",
    ):
        vals = np.asarray([row[key] for row in active], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        summary[key] = {
            "n": int(vals.size),
            "median": float(np.median(vals)) if vals.size else None,
            "mean": float(np.mean(vals)) if vals.size else None,
            "p10": float(np.percentile(vals, 10)) if vals.size else None,
            "p90": float(np.percentile(vals, 90)) if vals.size else None,
        }
    peak_counts = np.asarray([row["n_annual_max_peaks"] for row in active], dtype=np.int64)
    summary["annual_max_peak_count"] = {
        "total": int(peak_counts.sum()) if peak_counts.size else 0,
        "median_per_reach": float(np.median(peak_counts)) if peak_counts.size else None,
    }
    summary["source_counts"] = {
        source: sum(1 for row in rows if row["source"] == source)
        for source in sorted({row["source"] for row in rows})
    }
    return summary


def write_rows(path: str, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "node_idx",
        "source",
        "category",
        "cv",
        "r2",
        "nse",
        "kge",
        "l2_error",
        "high_flow_top2pct_l2_error",
        "annual_max_peak_abs_pct_error",
        "annual_max_peak_timing_error_h",
        "n_annual_max_peaks",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_stem(args: argparse.Namespace) -> str:
    stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
    stem += f"_mississippi_d{args.d_max}_trained"
    if args.max_leaf_subgraphs is not None:
        stem += f"_leaf{args.max_leaf_subgraphs}"
    if args.max_trunk_segments is not None:
        stem += f"_trunk{args.max_trunk_segments}"
    return stem


def prediction_path(results_dir: str, stem: str) -> str:
    return os.path.join(results_dir, f"{stem}_supp_predictions.npz")


def load_prediction_arrays(path: str) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    required = {"node_idx", "pred", "target", "source"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{path} missing prediction arrays: {sorted(missing)}")
    arrays = {key: data[key] for key in required}
    arrays["category"] = data["category"] if "category" in data.files else np.full(data["node_idx"].shape, "saved")
    return arrays


def metrics_from_prediction_arrays(
    arrays: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, node_idx in enumerate(arrays["node_idx"]):
        metrics = compute_reach_metrics(
            arrays["target"][i],
            arrays["pred"][i],
            dt_hours=args.dt_hours,
            peak_search_hours=args.peak_search_hours,
        )
        rows.append(
            {
                "node_idx": int(node_idx),
                "source": str(arrays["source"][i]),
                "category": str(arrays["category"][i]),
                **metrics,
            }
        )
    return rows


def candidate_priority(source_mode: str, local_j: int, sg_d: dict[str, Any]) -> tuple[int, int]:
    if source_mode == "trunk":
        return (-1, 0)
    is_outlet = local_j == sg_d["outlet_idx"]
    return (0 if is_outlet else 1, sg_d["m"])


def candidate_source(source_mode: str, local_j: int, sg_d: dict[str, Any]) -> str:
    if source_mode == "trunk":
        return "trunk"
    return "leaf_outlet" if local_j == sg_d["outlet_idx"] else "leaf_internal"


def update_node_best(
    node_best: dict[int, dict[str, Any]],
    sg_d: dict[str, Any],
    pred: torch.Tensor,
    source_mode: str,
    args: argparse.Namespace,
) -> None:
    target = sg_d["Q_target"]
    for local_j in range(sg_d["m"]):
        node_idx = int(sg_d["node_idx"][local_j])
        prio = candidate_priority(source_mode, local_j, sg_d)
        current = node_best.get(node_idx)
        if current is not None and prio >= current["prio"]:
            continue
        obs_np = target[local_j].numpy().astype(np.float32, copy=False)
        pred_np = pred[local_j].numpy().astype(np.float32, copy=False)
        node_best[node_idx] = {
            "prio": prio,
            "source": candidate_source(source_mode, local_j, sg_d),
            "category": sg_d.get("category", "unknown"),
            "target": obs_np.copy(),
            "pred": pred_np.copy(),
            "metrics": compute_reach_metrics(
                obs_np,
                pred_np,
                dt_hours=args.dt_hours,
                peak_search_hours=args.peak_search_hours,
            ),
        }


def run_group_inference(
    subgraphs: list[dict[str, Any]],
    source_mode: str,
    node_best: dict[int, dict[str, Any]],
    model: Any,
    enc_in: int,
    device: torch.device,
    args: argparse.Namespace,
    tag: str,
) -> None:
    start = time.time()
    for idx, sg_d in enumerate(subgraphs):
        prepare_static_inference_fields(sg_d, enc_in)
        try:
            pred = run_subgraph(model, sg_d, device)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and device.type == "cuda":
                torch.cuda.empty_cache()
                print(f"  OOM in {tag} subgraph {idx}; skipping")
                continue
            raise
        update_node_best(node_best, sg_d, pred, source_mode, args)
        if (idx + 1) % args.progress_subgraphs == 0:
            print(
                f"  {tag}: inferred {idx + 1}/{len(subgraphs)} "
                f"selected_nodes={len(node_best):,} elapsed={time.time() - start:.0f}s"
            )


def run_inference(
    basin_payload: dict[str, Any],
    model: Any,
    enc_in: int,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    sg_dict = basin_payload["sg_dict"]
    all_leaf_raw = sg_dict.get("train", []) + sg_dict.get("test", []) + sg_dict.get("coverage", [])
    if args.max_leaf_subgraphs is not None:
        all_leaf_raw = all_leaf_raw[: args.max_leaf_subgraphs]
    leaf_subgraphs = build_leaf_subgraphs(
        all_leaf_raw,
        basin_payload,
        max_m=args.full_basin_max_m,
        tag="mississippi_full_leaf",
    )
    trunk_raw = sg_dict.get("cascade", sg_dict.get("trunk", []))
    if args.max_trunk_segments is not None:
        trunk_raw = trunk_raw[: args.max_trunk_segments]
    trunk_subgraphs = rebuild_trunk_segments(trunk_raw, basin_payload)

    node_best: dict[int, dict[str, Any]] = {}
    run_group_inference(
        leaf_subgraphs,
        "leaf",
        node_best,
        model,
        enc_in,
        device,
        args,
        "mississippi_full_leaf",
    )
    run_group_inference(
        trunk_subgraphs,
        "trunk",
        node_best,
        model,
        enc_in,
        device,
        args,
        "mississippi_trunk",
    )

    rows: list[dict[str, Any]] = []
    pred_store: dict[str, list[Any]] = {"node_idx": [], "pred": [], "target": [], "source": [], "category": []}
    for node_idx in sorted(node_best):
        entry = node_best[node_idx]
        rows.append(
            {
                "node_idx": node_idx,
                "source": entry["source"],
                "category": entry["category"],
                **entry["metrics"],
            }
        )
        pred_store["node_idx"].append(node_idx)
        pred_store["source"].append(entry["source"])
        pred_store["category"].append(entry["category"])
        pred_store["pred"].append(entry["pred"])
        pred_store["target"].append(entry["target"])

    arrays = {
        "node_idx": np.asarray(pred_store["node_idx"], dtype=np.int64),
        "pred": np.stack(pred_store["pred"]).astype(np.float32),
        "target": np.stack(pred_store["target"]).astype(np.float32),
        "source": np.asarray(pred_store["source"]),
        "category": np.asarray(pred_store["category"]),
    }
    return rows, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute supplemental GraphSAGE+GRU Mississippi metrics")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--d-max", type=int, default=50)
    parser.add_argument("--t0", type=int, default=200)
    parser.add_argument("--tw", type=int, default=2400)
    parser.add_argument("--full-basin-max-m", type=int, default=50000)
    parser.add_argument("--missi-raw-root", type=str, default=DEFAULT_MISSISSIPPI_QPRIME)
    parser.add_argument("--min-cv", type=float, default=0.05)
    parser.add_argument("--peak-search-hours", type=float, default=24.0)
    parser.add_argument("--dt-hours", type=float, default=1.0)
    parser.add_argument("--force-inference", action="store_true")
    parser.add_argument("--no-save-predictions", action="store_true")
    parser.add_argument("--max-leaf-subgraphs", type=int, default=None)
    parser.add_argument("--max-trunk-segments", type=int, default=None)
    parser.add_argument("--progress-subgraphs", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    configure_local_basin_paths(args.data_root)
    device = choose_device(args.gpu_index)
    stem = run_stem(args)
    pred_path = prediction_path(args.results_dir, stem)

    print("=" * 72)
    print("GraphSAGE+GRU supplemental Mississippi metrics")
    print("=" * 72)
    print(f"checkpoint={args.checkpoint}")
    print(f"results_dir={args.results_dir}")
    print(f"device={device}")
    if device.type == "cuda":
        print(f"gpu_name={torch.cuda.get_device_name(device.index or 0)}")

    model, ckpt, enc_in = load_checkpoint_model(args.checkpoint, device)
    print(
        f"Loaded checkpoint: epoch={ckpt.get('epoch', '?')} "
        f"hidden_dim={ckpt.get('hidden_dim', '?')} "
        f"n_regimes={ckpt.get('n_regimes', '?')} enc_in={enc_in}"
    )

    pred_arrays: dict[str, np.ndarray] | None = None
    if os.path.exists(pred_path) and not args.force_inference:
        print(f"Using saved prediction hydrographs: {pred_path}")
        pred_arrays = load_prediction_arrays(pred_path)
        rows = metrics_from_prediction_arrays(pred_arrays, args)
    else:
        missi_payload = load_basin_payload(
            "mississippi",
            args.data_root,
            args.d_max,
            args.t0,
            args.tw,
            args.missi_raw_root,
            use_mississippi_2010=True,
        )
        rows, pred_arrays = run_inference(missi_payload, model, enc_in, device, args)

    summary = summarize_rows(rows, args.min_cv)
    csv_path = os.path.join(args.results_dir, f"{stem}_supp_metrics.csv")
    json_path = os.path.join(args.results_dir, f"{stem}_supp_summary.json")
    write_rows(csv_path, rows)

    out: dict[str, Any] = {
        "mode": "trained",
        "checkpoint": args.checkpoint,
        "settings": vars(args),
        "summary": summary,
        "files": {"per_reach_csv": csv_path},
    }
    if pred_arrays is not None and (args.force_inference or not os.path.exists(pred_path)) and not args.no_save_predictions:
        np.savez_compressed(pred_path, **pred_arrays)
        print(f"Saved {pred_path}")
    if os.path.exists(pred_path):
        out["files"]["predictions_npz"] = pred_path
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    out["files"]["summary_json"] = json_path

    print("\nSummary")
    print(f"  covered={summary['covered_nodes']:,} active={summary['active_nodes']:,}")
    for key in (
        "nse",
        "kge",
        "l2_error",
        "high_flow_top2pct_l2_error",
        "annual_max_peak_abs_pct_error",
        "annual_max_peak_timing_error_h",
    ):
        stats = summary[key]
        print(f"  {key}: median={stats['median']} mean={stats['mean']} n={stats['n']}")
    print(f"Saved {csv_path}")
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()

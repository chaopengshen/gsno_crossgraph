#!/usr/bin/env python3
"""Supplemental Mississippi SCGSNO metrics and random-weight ablation.

The original full-basin scripts save reach-scale R2/CV arrays for plotting but
do not save the per-reach prediction hydrographs needed for KGE and peak
diagnostics. This script reruns the same operational D50 inference path and
computes:

  - R2 / NSE
  - KGE
  - relative L2 error
  - relative L2 error during high flow (top 2% of target discharge)
  - annual maximum peak absolute percent error
  - annual maximum peak timing error in hours

For the 2,400-hour Mississippi 2010 evaluation window, each reach contributes
one event: the maximum target-flow peak within that window. The SCGSNO peak is searched only within a
+/- 24-hour window around that target peak.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import pickle
import sys
import time
from typing import Any

import numpy as np
import scipy.sparse as sp_sparse
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, REPO_ROOT)


from scripts.river.models.config import get_basin_paths, register_basin
from scripts.river.models.graph_utils import build_subgraph
from scripts.river.models.scgsno_model import FloodAwareSCGSNO_WS, compute_mc_anchors


from scripts.common.paths import RIVER_ROOT, RESULTS_ROOT, RIVER_CHECKPOINT, GRAPHSAGE_CHECKPOINT

DEFAULT_DATA_ROOT = str(RIVER_ROOT)
DEFAULT_RESULTS_DIR = str(RESULTS_ROOT / "river")
DEFAULT_CHECKPOINT = str(RIVER_CHECKPOINT)
DEFAULT_MISSISSIPPI_QPRIME = os.path.join(
    DEFAULT_DATA_ROOT, "q_prime_20100101_20101230.pt"
)
MAX_M = 2000
MAX_NITER = 200


class AnchorOnlyUntrainedSCGSNO_WS(FloodAwareSCGSNO_WS):
    """Untrained ablation that bypasses the random coefficient heads.

    The temporal regime-mixing network remains randomly initialized, but the
    routing coefficients are the physical MC anchors themselves.  Keeping this
    override local avoids changing the trained model implementation.
    """

    def get_all_coeffs(
        self,
        h: torch.Tensor,
        anchors: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del h
        if anchors is None:
            raise ValueError("The anchor-only untrained model requires MC anchors")
        c2 = anchors["c2"]
        c3 = anchors["c3"]
        c4 = anchors["c4"]
        c1 = 1.0 - c2 - c3
        return c1, c2, c3, c4


def configure_local_basin_paths(data_root: str) -> None:
    register_basin(
        "yangtze",
        dmc_data=os.path.join(data_root, "data_folder"),
        dmc_out=os.path.join(data_root, "data_folder"),
        gsno_data=os.path.join(data_root, "data"),
        n_nodes=50859,
        n_timesteps=1416,
    )
    register_basin(
        "mississippi",
        dmc_data=os.path.join(data_root, "missi_data"),
        dmc_out=os.path.join(data_root, "missi_data"),
        gsno_data=os.path.join(data_root, "missi_data"),
        n_nodes=91830,
        n_timesteps=8736,
    )


def choose_device(gpu_index: int) -> torch.device:
    if gpu_index < 0 or not torch.cuda.is_available():
        return torch.device("cpu")
    if gpu_index >= torch.cuda.device_count():
        raise ValueError(f"Requested GPU {gpu_index}, visible GPUs={torch.cuda.device_count()}")
    torch.cuda.set_device(gpu_index)
    return torch.device(f"cuda:{gpu_index}")


def torch_load(path: str, map_location: torch.device) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def scan_prediction_outputs(data_root: str, results_dir: str) -> list[str]:
    patterns = [
        os.path.join(data_root, "missi_data", "*pred*.npy"),
        os.path.join(data_root, "missi_data", "*pred*.npz"),
        os.path.join(data_root, "missi_data", "*prediction*.npy"),
        os.path.join(data_root, "missi_data", "*prediction*.npz"),
        os.path.join(results_dir, "*scgsno*pred*.npy"),
        os.path.join(results_dir, "*scgsno*pred*.npz"),
    ]
    hits: list[str] = []
    for pattern in patterns:
        hits.extend(glob.glob(pattern))
    return sorted(set(hits))


def load_model(
    checkpoint_path: str,
    device: torch.device,
    random_init: bool,
    seed: int,
    anchor_mode: str,
) -> tuple[FloodAwareSCGSNO_WS, dict[str, Any], int, bool]:
    ckpt = torch_load(checkpoint_path, map_location=device)
    state_dict = ckpt["model_state"]
    enc_in = state_dict["enc.0.weight"].shape[1]
    hidden_dim = ckpt.get("hidden_dim", state_dict["enc.0.weight"].shape[0])
    n_regimes = ckpt.get("n_regimes", 5)
    use_anchors = resolve_use_anchors("random" if random_init else "trained", anchor_mode, ckpt)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model_cls = AnchorOnlyUntrainedSCGSNO_WS if random_init else FloodAwareSCGSNO_WS
    model = model_cls(
        hidden_dim=hidden_dim,
        n_regimes=n_regimes,
        n_feat=enc_in,
        smooth_w=ckpt.get("smooth_w", 25),
        gnn_layers=ckpt.get("gnn_layers", 0),
        anchored=use_anchors,
        cnn_attr_channels=ckpt.get("cnn_attr_channels", 0),
        cnn_embed_dim=ckpt.get("cnn_embed_dim", 32),
    ).to(device)
    if not random_init:
        model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt, enc_in, use_anchors


def resolve_use_anchors(mode: str, anchor_mode: str, ckpt: dict[str, Any]) -> bool:
    if mode == "random":
        if anchor_mode == "never":
            raise ValueError("Random mode requires anchors because coefficient heads are bypassed")
        return True
    if anchor_mode == "always":
        return True
    if anchor_mode == "never":
        return False
    return bool(ckpt.get("anchored", False))


def load_mississippi_payload(
    data_root: str,
    missi_raw_root: str,
    d_max: int,
    t0: int,
    tw: int,
) -> dict[str, Any]:
    bp = get_basin_paths("mississippi")
    data_dir = bp["dmc_data"]
    gsno_dir = bp["gsno_data"]

    sa = torch_load(os.path.join(data_dir, "spatial_attributes.pt"), torch.device("cpu")).float()
    n_m = torch.from_numpy(np.load(os.path.join(data_dir, "n_manning.npy")).astype("f"))
    qsp = torch.from_numpy(np.load(os.path.join(data_dir, "q_spatial.npy")).astype("f"))
    psp = torch.from_numpy(np.load(os.path.join(data_dir, "p_spatial.npy")).astype("f"))
    uparea = torch.exp(sa[:, 6])

    tm = sp_sparse.load_npz(os.path.join(data_dir, "transfer_matrix_sparse.npz"))
    qp_path = missi_raw_root
    if os.path.isdir(qp_path):
        qp_path = os.path.join(qp_path, "q_prime_20100101_20101230.pt")
    qp_b = torch_load(qp_path, torch.device("cpu"))
    if torch.is_tensor(qp_b):
        qp_b = qp_b.numpy()
    qp_b = qp_b.astype(np.float32)
    if qp_b.shape[1] != tm.shape[0] and qp_b.shape[0] == tm.shape[0]:
        qp_b = qp_b.T
    qp_full = (qp_b @ tm).astype("f")
    del qp_b

    q_repro = np.load(os.path.join(data_dir, "Q_reproduced_2010.npy")).astype("f")
    if q_repro.shape[0] == sa.shape[0] and q_repro.shape[1] != sa.shape[0]:
        q_repro = q_repro.T
    if t0 + tw > q_repro.shape[0]:
        raise ValueError(f"T0+TW={t0 + tw} exceeds Q_reproduced length {q_repro.shape[0]}")

    conn = np.load(os.path.join(gsno_dir, "connectivity_edges.npz"))
    edges_all = list(zip(conn["indices"][0].tolist(), conn["indices"][1].tolist()))
    sg_path = os.path.join(gsno_dir, f"subgraphs_operational_D{d_max}.pkl")
    if not os.path.exists(sg_path):
        raise FileNotFoundError(sg_path)
    with open(sg_path, "rb") as f:
        sg_dict = pickle.load(f)

    return {
        "data_dir": data_dir,
        "sa": sa,
        "n_m": n_m,
        "qsp": qsp,
        "psp": psp,
        "uparea": uparea,
        "qp_full": qp_full,
        "Q_repro": q_repro,
        "edges_all": edges_all,
        "sg_dict": sg_dict,
        "m_full": sa.shape[0],
        "t0": t0,
        "tw": tw,
    }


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


def prediction_path(results_dir: str, stem: str) -> str:
    return os.path.join(results_dir, f"{stem}_predictions.npz")


def run_stem(args: argparse.Namespace) -> str:
    stem = f"scgsno_mississippi_d{args.d_max}_{args.mode}"
    if args.mode == "random":
        stem += "_anchor-only"
    if args.anchor_mode != "auto":
        stem += f"_anchor-{args.anchor_mode}"
    if args.max_leaf_subgraphs is not None:
        stem += f"_leaf{args.max_leaf_subgraphs}"
    return stem


def load_prediction_arrays(path: str) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    required = {"node_idx", "pred", "target", "source"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{path} missing prediction arrays: {sorted(missing)}")
    arrays = {key: data[key] for key in required}
    if "category" in data.files:
        arrays["category"] = data["category"]
    return arrays


def metrics_from_prediction_arrays(
    arrays: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    categories = arrays.get("category")
    if categories is None:
        categories = np.full(arrays["node_idx"].shape, "saved_prediction")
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
                "category": str(categories[i]),
                **metrics,
            }
        )
    return rows


def iter_leaf_subgraphs(payload: dict[str, Any], max_leaf_subgraphs: int | None) -> Any:
    raw = payload["sg_dict"].get("train", []) + payload["sg_dict"].get("test", [])
    if max_leaf_subgraphs is not None:
        raw = raw[:max_leaf_subgraphs]
    for idx, meta in enumerate(raw):
        sg = build_subgraph(
            meta,
            payload["edges_all"],
            payload["sa"],
            payload["n_m"],
            payload["qsp"],
            payload["psp"],
            payload["uparea"],
            payload["qp_full"],
            payload["Q_repro"],
            payload["t0"],
            payload["tw"],
            MAX_M,
            MAX_NITER,
        )
        if sg is not None:
            yield idx, sg, "leaf", sg.get("category", meta.get("category", "unknown"))


def iter_cascade_subgraphs(payload: dict[str, Any]) -> Any:
    for idx, sg_meta in enumerate(payload["sg_dict"].get("cascade", [])):
        sg = dict(sg_meta)
        node_list = sg["node_idx"]
        qp_base = payload["qp_full"][payload["t0"] : payload["t0"] + payload["tw"], node_list].T.copy()
        for local_i, _global_i, parent_global, _parent_uparea in sg.get("injection_nodes", []):
            qp_base[local_i] += payload["Q_repro"][payload["t0"] : payload["t0"] + payload["tw"], parent_global]
        sg["qp"] = torch.from_numpy(qp_base).float()
        sg["Q_target"] = torch.from_numpy(
            payload["Q_repro"][payload["t0"] : payload["t0"] + payload["tw"], node_list].T.copy()
        ).float()
        sg["Q_init"] = torch.from_numpy(payload["Q_repro"][max(payload["t0"] - 1, 0), node_list].copy()).float()
        yield idx, sg, "cascade", "cascade_D50"


def run_inference(
    payload: dict[str, Any],
    model: FloodAwareSCGSNO_WS,
    enc_in: int,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray] | None]:
    covered = np.zeros(payload["m_full"], dtype=bool)
    rows: list[dict[str, Any]] = []
    pred_store: dict[str, list[Any]] = {"node_idx": [], "pred": [], "target": [], "source": [], "category": []}

    streams = [
        ("leaf", iter_leaf_subgraphs(payload, args.max_leaf_subgraphs)),
        ("cascade", iter_cascade_subgraphs(payload)),
    ]
    start = time.time()
    for _stream_name, iterator in streams:
        for sg_i, sg, source, category in iterator:
            model.N = sg["N"].to(device)
            model.n_iter = sg["diameter"]
            qp_dev = sg["qp"].to(device)
            attrs_dev = sg["attrs"].to(device)[:, :enc_in]
            qi_dev = sg["Q_init"].to(device)
            anchors = compute_anchors(sg, model.N, model.K, attrs_dev) if model.anchored else None
            with torch.no_grad():
                pred = model(qp_dev, attrs_dev, Q_init=qi_dev, anchors=anchors).cpu().numpy()
            target = sg["Q_target"].numpy()

            for local_j, node_idx in enumerate(sg["node_idx"]):
                if covered[node_idx]:
                    continue
                metrics = compute_reach_metrics(
                    target[local_j],
                    pred[local_j],
                    dt_hours=args.dt_hours,
                    peak_search_hours=args.peak_search_hours,
                )
                rows.append(
                    {
                        "node_idx": int(node_idx),
                        "source": source,
                        "category": category,
                        **metrics,
                    }
                )
                covered[node_idx] = True
                pred_store["node_idx"].append(int(node_idx))
                pred_store["source"].append(source)
                pred_store["category"].append(category)
                pred_store["pred"].append(pred[local_j].astype(np.float32))
                pred_store["target"].append(target[local_j].astype(np.float32))

            if len(rows) and len(rows) % args.progress_nodes < sg["m"]:
                print(f"  covered={len(rows):,}/{payload['m_full']:,} elapsed={time.time() - start:.0f}s")

    arrays = {
        "node_idx": np.asarray(pred_store["node_idx"], dtype=np.int64),
        "pred": np.stack(pred_store["pred"]).astype(np.float32),
        "target": np.stack(pred_store["target"]).astype(np.float32),
        "source": np.asarray(pred_store["source"]),
        "category": np.asarray(pred_store["category"]),
    }
    return rows, arrays


def compute_anchors(
    sg: dict[str, Any],
    n_dev: torch.Tensor,
    n_regimes: int,
    attrs: torch.Tensor,
) -> dict[str, torch.Tensor]:
    slope_p = (attrs[:, 0] * (0.1 - 1e-6) + 1e-6).clamp(min=1e-4)
    length_p = (attrs[:, 1] * 10000.0).clamp(min=100)
    n_man_p = (attrs[:, 2] * 0.29 + 0.01).clamp(min=0.01)
    q_sp_p = (attrs[:, 3] * 3.0).clamp(min=0.01)
    p_sp_p = (attrs[:, 4] * 42.0).clamp(min=0.01)
    return compute_mc_anchors(
        sg["qp"].to(attrs.device),
        n_dev,
        slope_p,
        length_p,
        n_man_p,
        q_sp_p,
        p_sp_p,
        n_regimes=n_regimes,
        n_prop=sg["diameter"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute supplemental SCGSNO Mississippi metrics")
    parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--missi-raw-root", type=str, default=DEFAULT_MISSISSIPPI_QPRIME)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--d-max", type=int, default=50)
    parser.add_argument("--t0", type=int, default=200)
    parser.add_argument("--tw", type=int, default=2400)
    parser.add_argument("--mode", choices=("trained", "random"), default="trained")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--min-cv", type=float, default=0.05)
    parser.add_argument("--peak-search-hours", type=float, default=24.0)
    parser.add_argument("--dt-hours", type=float, default=1.0)
    parser.add_argument(
        "--anchor-mode",
        choices=("auto", "always", "never"),
        default="auto",
        help=(
            "auto uses direct MC coefficients for random mode and the checkpoint setting "
            "for trained mode; random mode does not support never"
        ),
    )
    parser.add_argument("--force-inference", action="store_true")
    parser.add_argument("--no-save-predictions", action="store_true")
    parser.add_argument("--max-leaf-subgraphs", type=int, default=None)
    parser.add_argument("--progress-nodes", type=int, default=5000)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    configure_local_basin_paths(args.data_root)
    device = choose_device(args.gpu_index)
    stem = run_stem(args)
    pred_path = prediction_path(args.results_dir, stem)
    pred_hits = scan_prediction_outputs(args.data_root, args.results_dir)
    print("=" * 72)
    print("SCGSNO supplemental Mississippi metrics")
    print("=" * 72)
    print(f"device={device}")
    if device.type == "cuda":
        print(f"gpu_name={torch.cuda.get_device_name(device.index or 0)}")
    print(f"checkpoint={args.checkpoint}")
    print(f"mode={args.mode}")
    if args.mode == "random":
        print("coefficient_mode=direct_mc_anchors (random coefficient heads bypassed)")
    print(f"existing_scgsno_prediction_files={len(pred_hits)}")
    for path in pred_hits[:20]:
        print(f"  {path}")
    if not pred_hits:
        print("  none found; rerunning inference to compute hydrograph metrics")

    model, ckpt, enc_in, use_anchors = load_model(
        args.checkpoint,
        device,
        random_init=args.mode == "random",
        seed=args.seed,
        anchor_mode=args.anchor_mode,
    )
    print(
        f"architecture: hidden={ckpt.get('hidden_dim', '?')} "
        f"K={ckpt.get('n_regimes', '?')} enc_in={enc_in} smooth_w={ckpt.get('smooth_w', '?')} "
        f"checkpoint_anchored={ckpt.get('anchored', False)} use_anchors={use_anchors}"
    )

    pred_arrays: dict[str, np.ndarray] | None = None
    if os.path.exists(pred_path) and not args.force_inference:
        print(f"Using saved prediction hydrographs: {pred_path}")
        pred_arrays = load_prediction_arrays(pred_path)
        rows = metrics_from_prediction_arrays(pred_arrays, args)
    else:
        payload = load_mississippi_payload(
            args.data_root, args.missi_raw_root, args.d_max, args.t0, args.tw
        )
        rows, pred_arrays = run_inference(payload, model, enc_in, device, args)
    summary = summarize_rows(rows, args.min_cv)

    csv_path = os.path.join(args.results_dir, f"{stem}_supp_metrics.csv")
    json_path = os.path.join(args.results_dir, f"{stem}_supp_summary.json")
    write_rows(csv_path, rows)
    out: dict[str, Any] = {
        "mode": args.mode,
        "checkpoint": args.checkpoint,
        "prediction_scan_hits": pred_hits,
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

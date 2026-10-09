#!/usr/bin/env python3
"""Evaluate a GraphSAGE+GRU checkpoint on Yangtze/Mississippi river tasks.

Outputs:
  1. Yangtze held-out leaf-subgraph reach R2
  2. Yangtze full-basin reach R2
  3. Mississippi full-basin reach R2 (2010 operational holdout)

Saved artifacts go to --results-dir and are designed to be comparable with the
FloodAwareSCGSNO_WS outputs used by scripts/figures/plot_river_transfer.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))


from scripts.river.models.graphsage_gru_model_batched import GraphSAGERiverGRU
from scripts.river.models import MAX_M, MAX_NITER, build_subgraph as _build_subgraph, r2_lin
from scripts.river.models.config import get_basin_paths, register_basin


from scripts.common.paths import RIVER_ROOT, RESULTS_ROOT, RIVER_CHECKPOINT, GRAPHSAGE_CHECKPOINT

DEFAULT_DATA_ROOT = str(RIVER_ROOT)
DEFAULT_RESULTS_DIR = str(RESULTS_ROOT / "river/graphsage_gru")
DEFAULT_YANGTZE_DMC_DATA = os.path.join(DEFAULT_DATA_ROOT, "data_folder")
DEFAULT_YANGTZE_GSNO_DATA = os.path.join(DEFAULT_DATA_ROOT, "data")
DEFAULT_MISSISSIPPI_DATA = os.path.join(DEFAULT_DATA_ROOT, "missi_data")
DEFAULT_YANGTZE_QREPRO = os.path.join(DEFAULT_DATA_ROOT, "Q_reproduced_icds.npy")
DEFAULT_MISSISSIPPI_QPRIME = os.path.join(
    DEFAULT_DATA_ROOT, "q_prime_20100101_20101230.pt"
)
DEFAULT_CHECKPOINT = str(GRAPHSAGE_CHECKPOINT)


def resolve_existing_path(*paths: str) -> str:
    for path in paths:
        if path and os.path.exists(path):
            return path
    return paths[0]


def configure_local_basin_paths(data_root: str) -> None:
    yangtze_dmc_data = os.path.join(data_root, "data_folder")
    yangtze_gsno_data = os.path.join(data_root, "data")
    register_basin(
        "yangtze",
        dmc_data=yangtze_dmc_data,
        dmc_out=yangtze_dmc_data,
        gsno_data=yangtze_gsno_data,
        n_nodes=50859,
        n_timesteps=1416,
    )
    missi_data = os.path.join(data_root, "missi_data")
    register_basin(
        "mississippi",
        dmc_data=missi_data,
        dmc_out=missi_data,
        gsno_data=missi_data,
        n_nodes=91830,
        n_timesteps=8736,
    )


def choose_device(gpu_index: int) -> tuple[torch.device, str | None]:
    if gpu_index < 0:
        return torch.device("cpu"), "Using CPU because --gpu-index was set to a negative value"
    if torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        if gpu_index >= n_gpu:
            raise ValueError(
                f"Requested --gpu-index {gpu_index}, but only {n_gpu} CUDA device(s) are visible"
            )
        torch.cuda.set_device(gpu_index)
        return torch.device(f"cuda:{gpu_index}"), None
    return torch.device("cpu"), (
        "torch.cuda.is_available() is False; PyTorch cannot see a CUDA device in this session"
    )


def torch_load_compat(path: str, map_location: torch.device) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def infer_gnn_layers(state_dict: dict[str, torch.Tensor]) -> int:
    layer_ids = set()
    for key in state_dict:
        if key.startswith("sage_mlps."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                layer_ids.add(int(parts[1]))
    return max(len(layer_ids), 1)


def load_checkpoint_model(checkpoint_path: str, device: torch.device) -> tuple[GraphSAGERiverGRU, dict[str, Any], int]:
    ckpt = torch_load_compat(checkpoint_path, map_location=device)
    state_dict = ckpt["model_state"]
    enc_in = state_dict["attr_encoder.0.weight"].shape[1]
    hidden_dim = ckpt.get("hidden_dim", state_dict["attr_encoder.0.weight"].shape[0])
    n_regimes = ckpt.get("n_regimes", 1)
    gnn_layers = infer_gnn_layers(state_dict)
    model = GraphSAGERiverGRU(
        hidden_dim=hidden_dim,
        n_regimes=n_regimes,
        n_feat=enc_in,
        gnn_layers=gnn_layers,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt, enc_in


def load_basin_payload(
    basin_name: str,
    data_root: str,
    d_max: int,
    t0: int,
    tw: int,
    missi_raw_root: str,
    use_mississippi_2010: bool,
) -> dict[str, Any]:
    paths = get_basin_paths(basin_name)
    data_dir = paths["dmc_data"]
    gsno_dir = paths["gsno_data"]
    m_expected = paths["n_nodes"]
    t_total = paths["n_timesteps"]

    print(f"\n--- Loading {basin_name} ---")
    sa = torch.load(f"{data_dir}/spatial_attributes.pt", map_location="cpu").float()
    n_m = torch.from_numpy(np.load(f"{data_dir}/n_manning.npy").astype("f"))
    qsp = torch.from_numpy(np.load(f"{data_dir}/q_spatial.npy").astype("f"))
    psp = torch.from_numpy(np.load(f"{data_dir}/p_spatial.npy").astype("f"))
    uparea = torch.exp(sa[:, 6])
    m_full = sa.shape[0]
    if m_full != m_expected:
        raise ValueError(f"{basin_name}: expected {m_expected} nodes, got {m_full}")

    tm = sp.load_npz(f"{data_dir}/transfer_matrix_sparse.npz")
    if basin_name == "mississippi" and use_mississippi_2010:
        qp_path = missi_raw_root
        if os.path.isdir(qp_path):
            qp_path = os.path.join(qp_path, "q_prime_20100101_20101230.pt")
        qp_b = torch.load(qp_path, map_location="cpu")
        if torch.is_tensor(qp_b):
            qp_b = qp_b.numpy()
        qp_b = qp_b.astype(np.float32)
        if qp_b.shape[1] != tm.shape[0] and qp_b.shape[0] == tm.shape[0]:
            qp_b = qp_b.T
        qp_full = (qp_b @ tm).astype("f")
        q_repro = np.load(f"{data_dir}/Q_reproduced_2010.npy")
        t_total = qp_full.shape[0]
        print(
            f"  Using Mississippi 2010 holdout: "
            f"qp_file={qp_path}, qp={qp_full.shape}, Q_repro={q_repro.shape}"
        )
    else:
        sf = np.load(f"{data_dir}/streamflow.npy")
        qp_full = (sf @ tm).astype("f")
        del sf
        q_repro = None
        q_repro_candidates = []
        if basin_name == "yangtze":
            q_repro_candidates.extend(
                [
                    os.path.join(data_dir, "Q_reproduced.npy"),
                    DEFAULT_YANGTZE_QREPRO,
                ]
            )
        else:
            for fname in ("Q_reproduced.npy", "Q_reproduced_icds.npy"):
                for base_dir in (data_dir, paths["dmc_out"], gsno_dir):
                    q_repro_candidates.append(os.path.join(base_dir, fname))
        for candidate in q_repro_candidates:
            if os.path.exists(candidate):
                q_repro = np.load(candidate)
                print(f"  Q_repro from {candidate}, shape={q_repro.shape}")
                break
        if q_repro is None:
            raise FileNotFoundError(f"{basin_name}: Q_reproduced*.npy not found")

    if q_repro.shape[0] == m_full and q_repro.shape[1] != m_full:
        q_repro = q_repro.T
    if q_repro.shape[1] != m_full:
        raise ValueError(f"{basin_name}: bad Q_repro shape {q_repro.shape}")
    if t0 + tw > q_repro.shape[0]:
        raise ValueError(f"{basin_name}: T0+TW={t0+tw} exceeds available steps {q_repro.shape[0]}")

    conn_data = np.load(f"{gsno_dir}/connectivity_edges.npz")
    edges_all = list(
        zip(conn_data["indices"][0].tolist(), conn_data["indices"][1].tolist())
    )

    subgraph_pkl = resolve_existing_path(
        os.path.join(gsno_dir, f"subgraphs_combined_D{d_max}.pkl"),
        os.path.join(gsno_dir, f"subgraphs_operational_D{d_max}.pkl"),
        os.path.join(gsno_dir, "subgraphs_combined.pkl"),
    )
    with open(subgraph_pkl, "rb") as f:
        sg_dict = pickle.load(f)
    print(f"  Subgraphs: {subgraph_pkl}")
    print(
        "  Counts: "
        f"train={len(sg_dict.get('train', []))}, "
        f"test={len(sg_dict.get('test', []))}, "
        f"coverage={len(sg_dict.get('coverage', []))}, "
        f"trunk={len(sg_dict.get('trunk', []))}, "
        f"cascade={len(sg_dict.get('cascade', []))}"
    )

    return {
        "paths": paths,
        "sa": sa,
        "n_m": n_m,
        "qsp": qsp,
        "psp": psp,
        "uparea": uparea,
        "qp_full": qp_full,
        "Q_repro": q_repro,
        "edges_all": edges_all,
        "sg_dict": sg_dict,
        "m_full": m_full,
        "t_total": t_total,
        "t0": t0,
        "tw": tw,
        "basin": basin_name,
    }


def prepare_attrs(sg_d: dict[str, Any], enc_in: int) -> torch.Tensor:
    attrs = sg_d["attrs"]
    if attrs.shape[1] >= enc_in:
        return attrs[:, :enc_in].contiguous()
    if attrs.shape[1] + 3 == enc_in:
        m = attrs.shape[0]
        log_diam = math.log(max(sg_d["diameter"], 1)) / 6.0
        log_m = math.log(max(sg_d["m"], 1)) / 8.0
        ctx = torch.zeros((m, 2), dtype=attrs.dtype)
        ctx[:, 0] = log_diam
        ctx[:, 1] = log_m
        rel_up = (sg_d["A"] / sg_d["A"].max().clamp(min=1e-8)).squeeze(-1)
        return torch.cat([attrs, ctx, rel_up.unsqueeze(1)], dim=1).contiguous()
    raise ValueError(
        f"Unsupported feature config: subgraph attrs={attrs.shape[1]}, checkpoint expects {enc_in}"
    )


def make_graph_payload_cpu(N_block: torch.Tensor) -> dict[str, Any]:
    N_block = N_block.contiguous().float()
    up_deg = N_block.sum(dim=1, keepdim=True).clamp(min=1.0)
    down_deg = N_block.sum(dim=0, keepdim=True).T.clamp(min=1.0)
    if N_block.shape[0] > 200:
        sparse = N_block.to_sparse_coo().coalesce()
        return {
            "dense": None,
            "sparse": sparse,
            "dense_t": None,
            "sparse_t": sparse.transpose(0, 1).coalesce(),
            "up_deg": up_deg,
            "down_deg": down_deg,
        }
    return {
        "dense": N_block,
        "sparse": None,
        "dense_t": N_block.T.contiguous(),
        "sparse_t": None,
        "up_deg": up_deg,
        "down_deg": down_deg,
    }


def move_graph_payload(payload_cpu: dict[str, Any], device: torch.device) -> dict[str, Any]:
    non_blocking = device.type == "cuda"
    return {
        "dense": None if payload_cpu["dense"] is None else payload_cpu["dense"].to(device, non_blocking=non_blocking),
        "sparse": None if payload_cpu["sparse"] is None else payload_cpu["sparse"].to(device),
        "dense_t": None if payload_cpu["dense_t"] is None else payload_cpu["dense_t"].to(device, non_blocking=non_blocking),
        "sparse_t": None if payload_cpu["sparse_t"] is None else payload_cpu["sparse_t"].to(device),
        "up_deg": payload_cpu["up_deg"].to(device, non_blocking=non_blocking),
        "down_deg": payload_cpu["down_deg"].to(device, non_blocking=non_blocking),
    }


def prepare_static_inference_fields(sg_d: dict[str, Any], enc_in: int) -> None:
    if "attrs_model" not in sg_d:
        sg_d["attrs_model"] = prepare_attrs(sg_d, enc_in)
    if "flow_scale_model" not in sg_d:
        sg_d["flow_scale_model"] = sg_d["Q_target"].mean(dim=1).clamp(min=1.0).contiguous()
    if "graph_payload_cpu" not in sg_d:
        sg_d["graph_payload_cpu"] = make_graph_payload_cpu(sg_d["N"])


def run_subgraph(
    model: GraphSAGERiverGRU,
    sg_d: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    non_blocking = device.type == "cuda"
    model.N = move_graph_payload(sg_d["graph_payload_cpu"], device)
    model.n_iter = sg_d["diameter"]
    with torch.no_grad():
        qp = sg_d["qp"].to(device, non_blocking=non_blocking)
        attrs = sg_d["attrs_model"].to(device, non_blocking=non_blocking)
        q_init = sg_d["Q_init"].to(device, non_blocking=non_blocking)
        flow_scale = sg_d["flow_scale_model"].to(device, non_blocking=non_blocking)
        pred = model(qp, attrs, Q_init=q_init, flow_scale=flow_scale)
    return pred.cpu()


def build_leaf_subgraphs(
    raw_graphs: list[dict[str, Any]],
    basin_payload: dict[str, Any],
    max_m: int,
    tag: str,
) -> list[dict[str, Any]]:
    out = []
    t_start = time.time()
    for idx, graph_info in enumerate(raw_graphs):
        sg_d = _build_subgraph(
            graph_info,
            basin_payload["edges_all"],
            basin_payload["sa"],
            basin_payload["n_m"],
            basin_payload["qsp"],
            basin_payload["psp"],
            basin_payload["uparea"],
            basin_payload["qp_full"],
            basin_payload["Q_repro"],
            basin_payload["t0"],
            basin_payload["tw"],
            max_m,
            MAX_NITER,
        )
        if sg_d is not None:
            sg_d["basin"] = basin_payload["basin"]
            sg_d["raw_index"] = idx
            out.append(sg_d)
        if (idx + 1) % 200 == 0:
            print(f"  {tag}: built {idx + 1}/{len(raw_graphs)} -> {len(out)} valid ({time.time() - t_start:.0f}s)")
    print(f"  {tag}: {len(out)} valid / {len(raw_graphs)} raw")
    return out


def rebuild_trunk_segments(
    raw_segments: list[dict[str, Any]],
    basin_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    out = []
    t0 = basin_payload["t0"]
    tw = basin_payload["tw"]
    qp_full = basin_payload["qp_full"]
    q_repro = basin_payload["Q_repro"]
    for idx, raw in enumerate(raw_segments):
        sg = dict(raw)
        node_list = sg["node_idx"]
        qp_base = qp_full[t0 : t0 + tw, node_list].T.copy()
        for local_i, global_i, parent_global, parent_uparea in sg.get("injection_nodes", []):
            del global_i, parent_uparea
            qp_base[local_i] += q_repro[t0 : t0 + tw, parent_global]
        sg["qp"] = torch.from_numpy(qp_base).float()
        sg["Q_target"] = torch.from_numpy(q_repro[t0 : t0 + tw, node_list].T.copy()).float()
        sg["Q_init"] = torch.from_numpy(q_repro[max(t0 - 1, 0), node_list].copy()).float()
        sg["basin"] = basin_payload["basin"]
        sg["raw_index"] = idx
        out.append(sg)
    print(f"  trunk/cascade: rebuilt {len(out)} segments")
    return out


def evaluate_unique_node_r2(
    subgraphs: list[dict[str, Any]],
    model: GraphSAGERiverGRU,
    enc_in: int,
    device: torch.device,
    n_nodes: int,
    source_mode: str,
    prefix: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    node_best: dict[int, tuple[tuple[int, int], float, float, str, str]] = {}
    t_start = time.time()
    for idx, sg_d in enumerate(subgraphs):
        prepare_static_inference_fields(sg_d, enc_in)
        try:
            pred = run_subgraph(model, sg_d, device)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and device.type == "cuda":
                torch.cuda.empty_cache()
                print(f"  OOM in {prefix} subgraph {idx}; skipping")
                continue
            raise
        target = sg_d["Q_target"]
        outlet_idx = sg_d["outlet_idx"]
        for local_j in range(sg_d["m"]):
            global_j = sg_d["node_idx"][local_j]
            qt = target[local_j]
            qp = pred[local_j]
            cv = float(np.std(qt.numpy()) / max(np.mean(qt.numpy()), 1e-10))
            r2_val = float(r2_lin(qt, qp))
            if source_mode == "trunk":
                prio = (-1, 0)
                source = "trunk"
            else:
                is_outlet = local_j == outlet_idx
                prio = (0 if is_outlet else 1, sg_d["m"])
                source = "leaf_outlet" if is_outlet else "leaf_internal"
            current = node_best.get(global_j)
            if current is None or prio < current[0]:
                node_best[global_j] = (
                    prio,
                    r2_val,
                    cv,
                    source,
                    sg_d.get("category", "unknown"),
                )
        if (idx + 1) % 200 == 0:
            print(f"  {prefix}: inferred {idx + 1}/{len(subgraphs)} ({time.time() - t_start:.0f}s)")

    node_r2 = np.full(n_nodes, np.nan, dtype=np.float32)
    node_cv = np.full(n_nodes, np.nan, dtype=np.float32)
    rows = []
    for node_idx in sorted(node_best):
        _, r2_val, cv, source, category = node_best[node_idx]
        node_r2[node_idx] = r2_val
        node_cv[node_idx] = cv
        rows.append(
            {
                "node_idx": node_idx,
                "r2": r2_val,
                "cv": cv,
                "source": source,
                "category": category,
            }
        )
    summary = summarize_node_metrics(node_r2, node_cv)
    summary["source_counts"] = {
        source: sum(1 for row in rows if row["source"] == source)
        for source in sorted({row["source"] for row in rows})
    }
    return node_r2, node_cv, rows, summary


def merge_node_results(
    leaf_r2: np.ndarray,
    leaf_cv: np.ndarray,
    leaf_rows: list[dict[str, Any]],
    trunk_r2: np.ndarray,
    trunk_cv: np.ndarray,
    trunk_rows: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    merged_r2 = leaf_r2.copy()
    merged_cv = leaf_cv.copy()
    rows_by_node = {int(row["node_idx"]): dict(row) for row in leaf_rows}
    trunk_sources = {int(row["node_idx"]): dict(row) for row in trunk_rows}
    for node_idx, row in trunk_sources.items():
        merged_r2[node_idx] = trunk_r2[node_idx]
        merged_cv[node_idx] = trunk_cv[node_idx]
        rows_by_node[node_idx] = row
    rows = [rows_by_node[idx] for idx in sorted(rows_by_node)]
    return merged_r2, merged_cv, rows


def summarize_node_metrics(node_r2: np.ndarray, node_cv: np.ndarray, min_cv: float = 0.05) -> dict[str, Any]:
    covered = np.isfinite(node_r2)
    active = covered & np.isfinite(node_cv) & (node_cv >= min_cv)
    summary = {
        "covered_nodes": int(covered.sum()),
        "active_nodes": int(active.sum()),
        "low_variance_nodes": int(covered.sum() - active.sum()),
        "coverage_fraction": float(covered.mean()),
        "active_fraction": float(active.mean()),
    }
    if active.any():
        active_r2 = node_r2[active]
        summary.update(
            {
                "median_r2_active": float(np.median(active_r2)),
                "mean_r2_active": float(np.mean(active_r2)),
                "pct_r2_gt_0_9_active": float(100.0 * np.mean(active_r2 > 0.9)),
                "pct_r2_gt_0_5_active": float(100.0 * np.mean(active_r2 > 0.5)),
            }
        )
    else:
        summary.update(
            {
                "median_r2_active": None,
                "mean_r2_active": None,
                "pct_r2_gt_0_9_active": None,
                "pct_r2_gt_0_5_active": None,
            }
        )
    return summary


def load_floodaware_reference(basin_name: str, data_root: str) -> tuple[np.ndarray, np.ndarray] | None:
    if basin_name == "yangtze":
        base = os.path.join(data_root, "data")
        r2_path = os.path.join(base, "node_r2_operational_d50.npy")
        cv_path = os.path.join(base, "node_cv_operational_d50.npy")
    elif basin_name == "mississippi":
        base = os.path.join(data_root, "missi_data")
        r2_path = os.path.join(base, "node_r2_operational_d50_2010.npy")
        cv_path = os.path.join(base, "node_cv_operational_d50_2010.npy")
    else:
        return None
    if not (os.path.exists(r2_path) and os.path.exists(cv_path)):
        return None
    return np.load(r2_path), np.load(cv_path)


def save_node_csv(path: str, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["node_idx", "r2", "cv", "source", "category"]
        )
        writer.writeheader()
        writer.writerows(rows)


def save_reference_comparison(
    path: str,
    node_r2: np.ndarray,
    node_cv: np.ndarray,
    ref_r2: np.ndarray,
    ref_cv: np.ndarray,
    min_cv: float = 0.05,
) -> dict[str, Any]:
    valid = (
        np.isfinite(node_r2)
        & np.isfinite(node_cv)
        & (node_cv >= min_cv)
        & np.isfinite(ref_r2)
        & np.isfinite(ref_cv)
        & (ref_cv >= min_cv)
    )
    rows = []
    if valid.any():
        diff = node_r2[valid] - ref_r2[valid]
        for node_idx in np.flatnonzero(valid):
            rows.append(
                {
                    "node_idx": int(node_idx),
                    "graphsage_r2": float(node_r2[node_idx]),
                    "floodaware_r2": float(ref_r2[node_idx]),
                    "diff_r2": float(node_r2[node_idx] - ref_r2[node_idx]),
                    "graphsage_cv": float(node_cv[node_idx]),
                    "floodaware_cv": float(ref_cv[node_idx]),
                }
            )
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "node_idx",
                    "graphsage_r2",
                    "floodaware_r2",
                    "diff_r2",
                    "graphsage_cv",
                    "floodaware_cv",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
        return {
            "overlap_active_nodes": int(valid.sum()),
            "graphsage_median_r2": float(np.median(node_r2[valid])),
            "floodaware_median_r2": float(np.median(ref_r2[valid])),
            "median_diff_r2": float(np.median(diff)),
            "mean_diff_r2": float(np.mean(diff)),
            "graphsage_better_count": int(np.sum(diff > 1e-3)),
            "floodaware_better_count": int(np.sum(diff < -1e-3)),
            "near_tie_count": int(np.sum(np.abs(diff) <= 1e-3)),
            "csv": path,
        }
    return {"overlap_active_nodes": 0}


def save_scenario_outputs(
    results_dir: str,
    run_stem: str,
    scenario_name: str,
    node_r2: np.ndarray,
    node_cv: np.ndarray,
    rows: list[dict[str, Any]],
) -> dict[str, str]:
    base = os.path.join(results_dir, f"{run_stem}_{scenario_name}")
    r2_path = f"{base}_node_r2.npy"
    cv_path = f"{base}_node_cv.npy"
    csv_path = f"{base}_per_reach.csv"
    np.save(r2_path, node_r2)
    np.save(cv_path, node_cv)
    save_node_csv(csv_path, rows)
    return {"node_r2": r2_path, "node_cv": cv_path, "per_reach_csv": csv_path}


def evaluate_heldout_yangtze(
    basin_payload: dict[str, Any],
    model: GraphSAGERiverGRU,
    enc_in: int,
    device: torch.device,
    max_m: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    print(f"\n{'=' * 72}")
    print("Yangtze held-out leaf subgraphs")
    print(f"{'=' * 72}")
    test_leaf = build_leaf_subgraphs(
        basin_payload["sg_dict"].get("test", []),
        basin_payload,
        max_m=max_m,
        tag="yangtze_test_leaf",
    )
    return evaluate_unique_node_r2(
        test_leaf,
        model,
        enc_in,
        device,
        basin_payload["m_full"],
        source_mode="leaf",
        prefix="yangtze_test_leaf",
    )


def evaluate_full_basin(
    basin_payload: dict[str, Any],
    model: GraphSAGERiverGRU,
    enc_in: int,
    device: torch.device,
    full_basin_max_m: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    basin_name = basin_payload["basin"]
    print(f"\n{'=' * 72}")
    print(f"{basin_name} full-basin")
    print(f"{'=' * 72}")
    sg_dict = basin_payload["sg_dict"]
    all_leaf_raw = sg_dict.get("train", []) + sg_dict.get("test", []) + sg_dict.get("coverage", [])
    leaf_subgraphs = build_leaf_subgraphs(
        all_leaf_raw,
        basin_payload,
        max_m=full_basin_max_m,
        tag=f"{basin_name}_full_leaf",
    )
    trunk_raw = sg_dict.get("cascade", sg_dict.get("trunk", []))
    trunk_subgraphs = rebuild_trunk_segments(trunk_raw, basin_payload)

    leaf_r2, leaf_cv, leaf_rows, leaf_summary = evaluate_unique_node_r2(
        leaf_subgraphs,
        model,
        enc_in,
        device,
        basin_payload["m_full"],
        source_mode="leaf",
        prefix=f"{basin_name}_full_leaf",
    )
    trunk_r2, trunk_cv, trunk_rows, trunk_summary = evaluate_unique_node_r2(
        trunk_subgraphs,
        model,
        enc_in,
        device,
        basin_payload["m_full"],
        source_mode="trunk",
        prefix=f"{basin_name}_trunk",
    )
    merged_r2, merged_cv, merged_rows = merge_node_results(
        leaf_r2, leaf_cv, leaf_rows, trunk_r2, trunk_cv, trunk_rows
    )
    merged_summary = summarize_node_metrics(merged_r2, merged_cv)
    merged_summary["leaf_only"] = leaf_summary
    merged_summary["trunk_only"] = trunk_summary
    return merged_r2, merged_cv, merged_rows, merged_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GraphSAGE+GRU river checkpoint")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--gpu-index",
        type=int,
        default=0,
        help="CUDA device index to use; set to -1 to force CPU",
    )
    parser.add_argument("--d-max", type=int, default=50)
    parser.add_argument("--t0", type=int, default=200)
    parser.add_argument("--tw", type=int, default=1200)
    parser.add_argument("--mississippi-tw", type=int, default=2400)
    parser.add_argument("--heldout-max-m", type=int, default=MAX_M)
    parser.add_argument("--full-basin-max-m", type=int, default=50000)
    parser.add_argument("--missi-raw-root", type=str, default=DEFAULT_MISSISSIPPI_QPRIME)
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    configure_local_basin_paths(args.data_root)
    device, device_note = choose_device(args.gpu_index)
    run_stem = os.path.splitext(os.path.basename(args.checkpoint))[0]

    print("=" * 72)
    print("GraphSAGE+GRU Basin Evaluation")
    print("=" * 72)
    print(f"checkpoint={args.checkpoint}")
    print(f"results_dir={args.results_dir}")
    print(f"device={device}")
    if device_note:
        print(f"device_note={device_note}")
    if device.type == "cuda":
        print(f"gpu_name={torch.cuda.get_device_name(device.index or 0)}")

    model, ckpt, enc_in = load_checkpoint_model(args.checkpoint, device)
    print(
        f"Loaded checkpoint: epoch={ckpt.get('epoch', '?')}, "
        f"hidden_dim={ckpt.get('hidden_dim', '?')}, "
        f"n_regimes={ckpt.get('n_regimes', '?')}, "
        f"enc_in={enc_in}"
    )

    yangtze_payload = load_basin_payload(
        "yangtze",
        args.data_root,
        args.d_max,
        args.t0,
        args.tw,
        args.missi_raw_root,
        use_mississippi_2010=False,
    )
    missi_payload = load_basin_payload(
        "mississippi",
        args.data_root,
        args.d_max,
        args.t0,
        args.mississippi_tw,
        args.missi_raw_root,
        use_mississippi_2010=True,
    )

    outputs: dict[str, Any] = {"checkpoint": args.checkpoint, "device": str(device), "scenarios": {}}

    yg_test_r2, yg_test_cv, yg_test_rows, yg_test_summary = evaluate_heldout_yangtze(
        yangtze_payload, model, enc_in, device, args.heldout_max_m
    )
    outputs["scenarios"]["yangtze_heldout"] = {
        "summary": yg_test_summary,
        "files": save_scenario_outputs(
            args.results_dir,
            run_stem,
            "yangtze_heldout",
            yg_test_r2,
            yg_test_cv,
            yg_test_rows,
        ),
    }

    yg_full_r2, yg_full_cv, yg_full_rows, yg_full_summary = evaluate_full_basin(
        yangtze_payload, model, enc_in, device, args.full_basin_max_m
    )
    outputs["scenarios"]["yangtze_full_basin"] = {
        "summary": yg_full_summary,
        "files": save_scenario_outputs(
            args.results_dir,
            run_stem,
            "yangtze_full_basin",
            yg_full_r2,
            yg_full_cv,
            yg_full_rows,
        ),
    }
    yg_ref = load_floodaware_reference("yangtze", args.data_root)
    if yg_ref is not None:
        cmp_path = os.path.join(args.results_dir, f"{run_stem}_yangtze_full_basin_vs_floodaware.csv")
        outputs["scenarios"]["yangtze_full_basin"]["floodaware_comparison"] = save_reference_comparison(
            cmp_path, yg_full_r2, yg_full_cv, yg_ref[0], yg_ref[1]
        )

    ms_full_r2, ms_full_cv, ms_full_rows, ms_full_summary = evaluate_full_basin(
        missi_payload, model, enc_in, device, args.full_basin_max_m
    )
    outputs["scenarios"]["mississippi_full_basin"] = {
        "summary": ms_full_summary,
        "files": save_scenario_outputs(
            args.results_dir,
            run_stem,
            "mississippi_full_basin",
            ms_full_r2,
            ms_full_cv,
            ms_full_rows,
        ),
    }
    ms_ref = load_floodaware_reference("mississippi", args.data_root)
    if ms_ref is not None:
        cmp_path = os.path.join(args.results_dir, f"{run_stem}_mississippi_full_basin_vs_floodaware.csv")
        outputs["scenarios"]["mississippi_full_basin"]["floodaware_comparison"] = save_reference_comparison(
            cmp_path, ms_full_r2, ms_full_cv, ms_ref[0], ms_ref[1]
        )

    summary_path = os.path.join(args.results_dir, f"{run_stem}_evaluation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(outputs, f, indent=2)

    print(f"\nSaved summary: {summary_path}")
    for scenario, payload in outputs["scenarios"].items():
        summary = payload["summary"]
        print(
            f"  {scenario}: covered={summary['covered_nodes']}, "
            f"active={summary['active_nodes']}, "
            f"median_active_r2={summary['median_r2_active']}"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate 4-geometry PDE checkpoints on 10-geometry held-out cases.

Outputs:
  - pde_4g_10geo_heldout_l2.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
PDE_SCRIPT_DIR = REPO_ROOT / "scripts" / "pde"
if str(PDE_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(PDE_SCRIPT_DIR))

from scripts.pde.four_geometry.pde_fno_model import (  # noqa: E402
    GCN_FNO,
    GraphSAGE_FNO,
    MLP_FNO,
    MeshGraphNet,
    SepFNO,
    build_adjacency,
    build_derivative_operators,
    compute_boundary_features,
    solve_poisson_exact,
)


from scripts.common.paths import PDE_ROOT, PDE_CHECKPOINTS, RESULTS_ROOT
DEFAULT_4G_DATA_DIR = PDE_ROOT / "NSE_data_qp"
DEFAULT_10G_DATA_DIR = PDE_ROOT / "NSE_data_10geo_clean"
DEFAULT_CKPT_DIR = PDE_CHECKPOINTS
DEFAULT_OUT_DIR = RESULTS_ROOT / "pde"
TRIANGLE_NOTCH = "triangular_with_a_notch_inc"
OUT_CSV = "pde_4g_10geo_heldout_l2.csv"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    cls: type[torch.nn.Module]
    kwargs: dict


def torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_nse_data(path: Path) -> dict:
    d = torch_load(path)
    omega = d["omega_history"] if "omega_history" in d else d["omega"]
    return {
        "omega": omega,
        "vertices": d["vertices"],
        "triangles": d["triangles"],
        "metadata": d.get("metadata", {}),
    }


def geo_name_from_path(path: Path) -> str:
    return path.stem.removeprefix("nse_")


def list_geos(data_dir: Path) -> list[str]:
    return sorted(geo_name_from_path(p) for p in data_dir.glob("*.pt"))


def find_data_path(data_dir: Path, geo_name: str) -> Path:
    candidates = [data_dir / f"nse_{geo_name}.pt", data_dir / f"{geo_name}.pt"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing data for geometry '{geo_name}' in {data_dir}")


def boundary_masks(triangles: torch.Tensor, n_nodes: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    edge_count: dict[tuple[int, int], int] = {}
    for tri in triangles.cpu().numpy():
        for i in range(3):
            edge = tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))
            edge_count[edge] = edge_count.get(edge, 0) + 1
    boundary_nodes = sorted({idx for edge, count in edge_count.items() if count == 1 for idx in edge})
    bmask = torch.zeros(n_nodes, dtype=torch.bool, device=device)
    bmask[boundary_nodes] = True
    return bmask, ~bmask


def prepare_geometry(
    data_dir: Path,
    geo_name: str,
    *,
    device: torch.device,
    t_window: int,
    t_start: int,
    seed: int | None = None,
) -> dict:
    data = load_nse_data(find_data_path(data_dir, geo_name))
    verts = data["vertices"]
    tris = data["triangles"]
    omega = data["omega"]
    n_nodes = verts.shape[0]
    total_window = t_window * 2

    if omega.ndim != 3:
        raise ValueError(f"{geo_name}: expected omega shape (samples, nodes, time), got {tuple(omega.shape)}")
    if omega.shape[1] != n_nodes:
        raise ValueError(f"{geo_name}: omega node count {omega.shape[1]} != mesh node count {n_nodes}")
    if omega[:, :, : t_start + total_window + 50].isnan().any():
        raise ValueError(f"{geo_name}: NaNs before evaluation window horizon")

    A = build_adjacency(tris, n_nodes).to(device)
    node_feat = compute_boundary_features(verts, tris, n_nodes).to(device).unsqueeze(0)
    Wx, Wy, Lap = build_derivative_operators(verts)
    deriv_ops = (Wx.to(device), Wy.to(device), Lap.to(device))

    max_start = min(200, omega.shape[2] - total_window)
    starts = list(range(t_start, max_start, t_window // 2))
    if not starts:
        raise ValueError(f"{geo_name}: no valid windows for t_start={t_start}, t_window={t_window}")

    omega_ins, omega_outs = [], []
    for start in starts:
        omega_ins.append(omega[:, :, start : start + t_window])
        omega_outs.append(omega[:, :, start + t_window : start + total_window])
    omega_ins = torch.cat(omega_ins, dim=0).to(device)
    omega_outs = torch.cat(omega_outs, dim=0).to(device)

    generator = torch.Generator()
    generator.manual_seed(42 if seed is None else seed)
    perm = torch.randperm(omega_ins.shape[0], generator=generator)
    perm = perm.to(device)
    n_train = int(omega_ins.shape[0] * 0.8)
    val_idx = perm[n_train:]

    with torch.no_grad():
        sample_omega = omega_ins[:100]
        sample_n = sample_omega.shape[0]
        dx = torch.bmm(deriv_ops[0].unsqueeze(0).expand(sample_n, -1, -1), sample_omega)
        dy = torch.bmm(deriv_ops[1].unsqueeze(0).expand(sample_n, -1, -1), sample_omega)
        lp = torch.bmm(deriv_ops[2].unsqueeze(0).expand(sample_n, -1, -1), sample_omega)
        deriv_stats = (dx.std().item(), dy.std().item(), lp.std().item())

    bmask, imask = boundary_masks(tris, n_nodes, device)
    L_ii = deriv_ops[2][imask][:, imask]

    return {
        "node_feat": node_feat,
        "A": A,
        "deriv_ops": deriv_ops,
        "deriv_stats": deriv_stats,
        "boundary_mask": bmask,
        "interior_mask": imask,
        "L_ii": L_ii,
        "vertices": verts.to(device),
        "omega_in": omega_ins[val_idx],
        "omega_out": omega_outs[val_idx],
        "n_eval": int(val_idx.numel()),
    }


def model_specs() -> list[ModelSpec]:
    common = {"n_node_feat": 6, "hidden": 96, "n_fno_layers": 4, "n_spatial_iters": 2, "dropout": 0.0}
    return [
        ModelSpec("SepFNO", SepFNO, {**common, "use_global_channel": False, "cheb_order": 6}),
        ModelSpec("MLP_FNO", MLP_FNO, common.copy()),
        ModelSpec("GCN_FNO", GCN_FNO, common.copy()),
        ModelSpec("GraphSAGE_FNO", GraphSAGE_FNO, common.copy()),
        ModelSpec("MeshGraphNet", MeshGraphNet, common.copy()),
    ]


def find_checkpoint(ckpt_dir: Path, model_name: str) -> Path | None:
    direct = [
        ckpt_dir / f"model_{model_name.lower()}.pt",
        ckpt_dir / f"{model_name}.pt",
        ckpt_dir / model_name / f"model_{model_name.lower()}.pt",
    ]
    for path in direct:
        if path.exists():
            return path

    candidates = list((ckpt_dir / model_name).glob(f"{model_name}_ep*.pt"))
    candidates += list(ckpt_dir.glob(f"{model_name}_ep*.pt"))
    if candidates:
        return max(candidates, key=lambda p: int(p.stem.rsplit("_ep", 1)[1]))
    run_dir = {
        "SepFNO": "ckpts_hp_os02",
        "GCN_FNO": "ckpts_baseline_GCN_FNO",
        "MLP_FNO": "ckpts_baseline_MLP_FNO",
        "GraphSAGE_FNO": "ckpts_baseline_GraphSAGE_FNO",
        "MeshGraphNet": "ckpts_baseline_MeshGraphNet",
    }.get(model_name)
    if not run_dir:
        return None

    matches = glob.glob(str(ckpt_dir / run_dir / f"{model_name}_ep*.pt"))
    return Path(max(matches, key=lambda p: int(Path(p).stem.rsplit("_ep", 1)[1]))) if matches else None


def load_model(spec: ModelSpec, ckpt_dir: Path, device: torch.device) -> tuple[torch.nn.Module, Path]:
    ckpt_path = find_checkpoint(ckpt_dir, spec.name)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found for {spec.name} under {ckpt_dir}")

    model = spec.cls(**spec.kwargs).to(device)
    payload = torch_load(ckpt_path)
    if isinstance(payload, dict) and "model" in payload:
        state_dict = payload["model"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    else:
        state_dict = payload
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt_path


@torch.no_grad()
def relative_l2(pred: torch.Tensor, true: torch.Tensor) -> float:
    pred_flat = pred.reshape(pred.shape[0], -1)
    true_flat = true.reshape(true.shape[0], -1)
    rel = torch.norm(pred_flat - true_flat, dim=1) / (torch.norm(true_flat, dim=1) + 1e-8)
    return rel.mean().item()


@torch.no_grad()
def evaluate_model(model: torch.nn.Module, gd: dict, batch_size: int, *, include_velocity: bool) -> dict:
    preds, trues = [], []
    for start in range(0, gd["omega_in"].shape[0], batch_size):
        end = min(start + batch_size, gd["omega_in"].shape[0])
        node_feat = gd["node_feat"][:1].expand(end - start, -1, -1)
        kwargs = {}
        if isinstance(model, MeshGraphNet):
            kwargs["vertices"] = gd["vertices"]
        pred = model(
            node_feat,
            gd["omega_in"][start:end],
            gd["A"],
            deriv_ops=gd["deriv_ops"],
            deriv_stats=gd["deriv_stats"],
            boundary_mask=gd["boundary_mask"],
            L_ii=gd["L_ii"],
            interior_mask=gd["interior_mask"],
            **kwargs,
        )
        preds.append(pred)
        trues.append(gd["omega_out"][start:end])

    pred_omega = torch.cat(preds, dim=0)
    true_omega = torch.cat(trues, dim=0)
    metrics = {"vorticity_l2": relative_l2(pred_omega, true_omega)}

    if include_velocity:
        Wx, Wy, _ = gd["deriv_ops"]
        pred_stream = solve_poisson_exact(
            pred_omega, gd["L_ii"], gd["interior_mask"], gd["boundary_mask"], Wx, Wy, pred_omega.shape[1]
        )
        true_stream = solve_poisson_exact(
            true_omega, gd["L_ii"], gd["interior_mask"], gd["boundary_mask"], Wx, Wy, true_omega.shape[1]
        )
        metrics["velocity_l2"] = relative_l2(pred_stream[..., 1:3], true_stream[..., 1:3])

    return metrics


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def format_rows(rows: list[dict], metric_columns: tuple[str, ...]) -> list[dict]:
    formatted = []
    for row in rows:
        out = row.copy()
        for col in metric_columns:
            if col in out and isinstance(out[col], float):
                out[col] = f"{out[col]:.6f}"
        formatted.append(out)
    return formatted


def run_heldout_table(args, specs: list[ModelSpec], device: torch.device) -> None:
    geos_4g = list_geos(args.data_4g_dir)
    if TRIANGLE_NOTCH not in geos_4g:
        raise ValueError(f"Expected {TRIANGLE_NOTCH} in {args.data_4g_dir}")
    train_4g = set(g for g in geos_4g if g != TRIANGLE_NOTCH)
    geos_10g = list_geos(args.data_10g_dir)
    heldout = [g for g in geos_10g if g not in train_4g]
    columns = ["model", "geometry", "n_eval", "vorticity_l2", "velocity_l2", "checkpoint"]
    if not heldout:
        note = (
            f"No held-out .pt geometries found in {args.data_10g_dir}. "
            f"4g training geometries were {sorted(train_4g)}."
        )
        raise ValueError(note)

    models = [(spec, load_model(spec, args.ckpt_dir, device)) for spec in specs]
    rows = []
    for geo in heldout:
        gd = prepare_geometry(
            args.data_10g_dir,
            geo,
            device=device,
            t_window=args.t_window,
            t_start=args.t_start,
            seed=args.seed,
        )
        for spec, (model, ckpt) in models:
            print(f"Evaluating {spec.name} on 10g held-out geometry {geo}")
            metrics = evaluate_model(model, gd, args.batch_size, include_velocity=True)
            rows.append({
                "model": spec.name,
                "geometry": geo,
                "n_eval": gd["n_eval"],
                "vorticity_l2": metrics["vorticity_l2"],
                "velocity_l2": metrics["velocity_l2"],
                "checkpoint": str(ckpt),
            })

    rows_fmt = format_rows(rows, ("vorticity_l2", "velocity_l2"))
    write_csv(args.out_dir / OUT_CSV, rows_fmt, columns)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-4g-dir", type=Path, default=DEFAULT_4G_DATA_DIR)
    parser.add_argument("--data-10g-dir", type=Path, default=DEFAULT_10G_DATA_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--t-window", type=int, default=20)
    parser.add_argument("--t-start", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models",
        default="SepFNO,MLP_FNO,GCN_FNO,GraphSAGE_FNO,MeshGraphNet",
        help="Comma-separated model names to evaluate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    requested = {name.strip() for name in args.models.split(",") if name.strip()}
    specs = [spec for spec in model_specs() if spec.name in requested]
    missing = requested - {spec.name for spec in specs}
    if missing:
        raise ValueError(f"Unknown model(s): {sorted(missing)}")

    run_heldout_table(args, specs, device)


if __name__ == "__main__":
    main()

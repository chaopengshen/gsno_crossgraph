#!/usr/bin/env python3
"""Measure one-epoch Yangtze D50 training timing for river model variants.

Runs:
  1. original SepGFNO trainer from scripts/river/train_trunk_leaf_basin.py
  2. SepGFNO-Sequential via scripts/river/train_sequential.py
  3. GraphSAGE+GRU via scripts/river/train_graphsage_gru_basin_batched.py

The parent process launches one child process per model, captures logs, and
writes JSON/CSV summaries to ``<data-root>/new_results``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import runpy
import subprocess
import sys
import time
from datetime import datetime
from typing import Any


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
from scripts.common.paths import RIVER_ROOT, RESULTS_ROOT, RIVER_CHECKPOINT, GRAPHSAGE_CHECKPOINT

DEFAULT_DATA_ROOT = str(RIVER_ROOT)
RESULT_MARKER = "__RIVER_TIMING_RESULT_JSON__"


def _configure_local_yangtze(data_root: str) -> None:
    sys.path.insert(0, REPO_ROOT)
    from scripts.river.models.config import register_basin

    yangtze_data = os.path.join(data_root, "data_folder")
    if not os.path.exists(yangtze_data):
        yangtze_data = os.path.join(data_root, "data")
    register_basin(
        "yangtze",
        dmc_data=yangtze_data,
        dmc_out=data_root,
        gsno_data=os.path.join(data_root, "data"),
        n_nodes=50859,
        n_timesteps=1416,
    )


def _yangtze_trainable_subgraph_path(data_root: str) -> str:
    candidates = [
        os.path.join(data_root, "data", "subgraphs_combined_D50.pkl"),
        os.path.join(data_root, "data", "subgraphs_operational_D50.pkl"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def _common_sepgfno_args(tag: str, data_root: str) -> list[str]:
    return [
        "--basin", "yangtze",
        "--d-max", "50",
        "--epochs", "1",
        "--subgraph-pkl", _yangtze_trainable_subgraph_path(data_root),
        "--hidden-dim", "64",
        "--n-regimes", "5",
        "--smooth-w", "25",
        "--trunk-repeat", "5",
        "--t0", "200",
        "--tw", "1200",
        "--tag", tag,
    ]


def _graphsage_args(data_root: str, results_dir: str, run_name: str) -> list[str]:
    return [
        "--basin", "yangtze",
        "--d-max", "50",
        "--epochs", "1",
        "--lr", "5e-4",
        "--t0", "200",
        "--tw", "1200",
        "--hidden-dim", "64",
        "--gnn-layers", "1",
        "--n-regimes", "5",
        "--trunk-repeat", "5",
        "--loss-transform", "log",
        "--eval-every", "1",
        "--eval-start-epoch", "1",
        "--leaf-batch-max-nodes", "4096",
        "--leaf-batch-max-graphs", "32",
        "--medium-batch-max-graphs", "8",
        "--trunk-batch-max-nodes", "4096",
        "--q-logit-cap", "20",
        "--q-max", "1000000",
        "--skip-nonfinite",
        "--data-root", data_root,
        "--results-dir", results_dir,
        "--run-name", run_name,
    ]


def _child_run(args: argparse.Namespace) -> None:
    _configure_local_yangtze(args.data_root)

    if args.model == "sepgfno":
        script = os.path.join(REPO_ROOT, "scripts", "river", "train_trunk_leaf_basin.py")
        trainer_args = _common_sepgfno_args(args.run_tag, args.data_root)
        launch_reference = "scripts/river/train.sh"
    elif args.model == "sepgfno_sequential":
        script = os.path.join(REPO_ROOT, "scripts", "river", "train_trunk_leaf_basin.py")
        trainer_args = _common_sepgfno_args(args.run_tag, args.data_root) + ["--temporal-solver", "sequential"]
        launch_reference = "scripts/river/train_trunk_leaf_basin.py --temporal-solver sequential"
    elif args.model == "graphsage_gru":
        script = os.path.join(REPO_ROOT, "scripts", "river", "train_graphsage_gru_basin_batched.py")
        trainer_args = _graphsage_args(args.data_root, args.model_results_dir, args.run_tag)
        launch_reference = "scripts/river/train_graphsage.sh"
    else:
        raise ValueError(args.model)

    if args.model != "graphsage_gru":
        trainer_args += ["--results-dir", args.model_results_dir]
    sys.argv = [script, *trainer_args]
    t0 = time.perf_counter()
    ns = runpy.run_path(script, run_name="__main__")
    process_wall_seconds = time.perf_counter() - t0

    peak_cuda_allocated_gb = None
    peak_cuda_reserved_gb = None
    cuda_device_name = None
    try:
        import torch

        if torch.cuda.is_available():
            peak_cuda_allocated_gb = torch.cuda.max_memory_allocated() / 1e9
            peak_cuda_reserved_gb = torch.cuda.max_memory_reserved() / 1e9
            cuda_device_name = torch.cuda.get_device_name()
    except Exception:
        pass

    train_sg = ns.get("train_sg") or []
    train_leaf = ns.get("train_leaf") or []
    test_leaf = ns.get("test_leaf") or []
    trunk_prebuilt = ns.get("trunk_prebuilt") or []
    static_work_items = ns.get("static_train_work_items")
    if static_work_items is None:
        work_items = ns.get("work_items") or []
    else:
        work_items = static_work_items

    result = {
        "model": args.model,
        "launch_reference": launch_reference,
        "script": os.path.relpath(script, REPO_ROOT),
        "trainer_args": trainer_args,
        "data_root": args.data_root,
        "process_wall_seconds_child": process_wall_seconds,
        "peak_cuda_allocated_gb": peak_cuda_allocated_gb,
        "peak_cuda_reserved_gb": peak_cuda_reserved_gb,
        "cuda_device_name": cuda_device_name,
        "parameter_count": int(ns.get("n_params", 0) or 0),
        "train_graphs": len(train_sg),
        "train_leaf_graphs": len(train_leaf),
        "test_leaf_graphs": len(test_leaf),
        "trunk_graphs": len(trunk_prebuilt),
        "total_train_reaches": int(sum(int(s.get("m", 0)) for s in train_sg)),
        "total_train_timesteps": int(sum(int(s.get("m", 0)) * int(s.get("qp").shape[1]) for s in train_sg if s.get("qp") is not None)),
        "train_work_items": len(work_items),
        "train_batches": len(work_items),
        "category_counts": _category_counts(train_sg),
    }
    print(f"{RESULT_MARKER}{json.dumps(result, sort_keys=True)}", flush=True)


def _category_counts(graphs: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sg in graphs:
        cat = str(sg.get("category", "unknown"))
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def _parse_epoch_train_seconds(output: str) -> float | None:
    matches = re.findall(r"\bep\s*1\b[^\n]*\((\d+(?:\.\d+)?)s\)", output)
    if matches:
        return float(matches[0])
    matches = re.findall(r"\bEp\s*1\b[^\n]*\((\d+(?:\.\d+)?)s\)", output)
    if matches:
        return float(matches[0])
    return None


def _parse_log_memory_gb(output: str) -> float | None:
    vals = [float(x) for x in re.findall(r"\bmem=(\d+(?:\.\d+)?)GB", output)]
    return max(vals) if vals else None


def _run_one_model(model: str, args: argparse.Namespace, run_id: str) -> dict[str, Any]:
    model_results_dir = os.path.join(args.results_dir, "one_epoch_timing", model)
    os.makedirs(model_results_dir, exist_ok=True)
    run_tag = f"timing_{run_id}_{model}"
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--_child",
        "--model", model,
        "--data-root", args.data_root,
        "--results-dir", args.results_dir,
        "--model-results-dir", model_results_dir,
        "--run-tag", run_tag,
    ]
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    parent_wall_seconds = time.perf_counter() - t0
    output = proc.stdout or ""

    log_path = os.path.join(args.results_dir, f"one_epoch_timing_{run_id}_{model}.log")
    with open(log_path, "w") as f:
        f.write(output)

    marker_payload = None
    for line in reversed(output.splitlines()):
        if line.startswith(RESULT_MARKER):
            marker_payload = json.loads(line[len(RESULT_MARKER):])
            break

    result: dict[str, Any] = marker_payload or {"model": model}
    result.update(
        {
            "returncode": proc.returncode,
            "success": proc.returncode == 0 and marker_payload is not None,
            "process_wall_seconds_parent": parent_wall_seconds,
            "epoch_train_seconds_from_log": _parse_epoch_train_seconds(output),
            "peak_cuda_allocated_gb_from_log": _parse_log_memory_gb(output),
            "log_path": log_path,
            "run_tag": run_tag,
        }
    )
    if marker_payload is None:
        result["error"] = "child timing marker not found; see log_path"
    return result


def _write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    fields = [
        "model",
        "success",
        "returncode",
        "epoch_train_seconds_from_log",
        "process_wall_seconds_parent",
        "process_wall_seconds_child",
        "peak_cuda_allocated_gb",
        "peak_cuda_reserved_gb",
        "peak_cuda_allocated_gb_from_log",
        "parameter_count",
        "train_graphs",
        "train_leaf_graphs",
        "trunk_graphs",
        "test_leaf_graphs",
        "train_batches",
        "train_work_items",
        "total_train_reaches",
        "total_train_timesteps",
        "cuda_device_name",
        "log_path",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _parent_run(args: argparse.Namespace) -> None:
    os.makedirs(args.results_dir, exist_ok=True)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    models = args.models or ["sepgfno", "sepgfno_sequential", "graphsage_gru"]

    rows = []
    for model in models:
        print(f"\n=== Timing {model} ===", flush=True)
        result = _run_one_model(model, args, run_id)
        rows.append(result)
        print(
            f"{model}: success={result['success']} "
            f"epoch_train_s={result.get('epoch_train_seconds_from_log')} "
            f"wall_s={result.get('process_wall_seconds_parent'):.1f} "
            f"peak_cuda_gb={result.get('peak_cuda_allocated_gb')}",
            flush=True,
        )

    payload = {
        "run_id": run_id,
        "data_root": args.data_root,
        "results_dir": args.results_dir,
        "models": models,
        "results": rows,
    }
    json_path = os.path.join(args.results_dir, f"one_epoch_training_timing_{run_id}.json")
    csv_path = os.path.join(args.results_dir, f"one_epoch_training_timing_{run_id}.csv")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    _write_csv(csv_path, rows)
    print(f"\nSaved {json_path}")
    print(f"Saved {csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--models", nargs="+", choices=["sepgfno", "sepgfno_sequential", "graphsage_gru"], default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", choices=["sepgfno", "sepgfno_sequential", "graphsage_gru"], default=None, help=argparse.SUPPRESS)
    parser.add_argument("--model-results-dir", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--run-tag", type=str, default="timing", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.results_dir is None:
        args.results_dir = str(RESULTS_ROOT / "river/timing")
    if args._child and (args.model is None or args.model_results_dir is None):
        parser.error("--_child requires --model and --model-results-dir")
    return args


def main() -> None:
    args = parse_args()
    if args._child:
        _child_run(args)
    else:
        _parent_run(args)


if __name__ == "__main__":
    main()

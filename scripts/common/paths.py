"""Shared filesystem defaults; environment overrides are read at process start."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("CROSSGRAPH_DATA_ROOT", REPO_ROOT / "deliver_data"))
RIVER_ROOT = Path(os.environ.get("RIVER_DATA_ROOT", DATA_ROOT / "river"))
PDE_ROOT = Path(os.environ.get("PDE_DATA_ROOT", DATA_ROOT / "pde"))
ARTIFACT_ROOT = Path(os.environ.get("CROSSGRAPH_ARTIFACT_ROOT", DATA_ROOT / "artifacts"))
RESULTS_ROOT = Path(os.environ.get("CROSSGRAPH_RESULTS_ROOT", DATA_ROOT / "results"))
FLOWLINE_ROOT = Path(os.environ.get("MERIT_FLOWLINE_ROOT", DATA_ROOT / "maps/flowline"))
RIVER_CHECKPOINT = Path(os.environ.get("RIVER_CHECKPOINT", ARTIFACT_ROOT / "river/model_trunk_leaf_k5_hybrid_best.pt"))
GRAPHSAGE_CHECKPOINT = Path(os.environ.get("GRAPHSAGE_CHECKPOINT", ARTIFACT_ROOT / "river/graphsage_gru_batched_yangtze_d50_ep150.pt"))
PDE_CHECKPOINTS = Path(os.environ.get("PDE_CKPT_DIR", ARTIFACT_ROOT / "pde/four_geometry"))

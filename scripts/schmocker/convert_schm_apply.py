"""Convert Schmocker .npy → SepFNO .pt using EXISTING norm_stats.json.

For zero-shot evaluation where we want to apply the training-set normalization
to a new geometry family (e.g. cylinder_stretch with stats from standard_cylinder).

Usage:
    python convert_schm_apply.py <task_root> <out_root> <stats_json>
"""
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import glob
import json
import os
import sys

import numpy as np
import torch

src_root = sys.argv[1]
out_root = sys.argv[2]
stats_path = sys.argv[3]

with open(stats_path) as f:
    stats = json.load(f)
mean = float(stats["mean"])
std = float(stats["std"])
chan = int(stats.get("channel", 0))
print(f"using mean={mean:.6f} std={std:.6f} chan={chan} from {stats_path}", flush=True)

os.makedirs(out_root, exist_ok=True)
# Re-save the same stats so eval script can find them.
with open(os.path.join(out_root, "norm_stats.json"), "w") as f:
    json.dump(stats, f)

all_dirs = sorted(glob.glob(os.path.join(src_root, "task_*")),
                  key=lambda p: int(os.path.basename(p).split("_")[1]))
done = [(d, int(os.path.basename(d).split("_")[1])) for d in all_dirs
        if os.path.isfile(os.path.join(d, "simdata_rest.npy"))]
print(f"found {len(done)} tasks", flush=True)

for d, idx in done:
    out_pt = os.path.join(out_root, f"nse_task_{idx}.pt")
    sim = np.load(os.path.join(d, "simdata_rest.npy"), allow_pickle=True)[0]
    v = sim["velocity"][:, :, chan]            # (T, N)
    cells = sim["cells"]                       # (T, M, 3)
    mesh_pos = sim["mesh_pos"]                 # (T, N, 2)
    omega = ((torch.from_numpy(v).float() - mean) / std).permute(1, 0).unsqueeze(0)
    vertices = torch.from_numpy(mesh_pos[0]).float()
    triangles = torch.from_numpy(cells[0]).long()
    pos = vertices.unsqueeze(0)
    meta = {"geometry": f"task_{idx}", "n_sample": 1,
            "n_nodes": int(omega.shape[1]),
            "n_timesteps": int(omega.shape[2]),
            "global_mean": mean, "global_std": std,
            "channel": ["vx", "vy"][chan], "is_train": False,
            "applied_stats_from": stats_path}
    torch.save({"pos": pos, "omega_history": omega, "vertices": vertices,
                "triangles": triangles, "metadata": meta}, out_pt)
    if idx % 20 == 0:
        print(f"  wrote {out_pt}", flush=True)
print(f"CONV_APPLY_OK {len(done)} files written")

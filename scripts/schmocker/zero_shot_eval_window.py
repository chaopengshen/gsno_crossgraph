#!/usr/bin/env python3
"""Single-window zero-shot eval: one T_w-step forward prediction per task.

Input  = omega[:, :, T_start : T_start+T_w]
Target = omega[:, :, T_start+T_w : T_start+2*T_w]
Per-task RMSE on raw m/s after denormalization.
"""
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import argparse, json, math, os, sys, time
import torch

PDE_REPO = str(_REPO / "scripts/pde/expanded")
sys.path.insert(0, PDE_REPO)

# Reuse the (working) machinery from the v1 script.
sys.path.insert(0, str(_REPO / "scripts/schmocker"))
from scripts.schmocker.zero_shot_eval import (  # noqa: E402
    build_task_geom, build_sepfno_from_state, build_transolver_from_state,
    sepfno_forward, transolver_forward,
)
from scripts.pde.expanded.pde_fno_model import load_nse_data  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--task-min", type=int, default=0)
    ap.add_argument("--task-max", type=int, default=440)
    ap.add_argument("--T-start", type=int, default=20)
    ap.add_argument("--T-w", type=int, default=20)
    ap.add_argument("--model-class", choices=["SepFNO", "Transolver"], default="SepFNO")
    ap.add_argument("--no-position", action="store_true", default=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    _Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    with open(os.path.join(args.data_dir, "norm_stats.json")) as f:
        stats = json.load(f)
    mean = float(stats["mean"]); std = float(stats["std"])
    print(f"[stats] mean={mean:.6f} std={std:.6f}", flush=True)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if args.model_class == "SepFNO":
        model, info = build_sepfno_from_state(state); fwd = sepfno_forward
    else:
        model, info = build_transolver_from_state(state); fwd = transolver_forward
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    print(f"[model] {args.model_class} info={info} "
          f"params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    T_w = info["T_w"] if args.model_class == "Transolver" else args.T_w
    T_start = args.T_start

    per_task = {}
    t0_all = time.time()
    for idx in range(args.task_min, args.task_max):
        path = os.path.join(args.data_dir, f"nse_task_{idx}.pt")
        if not os.path.isfile(path):
            continue
        t0 = time.time()
        data = load_nse_data(path)
        omega = data["omega"].to(device)        # (1, N, T) normalized
        if omega.isnan().any():
            print(f"  [skip] task_{idx}: NaN", flush=True); continue
        T = int(omega.shape[2])
        if T < T_start + 2 * T_w:
            print(f"  [skip] task_{idx}: T={T} too short", flush=True); continue
        geom = build_task_geom(data, device, no_position=args.no_position)

        oi = omega[:, :, T_start : T_start + T_w]               # (1, N, T_w)
        yt = omega[:, :, T_start + T_w : T_start + 2 * T_w]     # (1, N, T_w)
        pred = fwd(model, geom, oi)                             # (1, N, T_w)

        pred_raw = pred * std + mean
        targ_raw = yt * std + mean
        rmse = math.sqrt(float(((pred_raw - targ_raw) ** 2).mean().item()))

        # Sanity diagnostics (cheap, useful for understanding bimodality).
        in_std_raw = float((oi * std + mean).std().item())
        targ_std_raw = float(targ_raw.std().item())
        pred_std_raw = float(pred_raw.std().item())

        per_task[idx] = dict(rmse=rmse, N=int(omega.shape[1]), T=T,
                             in_std=in_std_raw, targ_std=targ_std_raw,
                             pred_std=pred_std_raw)
        print(f"  [task {idx}] N={omega.shape[1]:5d} T={T} "
              f"rmse_x1e3={rmse*1e3:8.3f}  in_std={in_std_raw:.3f} "
              f"targ_std={targ_std_raw:.3f} pred_std={pred_std_raw:.3f} "
              f"({time.time()-t0:.1f}s)", flush=True)
        del geom, omega, data, pred
        torch.cuda.empty_cache()

    rmses = sorted(v["rmse"] for v in per_task.values())
    n = len(rmses)
    if n == 0:
        print("NO TASKS EVALUATED"); return
    mean_r = sum(rmses) / n
    med_r = rmses[n // 2]
    summary = {
        "ckpt": args.ckpt, "data_dir": args.data_dir,
        "model_class": args.model_class, "T_start": T_start, "T_w": T_w,
        "task_range": [args.task_min, args.task_max], "n_tasks": n,
        "vel_window_rmse_mean": mean_r,
        "vel_window_rmse_median": med_r,
        "vel_window_rmse_mean_x1e3": mean_r * 1e3,
        "vel_window_rmse_median_x1e3": med_r * 1e3,
        "p25_x1e3": rmses[n // 4] * 1e3,
        "p75_x1e3": rmses[3 * n // 4] * 1e3,
        "min_x1e3": rmses[0] * 1e3,
        "max_x1e3": rmses[-1] * 1e3,
        "mean": mean, "std": std, "model_info": info,
        "per_task": {str(k): v for k, v in per_task.items()},
        "elapsed_sec": time.time() - t0_all,
    }
    print("=" * 70)
    print(f"FINAL  {args.model_class}  on {args.data_dir}  n={n}")
    print(f"  vel window RMSE  mean   (x1e-3) = {mean_r*1e3:.3f}")
    print(f"  vel window RMSE  median (x1e-3) = {med_r*1e3:.3f}")
    print(f"  min={rmses[0]*1e3:.3f}  p25={rmses[n//4]*1e3:.3f}  "
          f"p75={rmses[3*n//4]*1e3:.3f}  max={rmses[-1]*1e3:.3f}")
    print("=" * 70)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()

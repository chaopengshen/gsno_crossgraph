#!/usr/bin/env python3
"""Single-window 20-step zero-shot eval for SepFNO/Transolver.

For each task, takes input window omega[T_start:T_start+T_w], predicts next T_w
steps, denormalizes, computes RMSE in raw m/s. Aggregates across tasks.

Compare to MGN's 20-step rollout RMSE (run via main.py --eval --num_inf_time_steps 21).
"""
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import argparse, json, os, sys, time, math
import numpy as np
import torch

PDE = str(_REPO / "scripts/pde/expanded")
SCRIPTS = str(_REPO / "scripts/schmocker")
sys.path.insert(0, PDE)
sys.path.insert(0, SCRIPTS)

from scripts.schmocker.zero_shot_eval import (
    build_task_geom, build_sepfno_from_state, build_transolver_from_state,
    sepfno_forward, transolver_forward,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--task-min', type=int, default=0)
    ap.add_argument('--task-max', type=int, default=40)
    ap.add_argument('--t-start', type=int, default=20)
    ap.add_argument('--t-window', type=int, default=20)
    ap.add_argument('--model-class', choices=['SepFNO', 'Transolver'], default='SepFNO')
    ap.add_argument('--use-position', action='store_true', help='for normpos ckpt: include (x,y) in node features')
    ap.add_argument('--per-window-norm', action='store_true', help='match PWN training: normalize input window by its own mu/sig')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    _Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # norm stats
    with open(os.path.join(args.data_dir, 'norm_stats.json')) as f:
        ns = json.load(f)
    mean, std = float(ns['mean']), float(ns['std'])
    print(f'mean={mean:.4f}  std={std:.4f}', flush=True)

    # ckpt
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    if args.model_class == 'SepFNO':
        model, _info = build_sepfno_from_state(state); model = model.to(device)
        fwd = sepfno_forward
    else:
        model, _info = build_transolver_from_state(state); model = model.to(device)
        fwd = transolver_forward
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f'loaded {args.model_class} from {args.ckpt}', flush=True)

    sse_total, n_total = 0.0, 0
    per_task = {}

    with torch.no_grad():
        for idx in range(args.task_min, args.task_max):
            pt = os.path.join(args.data_dir, f'nse_task_{idx}.pt')
            if not os.path.isfile(pt):
                continue
            t0 = time.time()
            data = torch.load(pt, map_location='cpu', weights_only=False)
            omega = data['omega_history'].to(device)  # (1, N, T) z-scored
            T = omega.shape[2]
            ts, tw = args.t_start, args.t_window
            if T < ts + 2 * tw:
                continue
            geom = build_task_geom(data, device, no_position=not args.use_position)

            inp = omega[:, :, ts:ts+tw]              # (1, N, T_w)
            tgt = omega[:, :, ts+tw:ts+2*tw]         # (1, N, T_w)
            if args.per_window_norm:
                mu = inp.mean(dim=(1,2), keepdim=True)
                sig = inp.std(dim=(1,2), keepdim=True).clamp_min(1e-6)
                inp_n = (inp - mu) / sig
                pred_n = fwd(model, geom, inp_n)
                pred = pred_n * sig + mu  # back to z-scored space (matches training)
            else:
                pred = fwd(model, geom, inp)             # (1, N, T_w)

            pred_raw = pred * std + mean
            tgt_raw = tgt * std + mean
            sse = float(((pred_raw - tgt_raw) ** 2).sum().item())
            cnt = int(tgt_raw.numel())
            rmse = math.sqrt(sse / cnt)
            per_task[idx] = rmse
            sse_total += sse
            n_total += cnt
            print(f'  task_{idx:3d}: RMSE={rmse:.6f} m/s  ({rmse*1e3:.2f} x1e-3)  ({time.time()-t0:.1f}s)', flush=True)

    rmse_agg = math.sqrt(sse_total / max(n_total, 1))
    print(f'\n=== {args.model_class} 20-step single-window RMSE on vx ===')
    print(f'aggregate: {rmse_agg:.6f} m/s = {rmse_agg*1e3:.3f} x 1e-3')
    rmses = sorted(per_task.values())
    if rmses:
        med = rmses[len(rmses)//2]
        print(f'median:    {med:.6f} m/s = {med*1e3:.3f} x 1e-3')
        print(f'min:       {min(rmses)*1e3:.3f} x 1e-3')
        print(f'max:       {max(rmses)*1e3:.3f} x 1e-3')
        print(f'n_tasks:   {len(rmses)}')

    out = dict(model=args.model_class, ckpt=args.ckpt,
               vel_20step_rmse_agg=rmse_agg,
               vel_20step_rmse_agg_x1e3=rmse_agg*1e3,
               n_tasks=len(per_task), per_task=per_task,
               t_start=args.t_start, t_window=args.t_window,
               data_dir=args.data_dir, mean=mean, std=std)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()

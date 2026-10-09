#!/usr/bin/env python3
"""Zero-shot evaluation: SepFNO / Transolver on Schmocker cylinder-flow tasks.

Produces vel 1-step / 50-step / all-step RMSE on raw vx (m/s) x 1e-3, comparable
to Schmocker et al. 2024 (arXiv:2408.06101) Tables 3-7.

Usage:
  python zero_shot_eval.py \
      --ckpt   /.../ckpts_sepfno_v3_nopos/SepFNO_ep15.pt \
      --data-dir /.../Schmocker_std_global \
      --task-min 400 --task-max 440 \
      --rollout-steps 50 \
      --model-class SepFNO \
      --out  /.../results_std.json
"""
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

PDE_REPO = str(_REPO / "scripts/pde/expanded")
sys.path.insert(0, PDE_REPO)

# IMPORTANT: import SepFNO from the AMP/MoE-capable module so MoE expert weights
# are not silently dropped when loading MoE checkpoints. Other helpers (graph
# builders, data loader) are still pulled from the original module since they're
# unchanged and have no MoE dependence.
from scripts.pde.expanded.pde_fno_model_amp import SepFNO
from scripts.pde.expanded.pde_fno_model import (
    build_adjacency,
    build_derivative_operators,
    compute_boundary_features,
    load_nse_data,
)
from scripts.pde.expanded.transolver_baseline import Transolver  # noqa: E402


# ---------------------------------------------------------------------------
# Per-task graph + derivative-op construction (mirrors pde_fno_model.main()).
# ---------------------------------------------------------------------------

def build_task_geom(data, device, no_position=True, no_nodefeat=False):
    """Returns dict with everything SepFNO.forward needs."""
    verts = data["vertices"]
    tris = data["triangles"]
    n_nodes = verts.shape[0]

    A = build_adjacency(tris, n_nodes).to(device)
    bf = compute_boundary_features(verts, tris, n_nodes)
    if no_nodefeat:
        nf = torch.zeros(n_nodes, 0, device=device)
    elif no_position:
        nf = bf.to(device)
    else:
        nf = torch.cat([verts, bf], dim=1).to(device)

    Wx, Wy, Lap = build_derivative_operators(verts)
    deriv_ops = (Wx.to(device), Wy.to(device), Lap.to(device))

    # Boundary mask (matches main()).
    from collections import defaultdict
    ec = defaultdict(int)
    for tri in tris.numpy():
        for i in range(3):
            e = tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))
            ec[e] += 1
    bn = set(idx for e, c in ec.items() if c == 1 for idx in e)
    bmask = torch.zeros(n_nodes, dtype=torch.bool, device=device)
    bmask[list(bn)] = True
    imask = ~bmask

    Lap_cpu = Lap.cpu()
    L_ii = Lap_cpu[imask.cpu()][:, imask.cpu()].to(device)

    # Cheap deriv stats (model is already trained; need a value to pass in).
    deriv_stats = (1.0, 1.0, 1.0)

    return {
        "node_feat": nf.unsqueeze(0),  # (1, N, n_feat)
        "A": A,
        "deriv_ops": deriv_ops,
        "deriv_stats": deriv_stats,
        "boundary_mask": bmask,
        "interior_mask": imask,
        "L_ii": L_ii,
        "n_nodes": n_nodes,
    }


# ---------------------------------------------------------------------------
# Model construction from ckpt.
# ---------------------------------------------------------------------------

def build_sepfno_from_state(state):
    lift_w = state["lift.weight"]              # (hidden, n_node_feat + n_extra)
    hidden = int(lift_w.shape[0])
    n_in = int(lift_w.shape[1])
    n_layers = len({int(k.split(".")[1]) for k in state if k.startswith("spectral_convs.")})
    spat0 = state["spatial_blocks.0.0.weight"]  # (hidden, (K+1)*hidden) if cheb
    spat_in_per_branch = int(spat0.shape[1])
    cheb_order = spat_in_per_branch // hidden - 1
    use_layernorm = "layer_norms.0.weight" in state
    # n_extra: with no_global_channel, n_extra = 1; otherwise depends on n_global_channels.
    use_global_channel = any(k.startswith("global_channel.") for k in state)
    if use_global_channel:
        # Try to infer n_global_channels from MLP dims.
        gc_w = state.get("global_channel.mlp.0.weight")  # (?, 1+n_node_feat)
        # n_extra = 1 + 3 + 3*n_global_channels; reverse from (n_in - n_node_feat).
        n_node_feat = gc_w.shape[1] - 1 if gc_w is not None else 6
        n_extra = n_in - n_node_feat
        n_global_channels = (n_extra - 1 - 3) // 3
    else:
        n_extra = 1
        n_node_feat = n_in - n_extra
        n_global_channels = 2

    # Infer MoE expert count from state keys: spectral_convs.<layer>.experts.<idx>.*
    moe_experts = 0
    for k in state:
        if ".experts." in k and k.startswith("spectral_convs."):
            try:
                idx = int(k.split(".experts.")[1].split(".")[0])
                moe_experts = max(moe_experts, idx + 1)
            except (ValueError, IndexError):
                continue

    model = SepFNO(
        n_node_feat=n_node_feat,
        hidden=hidden,
        n_fno_layers=n_layers,
        n_spatial_iters=2,            # ignored when cheb_order > 0
        dropout=0.0,
        n_global_channels=n_global_channels,
        use_global_channel=use_global_channel,
        cheb_order=cheb_order,
        use_layernorm=use_layernorm,
        spat_bottleneck=0,
        freq_dropout=0.0,
        stoch_depth=0.0,
        hidden_dropout=0.0,
        ln_init_scale=1.0,
        film_conditioning=False,
        moe_experts=moe_experts,
        moe_balance_weight=0.0,        # eval doesn't optimize aux loss
    )
    info = dict(hidden=hidden, n_layers=n_layers, n_node_feat=n_node_feat,
                cheb_order=cheb_order, use_layernorm=use_layernorm,
                use_global_channel=use_global_channel, n_extra=n_extra,
                moe_experts=moe_experts)
    return model, info


def build_transolver_from_state(state):
    prep_w = state["preprocess.linear_pre.0.weight"]  # (hidden*2, in_dim)
    n_hidden = int(prep_w.shape[0]) // 2
    in_dim = int(prep_w.shape[1])
    n_layers = len({int(k.split(".")[1]) for k in state if k.startswith("blocks.")})
    out_dim = int(state[f"blocks.{n_layers - 1}.mlp2.weight"].shape[0])
    model = Transolver(in_dim=in_dim, out_dim=out_dim, n_hidden=n_hidden,
                       n_layers=n_layers, n_head=8, slice_num=32,
                       mlp_ratio=2, dropout=0.0)
    info = dict(in_dim=in_dim, out_dim=out_dim, n_hidden=n_hidden,
                n_layers=n_layers, T_w=out_dim, n_node_feat=in_dim - out_dim)
    return model, info


# ---------------------------------------------------------------------------
# Forward wrappers (single window: takes T_w-step input, returns T_w-step pred).
# ---------------------------------------------------------------------------

def sepfno_forward(model, geom, omega_in):
    nf = geom["node_feat"]
    return model(
        node_feat=nf,
        omega_seq=omega_in,
        A=geom["A"],
        deriv_ops=geom["deriv_ops"],
        deriv_stats=geom["deriv_stats"],
        boundary_mask=geom["boundary_mask"],
        L_ii=geom["L_ii"],
        interior_mask=geom["interior_mask"],
    )


def transolver_forward(model, geom, omega_in):
    nf = geom["node_feat"]                # (1, N, n_feat)
    x = torch.cat([nf, omega_in], dim=-1)  # (1, N, n_feat+T_w)
    return model(x)                        # (1, N, T_w)


# ---------------------------------------------------------------------------
# Metrics over one task.
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_task(model, fwd, geom, omega_norm, T_w, mean, std,
              rollout_steps=50, do_allstep=True, max_1step_starts=None):
    """omega_norm: (1, N, T) normalized vx tensor on device.

    Returns dict of (sum_sq_err, count) per metric (on raw m/s scale).
    """
    device = omega_norm.device
    _, N, T = omega_norm.shape

    # ---------- 1-step teacher-forced ----------
    sse_1, cnt_1 = 0.0, 0
    starts = list(range(T_w - 1, T - 1))
    if max_1step_starts is not None:
        # Subsample evenly to bound cost.
        if len(starts) > max_1step_starts:
            stride = max(1, len(starts) // max_1step_starts)
            starts = starts[::stride]
    for t in starts:
        oi = omega_norm[:, :, t - T_w + 1: t + 1]            # (1, N, T_w)
        pred = fwd(model, geom, oi)                          # (1, N, T_w)
        # First predicted step => corresponds to true[t+1] (since input ends at t).
        p1 = pred[:, :, 0] * std + mean
        y1 = omega_norm[:, :, t + 1] * std + mean
        diff = (p1 - y1)
        sse_1 += float((diff * diff).sum().item())
        cnt_1 += diff.numel()

    # ---------- 50-step rollout ----------
    sse_R, cnt_R = 0.0, 0
    target_R = rollout_steps
    if target_R > 0:
        sse_R, cnt_R = _rollout_metric(
            model, fwd, geom, omega_norm, T_w, mean, std, target_R)

    # ---------- all-step rollout ----------
    sse_A, cnt_A = 0.0, 0
    if do_allstep:
        target_A = T - T_w
        sse_A, cnt_A = _rollout_metric(
            model, fwd, geom, omega_norm, T_w, mean, std, target_A)

    return {
        "sse_1": sse_1, "cnt_1": cnt_1,
        "sse_R": sse_R, "cnt_R": cnt_R,
        "sse_A": sse_A, "cnt_A": cnt_A,
    }


@torch.no_grad()
def _rollout_metric(model, fwd, geom, omega_norm, T_w, mean, std, target_steps):
    """Autoregressive rollout: starting from omega[:, :, :T_w], predict next
    target_steps and compare to omega[:, :, T_w:T_w+target_steps]."""
    device = omega_norm.device
    _, N, T = omega_norm.shape
    target_steps = min(target_steps, T - T_w)
    if target_steps <= 0:
        return 0.0, 0

    cur = omega_norm[:, :, :T_w].clone()  # (1, N, T_w)
    preds = []
    produced = 0
    while produced < target_steps:
        out = fwd(model, geom, cur)       # (1, N, T_w)
        take = min(T_w, target_steps - produced)
        preds.append(out[:, :, :take])
        produced += take
        # New input window: shift in the last T_w predicted steps.
        # (Use the full T_w prediction even if we only took `take` for metric.)
        cur = out
    pred_all = torch.cat(preds, dim=2)                       # (1, N, target_steps)
    true_all = omega_norm[:, :, T_w:T_w + target_steps]      # (1, N, target_steps)
    pred_raw = pred_all * std + mean
    true_raw = true_all * std + mean
    diff = pred_raw - true_raw
    return float((diff * diff).sum().item()), int(diff.numel())


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--task-min", type=int, default=400)
    ap.add_argument("--task-max", type=int, default=440)
    ap.add_argument("--rollout-steps", type=int, default=50,
                    help="-1 means skip 50-step (only do allstep)")
    ap.add_argument("--no-allstep", action="store_true")
    ap.add_argument("--model-class", choices=["SepFNO", "Transolver"], default="SepFNO")
    ap.add_argument("--no-position", action="store_true", default=True)
    ap.add_argument("--max-1step-starts", type=int, default=None,
                    help="If set, subsample starts for the teacher-forced 1-step metric.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    _Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    # ---- norm stats ----
    with open(os.path.join(args.data_dir, "norm_stats.json")) as f:
        stats = json.load(f)
    mean = float(stats["mean"])
    std = float(stats["std"])
    print(f"[stats] mean={mean:.6f} std={std:.6f} chan={stats.get('channel')} "
          f"train_max={stats.get('train_max')}", flush=True)

    # ---- ckpt ----
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    if args.model_class == "SepFNO":
        model, info = build_sepfno_from_state(state)
        fwd = sepfno_forward
    else:
        model, info = build_transolver_from_state(state)
        fwd = transolver_forward
    print(f"[model] {args.model_class} info={info}", flush=True)

    missing, unexpected = model.load_state_dict(state, strict=False)
    # Filter out LoRA params: they are per-task adapters, registered lazily during
    # training, and absent from a freshly built eval model. They never affect the
    # base prediction (B init = 0). Anything else missing/unexpected is a real
    # architecture mismatch — fail loudly rather than silently use random weights
    # (this was Bug 2: MoE expert weights were silently dropped).
    real_missing = [k for k in missing if "lora_" not in k]
    real_unexpected = [k for k in unexpected if "lora_" not in k]
    if missing:
        print(f"[load] MISSING (lora filtered): {real_missing[:5]}"
              f"{'...' if len(real_missing) > 5 else ''}  "
              f"(total real={len(real_missing)}, lora={len(missing)-len(real_missing)})",
              flush=True)
    if unexpected:
        print(f"[load] UNEXPECTED (lora filtered): {real_unexpected[:5]}"
              f"{'...' if len(real_unexpected) > 5 else ''}  "
              f"(total real={len(real_unexpected)}, lora={len(unexpected)-len(real_unexpected)})",
              flush=True)
    if real_missing or real_unexpected:
        raise RuntimeError(
            f"Architecture mismatch when loading {args.ckpt}: "
            f"missing={real_missing[:10]} unexpected={real_unexpected[:10]}. "
            "If this is a MoE checkpoint, the inferred moe_experts may be wrong; "
            "if non-MoE, expert keys should be absent.")
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] params={n_params:,}", flush=True)

    # ---- T_w: SepFNO is window-agnostic; Transolver fixes T_w via out_dim. ----
    if args.model_class == "Transolver":
        T_w = info["T_w"]
    else:
        T_w = 20  # matches training script

    # ---- Iterate tasks ----
    tot = {"sse_1": 0.0, "cnt_1": 0, "sse_R": 0.0, "cnt_R": 0,
           "sse_A": 0.0, "cnt_A": 0}
    n_tasks = 0
    per_task = {}
    t0_all = time.time()
    for idx in range(args.task_min, args.task_max):
        path = os.path.join(args.data_dir, f"nse_task_{idx}.pt")
        if not os.path.isfile(path):
            continue
        t0 = time.time()
        data = load_nse_data(path)
        omega = data["omega"].to(device)            # (1, N, T)
        if omega.isnan().any():
            print(f"  [skip] task_{idx}: NaN", flush=True)
            continue
        geom = build_task_geom(data, device, no_position=args.no_position)
        rs = args.rollout_steps if args.rollout_steps > 0 else 0
        out = eval_task(
            model, fwd, geom, omega, T_w, mean, std,
            rollout_steps=rs,
            do_allstep=not args.no_allstep,
            max_1step_starts=args.max_1step_starts,
        )
        for k, v in out.items():
            tot[k] += v
        rmse_1 = math.sqrt(out["sse_1"] / max(out["cnt_1"], 1))
        rmse_R = math.sqrt(out["sse_R"] / max(out["cnt_R"], 1))
        rmse_A = math.sqrt(out["sse_A"] / max(out["cnt_A"], 1))
        per_task[idx] = dict(rmse_1=rmse_1, rmse_R=rmse_R, rmse_A=rmse_A,
                             N=geom["n_nodes"], T=int(omega.shape[2]))
        n_tasks += 1
        print(f"  [task {idx}] N={geom['n_nodes']:5d} "
              f"1step={rmse_1*1e3:7.3f}  {args.rollout_steps}step={rmse_R*1e3:7.3f}  "
              f"all={rmse_A*1e3:7.3f}  ({time.time()-t0:.1f}s)", flush=True)
        # Free per-task graph buffers.
        del geom, omega, data
        torch.cuda.empty_cache()

    rmse_1 = math.sqrt(tot["sse_1"] / max(tot["cnt_1"], 1))
    rmse_R = math.sqrt(tot["sse_R"] / max(tot["cnt_R"], 1))
    rmse_A = math.sqrt(tot["sse_A"] / max(tot["cnt_A"], 1))
    summary = {
        "ckpt": args.ckpt,
        "data_dir": args.data_dir,
        "model_class": args.model_class,
        "n_tasks": n_tasks,
        "task_range": [args.task_min, args.task_max],
        "T_w": T_w,
        "rollout_steps_target": args.rollout_steps,
        # All in m/s; multiply by 1e3 to compare to Schmocker tables.
        "vel_1step": rmse_1,
        "vel_50step": rmse_R,
        "vel_allstep": rmse_A,
        "vel_1step_x1e3": rmse_1 * 1e3,
        "vel_50step_x1e3": rmse_R * 1e3,
        "vel_allstep_x1e3": rmse_A * 1e3,
        "mean": mean, "std": std,
        "model_info": info,
        "per_task": per_task,
        "elapsed_sec": time.time() - t0_all,
    }
    print("=" * 70)
    print(f"FINAL  {args.model_class}  on {args.data_dir}  tasks={n_tasks}")
    print(f"  vel  1-step (x1e-3) = {rmse_1*1e3:.3f}")
    print(f"  vel {args.rollout_steps:>2d}-step (x1e-3) = {rmse_R*1e3:.3f}")
    print(f"  vel  all-step (x1e-3) = {rmse_A*1e3:.3f}")
    print("=" * 70)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()

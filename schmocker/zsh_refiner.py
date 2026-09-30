"""Refiner-aware eval: K-step DDPM denoising at inference time."""
import argparse, json, os, sys, time, math
import torch
PDE = '/storage/group/cxs1024/default/cxs1024/pde_crossgraph'
SCRIPTS = '/storage/group/cxs1024/default/cxs1024/schmocker_bench/scripts'
sys.path.insert(0, PDE); sys.path.insert(0, SCRIPTS)
from zero_shot_eval import build_task_geom, build_sepfno_from_state
from pde_fno_model_amp import RefinerScheduler

def refiner_predict(model, geom, omega_in, scheduler, K):
    """K-step denoising loop matching evaluate() in pde_fno_model_amp.py"""
    device = omega_in.device
    B, N, T_in = omega_in.shape
    target_noised = torch.randn(B, N, T_in, device=device)  # T_out == T_in for our model
    nf = geom['node_feat']
    for k in scheduler.timesteps:
        k_int = int(k)
        k_tensor = torch.tensor([k_int], device=device, dtype=torch.long).expand(B)
        with torch.no_grad():
            pred = model(nf, omega_in, geom['A'],
                         deriv_ops=geom['deriv_ops'], deriv_stats=geom['deriv_stats'],
                         boundary_mask=geom['boundary_mask'], L_ii=geom['L_ii'],
                         interior_mask=geom['interior_mask'],
                         vertices=getattr(model, '_vertices', None),
                         target_noised=target_noised, k_idx=k_tensor)
        target_noised = scheduler.step(pred, k_int, target_noised).prev_sample
    return target_noised

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--task-min', type=int, default=0)
    ap.add_argument('--task-max', type=int, default=440)
    ap.add_argument('--num-refinement-steps', type=int, default=3)
    ap.add_argument('--min-noise-std', type=float, default=4e-7)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with open(os.path.join(args.data_dir, 'norm_stats.json')) as f:
        ns = json.load(f)
    mean, std = float(ns['mean']), float(ns['std'])

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    model, info = build_sepfno_from_state(state)
    # If ckpt has refiner-specific keys, set them on model
    has_kembed = any(k.startswith('k_embed') for k in state)
    if has_kembed:
        # Need to instantiate with refiner_steps > 0; re-build
        from pde_fno_model_amp import SepFNO
        kwargs = dict(n_node_feat=info['n_node_feat'], hidden=info['hidden'],
                      n_fno_layers=info['n_layers'], n_spatial_iters=2, dropout=0.0,
                      n_global_channels=info.get('n_global_channels', 2),
                      use_global_channel=info.get('use_global_channel', False),
                      cheb_order=info.get('cheb_order', 6), use_layernorm=info.get('use_layernorm', True),
                      spat_bottleneck=0, freq_dropout=0.0, stoch_depth=0.0,
                      hidden_dropout=0.0, ln_init_scale=1.0, film_conditioning=False,
                      refiner_steps=args.num_refinement_steps)
        model = SepFNO(**kwargs)
    model = model.to(device)
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f'loaded ckpt; has_k_embed={has_kembed}')

    scheduler = RefinerScheduler(num_refinement_steps=args.num_refinement_steps,
                                  min_noise_std=args.min_noise_std, device=device)

    sse_total, n_total = 0.0, 0
    per_task = {}
    T_w, ts = 20, 20
    for idx in range(args.task_min, args.task_max):
        pt = os.path.join(args.data_dir, f'nse_task_{idx}.pt')
        if not os.path.isfile(pt): continue
        t0 = time.time()
        data = torch.load(pt, map_location='cpu', weights_only=False)
        omega = data['omega_history'].to(device)
        T = omega.shape[2]
        if T < ts + 2*T_w: continue
        geom = build_task_geom(data, device, no_position=False)
        inp = omega[:, :, ts:ts+T_w]
        tgt = omega[:, :, ts+T_w:ts+2*T_w]
        pred = refiner_predict(model, geom, inp, scheduler, args.num_refinement_steps)
        pred_raw = pred * std + mean
        tgt_raw = tgt * std + mean
        sse = float(((pred_raw - tgt_raw) ** 2).sum().item())
        cnt = int(tgt_raw.numel())
        rmse = math.sqrt(sse / cnt)
        per_task[idx] = rmse
        sse_total += sse; n_total += cnt
        print(f'  task_{idx:3d}: RMSE={rmse*1000:.2f} x1e-3  ({time.time()-t0:.1f}s)', flush=True)

    rmse_agg = math.sqrt(sse_total / max(n_total, 1))
    vals = sorted(per_task.values())
    n = len(vals); med = vals[n//2] if n else 0
    print(f'\n=== REFINER aggregate: {rmse_agg*1000:.2f} x1e-3, median: {med*1000:.2f} ===')
    print(f'min: {min(vals)*1000:.2f}, max: {max(vals)*1000:.2f}, n_tasks: {n}')
    out = dict(model='SepFNO_Refiner', vel_20step_rmse_agg_x1e3=rmse_agg*1000,
               n_tasks=n, per_task=per_task, K=args.num_refinement_steps)
    json.dump(out, open(args.out, 'w'), indent=2)
    print(f'wrote {args.out}')

if __name__ == '__main__':
    main()

"""Hard-gated router: choose high-flow expert if input window vx_std > threshold else low-flow."""
import argparse, json, os, sys, time, math
import torch
PDE = '/storage/group/cxs1024/default/cxs1024/pde_crossgraph'
SCRIPTS = '/storage/group/cxs1024/default/cxs1024/schmocker_bench/scripts'
sys.path.insert(0, PDE); sys.path.insert(0, SCRIPTS)
from zero_shot_eval import build_task_geom, build_sepfno_from_state, sepfno_forward

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt-high', required=True)
ap.add_argument('--ckpt-low', required=True)
ap.add_argument('--data-dir', required=True)
ap.add_argument('--task-min', type=int, default=0)
ap.add_argument('--task-max', type=int, default=440)
ap.add_argument('--threshold', type=float, default=0.3, help='vx_std threshold for routing')
ap.add_argument('--out', required=True)
args = ap.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
ns = json.load(open(os.path.join(args.data_dir, 'norm_stats.json')))
mean, std = float(ns['mean']), float(ns['std'])
print(f'mean={mean:.4f} std={std:.4f} threshold={args.threshold}', flush=True)

def load(ckpt):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    state = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    m, _ = build_sepfno_from_state(state)
    m = m.to(device); m.load_state_dict(state, strict=False); m.eval()
    return m

m_high = load(args.ckpt_high)
m_low = load(args.ckpt_low)
print('loaded both experts', flush=True)

T_w, ts = 20, 20
sse_total, n_total = 0.0, 0
per_task = {}
routes = {'high': 0, 'low': 0}

with torch.no_grad():
    for idx in range(args.task_min, args.task_max):
        pt = os.path.join(args.data_dir, f'nse_task_{idx}.pt')
        if not os.path.isfile(pt): continue
        data = torch.load(pt, map_location='cpu', weights_only=False)
        omega = data['omega_history'].to(device)
        T = omega.shape[2]
        if T < ts + 2*T_w: continue
        geom = build_task_geom(data, device)
        inp = omega[:, :, ts:ts+T_w]
        tgt = omega[:, :, ts+T_w:ts+2*T_w]
        # Compute input window's vx_std (z-scored space) for routing
        win_std = float(inp.std().item())
        chosen = m_high if win_std > args.threshold else m_low
        which = 'high' if win_std > args.threshold else 'low'
        routes[which] += 1
        pred = sepfno_forward(chosen, geom, inp)
        pred_raw = pred * std + mean
        tgt_raw = tgt * std + mean
        sse = float(((pred_raw - tgt_raw) ** 2).sum().item())
        cnt = int(tgt_raw.numel())
        rmse = math.sqrt(sse / cnt)
        per_task[idx] = rmse
        sse_total += sse; n_total += cnt
        print(f'  task_{idx:3d} (win_std={win_std:.3f}, route={which}): RMSE={rmse*1e3:.2f} x1e-3', flush=True)

rmse_agg = math.sqrt(sse_total / max(n_total, 1))
vals = sorted(per_task.values())
n = len(vals); med = vals[n//2] if n else 0
print(f'\n=== ROUTER aggregate: {rmse_agg*1e3:.2f} x1e-3, median: {med*1e3:.2f} ===')
print(f'min: {min(vals)*1e3:.2f}, max: {max(vals)*1e3:.2f}, n_tasks: {n}')
print(f'routing: {routes}')
out = dict(model='ROUTER', vel_20step_rmse_agg_x1e3=rmse_agg*1e3, n_tasks=n,
           per_task=per_task, threshold=args.threshold, routes=routes)
json.dump(out, open(args.out, 'w'), indent=2)
print(f'wrote {args.out}', flush=True)

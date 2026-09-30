import os, glob, json, torch
src = '/storage/group/cxs1024/default/cxs1024/pde_crossgraph/Schmocker_std_global'
dst = '/storage/group/cxs1024/default/cxs1024/pde_crossgraph/Schmocker_std_balanced'
os.makedirs(dst, exist_ok=True)
import shutil
shutil.copy(os.path.join(src, 'norm_stats.json'), os.path.join(dst, 'norm_stats.json'))
high, low = [], []
for p in sorted(glob.glob(os.path.join(src, 'nse_task_*.pt'))):
    d = torch.load(p, map_location='cpu', weights_only=False)
    s = float(d['omega_history'].std())
    if s > 0.4: high.append((p, s))
    elif s < 0.2: low.append((p, s))
high.sort(key=lambda x: -x[1])
low.sort(key=lambda x: x[1])
print(f'available: {len(high)} high-flow, {len(low)} low-flow')
sel = high[:20] + low[:20]
for p, s in sel:
    name = os.path.basename(p)
    dst_p = os.path.join(dst, name)
    if os.path.exists(dst_p): os.remove(dst_p)
    os.symlink(p, dst_p)
print(f'symlinked {len(sel)} tasks: 20 high + 20 low')

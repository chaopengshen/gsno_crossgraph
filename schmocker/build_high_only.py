import os, glob, torch, shutil
src = '/storage/group/cxs1024/default/cxs1024/pde_crossgraph/Schmocker_std_global'
dst = '/storage/group/cxs1024/default/cxs1024/pde_crossgraph/Schmocker_std_high'
os.makedirs(dst, exist_ok=True)
shutil.copy(os.path.join(src, 'norm_stats.json'), os.path.join(dst, 'norm_stats.json'))
high = []
for p in sorted(glob.glob(os.path.join(src, 'nse_task_*.pt'))):
    d = torch.load(p, map_location='cpu', weights_only=False)
    if float(d['omega_history'].std()) > 0.4:
        high.append(p)
high.sort()
sel = high[:20]
for p in sel:
    name = os.path.basename(p)
    dst_p = os.path.join(dst, name)
    if os.path.exists(dst_p): os.remove(dst_p)
    os.symlink(p, dst_p)
print(f'symlinked {len(sel)} high-flow tasks')

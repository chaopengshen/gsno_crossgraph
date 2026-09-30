#!/usr/bin/env python
"""
Cross-graph training with real dMC target.
Train on multiple river subgraphs, test on held-out subgraphs.

Proven on single graph (R²=0.997). Now test cross-graph generalization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp
import pickle, sys, time, random
from collections import deque

torch.manual_seed(42); np.random.seed(42); random.seed(42)

print("=" * 60)
print("Cross-graph training with real dMC target")
print("=" * 60)
sys.stdout.flush()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

DMC_DATA  = "/storage/group/cxs1024/default/pde_crossgraph/river_data/data/dmc/data_folder"
GSNO_DATA = "/storage/group/cxs1024/default/pde_crossgraph/river_data/river_GSNO/data"

# ── Settings ─────────────────────────────────────────────────────────────────
N_FEAT     = 11
T          = 200
TRAIN_END  = 700
TEST_START = 800
N_EPOCHS   = 300
HIDDEN_DIM = 64
LR         = 1e-3
MAX_TRAIN  = 100
MAX_TEST   = 50

# ── Load data ────────────────────────────────────────────────────────────────
print("\nLoading data...")
sa  = torch.load(f"{DMC_DATA}/spatial_attributes.pt", map_location='cpu').float()
n_m = torch.from_numpy(np.load(f"{DMC_DATA}/n_manning.npy").astype('f'))
qsp = torch.from_numpy(np.load(f"{DMC_DATA}/q_spatial.npy").astype('f'))
psp = torch.from_numpy(np.load(f"{DMC_DATA}/p_spatial.npy").astype('f'))
sf  = np.load(f"{DMC_DATA}/streamflow.npy")
tm  = sp.load_npz(f"{DMC_DATA}/transfer_matrix_sparse.npz")
qp_full = (sf @ tm).astype('f')        # (1416, 50859)
del sf
uparea = torch.exp(sa[:, 6])

conn_data = np.load(f"{GSNO_DATA}/connectivity_edges.npz")
edges_all = list(zip(conn_data['indices'][0].tolist(),
                     conn_data['indices'][1].tolist()))

with open(f"{GSNO_DATA}/subgraphs_1000.pkl", 'rb') as f:
    sg_dict = pickle.load(f)

print(f"Subgraph keys: {list(sg_dict.keys())}")
for k in sg_dict:
    print(f"  {k}: {len(sg_dict[k])} subgraphs")
sys.stdout.flush()


# ── Subgraph preprocessing ───────────────────────────────────────────────────
def build_subgraph(node_idx_list):
    """Build N matrix, position encoding, and per-graph metadata."""
    node_idx = list(node_idx_list)
    m = len(node_idx)
    idx_set = set(node_idx)
    g2l = {g: l for l, g in enumerate(node_idx)}
    local_edges = [(g2l[s], g2l[d]) for s, d in edges_all
                   if s in idx_set and d in idx_set]

    if local_edges:
        row = torch.tensor([e[0] for e in local_edges])
        col = torch.tensor([e[1] for e in local_edges])
        N_mat = torch.sparse_coo_tensor(
            torch.stack([row, col]), torch.ones(len(local_edges)), (m, m)
        ).to_dense().float()
    else:
        N_mat = torch.zeros(m, m)

    # Parents/children: N[s,d]=1 means d drains into s
    parents  = {i: [] for i in range(m)}
    children = {i: [] for i in range(m)}
    for s, d in local_edges:
        parents[s].append(d)
        children[d].append(s)

    topo_order = uparea[node_idx].argsort().tolist()

    # Strahler stream order
    strahler = torch.zeros(m, dtype=torch.long)
    for i in topo_order:
        up_o = [strahler[p].item() for p in parents[i]]
        if not up_o:
            strahler[i] = 1
        else:
            mx = max(up_o)
            strahler[i] = mx + 1 if sum(1 for o in up_o if o == mx) >= 2 else mx

    raw = sa[node_idx]
    # Flow distance (accumulated km from headwater)
    flow_dist = torch.zeros(m)
    for i in topo_order:
        if not parents[i]:
            flow_dist[i] = raw[i, 0] / 1000.0
        else:
            flow_dist[i] = max(flow_dist[p].item() for p in parents[i]) + raw[i, 0] / 1000.0

    rel_area = uparea[node_idx] / uparea[node_idx].max()
    in_deg = torch.tensor([len(parents[i]) for i in range(m)], dtype=torch.float)

    attrs = torch.zeros(m, N_FEAT)
    attrs[:, 0] = (raw[:, 3].clamp(1e-6, 0.1) - 1e-6) / (0.1 - 1e-6)
    attrs[:, 1] = raw[:, 0].clamp(100, 50000) / 10000.0
    attrs[:, 2] = (n_m[node_idx] - 0.01) / 0.29
    attrs[:, 3] = qsp[node_idx] / 3.0
    attrs[:, 4] = psp[node_idx] / 42.0
    attrs[:, 5] = raw[:, 5] / 2.0
    attrs[:, 6] = raw[:, 6] / 15.0
    attrs[:, 7] = strahler.float() / 8.0
    attrs[:, 8] = flow_dist / flow_dist.max().clamp(1)
    attrs[:, 9] = rel_area
    attrs[:, 10] = in_deg / 2.0

    # Diameter
    adj = {i: [] for i in range(m)}
    for s, d in local_edges:
        adj[s].append(d); adj[d].append(s)
    def bfs_d(start):
        dist = {start: 0}; q = deque([start])
        while q:
            v = q.popleft()
            for nb in adj[v]:
                if nb not in dist: dist[nb] = dist[v]+1; q.append(nb)
        return max(dist.values()) if dist else 0
    diameter = max(bfs_d(i) for i in range(m)) if m > 1 else 1

    return {
        'node_idx': node_idx, 'm': m, 'N': N_mat, 'attrs': attrs,
        'A': uparea[node_idx].unsqueeze(1),
        'topo_order': topo_order, 'diameter': diameter,
        'outlet_idx': uparea[node_idx].argmax().item(),
        'n_edges': len(local_edges),
    }


def compute_dmc_windows(sg_d, t0_list, T_win):
    """Compute real dMC target Q for multiple time windows."""
    nidx = sg_d['node_idx']
    m_loc = sg_d['m']
    topo = sg_d['topo_order']
    N_np = sg_d['N'].numpy()

    n_arr = n_m[nidx].numpy()
    q_arr = qsp[nidx].numpy()
    p_arr = psp[nidx].numpy()
    sl_arr = np.clip(sa[nidx, 3].numpy(), 1e-4, None)
    ln_arr = sa[nidx, 0].numpy()
    DT, X = 3600.0, 0.3

    windows = []
    for t0 in t0_list:
        qp_np = qp_full[t0:t0+T_win, nidx].T.astype('f')  # (m, T)
        Q = np.zeros((m_loc, T_win))
        Q[:, 0] = np.clip(qp_np[:, 0], 1e-4, None)
        for t in range(1, T_win):
            Qp = np.clip(Q[:, t-1], 1e-4, None)
            depth = np.power(Qp * n_arr * (q_arr+1) /
                             np.clip(p_arr * np.sqrt(sl_arr), 1e-8, None),
                             3.0 / (5.0 + 3.0*q_arr))
            v = (1.0/n_arr) * np.power(np.clip(depth, 1e-8, None), 2.0/3.0) * np.sqrt(sl_arr)
            cel = np.clip(v, 0.3, 15.0) * (5.0/3.0)
            k = ln_arr / cel
            dn = 2*k*(1-X) + DT
            c1t = (DT - 2*k*X)/dn
            c2t = (DT + 2*k*X)/dn
            c3t = (2*k*(1-X) - DT)/dn
            c4t = 2*DT/dn
            up_prev = N_np @ Q[:, t-1]
            for i in topo:
                up_curr_i = N_np[i, :] @ Q[:, t]
                Q[i, t] = max(c1t[i]*up_curr_i + c2t[i]*up_prev[i] +
                              c3t[i]*Q[i, t-1] + c4t[i]*max(qp_np[i, t], 0), 1e-4)
        windows.append((torch.from_numpy(qp_np),
                        torch.from_numpy(Q.astype('f'))))
    return windows


# ── Collect subgraphs ────────────────────────────────────────────────────────
print("\nCollecting subgraphs...")
train_list, test_list = [], []
for key in sg_dict:
    target = train_list if 'train' in key else test_list
    for g in sg_dict[key]:
        target.append(g)

# Fallback: random split if no train/test keys
if not train_list or not test_list:
    all_sg = train_list + test_list
    random.shuffle(all_sg)
    split = int(0.8 * len(all_sg))
    train_list, test_list = all_sg[:split], all_sg[split:]

random.shuffle(train_list)
random.shuffle(test_list)
train_list = train_list[:MAX_TRAIN]
test_list  = test_list[:MAX_TEST]
print(f"Training: {len(train_list)}, Testing: {len(test_list)}")

# Preprocess
print("\nPreprocessing subgraphs...")
t_pre = time.time()
train_sg, test_sg = [], []

for i, g in enumerate(train_list):
    sg_d = build_subgraph(g['indices'])
    if sg_d['n_edges'] < 1: continue
    train_sg.append(sg_d)
    if (i+1) % 25 == 0:
        print(f"  Preprocessed {i+1}/{len(train_list)} train ({time.time()-t_pre:.0f}s)")
        sys.stdout.flush()

for g in test_list:
    sg_d = build_subgraph(g['indices'])
    if sg_d['n_edges'] < 1: continue
    test_sg.append(sg_d)

sizes = [sg['m'] for sg in train_sg + test_sg]
print(f"  Valid: {len(train_sg)} train, {len(test_sg)} test")
print(f"  Sizes: min={min(sizes)} max={max(sizes)} mean={np.mean(sizes):.0f}")

# Pre-compute dMC targets
print("\nComputing dMC targets...")
train_t0 = list(range(0, TRAIN_END - T + 1, 100))  # 6 windows (every 100 steps)
test_t0  = [TEST_START]

for i, sg_d in enumerate(train_sg):
    sg_d['train_windows'] = compute_dmc_windows(sg_d, train_t0, T)
    sg_d['test_windows']  = compute_dmc_windows(sg_d, test_t0, T)
    if (i+1) % 10 == 0:
        print(f"  dMC: {i+1}/{len(train_sg)} train ({time.time()-t_pre:.0f}s)")
        sys.stdout.flush()

for i, sg_d in enumerate(test_sg):
    sg_d['test_windows'] = compute_dmc_windows(sg_d, test_t0, T)
    if (i+1) % 10 == 0:
        print(f"  dMC: {i+1}/{len(test_sg)} test ({time.time()-t_pre:.0f}s)")
        sys.stdout.flush()

print(f"  Total pre-computation: {time.time()-t_pre:.0f}s")
sys.stdout.flush()


# ── Model ────────────────────────────────────────────────────────────────────
class SCGSNO(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.n_iter = 10  # overridden per graph
        self.enc = nn.Sequential(
            nn.Linear(N_FEAT, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )
        self.c1h = nn.Linear(hidden_dim, 1)
        self.c2h = nn.Linear(hidden_dim, 1)
        self.c3h = nn.Linear(hidden_dim, 1)
        self.c4h = nn.Linear(hidden_dim, 1)
        self.N   = None

    def coeff(self, a):
        h = self.enc(a)
        c1 = torch.sigmoid(self.c1h(h)).squeeze(-1) * 2.0 - 0.5
        c2 = torch.sigmoid(self.c2h(h)).squeeze(-1) * 1.5
        c3 = torch.sigmoid(self.c3h(h)).squeeze(-1) * 0.98 + 0.01
        c4 = torch.sigmoid(self.c4h(h)).squeeze(-1) * 1.9 + 0.1
        return c1, c2, c3, c4

    def forward(self, qp, a):
        m, T = qp.shape
        c1, c2, c3, c4 = self.coeff(a)
        t_idx = torch.arange(T, device=qp.device, dtype=qp.dtype)
        h = torch.exp(t_idx.unsqueeze(0) * torch.log(c3.clamp(1e-8)).unsqueeze(1))
        n_fft = 2*T
        H = torch.fft.rfft(h, n=n_fft, dim=-1)
        Q = torch.fft.irfft(torch.fft.rfft(c4[:,None]*qp, n=n_fft, dim=-1)*H,
                            n=n_fft, dim=-1)[:,:T]
        for _ in range(self.n_iter):
            upstream = self.N @ Q
            upstream_prev = torch.zeros_like(upstream)
            upstream_prev[:, 1:] = upstream[:, :-1]
            u = c1[:,None]*upstream + c2[:,None]*upstream_prev + c4[:,None]*qp
            Q = torch.fft.irfft(torch.fft.rfft(u, n=n_fft, dim=-1)*H,
                                n=n_fft, dim=-1)[:,:T]
        return F.relu(Q)


def r2(yt, yp):
    ss_r = ((yt-yp)**2).sum()
    ss_t = ((yt-yt.mean())**2).sum()
    return (1 - ss_r/ss_t.clamp(1e-8)).item()


# ── Training ─────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
diams = [sg['diameter'] for sg in train_sg + test_sg]
print(f"Training: {len(train_sg)} graphs, {N_EPOCHS} epochs, "
      f"n_iter=diameter (range {min(diams)}-{max(diams)})")
print(f"{'='*60}")
sys.stdout.flush()

model = SCGSNO(hidden_dim=HIDDEN_DIM).to(device)
opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)

t0 = time.time()
for epoch in range(N_EPOCHS):
    model.train()
    ep_loss = ep_r2 = 0.0
    n_samples = 0

    order = list(range(len(train_sg)))
    random.shuffle(order)

    for sg_idx in order:
        sg_d = train_sg[sg_idx]
        model.N = sg_d['N'].to(device); model.n_iter = sg_d['diameter']
        attrs_d = sg_d['attrs'].to(device)
        A_d = sg_d['A'].to(device)

        # Random training window
        win_idx = random.randint(0, len(sg_d['train_windows'])-1)
        qp, Qt = sg_d['train_windows'][win_idx]
        qp_d, Qt_d = qp.to(device), Qt.to(device)

        opt.zero_grad()
        Qp = model(qp_d, attrs_d)
        pn = torch.log(Qp.clamp(1e-4)/A_d + 1e-8)
        tn = torch.log(Qt_d.clamp(1e-4)/A_d + 1e-8)

        c1_l, c2_l, c3_l, c4_l = model.coeff(attrs_d)
        mass_reg = F.mse_loss(c1_l + c2_l + c3_l, torch.ones_like(c3_l))
        loss = F.mse_loss(pn, tn) + 0.1 * mass_reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        ep_loss += loss.item()
        ep_r2   += r2(tn.detach().cpu(), pn.detach().cpu())
        n_samples += 1

    sched.step()

    if (epoch+1) % 50 == 0 or epoch == 0:
        model.eval()
        # Evaluate on test subgraphs
        test_r2_all, test_r2_out = [], []
        with torch.no_grad():
            for sg_d in test_sg:
                model.N = sg_d['N'].to(device); model.n_iter = sg_d['diameter']
                qp, Qt = sg_d['test_windows'][0]
                Qp = model(qp.to(device), sg_d['attrs'].to(device)).cpu()
                oi = sg_d['outlet_idx']
                pn = torch.log(Qp.clamp(1e-4)/sg_d['A'] + 1e-8)
                tn = torch.log(Qt.clamp(1e-4)/sg_d['A'] + 1e-8)
                test_r2_all.append(r2(tn, pn))
                test_r2_out.append(r2(Qt[oi], Qp[oi]))

        # Sample train graphs on test window
        train_test_r2 = []
        with torch.no_grad():
            for sg_d in train_sg[:20]:
                model.N = sg_d['N'].to(device); model.n_iter = sg_d['diameter']
                qp, Qt = sg_d['test_windows'][0]
                Qp = model(qp.to(device), sg_d['attrs'].to(device)).cpu()
                pn = torch.log(Qp.clamp(1e-4)/sg_d['A'] + 1e-8)
                tn = torch.log(Qt.clamp(1e-4)/sg_d['A'] + 1e-8)
                train_test_r2.append(r2(tn, pn))

        print(f"  Ep {epoch+1:3d}  loss={ep_loss/n_samples:.4f}  "
              f"train_R²={ep_r2/n_samples:.4f}  "
              f"train_test={np.mean(train_test_r2):.4f}  "
              f"test_R²={np.mean(test_r2_all):.4f}  "
              f"test_outlet={np.mean(test_r2_out):.4f}  "
              f"({time.time()-t0:.0f}s)")
        sys.stdout.flush()


# ── Final evaluation ─────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Final: {len(test_sg)} held-out subgraphs")
print(f"{'='*60}")

model.eval()
all_r2, all_r2_out = [], []
all_r2_flood, all_r2_base = [], []
all_r2_peak1pct = []

with torch.no_grad():
    for i, sg_d in enumerate(test_sg):
        model.N = sg_d['N'].to(device); model.n_iter = sg_d['diameter']
        qp, Qt = sg_d['test_windows'][0]
        Qp = model(qp.to(device), sg_d['attrs'].to(device)).cpu()
        oi = sg_d['outlet_idx']
        pn = torch.log(Qp.clamp(1e-4)/sg_d['A'] + 1e-8)
        tn = torch.log(Qt.clamp(1e-4)/sg_d['A'] + 1e-8)
        r2_a = r2(tn, pn)
        r2_o = r2(Qt[oi], Qp[oi])
        all_r2.append(r2_a)
        all_r2_out.append(r2_o)

        # Flood vs baseflow R² (per reach, split by qp magnitude)
        qp_90 = qp.quantile(0.9, dim=1, keepdim=True)
        flood_mask = qp > qp_90
        base_mask = ~flood_mask
        if flood_mask.any():
            all_r2_flood.append(r2(tn[flood_mask], pn[flood_mask]))
        if base_mask.any():
            all_r2_base.append(r2(tn[base_mask], pn[base_mask]))

        # Peak <1% recurrence R² (top 1% of qp per reach)
        qp_99 = qp.quantile(0.99, dim=1, keepdim=True)
        peak_mask = qp > qp_99
        if peak_mask.any():
            all_r2_peak1pct.append(r2(tn[peak_mask], pn[peak_mask]))

        ua = uparea[sg_d['node_idx'][oi]].item()
        print(f"  Graph {i:3d}  m={sg_d['m']:3d}  diam={sg_d['diameter']:2d}  "
              f"outlet_ua={ua:8.0f}  R²(all)={r2_a:.4f}  R²(outlet)={r2_o:.4f}")

print(f"\nSummary ({len(test_sg)} test subgraphs):")
print(f"  All-reach R²: mean={np.mean(all_r2):.4f}  "
      f"median={np.median(all_r2):.4f}  "
      f"min={np.min(all_r2):.4f}  max={np.max(all_r2):.4f}")
print(f"  Outlet R²:    mean={np.mean(all_r2_out):.4f}  "
      f"median={np.median(all_r2_out):.4f}  "
      f"min={np.min(all_r2_out):.4f}  max={np.max(all_r2_out):.4f}")
if all_r2_flood:
    print(f"  Flood R² (qp>p90):  mean={np.mean(all_r2_flood):.4f}  "
          f"median={np.median(all_r2_flood):.4f}")
if all_r2_base:
    print(f"  Baseflow R²:        mean={np.mean(all_r2_base):.4f}  "
          f"median={np.median(all_r2_base):.4f}")
if all_r2_peak1pct:
    print(f"  Peak <1% R²:        mean={np.mean(all_r2_peak1pct):.4f}  "
          f"median={np.median(all_r2_peak1pct):.4f}")

# Also evaluate on training graphs (temporal generalization)
train_r2 = []
with torch.no_grad():
    for sg_d in train_sg:
        model.N = sg_d['N'].to(device); model.n_iter = sg_d['diameter']
        qp, Qt = sg_d['test_windows'][0]
        Qp = model(qp.to(device), sg_d['attrs'].to(device)).cpu()
        pn = torch.log(Qp.clamp(1e-4)/sg_d['A'] + 1e-8)
        tn = torch.log(Qt.clamp(1e-4)/sg_d['A'] + 1e-8)
        train_r2.append(r2(tn, pn))

print(f"\nTraining graphs temporal generalization ({len(train_sg)} graphs):")
print(f"  All-reach R²: mean={np.mean(train_r2):.4f}  "
      f"median={np.median(train_r2):.4f}  "
      f"min={np.min(train_r2):.4f}  max={np.max(train_r2):.4f}")

print(f"\nDone! Total: {time.time()-t0:.0f}s")

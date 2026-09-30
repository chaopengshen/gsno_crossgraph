#!/usr/bin/env python3
"""Stage 2 patch."""
PATH = '/storage/group/cxs1024/default/cxs1024/pde_crossgraph/pde_fno_model_amp.py'
src = open(PATH).read()
orig_lines = len(src.splitlines())
n_changes = 0

def replace1(old, new, label):
    global src, n_changes
    if old not in src:
        if new in src:
            print(f'  [skip] {label} (already applied)')
            return
        raise SystemExit(f'PATCH FAILED: {label} - old block not found')
    src = src.replace(old, new, 1)
    n_changes += 1
    print(f'  [ok] {label}')

old_sig = (
    "    def __init__(self, n_node_feat=8, hidden=64, n_fno_layers=4,\n"
    "                 k_t=None, n_spatial_iters=2, dropout=0.1, n_global_channels=2,\n"
    "                 use_global_channel=True, cheb_order=0,\n"
    "                 use_layernorm=False, spat_bottleneck=0,\n"
    "                 freq_dropout=0.0, stoch_depth=0.0,\n"
    "                 hidden_dropout=0.0, ln_init_scale=1.0,\n"
    "                 film_conditioning=False, lora_rank=0,\n"
    "                 moe_experts=0, moe_balance_weight=0.0,\n"
    "                 ufno_spatial=False):"
)
new_sig = old_sig.replace("ufno_spatial=False):", "ufno_spatial=False, refiner_steps=0):")
replace1(old_sig, new_sig, 'SepFNO.__init__ signature')

anchor2 = '        self.film_conditioning = film_conditioning\n'
ksetup = (
    "        self.refiner_steps = int(refiner_steps) if refiner_steps else 0\n"
    "        if self.refiner_steps > 0:\n"
    "            k_emb_dim = max(64, hidden)\n"
    "            self._k_emb_dim = k_emb_dim\n"
    "            self.k_embed = nn.Sequential(\n"
    "                nn.Linear(k_emb_dim, k_emb_dim),\n"
    "                nn.SiLU(),\n"
    "                nn.Linear(k_emb_dim, hidden * 2),\n"
    "            )\n"
    "        else:\n"
    "            self.k_embed = None\n"
    "            self._k_emb_dim = 0\n"
)
replace1(anchor2, anchor2 + ksetup, 'SepFNO.__init__ k_embed setup')

old_fwd = (
    "    def forward(self, node_feat, omega_seq, A, deriv_ops=None, deriv_stats=None,\n"
    "                boundary_mask=None, L_ii=None, interior_mask=None,\n"
    "                task_name=None, **kwargs):"
)
new_fwd = (
    "    def forward(self, node_feat, omega_seq, A, deriv_ops=None, deriv_stats=None,\n"
    "                boundary_mask=None, L_ii=None, interior_mask=None,\n"
    "                task_name=None, target_noised=None, k_idx=None, **kwargs):"
)
replace1(old_fwd, new_fwd, 'SepFNO.forward signature')

anchor3 = '        B, N, T = omega_seq.shape\n'
concat_block = (
    "        T_in = T\n"
    "        if target_noised is not None:\n"
    "            assert target_noised.shape[0] == B and target_noised.shape[1] == N\n"
    "            omega_seq = torch.cat([omega_seq, target_noised], dim=2)\n"
    "            T = omega_seq.shape[2]\n"
)
replace1(anchor3, anchor3 + concat_block, 'forward: concat target_noised')

fno_anchor = '        # FNO layers\n        A_exp = A.unsqueeze(0).expand(B, -1, -1)  # (B, N, N)\n'
kmod_block = (
    "        if self.k_embed is not None and k_idx is not None:\n"
    "            if not torch.is_tensor(k_idx):\n"
    "                k_idx = torch.full((B,), int(k_idx), device=h.device, dtype=torch.long)\n"
    "            k_emb = _sinusoidal_embed(k_idx.to(h.device), self._k_emb_dim)\n"
    "            k_gb = self.k_embed(k_emb)\n"
    "            kg = k_gb[..., :self.hidden].view(B, 1, 1, self.hidden)\n"
    "            kb = k_gb[..., self.hidden:].view(B, 1, 1, self.hidden)\n"
    "            h = (1 + kg) * h + kb\n"
)
replace1(fno_anchor, kmod_block + fno_anchor, 'forward: k-embedding FiLM')

old_ret_a = (
    "            out = out.squeeze(-1)\n"
    "        else:\n"
    "            out = self.project(h).squeeze(-1)  # (B, N, T)\n"
    "        return out"
)
new_ret_a = (
    "            out = out.squeeze(-1)\n"
    "        else:\n"
    "            out = self.project(h).squeeze(-1)  # (B, N, T)\n"
    "        if target_noised is not None:\n"
    "            out = out[:, :, T_in:]\n"
    "        return out"
)
replace1(old_ret_a, new_ret_a, 'forward: slice output')

old_train_sig = (
    "def train_epoch(model, node_feat, omega_in, omega_out, A, bs, opt,\n"
    "                deriv_ops=None, deriv_stats=None, boundary_mask=None,\n"
    "                L_ii=None, interior_mask=None,\n"
    "                rotation_aug=False, bf_dropout=0.0, bf_noise=0.0,\n"
    "                drop_node=0.0, omega_noise=0.0, omega_scale=0.0,\n"
    "                omega_scale_mode='sample', task_name=None, task_weight=1.0,\n"
    "                per_window_norm=False, fft_loss_weight=0.0):"
)
new_train_sig = old_train_sig.replace(
    "                per_window_norm=False, fft_loss_weight=0.0):",
    "                per_window_norm=False, fft_loss_weight=0.0,\n"
    "                refiner_scheduler=None, predict_difference=False,\n"
    "                difference_weight=0.3):"
)
replace1(old_train_sig, new_train_sig, 'train_epoch signature')
old_loss_blk = (
    "        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):\n"
    "            pred = model(nf, oi_in, cur_A, deriv_ops=cur_deriv, deriv_stats=deriv_stats,\n"
    "                         boundary_mask=boundary_mask, L_ii=L_ii, interior_mask=interior_mask,\n"
    "                         vertices=getattr(model, '_vertices', None),\n"
    "                         task_name=task_name)\n"
    "            loss = F.mse_loss(pred, oo_tgt)"
)
new_loss_blk = (
    "        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):\n"
    "            if refiner_scheduler is not None:\n"
    "                y = oo_tgt\n"
    "                if predict_difference:\n"
    "                    y = (y - oi_in[:, :, -1:]) / difference_weight\n"
    "                K_total = refiner_scheduler.num_train_timesteps\n"
    "                k = torch.randint(0, K_total, (y.shape[0],), device=y.device)\n"
    "                ac = refiner_scheduler.alphas_cumprod.to(y.device)[k]\n"
    "                ac_b = ac.view(-1, 1, 1)\n"
    "                noise = torch.randn_like(y)\n"
    "                y_noised = (ac_b.sqrt()) * y + ((1 - ac_b).sqrt()) * noise\n"
    "                v_target = (ac_b.sqrt()) * noise - ((1 - ac_b).sqrt()) * y\n"
    "                pred = model(nf, oi_in, cur_A, deriv_ops=cur_deriv, deriv_stats=deriv_stats,\n"
    "                             boundary_mask=boundary_mask, L_ii=L_ii, interior_mask=interior_mask,\n"
    "                             vertices=getattr(model, '_vertices', None),\n"
    "                             task_name=task_name, target_noised=y_noised, k_idx=k)\n"
    "                loss = F.mse_loss(pred, v_target)\n"
    "            else:\n"
    "                pred = model(nf, oi_in, cur_A, deriv_ops=cur_deriv, deriv_stats=deriv_stats,\n"
    "                             boundary_mask=boundary_mask, L_ii=L_ii, interior_mask=interior_mask,\n"
    "                             vertices=getattr(model, '_vertices', None),\n"
    "                             task_name=task_name)\n"
    "                loss = F.mse_loss(pred, oo_tgt)"
)
replace1(old_loss_blk, new_loss_blk, 'train_epoch loss block')

old_eval_sig = (
    "def evaluate(model, node_feat, omega_in, omega_out, A, bs, deriv_ops=None, deriv_stats=None,\n"
    "             boundary_mask=None, L_ii=None, interior_mask=None, task_name=None,\n"
    "             per_window_norm=False):"
)
new_eval_sig = (
    "def evaluate(model, node_feat, omega_in, omega_out, A, bs, deriv_ops=None, deriv_stats=None,\n"
    "             boundary_mask=None, L_ii=None, interior_mask=None, task_name=None,\n"
    "             per_window_norm=False, refiner_scheduler=None,\n"
    "             predict_difference=False, difference_weight=0.3):"
)
replace1(old_eval_sig, new_eval_sig, 'evaluate signature')
old_eval_pred = (
    "        pred = model(nf, oi_in, A, deriv_ops=deriv_ops, deriv_stats=deriv_stats, vertices=getattr(model, '_vertices', None),\n"
    "                     boundary_mask=boundary_mask, L_ii=L_ii, interior_mask=interior_mask,\n"
    "                     task_name=task_name)"
)
new_eval_pred = (
    "        if refiner_scheduler is not None:\n"
    "            T_out = oo_b.shape[-1]\n"
    "            y_noised = torch.randn(oi_in.shape[0], oi_in.shape[1], T_out,\n"
    "                                   device=oi_in.device, dtype=oi_in.dtype)\n"
    "            for k_step in refiner_scheduler.timesteps.tolist():\n"
    "                v_pred = model(nf, oi_in, A, deriv_ops=deriv_ops, deriv_stats=deriv_stats,\n"
    "                               vertices=getattr(model, '_vertices', None),\n"
    "                               boundary_mask=boundary_mask, L_ii=L_ii,\n"
    "                               interior_mask=interior_mask, task_name=task_name,\n"
    "                               target_noised=y_noised, k_idx=k_step)\n"
    "                y_noised = refiner_scheduler.step(v_pred, k_step, y_noised).prev_sample\n"
    "            pred = y_noised\n"
    "            if predict_difference:\n"
    "                pred = pred * difference_weight + oi_in[:, :, -1:]\n"
    "        else:\n"
    "            pred = model(nf, oi_in, A, deriv_ops=deriv_ops, deriv_stats=deriv_stats, vertices=getattr(model, '_vertices', None),\n"
    "                         boundary_mask=boundary_mask, L_ii=L_ii, interior_mask=interior_mask,\n"
    "                         task_name=task_name)"
)
replace1(old_eval_pred, new_eval_pred, 'evaluate prediction block')

ufno_arg = (
    "    parser.add_argument('--ufno-spatial', action='store_true',\n"
    "                        help='Add U-FNO-style parallel high-freq spatial residual branch '\n"
    "                             '(per-node Cheb mixing, no FFT) to SepFNO. Off by default.')"
)
refiner_args = ufno_arg + (
    "\n"
    "    parser.add_argument('--use-refiner', action='store_true',\n"
    "                        help='Enable PDE-Refiner refinement-based denoising (v-prediction DDPM).')\n"
    "    parser.add_argument('--num-refinement-steps', type=int, default=3,\n"
    "                        help='K refinement steps for PDE-Refiner (default 3).')\n"
    "    parser.add_argument('--min-noise-std', type=float, default=4e-7,\n"
    "                        help='Minimum noise std for PDE-Refiner (default 4e-7).')\n"
    "    parser.add_argument('--predict-difference', action='store_true',\n"
    "                        help='PDE-Refiner predict_difference: model fits y diff.')\n"
    "    parser.add_argument('--difference-weight', type=float, default=0.3,\n"
    "                        help='Difference weight for predict_difference (default 0.3).')"
)
replace1(ufno_arg, refiner_args, 'CLI flags')

old_seed = "    args = parser.parse_args()\n\n    torch.manual_seed(args.seed)\n"
new_seed = (
    "    args = parser.parse_args()\n\n"
    "    refiner_scheduler = None\n"
    "    if args.use_refiner:\n"
    "        refiner_scheduler = RefinerScheduler(\n"
    "            num_refinement_steps=args.num_refinement_steps,\n"
    "            min_noise_std=args.min_noise_std,\n"
    "            device=args.device,\n"
    "        )\n"
    "        print(f'[PDE-Refiner] enabled: K={args.num_refinement_steps}, '\n"
    "              f'min_noise_std={args.min_noise_std}, predict_difference={args.predict_difference}')\n\n"
    "    torch.manual_seed(args.seed)\n"
)
replace1(old_seed, new_seed, 'main: scheduler init')
old_oracle = (
    "    model = SepFNO(n_node_feat=n_nf, hidden=args.hidden, n_fno_layers=args.n_layers,\n"
    "                   n_spatial_iters=args.n_spatial, dropout=args.dropout,\n"
    "                   use_global_channel=oracle_gc, n_global_channels=oracle_ngc,\n"
    "                   cheb_order=args.cheb_order,\n"
    "                   use_layernorm=args.use_layernorm,\n"
    "                   spat_bottleneck=args.spat_bottleneck,\n"
    "                   freq_dropout=args.freq_dropout,\n"
    "                   stoch_depth=args.stoch_depth,\n"
    "                   hidden_dropout=args.hidden_dropout,\n"
    "                   ln_init_scale=args.ln_init_scale,\n"
    "                   film_conditioning=args.film).to(device)"
)
new_oracle = old_oracle.replace(
    "                   film_conditioning=args.film).to(device)",
    "                   film_conditioning=args.film,\n"
    "                   refiner_steps=(args.num_refinement_steps if args.use_refiner else 0)).to(device)"
)
replace1(old_oracle, new_oracle, 'main: oracle SepFNO construction')

old_oracle_train = (
    "        loss = train_epoch(model, gd['node_feat'], gd['train_in'],\n"
    "                           gd['train_out'], gd['A'], args.batch_size, optimizer,\n"
    "                           deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],\n"
    "                                   boundary_mask=gd['boundary_mask'],\n"
    "                                   L_ii=gd['L_ii'], interior_mask=gd['interior_mask'], fft_loss_weight=args.fft_loss_weight)"
)
new_oracle_train = old_oracle_train.replace(
    "L_ii=gd['L_ii'], interior_mask=gd['interior_mask'], fft_loss_weight=args.fft_loss_weight)",
    "L_ii=gd['L_ii'], interior_mask=gd['interior_mask'], fft_loss_weight=args.fft_loss_weight,\n"
    "                                   refiner_scheduler=refiner_scheduler,\n"
    "                                   predict_difference=args.predict_difference,\n"
    "                                   difference_weight=args.difference_weight)"
)
replace1(old_oracle_train, new_oracle_train, 'main: oracle train_epoch call')

old_oracle_eval = (
    "            res = evaluate(model, gd['node_feat'], gd['val_in'],\n"
    "                           gd['val_out'], gd['A'], args.batch_size, deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],\n"
    "                                   boundary_mask=gd['boundary_mask'],\n"
    "                                   L_ii=gd['L_ii'], interior_mask=gd['interior_mask'])"
)
new_oracle_eval = old_oracle_eval.replace(
    "L_ii=gd['L_ii'], interior_mask=gd['interior_mask'])",
    "L_ii=gd['L_ii'], interior_mask=gd['interior_mask'],\n"
    "                                   refiner_scheduler=refiner_scheduler,\n"
    "                                   predict_difference=args.predict_difference,\n"
    "                                   difference_weight=args.difference_weight)"
)
replace1(old_oracle_eval, new_oracle_eval, 'main: oracle in-loop eval')

old_oracle_eval2 = (
    "    oracle = evaluate(model, gd['node_feat'], gd['val_in'],\n"
    "                      gd['val_out'], gd['A'], args.batch_size, deriv_ops=gd['deriv_ops'], deriv_stats=gd['deriv_stats'],\n"
    "                                   boundary_mask=gd['boundary_mask'],\n"
    "                                   L_ii=gd['L_ii'], interior_mask=gd['interior_mask'])"
)
new_oracle_eval2 = old_oracle_eval2.replace(
    "L_ii=gd['L_ii'], interior_mask=gd['interior_mask'])",
    "L_ii=gd['L_ii'], interior_mask=gd['interior_mask'],\n"
    "                                   refiner_scheduler=refiner_scheduler,\n"
    "                                   predict_difference=args.predict_difference,\n"
    "                                   difference_weight=args.difference_weight)"
)
replace1(old_oracle_eval2, new_oracle_eval2, 'main: oracle final eval')

old_multi_train = (
    "                loss = train_epoch(model, gd['node_feat'], gd['train_in'],\n"
    "                                   gd['train_out'], gd['A'], args.batch_size, optimizer,\n"
    "                                   deriv_ops=gd['deriv_ops'],\n"
    "                                   rotation_aug=args.rotation_aug,\n"
    "                                   bf_dropout=args.bf_dropout,\n"
    "                                   bf_noise=args.bf_noise,\n"
    "                                   drop_node=args.drop_node,\n"
    "                                   omega_noise=args.omega_noise,\n"
    "                                   omega_scale=args.omega_scale,\n"
    "                                   omega_scale_mode=args.omega_scale_mode,\n"
    "                                   task_name=name, task_weight=_w, per_window_norm=args.per_window_norm, fft_loss_weight=args.fft_loss_weight)"
)
new_multi_train = old_multi_train.replace(
    "fft_loss_weight=args.fft_loss_weight)",
    "fft_loss_weight=args.fft_loss_weight,\n"
    "                                   refiner_scheduler=refiner_scheduler,\n"
    "                                   predict_difference=args.predict_difference,\n"
    "                                   difference_weight=args.difference_weight)"
)
replace1(old_multi_train, new_multi_train, 'main: multi-geo train_epoch call')

open(PATH, 'w').write(src)
new_lines = len(src.splitlines())
print(f'Stage 2 done. {n_changes} changes. Lines: {orig_lines} -> {new_lines} (+{new_lines-orig_lines})')

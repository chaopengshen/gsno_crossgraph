#!/usr/bin/env python3
"""Apply PDE-Refiner support to pde_fno_model_amp.py - surgical, idempotent."""

PATH = '/storage/group/cxs1024/default/cxs1024/pde_crossgraph/pde_fno_model_amp.py'
src = open(PATH).read()
orig_lines = len(src.splitlines())

# 1) Insert RefinerScheduler class after imports block.
SCHED_BLOCK = (
    "\n\n# " + "-" * 70 + "\n"
    "# PDE-Refiner: minimal DDPM v-prediction scheduler.\n"
    "# Port of diffusers DDPMScheduler with prediction_type=v_prediction.\n"
    "# Lippe et al., NeurIPS 2023 (arXiv:2308.05732).\n"
    "# " + "-" * 70 + "\n"
    "class RefinerScheduler:\n"
    "    def __init__(self, num_refinement_steps=3, min_noise_std=4e-7, device='cpu'):\n"
    "        K = num_refinement_steps\n"
    "        self.K = K\n"
    "        self.num_train_timesteps = K + 1\n"
    "        betas = [float(min_noise_std) ** (k / K) for k in reversed(range(K + 1))]\n"
    "        self.betas = torch.tensor(betas, dtype=torch.float32, device=device)\n"
    "        self.alphas = 1.0 - self.betas\n"
    "        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)\n"
    "        self.timesteps = torch.arange(K, -1, -1, dtype=torch.long, device=device)\n"
    "    def to(self, device):\n"
    "        self.betas = self.betas.to(device)\n"
    "        self.alphas = self.alphas.to(device)\n"
    "        self.alphas_cumprod = self.alphas_cumprod.to(device)\n"
    "        self.timesteps = self.timesteps.to(device)\n"
    "        return self\n"
    "    def add_noise(self, y, noise, k):\n"
    "        ac = self.alphas_cumprod.to(y.device)[k]\n"
    "        while ac.ndim < y.ndim:\n"
    "            ac = ac.unsqueeze(-1)\n"
    "        return ac.sqrt() * y + (1 - ac).sqrt() * noise\n"
    "    def step(self, v_pred, k, y_noised):\n"
    "        device = y_noised.device\n"
    "        ac = self.alphas_cumprod.to(device)\n"
    "        k = int(k)\n"
    "        ac_k = ac[k]\n"
    "        x0_pred = ac_k.sqrt() * y_noised - (1 - ac_k).sqrt() * v_pred\n"
    "        if k == 0:\n"
    "            return type('S', (), {'prev_sample': x0_pred})()\n"
    "        ac_prev = ac[k - 1]\n"
    "        eps_pred = (1 - ac_k).sqrt() * y_noised + ac_k.sqrt() * v_pred\n"
    "        beta_k = self.betas.to(device)[k]\n"
    "        var = beta_k * (1 - ac_prev) / (1 - ac_k)\n"
    "        var = var.clamp_min(1e-20)\n"
    "        mean = ac_prev.sqrt() * x0_pred + (1 - ac_prev - var).clamp_min(0.0).sqrt() * eps_pred\n"
    "        noise = torch.randn_like(y_noised)\n"
    "        prev_sample = mean + var.sqrt() * noise\n"
    "        return type('S', (), {'prev_sample': prev_sample})()\n"
    "\n\n"
    "def _sinusoidal_embed(t, dim):\n"
    "    device = t.device\n"
    "    half = dim // 2\n"
    "    freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=device) / half)\n"
    "    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)\n"
    "    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)\n"
    "    if dim % 2 == 1:\n"
    "        emb = F.pad(emb, (0, 1))\n"
    "    return emb\n"
)

if 'class RefinerScheduler' not in src:
    anchor = 'from collections import defaultdict\n'
    src = src.replace(anchor, anchor + SCHED_BLOCK, 1)

# Save intermediate state (so we can verify class insertion before patching the rest).
open(PATH, 'w').write(src)
print(f'Stage 1 OK. Lines: {orig_lines} -> {len(src.splitlines())}')

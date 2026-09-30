#!/usr/bin/env python3
"""Generate Burgers' equation simulation data on all geometries.

2D Burgers: ∂u/∂t = -u·∂u/∂x - v·∂u/∂y + ν·∇²u + f
Purely LOCAL dynamics (no Poisson solve) → should transfer better than NSE.
"""
import os, sys, argparse, torch, numpy as np
from collections import defaultdict
from scipy.spatial import KDTree
from torchdiffeq import odeint

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def find_boundary_nodes(vertices, triangles):
    edge_count = defaultdict(int)
    tri_np = triangles.cpu().numpy() if torch.is_tensor(triangles) else triangles
    for tri in tri_np:
        for i in range(3):
            edge = tuple(sorted((tri[i], tri[(i+1)%3])))
            edge_count[edge] += 1
    boundary_edges = [e for e, c in edge_count.items() if c == 1]
    return list(set(idx for e in boundary_edges for idx in e))

class RobustDerivativeCalculator:
    def __init__(self, vertices, k_neighbors=16):
        self.vertices = vertices.to(device)
        self.k = k_neighbors
        self.build_kdtree()
        self.compute_weights()
    def build_kdtree(self):
        self.tree = KDTree(self.vertices.cpu().numpy())
    def compute_weights(self):
        n = len(self.vertices)
        self.Wx = torch.zeros(n, n, device=device)
        self.Wy = torch.zeros(n, n, device=device)
        self.Wxx = torch.zeros(n, n, device=device)
        self.Wyy = torch.zeros(n, n, device=device)
        for i in range(n):
            dists, indices = self.tree.query(self.vertices[i].cpu().numpy(), k=self.k)
            neighbors = torch.tensor(indices, device=device)
            Xi = self.vertices[neighbors] - self.vertices[i]
            xi, yi = Xi[:, 0], Xi[:, 1]
            hi = 0.5 * torch.norm(Xi, dim=1).max()
            wi = torch.exp(-(xi**2 + yi**2) / (0.5 * hi)**2)
            A = torch.stack([torch.ones_like(xi), xi, yi, xi**2, xi*yi, yi**2], dim=1)
            W = torch.diag(wi)
            M = A.T @ W @ A; B = A.T @ W
            try:
                C = torch.linalg.solve(M, B)
                self.Wx[i, neighbors] = C[1]; self.Wy[i, neighbors] = C[2]
                self.Wxx[i, neighbors] = 2*C[3]; self.Wyy[i, neighbors] = 2*C[5]
            except: pass
    def derivatives(self, f):
        f = f.to(device)
        if f.dim() == 1: f = f.unsqueeze(0)
        dx = torch.stack([self.Wx @ f[i] for i in range(f.shape[0])])
        dy = torch.stack([self.Wy @ f[i] for i in range(f.shape[0])])
        dxx = torch.stack([self.Wxx @ f[i] for i in range(f.shape[0])])
        dyy = torch.stack([self.Wyy @ f[i] for i in range(f.shape[0])])
        return {'dx': dx, 'dy': dy, 'dxx': dxx, 'dyy': dyy, 'laplace': dxx + dyy}

class BatchBurgersSolver:
    def __init__(self, vertices, triangles, nu=0.2, k_neighbors=16, forcing_amp=1.0):
        self.vertices = vertices.to(device)
        self.triangles = triangles.to(device)
        self.nu = nu
        self.forcing_amp = forcing_amp
        self.dcalc = RobustDerivativeCalculator(vertices, k_neighbors)
        self.boundary_nodes = find_boundary_nodes(vertices.cpu(), triangles.cpu())
        self.boundary_mask = torch.zeros(len(vertices), dtype=torch.bool, device=device)
        self.boundary_mask[self.boundary_nodes] = True

    def set_initial_conditions(self, u0, v0):
        self.u = u0.clone().to(device)
        self.v = v0.clone().to(device)
        self.batch_size = u0.shape[0]
        self.u[:, self.boundary_mask] = 0.0
        self.v[:, self.boundary_mask] = 0.0

    def forcing_terms(self, t):
        x, y = self.vertices[:, 0], self.vertices[:, 1]
        # Quasi-periodic forcing: irrational frequency ratio prevents steady state
        omega1 = 2 * np.pi
        omega2 = 2 * np.pi * np.sqrt(2)
        omega3 = 2 * np.pi * np.sqrt(3)
        temporal = torch.sin(omega1 * t) + torch.sin(omega2 * t) + 0.5 * torch.cos(omega3 * t)
        f = self.forcing_amp * temporal * torch.sin(2*np.pi*x) * torch.sin(2*np.pi*y)
        g = self.forcing_amp * temporal * torch.cos(2*np.pi*x) * torch.cos(2*np.pi*y)
        return f.expand(self.batch_size, -1), g.expand(self.batch_size, -1)

    def burgers_rhs(self, u, v, t):
        du = self.dcalc.derivatives(u)
        dv = self.dcalc.derivatives(v)
        f, g = self.forcing_terms(t)
        rhs_u = -u * du['dx'] - v * du['dy'] + self.nu * du['laplace'] + f
        rhs_v = -u * dv['dx'] - v * dv['dy'] + self.nu * dv['laplace'] + g
        rhs_u[:, self.boundary_mask] = 0.0
        rhs_v[:, self.boundary_mask] = 0.0
        return rhs_u, rhs_v

    def system(self, t, uv):
        n = len(self.vertices)
        u = uv[:n].T; v = uv[n:].T  # (batch, n)
        rhs_u, rhs_v = self.burgers_rhs(u, v, t)
        return torch.cat([rhs_u.T, rhs_v.T], dim=0)  # (2n, batch)

    def solve(self, t_span, n_steps=100, method='rk4', save_every=1):
        t_eval = torch.linspace(t_span[0], t_span[1], n_steps+1, device=device)
        uv0 = torch.cat([self.u.T, self.v.T], dim=0)  # (2n, batch)
        solution = odeint(self.system, uv0, t_eval, method=method, rtol=1e-6, atol=1e-8)
        # solution: (time, 2n, batch)
        n = len(self.vertices)
        u_hist = solution[:, :n, :].permute(2, 1, 0)  # (batch, n, time)
        v_hist = solution[:, n:, :].permute(2, 1, 0)
        return u_hist[::1, :, ::save_every], v_hist[::1, :, ::save_every]

def generate_batch_fields(vertices, max_field=5, batch_size=4, alpha=9.0, num_basis=100):
    vertices = vertices.to(device)
    fields = []
    for i in range(batch_size):
        directions = torch.randn(num_basis, 2, device=device)
        directions = directions / torch.norm(directions, dim=1, keepdim=True)
        frequencies = torch.linspace(1.0, 10.0, steps=num_basis, device=device).unsqueeze(1)
        dot = vertices[:, :2] @ directions.T
        phases = 2 * np.pi * frequencies.T * dot
        decay = (frequencies.squeeze()**2 + alpha)**-1
        coeffs = torch.randn(num_basis, device=device) * decay
        z_vals = (torch.cos(phases) * coeffs).sum(dim=1)
        a_vals = torch.where(z_vals > 0, torch.tensor(max_field, device=device),
                             torch.tensor(0.0, device=device))
        fields.append(a_vals)
    return torch.stack(fields)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--geo-dir', default='GEO_files')
    parser.add_argument('--out-dir', default='Burger_data')
    parser.add_argument('--n-sample', type=int, default=50)
    parser.add_argument('--nu', type=float, default=0.2)
    parser.add_argument('--t-end', type=float, default=1.0)
    parser.add_argument('--n-steps', type=int, default=2000)
    parser.add_argument('--save-every', type=int, default=20)
    parser.add_argument('--forcing-amp', type=float, default=1.0)
    parser.add_argument('--geo', type=str, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    geo_files = sorted([f for f in os.listdir(args.geo_dir) if f.endswith('.npz')])
    if args.geo:
        geo_files = [f for f in geo_files if args.geo in f]

    for geo_file in geo_files:
        geo_name = geo_file.replace('.npz', '')
        print(f'\n{"="*60}')
        print(f'  Geometry: {geo_name}')
        data = np.load(os.path.join(args.geo_dir, geo_file))
        vertices = torch.tensor(data['vertices'], dtype=torch.float32)
        triangles = torch.tensor(data['triangles'], dtype=torch.long)
        print(f'  Nodes: {vertices.shape[0]}, Triangles: {triangles.shape[0]}')

        torch.manual_seed(42)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)

        # Generate ICs for both u and v
        u0 = generate_batch_fields(vertices, max_field=5, batch_size=args.n_sample, alpha=9.0)
        v0 = generate_batch_fields(vertices, max_field=5, batch_size=args.n_sample, alpha=9.0)

        solver = BatchBurgersSolver(vertices, triangles, nu=args.nu, forcing_amp=args.forcing_amp)
        solver.set_initial_conditions(u0, v0)

        print(f'  Solving Burgers (nu={args.nu}, forcing={args.forcing_amp})...')
        u_hist, v_hist = solver.solve(t_span=[0, args.t_end], n_steps=args.n_steps,
                                       method='rk4', save_every=args.save_every)
        # Stack u,v into single tensor: (batch, n, time, 2)
        solution = torch.stack([u_hist.cpu(), v_hist.cpu()], dim=-1)

        out_file = os.path.join(args.out_dir, f'burger_{geo_name}.pt')
        torch.save({
            'solution': solution,  # (n_sample, n_nodes, n_timesteps, 2)
            'vertices': vertices.cpu(),
            'triangles': triangles.cpu(),
            'metadata': {
                'geometry': geo_name, 'n_sample': args.n_sample,
                'n_nodes': vertices.shape[0], 'n_timesteps': solution.shape[2],
                'nu': args.nu, 't_end': args.t_end, 'forcing_amp': args.forcing_amp,
            }
        }, out_file)
        has_nan = solution.isnan().any().item()
        print(f'  Saved: {out_file}, shape={solution.shape}, NaN={has_nan}')

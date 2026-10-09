#!/usr/bin/env python3
"""Generate NSE simulation data on all 5 geometries.

Runs the stream-vorticity Navier-Stokes solver from Graph_solvers
on each geometry, saving (pos, omega_history, triangles) per geometry.
"""
from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import os
import sys
import torch
import numpy as np
from collections import defaultdict
from scipy.spatial import KDTree
from torch.utils.data import TensorDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# -----------------------------------------------------------------------
# Solver code (extracted from Navier_Stokes_solver.ipynb)
# -----------------------------------------------------------------------

from torchdiffeq import odeint

def find_boundary_nodes(vertices, triangles):
    edge_count = defaultdict(int)
    triangles_np = triangles.cpu().numpy() if torch.is_tensor(triangles) else triangles
    for tri in triangles_np:
        for i in range(3):
            edge = tuple(sorted((tri[i], tri[(i+1)%3])))
            edge_count[edge] += 1
    boundary_edges = [e for e, c in edge_count.items() if c == 1]
    boundary_nodes = set([idx for edge in boundary_edges for idx in edge])
    return list(boundary_nodes)


class RobustDerivativeCalculator:
    def __init__(self, vertices, k_neighbors=16):
        self.vertices = vertices.to(device)
        self.k = k_neighbors
        self.build_kdtree()
        self.compute_weights()

    def build_kdtree(self):
        self.tree = KDTree(self.vertices.cpu().numpy())

    def compute_weights(self):
        n_points = len(self.vertices)
        self.Wx = torch.zeros(n_points, n_points, device=device)
        self.Wy = torch.zeros(n_points, n_points, device=device)
        self.Wxx = torch.zeros(n_points, n_points, device=device)
        self.Wyy = torch.zeros(n_points, n_points, device=device)
        self.Wxy = torch.zeros(n_points, n_points, device=device)

        for i in range(n_points):
            dists, indices = self.tree.query(self.vertices[i].cpu().numpy(), k=self.k)
            neighbors = torch.tensor(indices, device=device)
            Xi = self.vertices[neighbors] - self.vertices[i]
            xi, yi = Xi[:, 0], Xi[:, 1]
            hi = 0.5 * torch.norm(Xi, dim=1).max()
            wi = torch.exp(-(xi**2 + yi**2) / (0.5 * hi)**2)
            A = torch.stack([torch.ones_like(xi), xi, yi, xi**2, xi*yi, yi**2], dim=1)
            W = torch.diag(wi)
            M = A.T @ W @ A
            B = A.T @ W
            try:
                C = torch.linalg.solve(M, B)
                self.Wx[i, neighbors] = C[1]
                self.Wy[i, neighbors] = C[2]
                self.Wxx[i, neighbors] = 2 * C[3]
                self.Wyy[i, neighbors] = 2 * C[5]
                self.Wxy[i, neighbors] = C[4]
            except:
                if len(neighbors) > 1:
                    self.Wx[i, neighbors[1]] = 1 / (Xi[1, 0] + 1e-8)
                    self.Wy[i, neighbors[1]] = 1 / (Xi[1, 1] + 1e-8)

    def derivatives(self, f):
        f = f.to(device)
        if f.dim() == 1:
            f = f.unsqueeze(0)
        dx = torch.matmul(f, self.Wx.T)
        dy = torch.matmul(f, self.Wy.T)
        dxx = torch.matmul(f, self.Wxx.T)
        dyy = torch.matmul(f, self.Wyy.T)
        dxy = torch.matmul(f, self.Wxy.T)
        return {'dx': dx, 'dy': dy, 'dxx': dxx, 'dyy': dyy, 'dxy': dxy,
                'laplace': dxx + dyy}


class NSEStreamVorticitySolver:
    def __init__(self, vertices, triangles, nu=0.01, k_neighbors=16, forcing_amp=1.0):
        self.vertices = vertices.to(device)
        self.triangles = triangles.to(device)
        self.nu = nu
        self.forcing_amp = forcing_amp
        self.n_points = len(vertices)
        self.dcalc = RobustDerivativeCalculator(vertices, k_neighbors)
        self.boundary_nodes = find_boundary_nodes(vertices.cpu(), triangles.cpu())
        self.boundary_mask = torch.zeros(self.n_points, dtype=torch.bool, device=device)
        self.boundary_mask[self.boundary_nodes] = True
        self.interior_mask = ~self.boundary_mask
        self.interior_idx = torch.where(self.interior_mask)[0]
        self.boundary_idx = torch.where(self.boundary_mask)[0]
        self.L = self.dcalc.Wxx + self.dcalc.Wyy
        self.L_ii = self.L[self.interior_mask][:, self.interior_mask]
        self.LU, self.pivots = torch.linalg.lu_factor(self.L_ii)
        self.build_boundary_adjacency()

    def build_boundary_adjacency(self):
        self.boundary_to_interior = {}
        for b_idx in self.boundary_idx:
            neighbors = torch.where(self.dcalc.Wx[b_idx] != 0)[0]
            interior_neighbors = neighbors[~self.boundary_mask[neighbors]]
            if len(interior_neighbors) > 0:
                self.boundary_to_interior[b_idx.item()] = interior_neighbors[0].item()
            else:
                self.boundary_to_interior[b_idx.item()] = b_idx.item()

    def set_initial_conditions(self, omega0):
        self.omega = omega0.clone().to(device)
        self.batch_size = omega0.shape[0]
        self.apply_boundary_conditions(self.omega)

    def apply_boundary_conditions(self, omega):
        psi = self.solve_stream_function(omega)
        self.update_boundary_vorticity(omega, psi)
        return omega

    def forcing_term(self, t):
        x, y = self.vertices[:, 0], self.vertices[:, 1]
        # Quasi-periodic forcing: irrational frequency ratio prevents steady state
        omega1 = 2 * np.pi
        omega2 = 2 * np.pi * np.sqrt(2)  # irrational ratio with omega1
        omega3 = 2 * np.pi * np.sqrt(3)  # third incommensurate frequency

        spatial = (torch.sin(2 * np.pi * (x + y))
                   + torch.cos(2 * np.pi * (2*x - y))
                   + 0.5 * torch.sin(4 * np.pi * x))
        temporal = (torch.sin(omega1 * t) + torch.sin(omega2 * t)
                    + 0.5 * torch.cos(omega3 * t))

        f = self.forcing_amp * temporal * spatial
        return f.expand(self.batch_size, -1)

    def solve_stream_function(self, omega):
        rhs = -omega
        psi = torch.zeros_like(omega)
        rhs_i = rhs[:, self.interior_mask]
        psi[:, self.interior_mask] = torch.linalg.lu_solve(self.LU, self.pivots, rhs_i.T).T
        return psi

    def update_boundary_vorticity(self, omega, psi):
        derivs_psi = self.dcalc.derivatives(psi)
        lap_psi = derivs_psi['laplace']
        for b_idx, i_idx in self.boundary_to_interior.items():
            omega[:, b_idx] = -lap_psi[:, i_idx]

    def compute_velocity(self, psi):
        derivs = self.dcalc.derivatives(psi)
        return derivs['dy'], -derivs['dx']

    def nse_rhs(self, omega, t):
        psi = self.solve_stream_function(omega)
        u, v = self.compute_velocity(psi)
        derivs_omega = self.dcalc.derivatives(omega)
        advection = u * derivs_omega['dx'] + v * derivs_omega['dy']
        diffusion = self.nu * derivs_omega['laplace']
        f = self.forcing_term(t)
        rhs = -advection + diffusion + f
        rhs = self.apply_boundary_conditions(rhs)
        return rhs

    def system(self, t, omega):
        return self.nse_rhs(omega, t)

    def solve(self, t_span, n_steps=100, method='adaptive_heun', save_every=1):
        t_eval = torch.linspace(t_span[0], t_span[1], n_steps + 1, device=device)
        omega0 = self.omega.clone()
        solution = odeint(self.system, omega0, t_eval, method=method, rtol=1e-6, atol=1e-8)
        return solution[::save_every].cpu()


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


# -----------------------------------------------------------------------
# Main: generate data on all geometries
# -----------------------------------------------------------------------

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--geo-dir', default=str(PDE_ROOT / 'meshes'))
    parser.add_argument('--out-dir', default=str(RESULTS_ROOT / 'pde/generated_data'))
    parser.add_argument('--n-sample', type=int, default=50)
    parser.add_argument('--nu', type=float, default=0.01)
    parser.add_argument('--t-end', type=float, default=9.0)
    parser.add_argument('--n-steps', type=int, default=1000)
    parser.add_argument('--save-every', type=int, default=4)
    parser.add_argument('--forcing-amp', type=float, default=1.0,
                        help='Forcing amplitude (0.01=original weak, 1.0=strong)')
    parser.add_argument('--geo', type=str, default=None,
                        help='Run single geometry (e.g. ellipse_triangle_hole)')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    geo_files = sorted([f for f in os.listdir(args.geo_dir) if f.endswith('.npz')])
    if args.geo:
        geo_files = [f for f in geo_files if args.geo in f]

    for geo_file in geo_files:
        geo_name = geo_file.replace('.npz', '')
        print(f'\n{"="*60}')
        print(f'  Geometry: {geo_name}')
        print(f'{"="*60}')

        data = np.load(os.path.join(args.geo_dir, geo_file))
        vertices_np = data['vertices']
        triangles_np = data['triangles']
        print(f'  Nodes: {vertices_np.shape[0]}, Triangles: {triangles_np.shape[0]}')

        vertices = torch.tensor(vertices_np, dtype=torch.float32)
        triangles = torch.tensor(triangles_np, dtype=torch.long)

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

        # Generate initial conditions
        print(f'  Generating {args.n_sample} initial conditions...')
        omega0_all = generate_batch_fields(vertices, max_field=10, batch_size=args.n_sample, alpha=9.0)

        # Initialize solver
        print(f'  Initializing solver (nu={args.nu})...')
        solver = NSEStreamVorticitySolver(vertices, triangles, nu=args.nu,
                                         forcing_amp=args.forcing_amp)

        # Solve in batches
        batch_size = min(50, args.n_sample)
        n_batches = (args.n_sample + batch_size - 1) // batch_size
        omega_history_all = []

        for i in range(n_batches):
            start = i * batch_size
            end = min((i + 1) * batch_size, args.n_sample)
            print(f'  Batch {i+1}/{n_batches} (samples {start}-{end-1})...')

            solver.set_initial_conditions(omega0_all[start:end])
            omega_history = solver.solve(
                t_span=[0, args.t_end],
                n_steps=args.n_steps,
                method='adaptive_heun',
                save_every=args.save_every
            )
            omega_history = omega_history.permute(1, 2, 0)  # (batch, nodes, time)
            omega_history_all.append(omega_history)

            if omega_history.isnan().any():
                print(f'  WARNING: NaNs in batch {i+1}!')

        omega_history_all = torch.cat(omega_history_all, dim=0)
        pos = vertices.unsqueeze(0).repeat(args.n_sample, 1, 1)

        # Save
        out_file = os.path.join(args.out_dir, f'nse_{geo_name}.pt')
        torch.save({
            'pos': pos.cpu(),
            'omega_history': omega_history_all.cpu(),
            'triangles': triangles.cpu(),
            'vertices': vertices.cpu(),
            'metadata': {
                'geometry': geo_name,
                'n_sample': args.n_sample,
                'n_nodes': vertices.shape[0],
                'n_timesteps': omega_history_all.shape[2],
                'nu': args.nu,
                't_end': args.t_end,
                'n_steps': args.n_steps,
                'save_every': args.save_every,
                'forcing_amp': args.forcing_amp,
            }
        }, out_file)

        print(f'  Saved: {out_file}')
        print(f'  Shape: omega_history {omega_history_all.shape}, pos {pos.shape}')
        print(f'  NaNs: {omega_history_all.isnan().any()}')

#!/usr/bin/env python
"""Salvage partial trajectories from a task that hit SLURM TIMEOUT.

Reads tmp1.h5 (velocity TimeSeries) + tmp2.h5 (pressure TimeSeries) that
generator.py was writing incrementally before the kill. Reconstructs the
same sim_data dict generator.py would have written, with however many
timesteps actually got saved, and writes simdata_rest.npy in the same
format the trainer expects.

Usage:
    python salvage_partial.py <task_dir>
or  python salvage_partial.py --all <root_dir>   (e.g. datasets_per_task/standard_cylinder)

Skips dirs that already have simdata_rest.npy or that have no tmp files.
"""
import os
import sys
import re
import glob
import numpy as np
from fenics import (
    Mesh, FunctionSpace, VectorFunctionSpace, Function,
    TimeSeries, DirichletBC, dof_to_vertex_map,
    HDF5File, XDMFFile, Point,
)
from dolfin import MPI


def _read_meshpath_and_nsave(sim_log_path):
    mesh_path = None
    n_save = None
    inflow_peak = None
    if not os.path.exists(sim_log_path):
        return None, None, None
    with open(sim_log_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('Mesh:'):
                mesh_path = line.split('Mesh:', 1)[1].strip()
            elif 'saveN:' in line:
                m = re.search(r'saveN:\s*(\d+)', line)
                if m: n_save = int(m.group(1))
            elif line.startswith('Width:'):
                m = re.search(r'Inflow peak:\s*([\d.]+)', line)
                if m: inflow_peak = float(m.group(1))
    return mesh_path, n_save, inflow_peak


def salvage_one(task_dir, modulus_root):
    out_npy = os.path.join(task_dir, 'simdata_rest.npy')
    if os.path.exists(out_npy):
        return f'SKIP-EXISTS {task_dir}'
    tmp1 = os.path.join(task_dir, 'tmp1.h5')
    tmp2 = os.path.join(task_dir, 'tmp2.h5')
    if not (os.path.exists(tmp1) and os.path.exists(tmp2)):
        return f'SKIP-NOTMP {task_dir}'

    sim_log = os.path.join(task_dir, 'sim.log')
    mesh_path_rel, n_save, _ = _read_meshpath_and_nsave(sim_log)
    if mesh_path_rel is None:
        return f'FAIL-NOLOG {task_dir}'
    if n_save is None:
        n_save = 40   # default for dt_real=0.01, dt_sim=0.00025, inflow=1.25

    mesh_dir = os.path.join(modulus_root, mesh_path_rel)
    mesh_xdmf = os.path.join(mesh_dir, 'mesh.xdmf')
    if not os.path.exists(mesh_xdmf):
        return f'FAIL-NOMESH {task_dir} ({mesh_xdmf})'

    mesh = Mesh()
    with XDMFFile(MPI.comm_world, mesh_xdmf) as xf:
        xf.read(mesh)

    V = VectorFunctionSpace(mesh, 'P', 2)
    Q = FunctionSpace(mesh, 'P', 1)
    u_ = Function(V)
    p_ = Function(Q)

    base_u = os.path.join(task_dir, 'tmp1')
    base_p = os.path.join(task_dir, 'tmp2')
    ts_u = TimeSeries(base_u)
    ts_p = TimeSeries(base_p)
    times_v = ts_u.vector_times()
    times_p = ts_p.vector_times()
    T_actual = min(len(times_v), len(times_p))
    if T_actual <= n_save:
        return f'FAIL-TOOSHORT {task_dir} (only {T_actual} steps)'

    n = mesh.num_vertices()
    velocity = np.zeros((T_actual, n, 2), dtype=np.float32)
    pressure = np.zeros((T_actual, n, 1), dtype=np.float32)
    for i in range(T_actual):
        ts_u.retrieve(u_.vector(), times_v[i])
        x = u_.compute_vertex_values(mesh)
        velocity[i] = np.concatenate((x[0:n, np.newaxis], x[n:, np.newaxis]), axis=-1)
        ts_p.retrieve(p_.vector(), times_p[i])
        y = p_.compute_vertex_values(mesh)
        pressure[i] = y[:, np.newaxis]

    cells = np.repeat(np.array(list(mesh.cells()), dtype=np.int32)[np.newaxis], T_actual, axis=0)
    mesh_pos = np.repeat(np.array(list(mesh.coordinates()), dtype=np.float32)[np.newaxis], T_actual, axis=0)

    # node_type reconstruction would need boundary conditions; cheaper to mark all 0 and
    # let downstream recompute if needed. Leave a placeholder of zeros (interior) for now.
    node_type = np.zeros((T_actual, n, 1), dtype=np.int32)

    sim_data = {
        'velocity': velocity[(n_save - 1)::n_save],
        'pressure': pressure[(n_save - 1)::n_save],
        'cells':    cells[(n_save - 1)::n_save],
        'mesh_pos': mesh_pos[(n_save - 1)::n_save],
        'node_type': node_type[(n_save - 1)::n_save],
    }
    T_kept = sim_data['velocity'].shape[0]
    if T_kept == 0:
        return f'FAIL-EMPTY {task_dir} (T_actual={T_actual} n_save={n_save})'

    np.save(out_npy, [sim_data])
    return f'OK {task_dir} T_actual={T_actual} T_kept={T_kept} N={n}'


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    modulus_root = '/storage/group/cxs1024/default/cxs1024/schmocker_bench/modulus'
    if sys.argv[1] == '--all':
        root = sys.argv[2]
        for task_dir in sorted(glob.glob(os.path.join(root, 'task_*'))):
            try:
                print(salvage_one(task_dir, modulus_root), flush=True)
            except Exception as e:
                print(f'ERROR {task_dir}: {e}', flush=True)
    else:
        print(salvage_one(sys.argv[1], modulus_root), flush=True)


if __name__ == '__main__':
    main()

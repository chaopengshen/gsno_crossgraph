#!/usr/bin/env python3
"""Prepare a new MERIT-resolution basin for the GSNO pipeline.

This script converts raw dMC data (spatial_attributes, connectivity,
streamflow, parameters) into the standard format expected by the
4-stage GSNO pipeline:
  1. extract_subgraphs_basin.py
  2. extract_trunks_basin.py
  3. train_trunk_leaf_basin.py
  4. infer_cascaded_trunk_basin.py

Data requirements (in --src-dir):
  - spatial_attributes.pt  [m, 7] or connectivity_matrix.pt  [m, m]
  - n_manning.npy (or .pt)  [m]
  - q_spatial.npy (or .pt)  [m]
  - p_spatial.npy (or .pt)  [m]
  - streamflow.npy  [T, n_gauges]
  - transfer_matrix_sparse.npz (or transfer_matrix.pt)  [n_gauges, m]
  - Q_reproduced.npy (optional, can be generated via --run-dmc)

Output (in --out-dir):
  - spatial_attributes.pt  [m, 7] (verified column order)
  - n_manning.npy, q_spatial.npy, p_spatial.npy  [m]
  - connectivity_edges.npz  (COO format)
  - streamflow.npy  [T, n_gauges]
  - transfer_matrix_sparse.npz  [n_gauges, m]
  - Q_reproduced.npy  [T, m] (if --run-dmc or copied from source)

Usage:
  # Convert data from dMC output directory
  python scripts/prepare_merit_basin.py \\
      --name amazon \\
      --src-dir /path/to/dmc/data_folder \\
      --out-dir /path/to/river_GSNO/amazon_data \\
      --n-nodes 150000 \\
      --n-timesteps 8736 \\
      --run-dmc  # optional: generate Q_reproduced.npy via numpy MC

  # Then register and run the pipeline:
  #   extract_subgraphs_basin.py --basin amazon
  #   extract_trunks_basin.py --basin amazon
  #   train_trunk_leaf_basin.py --basin amazon
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def convert_connectivity(src_dir, out_dir, m):
    """Convert connectivity_matrix.pt to connectivity_edges.npz (COO format)."""
    out_path = os.path.join(out_dir, "connectivity_edges.npz")
    if os.path.exists(out_path):
        print(f"  connectivity_edges.npz already exists, skipping")
        return

    conn_path = os.path.join(src_dir, "connectivity_matrix.pt")
    if not os.path.exists(conn_path):
        # Try edges format directly
        edges_path = os.path.join(src_dir, "connectivity_edges.npz")
        if os.path.exists(edges_path):
            import shutil
            shutil.copy2(edges_path, out_path)
            print(f"  Copied existing connectivity_edges.npz")
            return
        raise FileNotFoundError(f"No connectivity data found in {src_dir}")

    conn = torch.load(conn_path, map_location='cpu', weights_only=False)

    if hasattr(conn, 'layout') and conn.layout == torch.sparse_csr:
        crow = conn.crow_indices().numpy()
        col = conn.col_indices().numpy()
        vals = conn.values().numpy()
        csr = sp.csr_matrix((vals, col, crow), shape=conn.shape)
        coo = csr.tocoo()
    elif conn.is_sparse:
        idx = conn.coalesce().indices().numpy()
        coo_row, coo_col = idx[0], idx[1]
        coo = sp.coo_matrix((np.ones(len(coo_row)), (coo_row, coo_col)), shape=conn.shape)
    else:
        dense = conn.numpy()
        coo = sp.coo_matrix(dense)

    indices = np.array([coo.row, coo.col])
    np.savez(out_path, indices=indices)
    print(f"  Saved connectivity_edges.npz: {indices.shape[1]} edges, {m} nodes")


def convert_parameters(src_dir, out_dir, m):
    """Convert n_manning, q_spatial, p_spatial from .pt or .npy format."""
    for name in ['n_manning', 'q_spatial', 'p_spatial']:
        out_path = os.path.join(out_dir, f"{name}.npy")
        if os.path.exists(out_path):
            data = np.load(out_path)
            print(f"  {name}.npy exists: shape={data.shape}, range=[{data.min():.4f}, {data.max():.4f}]")
            continue

        # Try .npy first, then .pt
        npy_path = os.path.join(src_dir, f"{name}.npy")
        pt_path = os.path.join(src_dir, f"{name}.pt")

        if os.path.exists(npy_path):
            data = np.load(npy_path)
        elif os.path.exists(pt_path):
            data = torch.load(pt_path, map_location='cpu', weights_only=False)
            if isinstance(data, torch.Tensor):
                data = data.numpy()
        else:
            # Try in dmc_learned_parameters.npz
            params_path = os.path.join(src_dir, "dmc_learned_parameters.npz")
            if os.path.exists(params_path):
                params = np.load(params_path)
                key = name.replace('_manning', '')  # 'n' for n_manning
                if key == 'n_manning':
                    key = 'n'
                if key in params:
                    data = params[key]
                else:
                    raise FileNotFoundError(f"Could not find {name} in {src_dir}")
            else:
                raise FileNotFoundError(f"Could not find {name}.npy or .pt in {src_dir}")

        data = data.astype(np.float32).flatten()
        assert len(data) == m, f"{name}: expected {m} values, got {len(data)}"
        np.save(out_path, data)
        print(f"  Saved {name}.npy: shape={data.shape}, range=[{data.min():.4f}, {data.max():.4f}]")


def convert_spatial_attributes(src_dir, out_dir, m):
    """Ensure spatial_attributes.pt exists with correct shape [m, 7]."""
    out_path = os.path.join(out_dir, "spatial_attributes.pt")
    if os.path.exists(out_path):
        sa = torch.load(out_path, map_location='cpu', weights_only=False)
        print(f"  spatial_attributes.pt exists: shape={sa.shape}")
        verify_spatial_attributes(sa)
        return

    src_path = os.path.join(src_dir, "spatial_attributes.pt")
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"spatial_attributes.pt not found in {src_dir}")

    sa = torch.load(src_path, map_location='cpu', weights_only=False)
    assert sa.shape[0] == m, f"Expected {m} nodes, got {sa.shape[0]}"
    assert sa.shape[1] == 7, f"Expected 7 columns, got {sa.shape[1]}"

    verify_spatial_attributes(sa)
    torch.save(sa, out_path)
    print(f"  Saved spatial_attributes.pt: {sa.shape}")


def verify_spatial_attributes(sa):
    """Verify spatial_attributes columns are in correct order."""
    length = sa[:, 0]
    slope = sa[:, 3]
    log_uparea = sa[:, 6]

    # Column 0: length in meters (typically 1000-50000)
    assert length.min() > 0, f"Column 0 (length) has non-positive values: {length.min()}"
    if length.median() < 10:
        print(f"  WARNING: length median={length.median():.1f} — may be in km, expected meters")

    # Column 3: slope in m/m (typically 0-0.5)
    if slope.max() > 1.0:
        print(f"  WARNING: slope max={slope.max():.3f} — may be in degrees or %, expected m/m")
    if slope.median() > 0.1:
        print(f"  WARNING: slope median={slope.median():.4f} — unusually high for channel slope")

    # Column 6: log(upstream_area) in km² (typically 2-15)
    if log_uparea.max() < 5:
        print(f"  WARNING: log_uparea max={log_uparea.max():.2f} — unusually small")

    print(f"  Verified: length=[{length.min():.0f}, {length.max():.0f}]m, "
          f"slope=[{slope.min():.6f}, {slope.max():.4f}], "
          f"log_uparea=[{log_uparea.min():.1f}, {log_uparea.max():.1f}]")


def convert_streamflow(src_dir, out_dir):
    """Ensure streamflow.npy and transfer_matrix_sparse.npz exist."""
    for fname in ['streamflow.npy']:
        src = os.path.join(src_dir, fname)
        dst = os.path.join(out_dir, fname)
        if os.path.exists(dst):
            data = np.load(dst)
            print(f"  {fname} exists: shape={data.shape}")
            continue
        if os.path.exists(src):
            import shutil
            shutil.copy2(src, dst)
            data = np.load(dst)
            print(f"  Copied {fname}: shape={data.shape}")
        else:
            print(f"  WARNING: {fname} not found in {src_dir}")

    # Transfer matrix
    dst = os.path.join(out_dir, "transfer_matrix_sparse.npz")
    if os.path.exists(dst):
        tm = sp.load_npz(dst)
        print(f"  transfer_matrix_sparse.npz exists: shape={tm.shape}, nnz={tm.nnz}")
        return

    # Try .npz then .pt
    src_npz = os.path.join(src_dir, "transfer_matrix_sparse.npz")
    src_pt = os.path.join(src_dir, "transfer_matrix.pt")

    if os.path.exists(src_npz):
        import shutil
        shutil.copy2(src_npz, dst)
        print(f"  Copied transfer_matrix_sparse.npz")
    elif os.path.exists(src_pt):
        tm_t = torch.load(src_pt, map_location='cpu', weights_only=False)
        if isinstance(tm_t, torch.Tensor):
            if tm_t.is_sparse:
                idx = tm_t.coalesce().indices().numpy()
                vals = tm_t.values().numpy()
                tm_sp = sp.coo_matrix((vals, (idx[0], idx[1])), shape=tm_t.shape).tocsr()
            elif hasattr(tm_t, 'crow_indices'):
                crow = tm_t.crow_indices().numpy()
                col = tm_t.col_indices().numpy()
                vals = tm_t.values().numpy()
                tm_sp = sp.csr_matrix((vals, col, crow), shape=tm_t.shape)
            else:
                tm_sp = sp.csr_matrix(tm_t.numpy())
        else:
            tm_sp = sp.csr_matrix(tm_t)
        sp.save_npz(dst, tm_sp.tocsr())
        print(f"  Converted transfer_matrix.pt → transfer_matrix_sparse.npz: shape={tm_sp.shape}")
    else:
        print(f"  WARNING: No transfer matrix found in {src_dir}")


def copy_q_reproduced(src_dir, out_dir):
    """Copy Q_reproduced.npy if it exists."""
    for fname in ['Q_reproduced.npy', 'Q_reproduced_icds.npy']:
        src = os.path.join(src_dir, fname)
        if os.path.exists(src):
            dst = os.path.join(out_dir, 'Q_reproduced.npy')
            if not os.path.exists(dst):
                import shutil
                shutil.copy2(src, dst)
            data = np.load(dst)
            print(f"  Q_reproduced.npy: shape={data.shape}")
            return True
    return False


def run_dmc_forward(out_dir, m, T, dt=3600, x_storage=0.3):
    """Run numpy Muskingum-Cunge forward model to generate Q_reproduced.npy.

    Uses the same physics as reproduce_dmc_icds.py (proven R²=1.0).
    """
    from scipy.sparse.linalg import spsolve_triangular

    print(f"\n  Running dMC forward ({m} nodes, {T} timesteps)...")
    t0 = time.perf_counter()

    sa = torch.load(os.path.join(out_dir, "spatial_attributes.pt"),
                    map_location='cpu', weights_only=False).numpy()
    n_man = np.load(os.path.join(out_dir, "n_manning.npy")).astype(np.float64)
    q_sp = np.load(os.path.join(out_dir, "q_spatial.npy")).astype(np.float64)
    p_sp = np.load(os.path.join(out_dir, "p_spatial.npy")).astype(np.float64)
    length = sa[:, 0].astype(np.float64)
    slope = np.clip(sa[:, 3].astype(np.float64), 1e-6, None)
    uparea = np.exp(sa[:, 6].astype(np.float64))

    # Sort by upstream area (headwaters first)
    order = np.argsort(uparea)
    inv_order = np.argsort(order)

    # Load connectivity and build sparse N
    edges_data = np.load(os.path.join(out_dir, "connectivity_edges.npz"))
    idx = edges_data['indices']
    row, col = idx[0], idx[1]
    # Reindex to sorted order
    row_s = inv_order[row]
    col_s = inv_order[col]
    N = sp.csr_matrix((np.ones(len(row_s), dtype=np.float64), (row_s, col_s)), shape=(m, m))

    # Sort parameters
    n_man = n_man[order]
    q_sp = q_sp[order]
    p_sp = p_sp[order]
    length_s = length[order]
    slope_s = slope[order]

    # Load lateral inflow
    sf = np.load(os.path.join(out_dir, "streamflow.npy")).astype(np.float64)
    tm = sp.load_npz(os.path.join(out_dir, "transfer_matrix_sparse.npz"))
    qp = (sf @ tm).astype(np.float64)  # [T, m]
    qp = qp[:, order]  # sort

    # MC forward
    Q = np.zeros((T, m), dtype=np.float64)
    Q[0] = np.clip(qp[0], 0, None)

    for t in range(1, T):
        Q_prev = np.clip(Q[t-1], 1e-4, None)
        # Manning celerity
        depth = np.power(Q_prev * n_man * (q_sp + 1) / (p_sp * np.power(slope_s, 0.5)),
                         3.0 / (5.0 + 3.0 * q_sp))
        v = (1.0 / n_man) * np.power(depth, 2.0/3.0) * np.power(slope_s, 0.5)
        celerity = np.clip(v, 0.3, 15.0) * 5.0 / 3.0
        K_wave = length_s / celerity
        denom = 2.0 * K_wave * (1.0 - x_storage) + dt
        c1 = (dt - 2.0 * K_wave * x_storage) / denom
        c2 = (dt + 2.0 * K_wave * x_storage) / denom
        c3 = (2.0 * K_wave * (1.0 - x_storage) - dt) / denom
        c4 = (2.0 * dt) / denom

        I_t = N @ Q[t-1]
        b = c2 * I_t + c3 * Q[t-1] + c4 * np.clip(qp[t-1], 0, None)
        c1_neg = -c1.copy()
        c1_neg[0] = 0.0
        A = sp.eye(m) + sp.diags(c1_neg) @ N
        Q[t] = np.clip(spsolve_triangular(A.tocsr(), b, lower=True), 1e-4, None)

        if (t + 1) % 1000 == 0:
            outlet_Q = Q[t, -1]
            print(f"    t={t+1}/{T}, outlet Q={outlet_Q:.2f} m³/s")

    # Unsort back to original order
    Q_out = Q[:, inv_order].astype(np.float32)
    out_path = os.path.join(out_dir, "Q_reproduced.npy")
    np.save(out_path, Q_out)
    elapsed = time.perf_counter() - t0
    print(f"  Saved Q_reproduced.npy: shape={Q_out.shape}, {elapsed:.0f}s")
    print(f"  Outlet Q range: [{Q_out[:, -1].min():.2f}, {Q_out[:, -1].max():.2f}] m³/s")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a new MERIT basin for the GSNO pipeline")
    parser.add_argument("--name", type=str, required=True,
                        help="Basin name (e.g., amazon, danube)")
    parser.add_argument("--src-dir", type=str, required=True,
                        help="Source directory with dMC data files")
    parser.add_argument("--out-dir", type=str, required=True,
                        help="Output directory for GSNO-format data")
    parser.add_argument("--n-nodes", type=int, required=True,
                        help="Total number of reaches in the network")
    parser.add_argument("--n-timesteps", type=int, required=True,
                        help="Total number of timesteps in streamflow data")
    parser.add_argument("--dt", type=int, default=3600,
                        help="Timestep in seconds (default: 3600)")
    parser.add_argument("--run-dmc", action="store_true",
                        help="Generate Q_reproduced.npy via numpy MC forward model")
    args = parser.parse_args()

    name = args.name.lower()
    src_dir = args.src_dir
    out_dir = args.out_dir
    m = args.n_nodes
    T = args.n_timesteps

    print("=" * 60)
    print(f"Preparing basin: {name}")
    print(f"  Source: {src_dir}")
    print(f"  Output: {out_dir}")
    print(f"  Nodes: {m}, Timesteps: {T}, dt: {args.dt}s")
    print("=" * 60)

    os.makedirs(out_dir, exist_ok=True)

    # Step 1: Convert spatial attributes
    print("\n1. Spatial attributes")
    convert_spatial_attributes(src_dir, out_dir, m)

    # Step 2: Convert physical parameters
    print("\n2. Physical parameters (n, p, q)")
    convert_parameters(src_dir, out_dir, m)

    # Step 3: Convert connectivity
    print("\n3. Network connectivity")
    convert_connectivity(src_dir, out_dir, m)

    # Step 4: Convert streamflow and transfer matrix
    print("\n4. Streamflow and transfer matrix")
    convert_streamflow(src_dir, out_dir)

    # Step 5: Q_reproduced
    print("\n5. Q_reproduced (dMC ground truth)")
    has_q = copy_q_reproduced(src_dir, out_dir)
    if not has_q and args.run_dmc:
        run_dmc_forward(out_dir, m, T, args.dt)
    elif not has_q:
        print("  WARNING: No Q_reproduced.npy found. Use --run-dmc to generate.")

    # Step 6: Register basin
    print(f"\n6. Basin registration")
    print(f"  Add to src/lib/config.py:")
    print(f"    register_basin('{name}', '{out_dir}', {m}, {T}, dt={args.dt})")
    print(f"  Or add to BASIN_PATHS dict:")
    print(f"    '{name}': {{")
    print(f"        'dmc_data':  '{out_dir}',")
    print(f"        'dmc_out':   '{out_dir}',")
    print(f"        'gsno_data': '{out_dir}',")
    print(f"        'n_nodes':   {m},")
    print(f"        'n_timesteps': {T},")
    print(f"        'dt': {args.dt},")
    print(f"    }}")

    # Summary
    print(f"\n{'='*60}")
    print(f"DONE. Next steps:")
    print(f"  1. Register basin in config.py")
    print(f"  2. python scripts/extract_subgraphs_basin.py --basin {name}")
    print(f"  3. python scripts/extract_trunks_basin.py --basin {name}")
    print(f"  4. python scripts/train_trunk_leaf_basin.py --basin {name} --epochs 200")
    print(f"  5. python scripts/infer_cascaded_trunk_basin.py --basin {name} --checkpoint ...")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

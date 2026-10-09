#!/usr/bin/env python3
"""Generate additional diverse geometries for cross-geometry PDE experiment."""
from scripts.common.paths import PDE_ROOT, RESULTS_ROOT
from pathlib import Path as _Path
from pathlib import Path as _Path
import os as _os
from scripts.common.paths import DATA_ROOT as _DATA, PDE_ROOT as _PDE, ARTIFACT_ROOT as _ART, REPO_ROOT as _REPO
import numpy as np
import math
import os
from meshpy.triangle import MeshInfo, build


def make_polygon_points(n_sides, radius=1.0, center=(0, 0)):
    """Regular polygon vertices."""
    return [(center[0] + radius * math.cos(2*math.pi*i/n_sides),
             center[1] + radius * math.sin(2*math.pi*i/n_sides))
            for i in range(n_sides)]


def make_circle_points(radius=1.0, center=(0, 0), n_pts=64):
    return [(center[0] + radius * math.cos(2*math.pi*i/n_pts),
             center[1] + radius * math.sin(2*math.pi*i/n_pts))
            for i in range(n_pts)]


def build_mesh(outer_pts, holes_pts=None, holes_centers=None, max_volume=5e-4):
    """Build triangular mesh from boundary points and optional holes."""
    mesh_info = MeshInfo()
    all_pts = list(outer_pts)
    n_outer = len(outer_pts)

    # Outer boundary facets
    facets = [(i, (i+1) % n_outer) for i in range(n_outer)]

    # Add holes
    if holes_pts:
        for hole_pts in holes_pts:
            offset = len(all_pts)
            n_h = len(hole_pts)
            all_pts.extend(hole_pts)
            facets.extend([(offset + i, offset + (i+1) % n_h) for i in range(n_h)])

    mesh_info.set_points(all_pts)
    mesh_info.set_facets(facets)

    if holes_centers:
        mesh_info.set_holes(holes_centers)

    mesh = build(mesh_info, max_volume=max_volume)

    vertices = np.array(mesh.points, dtype=np.float64)
    triangles = np.array(mesh.elements, dtype=np.int64)
    return vertices, triangles


def generate_geometries(out_dir, max_volume=5e-4):
    os.makedirs(out_dir, exist_ok=True)
    geos = {}

    # 1. Pentagon with circular hole
    outer = make_polygon_points(5, radius=1.0)
    hole = make_circle_points(0.25, center=(0, 0), n_pts=32)
    v, t = build_mesh(outer, [hole], [(0, 0)], max_volume)
    geos['pentagon_circle_hole'] = (v, t, 'Pentagon with circular hole')

    # 2. Hexagon with square hole
    outer = make_polygon_points(6, radius=1.0)
    hole = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]
    v, t = build_mesh(outer, [hole], [(0, 0)], max_volume)
    geos['hexagon_square_hole'] = (v, t, 'Hexagon with square hole')

    # 3. L-shape (no hole)
    outer = [(0,0), (1,0), (1,0.5), (0.5,0.5), (0.5,1), (0,1)]
    v, t = build_mesh(outer, max_volume=max_volume)
    geos['l_shape'] = (v, t, 'L-shaped domain')

    # 4. Circle with two small holes
    outer = make_circle_points(1.0, n_pts=64)
    hole1 = make_circle_points(0.15, center=(-0.4, 0), n_pts=20)
    hole2 = make_circle_points(0.15, center=(0.4, 0), n_pts=20)
    v, t = build_mesh(outer, [hole1, hole2], [(-0.4, 0), (0.4, 0)], max_volume)
    geos['circle_two_holes'] = (v, t, 'Circle with two circular holes')

    # 5. Star shape (5-pointed)
    star_pts = []
    for i in range(10):
        angle = math.pi/2 + 2*math.pi*i/10
        r = 1.0 if i % 2 == 0 else 0.45
        star_pts.append((r*math.cos(angle), r*math.sin(angle)))
    v, t = build_mesh(star_pts, max_volume=max_volume)
    geos['star_5point'] = (v, t, 'Five-pointed star')

    # 6. Rectangle with two triangle holes
    outer = [(0,0), (2,0), (2,1), (0,1)]
    hole1 = [(0.3,0.3), (0.7,0.3), (0.5,0.7)]
    hole2 = [(1.3,0.3), (1.7,0.3), (1.5,0.7)]
    v, t = build_mesh(outer, [hole1, hole2], [(0.5,0.43), (1.5,0.43)], max_volume)
    geos['rect_two_triangles'] = (v, t, 'Rectangle with two triangle holes')

    # 7. Kidney shape
    kidney_pts = []
    for i in range(64):
        theta = 2*math.pi*i/64
        r = 0.8 + 0.3*math.cos(theta) + 0.1*math.cos(2*theta)
        kidney_pts.append((r*math.cos(theta), r*math.sin(theta)))
    v, t = build_mesh(kidney_pts, max_volume=max_volume)
    geos['kidney_shape'] = (v, t, 'Kidney-shaped domain')

    # 8. Square with diamond hole
    outer = [(-1,-1), (1,-1), (1,1), (-1,1)]
    hole = [(0, -0.3), (0.3, 0), (0, 0.3), (-0.3, 0)]
    v, t = build_mesh(outer, [hole], [(0, 0)], max_volume)
    geos['square_diamond_hole'] = (v, t, 'Square with diamond hole')

    # Save all
    for name, (vertices, triangles, desc) in geos.items():
        out_path = os.path.join(out_dir, f'{name}.npz')
        np.savez(out_path, vertices=vertices, triangles=triangles, geo_name=desc)
        print(f'  {name}: {vertices.shape[0]} nodes, {triangles.shape[0]} triangles')

    return geos


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default=str(RESULTS_ROOT / 'pde/generated_meshes'))
    parser.add_argument('--max-volume', type=float, default=5e-4)
    args = parser.parse_args()

    print('Generating extra geometries...')
    generate_geometries(args.out_dir, args.max_volume)
    print('Done!')

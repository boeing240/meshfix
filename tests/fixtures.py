import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meshfix import core  # noqa: E402


def defective_sphere(subdivisions: int = 4) -> core.Mesh:
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions)
    rng = np.random.default_rng(7)
    mesh.vertices += rng.normal(0, 0.006, mesh.vertices.shape)
    mesh.update_faces(~(mesh.triangles_center[:, 0] > 0.9))
    mesh.remove_unreferenced_vertices()
    debris = trimesh.creation.icosphere(subdivisions=0)
    debris.apply_translation([2.5, 0.0, 0.0])
    combined = trimesh.util.concatenate([mesh, debris])
    vertices = np.vstack([combined.vertices, combined.vertices[:5]])
    faces = np.vstack([combined.faces, combined.faces[:3] + 0])
    return core.weld_exact(vertices, faces)


def folded_fan_with_twisted_rim(n: int = 40) -> core.Mesh:
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    rim = np.column_stack(
        [np.sin(t), 0.5 * np.sin(2.0 * t), 0.15 * np.sin(t - math.pi / 4.0)]
    )
    vertices = np.vstack([rim, [[0.0, 0.0, 0.5]]])
    faces = np.asarray([(i, (i + 1) % n, n) for i in range(n)], dtype=np.int64)
    return core.Mesh(vertices, faces)


def thick_ring_with_ragged_hole(rows: int = 3, n: int = 64) -> tuple[core.Mesh, float]:
    R, r, h = 10.0, 5.0, 3.0
    rng = np.random.default_rng(1)
    verts = []
    faces = []

    def vid(x, y, z):
        verts.append((x, y, z))
        return len(verts) - 1

    ang = [2 * math.pi * i / n for i in range(n)]
    ob = [vid(R * math.cos(a), R * math.sin(a), 0) for a in ang]
    ot = [vid(R * math.cos(a), R * math.sin(a), h) for a in ang]
    ib = [vid(r * math.cos(a), r * math.sin(a), 0) for a in ang]
    it = [vid(r * math.cos(a), r * math.sin(a), h) for a in ang]
    rings = [it]
    for k in range(1, rows):
        z = h * (rows - k) / rows
        rings.append([vid(r * math.cos(a), r * math.sin(a), z) for a in ang])
    rings.append(ib)

    def quad(a, b, c, d):
        faces.append((a, b, c))
        faces.append((a, c, d))

    for i in range(n):
        j = (i + 1) % n
        quad(ob[i], ob[j], ot[j], ot[i])
        quad(ot[i], ot[j], it[j], it[i])
        quad(ib[i], ib[j], ob[j], ob[i])
        for a, b in zip(rings, rings[1:]):
            quad(a[i], a[j], b[j], b[i])
    v = np.array(verts, float) + rng.normal(0, 0.05, (len(verts), 3))
    base = core.Mesh(v, np.array(faces, np.int32))
    cen = base.vertices[base.faces].mean(axis=1)
    a = np.arctan2(cen[:, 1], cen[:, 0])
    rad = np.hypot(cen[:, 0], cen[:, 1])
    top = (np.abs(cen[:, 2] - h) < 0.25) & (rad > r - 0.5) & (rad < R - 2.0) & (np.abs(a) < 0.8)
    depth = 1.2 + 0.5 * np.cos(5.0 * a) + 0.25 * np.sin(11.0 * a)
    inner = (rad < r + 0.6) & (rad > r - 0.6) & (cen[:, 2] > depth) & (np.abs(a) < 0.8)
    damaged = core.Mesh(base.vertices.copy(), base.faces[~(top | inner)].astype(np.int32))
    return damaged, core.diagnose(base).volume


def cup_with_ragged_recess(n: int = 48) -> tuple[core.Mesh, float]:
    R, r, H, D, rings = 10.0, 3.0, 4.0, 1.0, 4
    verts = []
    faces = []

    def vid(x, y, z):
        verts.append((x, y, z))
        return len(verts) - 1

    ang = [2 * math.pi * i / n for i in range(n)]
    ob = [vid(R * math.cos(a), R * math.sin(a), 0) for a in ang]
    ot = [vid(R * math.cos(a), R * math.sin(a), H) for a in ang]
    ib = [vid(r * math.cos(a), r * math.sin(a), D) for a in ang]
    it = [vid(r * math.cos(a), r * math.sin(a), H) for a in ang]
    wall = [it]
    for k in range(1, rings):
        z = H + (D - H) * k / rings
        wall.append([vid(r * math.cos(a), r * math.sin(a), z) for a in ang])
    wall.append(ib)
    cb = vid(0, 0, 0)
    ct = vid(0, 0, D)

    def quad(a, b, c, d):
        faces.append((a, b, c))
        faces.append((a, c, d))

    for i in range(n):
        j = (i + 1) % n
        quad(ob[i], ob[j], ot[j], ot[i])
        quad(ot[i], ot[j], it[j], it[i])
        for a, b in zip(wall, wall[1:]):
            quad(a[i], a[j], b[j], b[i])
        faces.append((ob[j], ob[i], cb))
        faces.append((ib[i], ib[j], ct))
    base = core.Mesh(np.array(verts, float), np.array(faces, np.int32))
    cen = base.vertices[base.faces].mean(axis=1)
    a = np.arctan2(cen[:, 1], cen[:, 0])
    rad = np.hypot(cen[:, 0], cen[:, 1])
    bottom = (np.abs(cen[:, 2] - D) < 1e-6) & (rad < r + 0.2)
    wall_mask = (rad < r + 0.2) & (rad > r - 0.2)
    depth = D + 1.2 + 0.5 * np.cos(4.0 * a) + 0.2 * np.sin(9.0 * a)
    upper = wall_mask & (cen[:, 2] < depth) & (cen[:, 2] > D - 0.01)
    damaged = core.Mesh(base.vertices.copy(), base.faces[~(bottom | upper)].astype(np.int32))
    solid_volume = 0.5 * n * R * R * math.sin(2 * math.pi / n) * H
    return damaged, solid_volume


def plate_with_ragged_hole(
    N: int = 24,
    half: float = 10.0,
    thick: float = 2.0,
    hole_r: float = 2.5,
    seed: int = 5,
) -> tuple[core.Mesh, list[int]]:
    rng = np.random.default_rng(seed)
    xs = np.linspace(-half, half, N + 1)
    verts: list[tuple[float, float, float]] = []
    top: dict[tuple[int, int], int] = {}
    bottom: dict[tuple[int, int], int] = {}
    for j in range(N + 1):
        for i in range(N + 1):
            top[(i, j)] = len(verts)
            verts.append((xs[i], xs[j], 0.0))
    for j in range(N + 1):
        for i in range(N + 1):
            bottom[(i, j)] = len(verts)
            verts.append((xs[i], xs[j], -thick))
    faces: list[tuple[int, int, int]] = []
    for j in range(N):
        for i in range(N):
            a, b, c, d = top[(i, j)], top[(i + 1, j)], top[(i + 1, j + 1)], top[(i, j + 1)]
            faces += [(a, b, c), (a, c, d)]
            a, b, c, d = bottom[(i, j)], bottom[(i, j + 1)], bottom[(i + 1, j + 1)], bottom[(i + 1, j)]
            faces += [(a, b, c), (a, c, d)]
    for i in range(N):
        for tp, bt in (
            ([top[(i, 0)], top[(i + 1, 0)]], [bottom[(i, 0)], bottom[(i + 1, 0)]]),
            ([top[(N, i)], top[(N, i + 1)]], [bottom[(N, i)], bottom[(N, i + 1)]]),
            ([top[(N - i, N)], top[(N - i - 1, N)]], [bottom[(N - i, N)], bottom[(N - i - 1, N)]]),
            ([top[(0, N - i)], top[(0, N - i - 1)]], [bottom[(0, N - i)], bottom[(0, N - i - 1)]]),
        ):
            t0, t1 = tp
            b0, b1 = bt
            faces += [(t0, b0, b1), (t0, b1, t1)]
    v = np.array(verts, dtype=float)
    f = np.array(faces, dtype=np.int64)
    vf = v[f]
    on_top = np.abs(vf[:, :, 2]) < 1e-9
    inside = on_top & (np.hypot(vf[:, :, 0], vf[:, :, 1]) < hole_r)
    f = f[~inside.any(axis=1)]
    lp = max(core.boundary_loops(f, len(v)), key=len)
    for vi in lp:
        x, y, _ = v[vi]
        r = math.hypot(x, y)
        ang = math.atan2(y, x)
        v[vi, 2] += 0.45 * math.sin(3.0 * ang) + rng.normal(0, 0.25)
        s = (r + 0.35 * math.sin(7.0 * ang)) / max(r, 1e-9)
        v[vi, 0] *= s
        v[vi, 1] *= s
    return core.Mesh(v, f.astype(np.int32)), lp


def plate_mesh(xs, ys, thick: float, hole_pred=None) -> core.Mesh:
    nx, ny = len(xs) - 1, len(ys) - 1
    verts = []
    top = {}
    bottom = {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            top[(i, j)] = len(verts)
            verts.append((x, y, 0.0))
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            bottom[(i, j)] = len(verts)
            verts.append((x, y, -thick))
    faces = []
    for j in range(ny):
        for i in range(nx):
            cx = 0.5 * (xs[i] + xs[i + 1])
            cy = 0.5 * (ys[j] + ys[j + 1])
            a, b, c, d = top[(i, j)], top[(i + 1, j)], top[(i + 1, j + 1)], top[(i, j + 1)]
            if hole_pred is None or not hole_pred(cx, cy):
                faces += [(a, b, c), (a, c, d)]
            a, b, c, d = bottom[(i, j)], bottom[(i, j + 1)], bottom[(i + 1, j + 1)], bottom[(i + 1, j)]
            faces += [(a, b, c), (a, c, d)]

    def side(tp, bt):
        t0, t1 = tp
        b0, b1 = bt
        faces.append((t0, b0, b1))
        faces.append((t0, b1, t1))

    for i in range(nx):
        side([top[(i, 0)], top[(i + 1, 0)]], [bottom[(i, 0)], bottom[(i + 1, 0)]])
        side([top[(nx - i, ny)], top[(nx - i - 1, ny)]], [bottom[(nx - i, ny)], bottom[(nx - i - 1, ny)]])
    for j in range(ny):
        side([top[(nx, j)], top[(nx, j + 1)]], [bottom[(nx, j)], bottom[(nx, j + 1)]])
        side([top[(0, ny - j)], top[(0, ny - j - 1)]], [bottom[(0, ny - j)], bottom[(0, ny - j - 1)]])
    return core.Mesh(np.array(verts, dtype=float), np.array(faces, dtype=np.int64))


def plane_cut_fixture() -> tuple[core.Mesh, core.Mesh]:
    xs = np.linspace(-10.0, 10.0, 41)
    clean = plate_mesh(xs, xs, 2.0)
    damaged = plate_mesh(xs, xs, 2.0, lambda x, y: math.hypot(x, y) < 1.5)
    return damaged, clean


def variable_seam_fixture() -> tuple[core.Mesh, core.Mesh]:
    xs = np.array(
        [-10, -9, -8, -7, -6, -5, -4, -3, -2, -1.75, -1.5, -1.25, -1.0, -0.75,
         -0.5, -0.25, 0.0, 0.75, 1.5, 2.25, 3.0, 4, 5, 6, 7, 8, 9, 10],
        dtype=float,
    )
    ys = np.arange(-10.0, 10.001, 0.5)
    clean = plate_mesh(xs, ys, 2.0)
    damaged = plate_mesh(
        xs, ys, 2.0, lambda x, y: (-1.5 < x < 0.0) and (-1.5 < y < 1.5)
    )
    return damaged, clean


def sphere_cut_fixture() -> tuple[core.Mesh, core.Mesh]:
    radius = 20.0
    hole_radius = 1.5
    mesh = trimesh.creation.icosphere(subdivisions=6, radius=radius)
    clean = core.weld_exact(mesh.vertices, mesh.faces)
    centers = mesh.triangles_center
    keep = ~(
        centers[:, 2]
        > radius * math.cos(math.asin(hole_radius / radius))
    )
    damaged = core.weld_exact(mesh.vertices, mesh.faces[keep])
    return damaged, clean


def cylinder_cut_fixture() -> tuple[core.Mesh, core.Mesh]:
    radius, zmin, zmax = 20.0, -10.0, 10.0
    sections, rows = 252, 40
    verts = []
    idx = {}
    for j in range(rows + 1):
        z = zmin + (zmax - zmin) * j / rows
        for i in range(sections):
            ang = 2.0 * math.pi * i / sections
            idx[(i, j)] = len(verts)
            verts.append((radius * math.cos(ang), radius * math.sin(ang), z))
    top_center = len(verts)
    verts.append((0.0, 0.0, zmax))
    bottom_center = len(verts)
    verts.append((0.0, 0.0, zmin))
    faces = []
    for j in range(rows):
        for i in range(sections):
            i2 = (i + 1) % sections
            a, b, c, d = idx[(i, j)], idx[(i2, j)], idx[(i2, j + 1)], idx[(i, j + 1)]
            faces += [(a, b, c), (a, c, d)]
    for i in range(sections):
        i2 = (i + 1) % sections
        faces.append((top_center, idx[(i, rows)], idx[(i2, rows)]))
        faces.append((bottom_center, idx[(i2, 0)], idx[(i, 0)]))
    v = np.asarray(verts, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    clean = core.Mesh(v.copy(), f.copy())
    centers = v[f].mean(axis=1)
    ang = np.arctan2(centers[:, 1], centers[:, 0])
    dist = np.sqrt((radius * ang) ** 2 + centers[:, 2] ** 2)
    damaged = core.Mesh(v, f[~(dist < 1.5)])
    return damaged, clean


def edge_cut_fixture() -> tuple[core.Mesh, core.Mesh]:
    box_mesh = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
    v, f = trimesh.remesh.subdivide_to_size(
        box_mesh.vertices, box_mesh.faces, max_edge=0.5
    )
    clean = core.weld_exact(np.asarray(v, float), np.asarray(f, np.int64))
    centers = clean.vertices[clean.faces].mean(axis=1)
    dist = np.sqrt(
        (centers[:, 0] - 10.0) ** 2
        + (centers[:, 1] - 10.0) ** 2
        + centers[:, 2] ** 2
    )
    damaged = core.Mesh(clean.vertices.copy(), clean.faces[~(dist < 1.5)].copy())
    return damaged, clean


def two_wall_gap_fixture(gap: float = 0.5) -> tuple[core.Mesh, core.Mesh]:
    xs = np.linspace(-10.0, 10.0, 41)
    bottom_clean = plate_mesh(xs, xs, 1.0)
    bottom_damaged = plate_mesh(xs, xs, 1.0, lambda x, y: math.hypot(x, y) < 1.5)
    top = trimesh.creation.box(extents=(20.0, 20.0, 1.0))
    top.apply_translation((0.0, 0.0, gap + 0.5))
    tv = np.asarray(top.vertices, float)
    tf = np.asarray(top.faces, np.int64)

    def combine(plate: core.Mesh) -> core.Mesh:
        return core.Mesh(
            np.vstack([plate.vertices, tv]),
            np.vstack([plate.faces, tf + len(plate.vertices)]),
        )

    return combine(bottom_damaged), combine(bottom_clean)


def subdivided_box(extent: float = 10.0, max_edge: float = 1.0) -> core.Mesh:
    box_mesh = trimesh.creation.box(extents=[extent, extent, extent])
    v, f = trimesh.remesh.subdivide_to_size(
        box_mesh.vertices, box_mesh.faces, max_edge=max_edge
    )
    return core.weld_exact(np.asarray(v), np.asarray(f))


def box(size: float = 20.0, center=(0.0, 0.0, 0.0)) -> core.Mesh:
    m = trimesh.creation.box(extents=(size, size, size))
    m.apply_translation(center)
    return core.Mesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32))


def overlapping_boxes() -> core.Mesh:
    a = box(20.0, (0.0, 0.0, 0.0))
    b = box(20.0, (10.0, 5.0, 5.0))
    return core.Mesh(
        np.vstack([a.vertices, b.vertices]),
        np.vstack([a.faces, b.faces + len(a.vertices)]),
    )


def open_tube(radius: float = 10.0, height: float = 40.0, sections: int = 64) -> core.Mesh:
    cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    faces = cyl.faces[np.abs(cyl.triangles_center[:, 2]) < height * 0.4]
    tube = trimesh.Trimesh(cyl.vertices, faces, process=False)
    tube.remove_unreferenced_vertices()
    return core.weld_exact(np.asarray(tube.vertices), np.asarray(tube.faces))


def oval_tube(
    radius: float = 10.0,
    height: float = 20.0,
    sections: int = 64,
    flatten: float = 0.5,
) -> core.Mesh:
    tube = open_tube(radius=radius, height=height, sections=sections)
    vertices = tube.vertices.copy()
    vertices[:, 1] *= flatten
    return core.Mesh(vertices, tube.faces.copy())


def branched_boundary() -> core.Mesh:
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int32)
    return core.Mesh(vertices, faces)


def pipe_wall_defect(
    radius: float = 10.0,
    height: float = 40.0,
    sections: int = 64,
    rows: int = 17,
    defect_radius: float = 3.0,
    seed: int = 4,
) -> tuple[core.Mesh, core.Mesh, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    zs = np.linspace(0.0, height, rows)
    verts = np.array(
        [(radius * np.cos(a), radius * np.sin(a), z) for z in zs for a in angles]
    )
    faces = []
    for r in range(rows - 1):
        for s in range(sections):
            a = r * sections + s
            b = r * sections + (s + 1) % sections
            c = (r + 1) * sections + s
            d = (r + 1) * sections + (s + 1) % sections
            faces.append((a, b, d))
            faces.append((a, d, c))
    faces = np.asarray(faces, dtype=np.int64)
    centers = verts[faces].mean(axis=1)
    rng = np.random.default_rng(seed)
    dist = np.linalg.norm(centers - np.array([radius, 0.0, height / 2.0]), axis=1)
    keep = ~(dist < defect_radius + rng.normal(0.0, 0.5, len(centers)))
    clean = core.Mesh(verts, faces)
    defect = core.Mesh(verts, faces[keep].astype(np.int32))
    return clean, defect, np.flatnonzero(~keep)


def pipe_wall_hole(
    radius: float = 10.0,
    height: float = 40.0,
    sections: int = 64,
    rows: int = 41,
    hole_radius: float = 10.0,
) -> core.Mesh:
    angles = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    zs = np.linspace(0.0, height, rows)
    verts = np.array(
        [(radius * np.cos(a), radius * np.sin(a), z) for z in zs for a in angles]
    )
    faces = []
    for r in range(rows - 1):
        for s in range(sections):
            a = r * sections + s
            b = r * sections + (s + 1) % sections
            c = (r + 1) * sections + s
            d = (r + 1) * sections + (s + 1) % sections
            faces.append((a, b, d))
            faces.append((a, d, c))
    faces = np.asarray(faces, dtype=np.int64)
    centers = verts[faces].mean(axis=1)
    dist = np.linalg.norm(centers - np.array([radius, 0.0, height / 2.0]), axis=1)
    keep = ~(dist < hole_radius)
    return core.Mesh(verts, faces[keep].astype(np.int32))


def noisy_sphere(
    radius: float = 20.0,
    subdivisions: int = 4,
    sigma: float = 0.15,
    seed: int = 42,
) -> tuple[core.Mesh, core.Mesh]:
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    clean = core.Mesh(
        np.asarray(sphere.vertices, float), np.asarray(sphere.faces, np.int32)
    )
    rng = np.random.default_rng(seed)
    v = clean.vertices.copy()
    dirs = v / np.linalg.norm(v, axis=1, keepdims=True)
    v += dirs * rng.normal(0.0, sigma, (len(v), 1))
    return clean, core.Mesh(v, clean.faces.copy())


def channel_body(
    outer_radius: float = 5.0,
    channel_radius: float = 1.0,
    height: float = 10.0,
    sections: int = 96,
    rows: int = 20,
) -> core.Mesh:
    angles = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    zs = np.linspace(0.0, height, rows + 1)
    verts = []
    faces = []

    def add_vertex(x: float, y: float, z: float) -> int:
        verts.append((x, y, z))
        return len(verts) - 1

    def quad(a: int, b: int, c: int, d: int) -> None:
        faces.append((a, b, c))
        faces.append((a, c, d))

    outer = [
        [add_vertex(outer_radius * np.cos(a), outer_radius * np.sin(a), z) for a in angles]
        for z in zs
    ]
    inner = [
        [add_vertex(channel_radius * np.cos(a), channel_radius * np.sin(a), z) for a in angles]
        for z in zs
    ]
    for k in range(rows):
        for i in range(sections):
            j = (i + 1) % sections
            quad(outer[k][i], outer[k][j], outer[k + 1][j], outer[k + 1][i])
            quad(inner[k][i], inner[k + 1][i], inner[k + 1][j], inner[k][j])
    for i in range(sections):
        j = (i + 1) % sections
        quad(outer[0][i], inner[0][i], inner[0][j], outer[0][j])
        quad(outer[-1][i], outer[-1][j], inner[-1][j], inner[-1][i])
    return core.Mesh(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32))

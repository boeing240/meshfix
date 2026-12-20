import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

import sys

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


def subdivided_box(extent: float = 10.0, max_edge: float = 1.0) -> core.Mesh:
    box = trimesh.creation.box(extents=[extent, extent, extent])
    v, f = trimesh.remesh.subdivide_to_size(
        box.vertices, box.faces, max_edge=max_edge
    )
    return core.weld_exact(np.asarray(v), np.asarray(f))


class CoreTests(unittest.TestCase):
    def test_diagnose_finds_defects(self):
        mesh = defective_sphere()
        d = core.diagnose(mesh)
        self.assertFalse(d.watertight)
        self.assertGreater(d.boundary_edges, 0)
        self.assertGreaterEqual(d.components, 2)
        self.assertGreaterEqual(len(d.holes), 1)

    def test_repair_makes_printable(self):
        mesh = defective_sphere()
        fixed, report = core.repair(mesh)
        d = report.after
        self.assertTrue(d.watertight, d)
        self.assertEqual(d.components, 1)
        self.assertEqual(d.holes, [])
        self.assertGreater(d.volume, 3.0)
        self.assertLess(d.volume, 5.0)
        self.assertGreater(report.removed_components, 0)
        self.assertGreater(report.holes_closed, 0)
        self.assertTrue(report.steps)
        self.assertEqual(report.skipped, [])

    def test_taubin_reduces_noise(self):
        mesh = trimesh.creation.icosphere(subdivisions=4)
        rng = np.random.default_rng(3)
        noisy = core.Mesh(
            mesh.vertices + rng.normal(0, 0.01, mesh.vertices.shape),
            mesh.faces.copy(),
        )
        before = np.abs(np.linalg.norm(noisy.vertices, axis=1) - 1.0).mean()
        smoothed = core.taubin_smooth(noisy, iterations=15)
        after = np.abs(np.linalg.norm(smoothed.vertices, axis=1) - 1.0).mean()
        self.assertLess(after, before * 0.7)

    def test_smooth_keeps_box_shape_and_sharp_edges(self):
        src = subdivided_box()
        rng = np.random.default_rng(5)
        noisy = core.Mesh(
            src.vertices + rng.normal(0, 0.02, src.vertices.shape), src.faces.copy()
        )
        smoothed = core.taubin_smooth(noisy, iterations=10)
        after = core.diagnose(smoothed)
        self.assertTrue(after.watertight)
        for s in after.size:
            self.assertAlmostEqual(s, 10.0, delta=0.15)
        self.assertAlmostEqual(after.volume, 1000.0, delta=5.0)
        corners = np.all(np.abs(noisy.vertices) > 4.8, axis=1)
        self.assertEqual(int(corners.sum()), 8)
        disp = np.linalg.norm(smoothed.vertices - noisy.vertices, axis=1)
        self.assertLess(float(disp[corners].max()), 1e-9)
        self.assertGreater(int((disp > 1e-6).sum()), 500)

        def plane_dev(v: np.ndarray) -> float:
            return float(np.abs(5.0 - np.abs(v).max(axis=1)).mean())

        self.assertLess(plane_dev(smoothed.vertices), plane_dev(noisy.vertices) * 0.8)

    def test_smooth_keeps_coarse_box_unchanged(self):
        box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
        src = core.weld_exact(box.vertices, box.faces)
        smoothed = core.taubin_smooth(src, iterations=10)
        self.assertLess(
            float(np.abs(smoothed.vertices - src.vertices).max()), 1e-9
        )
        self.assertAlmostEqual(core.diagnose(smoothed).volume, 1000.0, delta=0.01)

    def test_smooth_pins_open_boundary(self):
        mesh = trimesh.creation.icosphere(subdivisions=3)
        mesh.update_faces(~(mesh.triangles_center[:, 0] > 0.5))
        mesh.remove_unreferenced_vertices()
        src = core.weld_exact(mesh.vertices, mesh.faces)
        loops = core.boundary_loops(src.faces, len(src.vertices))
        boundary = np.unique(np.concatenate(loops))
        rng = np.random.default_rng(4)
        noisy = core.Mesh(
            src.vertices + rng.normal(0, 0.01, src.vertices.shape), src.faces.copy()
        )
        smoothed = core.taubin_smooth(noisy, iterations=10)
        self.assertLess(
            float(
                np.abs(
                    smoothed.vertices[boundary] - noisy.vertices[boundary]
                ).max()
            ),
            1e-9,
        )
        inner = np.setdiff1d(np.arange(len(src.vertices)), boundary)
        self.assertGreater(
            float(
                np.linalg.norm(
                    smoothed.vertices[inner] - noisy.vertices[inner], axis=1
                ).mean()
            ),
            1e-4,
        )

    def test_smooth_selected_keeps_edges_and_outside(self):
        src = subdivided_box()
        rng = np.random.default_rng(5)
        noisy = core.Mesh(
            src.vertices + rng.normal(0, 0.02, src.vertices.shape), src.faces.copy()
        )
        centers = noisy.vertices[noisy.faces].mean(axis=1)
        mask = centers[:, 2] > 3.0
        smoothed = core.smooth_selected(noisy, mask, iterations=5)
        outside = np.setdiff1d(
            np.arange(len(noisy.vertices)), np.unique(noisy.faces[mask])
        )
        self.assertLess(
            float(
                np.abs(
                    smoothed.vertices[outside] - noisy.vertices[outside]
                ).max()
            ),
            1e-9,
        )
        sel_verts = np.unique(noisy.faces[mask])
        on_edge = np.sort(np.abs(noisy.vertices[sel_verts]), axis=1)[:, 1] > 4.7
        self.assertGreater(int(on_edge.sum()), 0)
        self.assertLess(
            float(
                np.abs(
                    smoothed.vertices[sel_verts[on_edge]]
                    - noisy.vertices[sel_verts[on_edge]]
                ).max()
            ),
            1e-9,
        )
        self.assertGreater(
            float(
                np.abs(
                    smoothed.vertices[sel_verts] - noisy.vertices[sel_verts]
                ).max()
            ),
            1e-4,
        )

    def test_repair_smoothing_keeps_box_shape(self):
        src = subdivided_box()
        centers = src.vertices[src.faces].mean(axis=1)
        hole = int(
            np.argmin(np.linalg.norm(centers - np.array([0.0, 0.0, 5.0]), axis=1))
        )
        keep = np.arange(len(src.faces)) != hole
        holed = core.Mesh(src.vertices.copy(), src.faces[keep])
        repaired, report = core.repair(
            holed, core.RepairParams(smooth_iterations=10, max_hole_diameter=5.0)
        )
        d = core.diagnose(repaired)
        self.assertTrue(d.watertight, d)
        for s in d.size:
            self.assertAlmostEqual(s, 10.0, delta=0.05)
        self.assertAlmostEqual(d.volume, 1000.0, delta=5.0)
        self.assertTrue(any("smoothing" in step for step in report.steps))

    def test_decimate_keeps_watertight(self):
        mesh = trimesh.creation.icosphere(subdivisions=4)
        src = core.Mesh(mesh.vertices.copy(), mesh.faces.copy())
        out = core.decimate(src, 1000)
        self.assertLessEqual(len(out.faces), 1100)
        self.assertTrue(core.diagnose(out).watertight)

    def test_fill_holes_own_filler(self):
        mesh = trimesh.creation.icosphere(subdivisions=4)
        mesh.update_faces(~(mesh.triangles_center[:, 0] > 0.85))
        mesh.remove_unreferenced_vertices()
        src = core.weld_exact(mesh.vertices, mesh.faces)
        self.assertFalse(core.diagnose(src).watertight)
        filled, count = core.fill_holes(src, max_edges=500)
        self.assertEqual(count, 1)
        d = core.diagnose(filled)
        self.assertTrue(d.watertight, d)
        self.assertAlmostEqual(d.volume, 4.18, delta=0.3)

    def test_fill_holes_splits_pinched_boundary_loop(self):
        mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
        faces = mesh.faces.copy()
        pair = None
        for i in range(len(faces)):
            for j in range(i + 1, len(faces)):
                if len(set(faces[i]) & set(faces[j])) == 1:
                    pair = (i, j)
                    break
            if pair:
                break
        self.assertIsNotNone(pair)
        keep = np.ones(len(faces), dtype=bool)
        keep[list(pair)] = False
        src = core.weld_exact(mesh.vertices, faces[keep])
        loops = core.boundary_loops(src.faces, len(src.vertices))
        self.assertEqual(len(loops), 1)
        self.assertEqual(len(loops[0]), 6)
        self.assertEqual(len(set(loops[0])), 5)
        filled, count = core.fill_holes(src)
        self.assertEqual(count, 2)
        d = core.diagnose(filled)
        self.assertTrue(d.watertight, d)
        self.assertEqual(d.non_manifold_edges, 0)
        self.assertEqual(len(filled.faces), len(src.faces) + 2)
        keys = {tuple(sorted(face)) for face in filled.faces.tolist()}
        self.assertEqual(len(keys), len(filled.faces))

    def test_diagnose_ignores_flap_triangle(self):
        mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
        vertices = np.vstack([mesh.vertices, [[0.0, 0.0, 3.0]]])
        faces = np.vstack([mesh.faces, [[0, 6, 8]]])
        src = core.Mesh(vertices, faces)
        loops = core.boundary_loops(src.faces, len(vertices))
        self.assertEqual(len(loops), 1)
        self.assertEqual(len(loops[0]), 3)
        d = core.diagnose(src)
        self.assertEqual(d.holes, [])
        self.assertEqual(d.hole_info, [])

    def test_fill_holes_nonplanar_loop_uses_3d_triangulation(self):
        src = folded_fan_with_twisted_rim()
        self.assertEqual(len(core.boundary_loops(src.faces, len(src.vertices))), 1)
        filled, count = core.fill_holes(src)
        self.assertEqual(count, 1)
        d = core.diagnose(filled)
        self.assertTrue(d.watertight, d)
        self.assertEqual(len(filled.faces), len(src.faces) + 38)

    def test_fill_holes_thick_wall_ragged_rim_flush(self):
        src, base_volume = thick_ring_with_ragged_hole()
        self.assertFalse(core.diagnose(src).watertight)
        filled, count = core.fill_holes(src)
        self.assertEqual(count, 1)
        d = core.diagnose(filled)
        self.assertTrue(d.watertight, d)
        self.assertAlmostEqual(d.volume, base_volume, delta=base_volume * 0.05)
        patch = filled.faces[len(src.faces):]
        patch_z = filled.vertices[patch][:, :, 2].mean(axis=1)
        self.assertGreater(float(patch_z.min()), 2.5)

    def test_fill_holes_ragged_recess_caps_opening(self):
        src, solid_volume = cup_with_ragged_recess()
        self.assertFalse(core.diagnose(src).watertight)
        filled, count = core.fill_holes(src)
        self.assertEqual(count, 1)
        d = core.diagnose(filled)
        self.assertTrue(d.watertight, d)
        self.assertAlmostEqual(d.volume, solid_volume, delta=solid_volume * 0.05)
        top = filled.vertices[filled.faces][:, :, 2] > 3.9
        self.assertGreater(int(top.all(axis=1).sum()), 0)

    def test_delete_and_smooth_selection(self):
        mesh = trimesh.creation.icosphere(subdivisions=3)
        src = core.Mesh(mesh.vertices.copy(), mesh.faces.copy())
        mask = np.zeros(len(src.faces), dtype=bool)
        mask[:50] = True
        smoothed = core.smooth_selected(src, mask, iterations=3)
        self.assertEqual(len(smoothed.faces), len(src.faces))
        deleted = core.delete_faces(src, mask)
        self.assertEqual(len(deleted.faces), len(src.faces) - 50)

    def test_place_on_bed(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.apply_translation([10.0, -4.0, 7.0])
        src = core.Mesh(mesh.vertices.copy(), mesh.faces.copy())
        placed = core.place_on_bed(src)
        self.assertAlmostEqual(float(placed.vertices[:, 2].min()), 0.0, places=5)
        center = (placed.vertices.min(axis=0) + placed.vertices.max(axis=0)) / 2
        self.assertAlmostEqual(float(center[0]), 0.0, places=5)
        self.assertAlmostEqual(float(center[1]), 0.0, places=5)

    def test_stl_roundtrip(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        src = core.Mesh(mesh.vertices.copy(), mesh.faces.copy())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.stl"
            core.save_stl(src, path)
            loaded = core.load_mesh(path)
        self.assertEqual(len(loaded.faces), len(src.faces))
        self.assertTrue(core.diagnose(loaded).watertight)

    def test_keep_largest_component(self):
        mesh = defective_sphere(subdivisions=3)
        kept = core.keep_largest_component(mesh)
        d = core.diagnose(kept)
        self.assertEqual(d.components, 1)
        self.assertLess(len(kept.faces), len(mesh.faces))

    def test_remove_loose_parts(self):
        main = trimesh.creation.icosphere(subdivisions=3)
        small = trimesh.creation.box(extents=[0.2, 0.2, 0.2])
        small.apply_translation([5.0, 0.0, 0.0])
        big = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        big.apply_translation([-5.0, 0.0, 0.0])
        combined = trimesh.util.concatenate([main, small, big])
        src = core.weld_exact(combined.vertices, combined.faces)
        self.assertEqual(core.diagnose(src).components, 3)
        kept, shells, faces = core.remove_loose_parts(src)
        d = core.diagnose(kept)
        self.assertEqual(d.components, 1)
        self.assertTrue(d.watertight, d)
        self.assertEqual(shells, 2)
        self.assertEqual(faces, len(src.faces) - len(kept.faces))
        self.assertAlmostEqual(d.volume, 4.18, delta=0.1)
        single = core.weld_exact(main.vertices, main.faces)
        same, shells2, faces2 = core.remove_loose_parts(single)
        self.assertEqual((shells2, faces2), (0, 0))
        self.assertEqual(len(same.faces), len(single.faces))

    def test_front_facing_keeps_only_camera_side(self):
        box = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
        src = core.weld_exact(box.vertices, box.faces)
        centers = src.vertices[src.faces].mean(axis=1)
        top = core.front_facing(src, eye=np.array([0.0, 0.0, 10.0]))
        self.assertEqual(int(top.sum()), 2)
        self.assertTrue(np.all(centers[top, 2] > 0.9))
        parallel = core.front_facing(src, view_dir=np.array([0.0, 0.0, -1.0]))
        self.assertTrue(np.array_equal(top, parallel))
        hidden = core.front_facing(
            src, face_mask=centers[:, 2] < -0.9, eye=np.array([0.0, 0.0, 10.0])
        )
        self.assertFalse(hidden.any())
        sphere = trimesh.creation.icosphere(subdivisions=3)
        ball = core.Mesh(sphere.vertices.copy(), sphere.faces.copy())
        front = core.front_facing(ball, eye=np.array([10.0, 0.0, 0.0]))
        self.assertGreater(int(front.sum()), 0)
        self.assertLess(int(front.sum()), len(ball.faces) // 2)
        self.assertTrue(
            np.all(ball.vertices[ball.faces[front]].mean(axis=1)[:, 0] > 0.0)
        )

    def test_part_index_crease_regions(self):
        box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
        src = core.weld_exact(box.vertices, box.faces)
        top = int(np.argmax(src.vertices[src.faces].mean(axis=1)[:, 2]))
        mask = core.select_part(src, top)
        self.assertTrue(mask[top])
        self.assertEqual(int(mask.sum()), 2)
        cyl = trimesh.creation.cylinder(radius=5.0, height=10.0, sections=32)
        cmesh = core.weld_exact(cyl.vertices, cyl.faces)
        centers = cmesh.vertices[cmesh.faces].mean(axis=1)
        index = core.PartIndex(cmesh)
        side = int(np.argmax(np.abs(centers[:, 2]) < 4.0))
        cmask = index.region(side)
        self.assertEqual(int(cmask.sum()), 64)
        self.assertTrue(np.all(np.abs(centers[cmask, 2]) < 4.9))
        cap = int(np.argmax(centers[:, 2]))
        capmask = index.region(cap)
        self.assertEqual(int(capmask.sum()), 32)
        self.assertTrue(np.all(centers[capmask, 2] > 4.9))

    def test_part_index_smooth_shell_limits_spread(self):
        sphere = trimesh.creation.icosphere(subdivisions=3)
        src = core.weld_exact(sphere.vertices, sphere.faces)
        index = core.PartIndex(src)
        mask = index.region(0)
        self.assertTrue(mask[0])
        self.assertGreater(int(mask.sum()), 50)
        self.assertLess(int(mask.sum()), len(src.faces) // 2)
        second = index.region(100)
        self.assertTrue(second[100])
        self.assertGreater(int(second.sum()), 50)
        self.assertLess(int(second.sum()), len(src.faces) // 2)

    def test_reconstruct_poisson_closes_hole(self):
        mesh = trimesh.creation.icosphere(subdivisions=3)
        mesh.update_faces(~(mesh.triangles_center[:, 0] > 0.85))
        mesh.remove_unreferenced_vertices()
        src = core.weld_exact(mesh.vertices, mesh.faces)
        self.assertFalse(core.diagnose(src).watertight)
        out = core.reconstruct_poisson(src, depth=6)
        d = core.diagnose(out)
        self.assertTrue(d.watertight, d)
        self.assertAlmostEqual(d.volume, 4.18, delta=0.5)

    def test_hole_size_threshold_skips_large_holes(self):
        mesh, _ = plate_with_ragged_hole()
        d = core.diagnose(mesh)
        self.assertEqual(len(d.holes), 1)
        self.assertAlmostEqual(d.hole_diameters[0], 5.5, delta=0.5)
        kept, count = core.fill_holes(mesh, max_diameter=3.0)
        self.assertEqual(count, 0)
        self.assertEqual(len(core.diagnose(kept).holes), 1)
        filled, count = core.fill_holes(mesh, max_diameter=8.0)
        self.assertEqual(count, 1)
        d2 = core.diagnose(filled)
        self.assertTrue(d2.watertight, d2)
        self.assertAlmostEqual(d2.volume, 800.0, delta=16.0)

    def test_repair_respects_hole_size_limit(self):
        mesh, _ = plate_with_ragged_hole()
        _, report = core.repair(
            mesh, core.RepairParams(max_hole_diameter=3.0, smooth_iterations=0)
        )
        self.assertEqual(report.holes_closed, 0)
        self.assertEqual(report.holes_left, 1)
        fixed, report = core.repair(
            mesh, core.RepairParams(max_hole_diameter=8.0, smooth_iterations=0)
        )
        self.assertEqual(report.holes_closed, 1)
        self.assertTrue(report.after.watertight, report.after)

    def test_repair_flag_fill_holes_off(self):
        mesh = defective_sphere()
        fixed, report = core.repair(
            mesh, core.RepairParams(fill_holes=False, smooth=False)
        )
        self.assertEqual(report.holes_closed, 0)
        self.assertGreater(report.holes_left, 0)
        self.assertFalse(report.after.watertight)
        self.assertIn("Fill holes", report.skipped)

    def test_repair_flags_off_keeps_input(self):
        box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
        verts = np.vstack([box.vertices, box.vertices[:2]])
        faces = np.vstack([box.faces, box.faces[:1]])
        raw = core.Mesh(verts.astype(float), faces.astype(np.int32))
        fixed, report = core.repair(
            raw,
            core.RepairParams(
                weld=False,
                remove_fragments=False,
                repair_non_manifold=False,
                fill_holes=False,
                smooth=False,
                simplify=False,
            ),
        )
        self.assertEqual(len(fixed.faces), len(raw.faces))
        self.assertEqual(len(fixed.vertices), len(raw.vertices))
        self.assertEqual(
            report.skipped,
            [
                "Clean up",
                "Remove small fragments",
                "Repair topology",
                "Fill holes",
                "Smooth",
                "Simplify",
            ],
        )
        fixed2, _ = core.repair(raw, core.RepairParams(smooth=False))
        self.assertLess(len(fixed2.faces), len(raw.faces))

    def test_repair_flag_remove_fragments_off(self):
        mesh = defective_sphere()
        _, report = core.repair(
            mesh,
            core.RepairParams(remove_fragments=False, fill_holes=False, smooth=False),
        )
        self.assertEqual(report.removed_components, 0)
        self.assertIn("Remove small fragments", report.skipped)
        self.assertGreaterEqual(report.after.components, 2)

    def test_repair_flag_non_manifold_off(self):
        box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
        v = np.vstack([box.vertices, [[0.0, 0.0, 8.0]]])
        fin = np.array([[box.faces[0][0], box.faces[0][1], 8]], dtype=np.int32)
        raw = core.Mesh(v.astype(float), np.vstack([box.faces, fin]).astype(np.int32))
        self.assertGreater(core.diagnose(raw).non_manifold_edges, 0)
        fixed, report = core.repair(
            raw,
            core.RepairParams(
                repair_non_manifold=False, fill_holes=False, smooth=False
            ),
        )
        self.assertIn("Repair topology", report.skipped)
        self.assertGreater(core.diagnose(fixed).non_manifold_edges, 0)
        fixed2, _ = core.repair(raw, core.RepairParams(fill_holes=False, smooth=False))
        self.assertEqual(core.diagnose(fixed2).non_manifold_edges, 0)

    def test_repair_flag_smooth_off(self):
        src = subdivided_box()
        rng = np.random.default_rng(5)
        noisy = core.Mesh(
            src.vertices + rng.normal(0, 0.02, src.vertices.shape), src.faces.copy()
        )
        base = dict(
            weld=False,
            remove_fragments=False,
            repair_non_manifold=False,
            fill_holes=False,
            simplify=False,
        )
        fixed, report = core.repair(noisy, core.RepairParams(smooth=False, **base))
        self.assertIn("Smooth", report.skipped)
        self.assertTrue(np.array_equal(fixed.vertices, noisy.vertices))
        smoothed, report2 = core.repair(noisy, core.RepairParams(smooth=True, **base))
        self.assertFalse(np.array_equal(smoothed.vertices, noisy.vertices))
        self.assertIn("Shape-preserving smoothing: 10 steps", report2.steps)

    def test_repair_flag_simplify_off(self):
        sphere = trimesh.creation.icosphere(subdivisions=4)
        src = core.weld_exact(sphere.vertices, sphere.faces)
        base = dict(
            weld=False,
            remove_fragments=False,
            repair_non_manifold=False,
            fill_holes=False,
            smooth=False,
            decimate_threshold=1000,
            decimate_target=1000,
        )
        fixed, report = core.repair(src, core.RepairParams(simplify=False, **base))
        self.assertEqual(len(fixed.faces), len(src.faces))
        self.assertIn("Simplify", report.skipped)
        reduced, _ = core.repair(src, core.RepairParams(simplify=True, **base))
        self.assertLessEqual(len(reduced.faces), 1000)
        self.assertGreater(len(reduced.faces), 900)

    def test_smooth_boundary_and_fill(self):
        mesh, lp = plate_with_ragged_hole()
        mask = np.isin(mesh.faces, lp).any(axis=1)

        def roughness(pts: np.ndarray) -> float:
            lap = pts - 0.5 * (np.roll(pts, 1, axis=0) + np.roll(pts, -1, axis=0))
            return float(np.linalg.norm(lap, axis=1).mean())

        before = roughness(mesh.vertices[np.asarray(lp)])
        smooth = core.smooth_boundary(mesh, face_mask=mask, iterations=10)
        after = roughness(smooth.vertices[np.asarray(lp)])
        self.assertLess(after, before * 0.6)
        filled, count = core.fill_holes(smooth, face_mask=mask)
        self.assertEqual(count, 1)
        self.assertTrue(core.diagnose(filled).watertight)

    def test_fill_trim_rim_enlarges_hole(self):
        mesh, lp = plate_with_ragged_hole()
        mask = np.isin(mesh.faces, lp).any(axis=1)
        out, count = core.fill_holes(mesh, face_mask=mask, trim_mm=1.0)
        self.assertEqual(count, 1)
        d = core.diagnose(out)
        self.assertTrue(d.watertight, d)
        self.assertAlmostEqual(d.volume, 800.0, delta=16.0)
        orig = mesh.vertices[np.asarray(lp)]
        same = np.isclose(out.vertices[:, None, :], orig[None, :, :], atol=1e-6).all(axis=2)
        self.assertFalse(bool(same.any()))

    def test_close_end_extrudes_and_caps(self):
        R, H, nseg = 5.0, 10.0, 32
        zs = [0.0, 5.0, 10.0]
        verts = []
        faces = []
        for z in zs:
            for i in range(nseg):
                a = 2 * math.pi * i / nseg
                verts.append((R * math.cos(a), R * math.sin(a), z))
        for r in range(len(zs) - 1):
            for i in range(nseg):
                j = (i + 1) % nseg
                a0, a1 = r * nseg + i, r * nseg + j
                b0, b1 = (r + 1) * nseg + i, (r + 1) * nseg + j
                faces.append((a0, a1, b1))
                faces.append((a0, b1, b0))
        cyl = core.Mesh(np.array(verts, float), np.array(faces, np.int32))
        cen = cyl.vertices[cyl.faces].mean(axis=1)
        top, n = core.close_end(cyl, face_mask=cen[:, 2] > 5, length=2.0)
        self.assertEqual(n, 1)
        d = core.diagnose(top)
        self.assertFalse(d.watertight)
        self.assertEqual(len(d.holes), 1)
        self.assertAlmostEqual(float(top.vertices[:, 2].max()), 12.0, places=5)
        bottom_mask = top.vertices[top.faces].mean(axis=1)[:, 2] < 5
        both, n2 = core.close_end(top, face_mask=bottom_mask, length=0.0)
        self.assertEqual(n2, 1)
        d2 = core.diagnose(both)
        self.assertTrue(d2.watertight, d2)
        self.assertAlmostEqual(d2.volume, math.pi * R * R * 12.0, delta=15.0)

    def test_make_wall_directions(self):
        N = 6
        xs = np.linspace(0.0, 6.0, N + 1)
        verts = [(x, y, 0.0) for y in xs for x in xs]
        faces = []
        for j in range(N):
            for i in range(N):
                a = j * (N + 1) + i
                faces.append((a, a + 1, a + N + 2))
                faces.append((a, a + N + 2, a + N + 1))
        patch = core.Mesh(np.array(verts, float), np.array(faces, np.int32))
        mask = np.ones(len(patch.faces), dtype=bool)
        for direction, zmin, zmax in (
            ("outward", 0.0, 1.0),
            ("inward", -1.0, 0.0),
            ("both", -0.5, 0.5),
        ):
            wall = core.make_wall(patch, mask, 1.0, direction)
            d = core.diagnose(wall)
            self.assertTrue(d.watertight, (direction, d))
            self.assertAlmostEqual(d.volume, 36.0, delta=0.5)
            self.assertAlmostEqual(float(wall.vertices[:, 2].min()), zmin, places=5)
            self.assertAlmostEqual(float(wall.vertices[:, 2].max()), zmax, places=5)
        box = trimesh.creation.box(extents=[10.0, 10.0, 2.0])
        src = core.weld_exact(box.vertices, box.faces)
        top = src.vertices[src.faces].mean(axis=1)[:, 2] > 0.9
        out = core.make_wall(src, top, 1.0, "outward")
        d = core.diagnose(out)
        self.assertTrue(d.watertight, d)
        self.assertAlmostEqual(d.volume, 300.0, delta=1.0)
        rec = core.make_wall(src, top, 1.0, "inward")
        d = core.diagnose(rec)
        self.assertTrue(d.watertight, d)
        self.assertAlmostEqual(d.volume, 100.0, delta=1.0)

    def _open_tube(self, radius=10.0, height=40.0, sections=64):
        cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
        faces = cyl.faces[np.abs(cyl.triangles_center[:, 2]) < height * 0.4]
        tube = trimesh.Trimesh(cyl.vertices, faces, process=False)
        tube.remove_unreferenced_vertices()
        return core.weld_exact(np.asarray(tube.vertices), np.asarray(tube.faces))

    def test_classify_holes_pipe_ends_are_openings(self):
        d = core.diagnose(self._open_tube())
        self.assertEqual(len(d.hole_info), 2)
        self.assertTrue(all(h.kind == "opening" for h in d.hole_info), d.hole_info)
        for h in d.hole_info:
            self.assertAlmostEqual(h.diameter, 20.0, delta=0.5)
            self.assertGreater(h.circularity, 0.9)
            self.assertLess(h.planarity, 0.02)
            self.assertLess(h.tube, 0.2)

    def test_hole_info_exposes_ambiguous_flag(self):
        d = core.diagnose(self._open_tube())
        self.assertTrue(all(isinstance(h.ambiguous, bool) for h in d.hole_info))
        self.assertTrue(all(not h.ambiguous for h in d.hole_info))

    def test_wall_defect_in_pipe_is_not_ambiguous(self):
        angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        zs = np.linspace(0.0, 40.0, 9)
        verts = np.array(
            [(10.0 * np.cos(a), 10.0 * np.sin(a), z) for z in zs for a in angles]
        )
        faces = []
        for r in range(8):
            for s in range(32):
                a = r * 32 + s
                b = r * 32 + (s + 1) % 32
                c = (r + 1) * 32 + s
                d = (r + 1) * 32 + (s + 1) % 32
                faces.append((a, b, d))
                faces.append((a, d, c))
        faces = np.asarray(faces, dtype=np.int64)
        centers = verts[faces].mean(axis=1)
        dist = np.linalg.norm(centers - np.array([10.0, 0.0, 20.0]), axis=1)
        m = core.Mesh(verts, faces[dist > 3.6].astype(np.int32))
        d = core.diagnose(m)
        defects = [h for h in d.hole_info if h.kind == "defect"]
        self.assertEqual(len(defects), 1, d.hole_info)
        self.assertAlmostEqual(defects[0].diameter, 7.85, delta=0.1)
        self.assertGreater(defects[0].tube, 0.85)
        self.assertFalse(defects[0].ambiguous)

    def test_classify_holes_pipe_wall_defect_is_not_opening(self):
        tube = self._open_tube()
        v, f = trimesh.remesh.subdivide_to_size(tube.vertices, tube.faces, max_edge=2.0)
        mesh = trimesh.Trimesh(np.asarray(v), np.asarray(f), process=False)
        centers = mesh.triangles_center
        rng = np.random.default_rng(4)
        dist = np.linalg.norm(centers - np.array([10.0, 0.0, 0.0]), axis=1)
        mask = dist < (3.0 + rng.normal(0.0, 0.5, len(centers)))
        mesh.update_faces(~mask)
        mesh.remove_unreferenced_vertices()
        m = core.weld_exact(np.asarray(mesh.vertices), np.asarray(mesh.faces))
        d = core.diagnose(m)
        kinds = [h.kind for h in d.hole_info]
        self.assertEqual(kinds.count("opening"), 2, d.hole_info)
        self.assertGreaterEqual(kinds.count("defect"), 1, d.hole_info)

    def test_classify_holes_sphere_cap_is_defect(self):
        sphere = trimesh.creation.icosphere(subdivisions=4, radius=20.0)
        sphere.update_faces(~(sphere.triangles_center[:, 0] > 18.0))
        sphere.remove_unreferenced_vertices()
        m = core.weld_exact(np.asarray(sphere.vertices), np.asarray(sphere.faces))
        d = core.diagnose(m)
        self.assertTrue(d.hole_info)
        self.assertTrue(all(h.kind == "defect" for h in d.hole_info), d.hole_info)

    def test_classify_holes_ragged_box_wall_is_defect(self):
        box = trimesh.creation.box(extents=[30.0, 30.0, 30.0])
        v, f = trimesh.remesh.subdivide_to_size(box.vertices, box.faces, max_edge=1.5)
        box = trimesh.Trimesh(np.asarray(v), np.asarray(f), process=False)
        centers = box.triangles_center
        rng = np.random.default_rng(5)
        dist = np.linalg.norm(centers[:, :2] - np.array([5.0, 0.0]), axis=1)
        mask = (centers[:, 2] > 14.9) & (
            dist < (5.0 + rng.normal(0.0, 1.0, len(centers)))
        )
        box.update_faces(~mask)
        box.remove_unreferenced_vertices()
        m = core.weld_exact(np.asarray(box.vertices), np.asarray(box.faces))
        d = core.diagnose(m)
        self.assertTrue(d.hole_info)
        self.assertTrue(all(h.kind == "defect" for h in d.hole_info), d.hole_info)

    def test_real_stl(self):
        path = Path(
            r"C:\Users\jouyj\Downloads\Telegram Desktop"
            r"\Бачок_для_тормозной_жидкости_заднего_тормоза_хаябуса_part_1.stl"
        )
        if not path.is_file():
            self.skipTest("нет файла")
        mesh = core.load_mesh(path)
        before = core.diagnose(mesh)
        self.assertTrue(before.watertight)
        fixed, report = core.repair(mesh)
        self.assertTrue(report.after.watertight)
        self.assertEqual(report.after.components, 1)


class NewToolsTests(unittest.TestCase):
    def _box(self, size=20.0, center=(0.0, 0.0, 0.0)) -> core.Mesh:
        m = trimesh.creation.box(extents=(size, size, size))
        m.apply_translation(center)
        return core.Mesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32))

    def _overlapping_boxes(self) -> core.Mesh:
        a = self._box(20.0, (0.0, 0.0, 0.0))
        b = self._box(20.0, (10.0, 5.0, 5.0))
        return core.Mesh(
            np.vstack([a.vertices, b.vertices]),
            np.vstack([a.faces, b.faces + len(a.vertices)]),
        )

    def test_diagnose_new_defects(self):
        cube = core.diagnose(self._box())
        self.assertEqual(cube.self_intersections, 0)
        self.assertEqual(cube.non_manifold_vertices, 0)
        self.assertEqual(cube.spikes, 0)
        self.assertEqual(cube.rough_faces, 0)
        two = core.diagnose(self._overlapping_boxes())
        self.assertGreater(two.self_intersections, 0)
        sphere = trimesh.creation.icosphere(subdivisions=4, radius=20.0)
        v = np.asarray(sphere.vertices, float).copy()
        f = np.asarray(sphere.faces, np.int32)
        rng = np.random.default_rng(1)
        noisy = v[:, 2] > 5.0
        v[noisy] += rng.normal(0.0, 1.5, (int(noisy.sum()), 3))
        d = core.diagnose(core.Mesh(v, f))
        self.assertGreater(d.rough_faces, 100)
        self.assertGreater(d.spikes, 0)

    def test_selection_masks(self):
        two = self._overlapping_boxes()
        self.assertGreater(int(core.self_intersection_mask(two).sum()), 0)
        cube = self._box()
        self.assertEqual(int(core.planar_face_mask(cube).sum()), 12)
        self.assertEqual(int(core.planar_face_mask(cube, largest=True).sum()), 2)
        self.assertEqual(int(core.facing_mask(cube, (0, 0, 1), 30).sum()), 2)
        self.assertEqual(int(core.sharp_face_mask(cube).sum()), 12)
        self.assertEqual(int(core.boundary_face_mask(cube).sum()), 0)
        one = np.zeros(len(cube.faces), dtype=bool)
        one[0] = True
        grown = core.grow_face_mask(cube, one, 1)
        self.assertGreater(int(grown.sum()), 1)
        shrunk = core.shrink_face_mask(cube, grown, 1)
        self.assertEqual(np.flatnonzero(shrunk).tolist(), [0])
        nm = core.Mesh(cube.vertices, np.vstack([cube.faces, [[0, 1, 2]]]))
        self.assertGreater(int(core.non_manifold_face_mask(nm).sum()), 0)

    def test_outer_inner_and_shells(self):
        outer = self._box()
        inner = self._box(10.0)
        hollow = core.Mesh(
            np.vstack([outer.vertices, inner.vertices]),
            np.vstack([outer.faces, inner.faces[:, ::-1] + len(outer.vertices)]),
        )
        om, im, _ = core.outer_inner_face_masks(hollow)
        self.assertEqual(int(om.sum()), 12)
        self.assertEqual(int(im.sum()), 12)
        self.assertEqual(int(core.shell_face_mask(hollow, "largest").sum()), 12)
        self.assertEqual(int(core.shell_face_mask(hollow, "others").sum()), 12)
        om2, im2, _ = core.outer_inner_face_masks(outer)
        self.assertEqual(int(om2.sum()), 12)
        self.assertEqual(int(im2.sum()), 0)

    def test_plane_cut_caps_and_keeps_side(self):
        cube = self._box()
        cut, filled = core.cut_plane(cube, axis="z", value=5.0, keep="below")
        d = core.diagnose(cut)
        self.assertGreaterEqual(filled, 1)
        self.assertTrue(d.watertight)
        self.assertAlmostEqual(d.volume, 6000.0, places=3)
        self.assertAlmostEqual(float(cut.vertices[:, 2].max()), 5.0, places=6)
        top, _ = core.cut_plane(cube, axis="z", value=5.0, keep="above")
        self.assertAlmostEqual(core.diagnose(top).volume, 2000.0, places=3)
        with self.assertRaises(ValueError):
            core.cut_plane(cube, axis="z", value=10.0, keep="below")

    def test_fair_fill_keeps_shape_and_closes(self):
        cube = self._box()
        centers = cube.vertices[cube.faces].mean(axis=1)
        open_mesh = core.delete_faces(cube, centers[:, 2] > 9.0)
        plain, n1 = core.fill_holes(open_mesh)
        fair, n2 = core.fill_holes(open_mesh, fair=True)
        self.assertEqual((n1, n2), (1, 1))
        self.assertGreater(len(fair.faces), len(plain.faces))
        dp = core.diagnose(plain)
        df = core.diagnose(fair)
        self.assertTrue(dp.watertight)
        self.assertTrue(df.watertight)
        self.assertAlmostEqual(dp.volume, 8000.0, places=3)
        self.assertAlmostEqual(df.volume, 8000.0, places=1)

    def test_meshfix_repair_removes_self_intersections(self):
        fixed = core.meshfix_repair(self._overlapping_boxes())
        d = core.diagnose(fixed)
        self.assertTrue(d.watertight)
        self.assertEqual(d.self_intersections, 0)
        self.assertGreater(len(fixed.faces), 0)

    def test_fix_normals_reorients_coherently(self):
        cube = self._box()
        bad = core.Mesh(
            cube.vertices,
            np.vstack([cube.faces[:3], cube.faces[3:, ::-1]]),
        )
        self.assertGreater(core.diagnose(bad).inconsistent_edges, 0)
        fixed = core.fix_normals(bad)
        d = core.diagnose(fixed)
        self.assertEqual(d.inconsistent_edges, 0)
        self.assertAlmostEqual(d.volume, 8000.0, places=1)

    def test_remove_spikes_pulls_outlier_back(self):
        cube = self._box()
        v = cube.vertices.copy()
        v[0] += np.array([40.0, 40.0, 40.0])
        spiky = core.Mesh(v, cube.faces)
        self.assertEqual(int(core.spike_vertex_mask(spiky).sum()), 1)
        fixed, moved = core.remove_spikes(spiky)
        self.assertEqual(moved, 1)
        self.assertEqual(core.diagnose(fixed).spikes, 0)
        self.assertTrue(core.diagnose(fixed).watertight)

    def test_diagnose_reports_median_edge(self):
        cube = core.diagnose(self._box())
        self.assertAlmostEqual(cube.median_edge, 20.0, places=3)
        remeshed = core.remesh_isotropic(self._box(), target_edge=5.0)
        self.assertLess(core.diagnose(remeshed).median_edge, 10.0)

    def test_remesh_isotropic(self):
        cube = self._box()
        remeshed = core.remesh_isotropic(cube, target_edge=3.0)
        d = core.diagnose(remeshed)
        self.assertGreater(len(remeshed.faces), len(cube.faces))
        self.assertTrue(d.watertight)
        self.assertAlmostEqual(d.volume, 8000.0, delta=40.0)


if __name__ == "__main__":
    unittest.main()

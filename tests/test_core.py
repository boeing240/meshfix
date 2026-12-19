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


if __name__ == "__main__":
    unittest.main()

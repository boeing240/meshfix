import math
import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from meshfix import core  # noqa: E402
import fixtures  # noqa: E402


def _face_key(vertices, face):
    return tuple(sorted(tuple(np.round(vertices[i], 7)) for i in face))


def _face_keys(mesh):
    return {_face_key(mesh.vertices, face) for face in mesh.faces}


def _patch_indices(src, out):
    keys = _face_keys(src)
    return np.asarray(
        [i for i, face in enumerate(out.faces) if _face_key(out.vertices, face) not in keys],
        dtype=np.int64,
    )


def _face_normals(mesh):
    tri = mesh.vertices[mesh.faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    return cross / np.where(length[:, None] > 0, length[:, None], 1.0)


def _angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def _edge_map(mesh):
    result = {}
    keys = [tuple(np.round(p, 7)) for p in mesh.vertices]
    for fi, face in enumerate(mesh.faces):
        for k in range(3):
            a = keys[face[k]]
            b = keys[face[(k + 1) % 3]]
            result.setdefault(tuple(sorted((a, b))), []).append(fi)
    return result


def _local_h(clean, center, radius=3.0):
    tri = clean.vertices[clean.faces]
    centers = tri.mean(axis=1)
    mask = np.linalg.norm(centers - np.asarray(center), axis=1) < radius
    selected = tri[mask]
    edges = np.concatenate(
        [
            np.linalg.norm(selected[:, 0] - selected[:, 1], axis=1),
            np.linalg.norm(selected[:, 1] - selected[:, 2], axis=1),
            np.linalg.norm(selected[:, 2] - selected[:, 0], axis=1),
        ]
    )
    edges = edges[edges > 0]
    return float(np.median(edges))


def _seam_angles(clean, damaged, filled):
    loops = core.boundary_loops(damaged.faces, len(damaged.vertices))
    keys = [tuple(np.round(p, 7)) for p in damaged.vertices]
    clean_edges = _edge_map(clean)
    fill_edges = _edge_map(filled)
    clean_normals = _face_normals(clean)
    fill_normals = _face_normals(filled)
    ref = []
    got = []
    for loop in loops:
        for k in range(len(loop)):
            a, b = loop[k], loop[(k + 1) % len(loop)]
            key = tuple(sorted((keys[a], keys[b])))
            fc = clean_edges.get(key, [])
            ff = fill_edges.get(key, [])
            if len(fc) < 2 or len(ff) < 2:
                continue
            ref.append(
                max(
                    _angle_deg(clean_normals[fc[i]], clean_normals[fc[j]])
                    for i in range(len(fc))
                    for j in range(i + 1, len(fc))
                )
            )
            got.append(
                max(
                    _angle_deg(fill_normals[ff[i]], fill_normals[ff[j]])
                    for i in range(len(ff))
                    for j in range(i + 1, len(ff))
                )
            )
    return np.asarray(ref), np.asarray(got)


def _closest(mesh, points):
    tm = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, float),
        faces=np.asarray(mesh.faces, int),
        process=False,
    )
    return trimesh.proximity.closest_point(tm, points)[1]


def _patch_deviation(clean, damaged, out, patch_indices, count=20000, seed=42):
    tm_clean = trimesh.Trimesh(
        vertices=np.asarray(clean.vertices, float),
        faces=np.asarray(clean.faces, int),
        process=False,
    )
    tm_out = trimesh.Trimesh(
        vertices=np.asarray(out.vertices, float),
        faces=np.asarray(out.faces, int),
        process=False,
    )
    tm_patch = trimesh.Trimesh(
        vertices=np.asarray(out.vertices, float),
        faces=np.asarray(out.faces[patch_indices], int),
        process=False,
    )
    loops = core.boundary_loops(damaged.faces, len(damaged.vertices))
    rim = damaged.vertices[np.asarray(loops[0])]
    clean_pts = tm_clean.sample(count, seed=seed)
    out_pts = tm_out.sample(count, seed=seed)
    patch_pts = np.vstack([tm_patch.sample(count, seed=seed), rim])
    d_clean_out = _closest(out, clean_pts)
    d_out_clean = _closest(clean, out_pts)
    d_patch_clean = _closest(clean, patch_pts)
    p95 = max(
        float(np.percentile(d_clean_out, 95)),
        float(np.percentile(d_out_clean, 95)),
        float(np.percentile(d_patch_clean, 95)),
    )
    maximum = max(
        float(d_clean_out.max()),
        float(d_out_clean.max()),
        float(d_patch_clean.max()),
    )
    return p95, maximum


def _check_closed(test, out, closed, expected_closed=1):
    test.assertEqual(closed, expected_closed)
    diag = core.diagnose(out)
    test.assertTrue(diag.watertight, diag)
    test.assertEqual(diag.self_intersections, 0)
    test.assertEqual(diag.non_manifold_edges, 0)
    return diag


class PatchGeometryT16Tests(unittest.TestCase):
    def test_t16_plane_patch_is_flat_and_watertight(self):
        damaged, clean = fixtures.plane_cut_fixture()
        center = np.array([0.0, 0.0, 0.0])
        h = _local_h(clean, center)
        out, closed = core.fill_holes(damaged)
        diag = _check_closed(self, out, closed)
        clean_diag = core.diagnose(clean)
        self.assertEqual(diag.components, 1)
        self.assertAlmostEqual(
            diag.volume, clean_diag.volume, delta=abs(clean_diag.volume) * 1e-4
        )
        patch = _patch_indices(damaged, out)
        self.assertGreater(len(patch), 0)
        patch_z = out.vertices[np.unique(out.faces[patch])][:, 2]
        self.assertLessEqual(float(np.max(np.abs(patch_z))), 1e-9)
        p95, maximum = _patch_deviation(clean, damaged, out, patch)
        self.assertLessEqual(p95, 0.02 * h)
        self.assertLessEqual(maximum, 0.02 * h)
        ref, got = _seam_angles(clean, damaged, out)
        self.assertGreater(len(ref), 0)
        self.assertLessEqual(float(np.percentile(np.abs(got - ref), 95)), 5.0)

    def test_t16_sphere_patch_follows_curvature(self):
        damaged, clean = fixtures.sphere_cut_fixture()
        center = damaged.vertices[
            np.asarray(core.boundary_loops(damaged.faces, len(damaged.vertices))[0])
        ].mean(axis=0)
        h = _local_h(clean, center)
        out, closed = core.fill_holes(damaged)
        diag = _check_closed(self, out, closed)
        clean_diag = core.diagnose(clean)
        self.assertEqual(diag.components, 1)
        self.assertAlmostEqual(
            diag.volume, clean_diag.volume, delta=abs(clean_diag.volume) * 1e-4
        )
        patch = _patch_indices(damaged, out)
        self.assertGreater(len(patch), 0)
        p95, maximum = _patch_deviation(clean, damaged, out, patch)
        self.assertLessEqual(p95, 0.25 * h)
        self.assertLessEqual(maximum, 0.5 * h)
        ref, got = _seam_angles(clean, damaged, out)
        self.assertGreater(len(ref), 0)
        self.assertLessEqual(float(np.percentile(np.abs(got - ref), 95)), 5.0)

    def test_t16_cylinder_patch_follows_curvature(self):
        damaged, clean = fixtures.cylinder_cut_fixture()
        center = damaged.vertices[
            np.asarray(core.boundary_loops(damaged.faces, len(damaged.vertices))[0])
        ].mean(axis=0)
        h = _local_h(clean, center)
        out, closed = core.fill_holes(damaged)
        diag = _check_closed(self, out, closed)
        clean_diag = core.diagnose(clean)
        self.assertEqual(diag.components, 1)
        self.assertAlmostEqual(
            diag.volume, clean_diag.volume, delta=abs(clean_diag.volume) * 1e-4
        )
        patch = _patch_indices(damaged, out)
        self.assertGreater(len(patch), 0)
        p95, maximum = _patch_deviation(clean, damaged, out, patch)
        self.assertLessEqual(p95, 0.25 * h)
        self.assertLessEqual(maximum, 0.5 * h)
        ref, got = _seam_angles(clean, damaged, out)
        self.assertGreater(len(ref), 0)
        self.assertLessEqual(float(np.percentile(np.abs(got - ref), 95)), 5.0)

    def test_t16_variable_seam_step_is_supported(self):
        damaged, clean = fixtures.variable_seam_fixture()
        loops = core.boundary_loops(damaged.faces, len(damaged.vertices))
        self.assertEqual(len(loops), 1)
        rim = damaged.vertices[np.asarray(loops[0])]
        lengths = np.linalg.norm(rim - np.roll(rim, -1, axis=0), axis=1)
        self.assertGreaterEqual(float(lengths.max() / lengths.min()), 1.9)
        h = _local_h(clean, rim.mean(axis=0))
        out, closed = core.fill_holes(damaged)
        diag = _check_closed(self, out, closed)
        self.assertEqual(diag.components, 1)
        patch = _patch_indices(damaged, out)
        self.assertGreater(len(patch), 0)
        p95, maximum = _patch_deviation(clean, damaged, out, patch)
        self.assertLessEqual(p95, 0.02 * h)
        self.assertLessEqual(maximum, 0.02 * h)


class PatchGeometryT17Tests(unittest.TestCase):
    def test_t17_edge_crease_restored_within_3_degrees(self):
        damaged, clean = fixtures.edge_cut_fixture()
        out, closed = core.fill_holes(damaged)
        diag = _check_closed(self, out, closed)
        self.assertEqual(diag.components, 1)
        self.assertAlmostEqual(
            diag.volume, core.diagnose(clean).volume, delta=8000.0 * 1e-4
        )
        patch = _patch_indices(damaged, out)
        self.assertGreater(len(patch), 0)
        normals = _face_normals(out)[patch]
        px = normals[:, 0] > 0.9
        py = normals[:, 1] > 0.9
        self.assertGreater(int(px.sum()), 0)
        self.assertGreater(int(py.sum()), 0)
        self.assertTrue(bool(np.all(px | py)))
        mean_angle = _angle_deg(normals[px].mean(axis=0), normals[py].mean(axis=0))
        self.assertLessEqual(abs(mean_angle - 90.0), 3.0)
        edges = {}
        for local, fi in enumerate(patch):
            face = out.faces[fi]
            for k in range(3):
                a, b = int(face[k]), int(face[(k + 1) % 3])
                edges.setdefault(tuple(sorted((a, b))), []).append(local)
        crease = []
        for (a, b), owners in edges.items():
            if len(owners) != 2:
                continue
            angle = _angle_deg(normals[owners[0]], normals[owners[1]])
            if angle > 45.0:
                crease.append((angle, a, b))
        self.assertGreater(len(crease), 0)
        for angle, a, b in crease:
            self.assertLessEqual(abs(angle - 90.0), 3.0)
            for vi in (a, b):
                self.assertAlmostEqual(float(out.vertices[vi, 0]), 10.0, places=6)
                self.assertAlmostEqual(float(out.vertices[vi, 1]), 10.0, places=6)

    def test_t17_two_walls_with_gap_stay_separate(self):
        damaged, clean = fixtures.two_wall_gap_fixture(0.5)
        before = core.diagnose(damaged)
        self.assertFalse(before.watertight)
        self.assertEqual(before.components, 2)
        out, closed = core.fill_holes(damaged)
        diag = _check_closed(self, out, closed)
        self.assertEqual(diag.components, 2)
        self.assertAlmostEqual(
            diag.volume, core.diagnose(clean).volume, delta=800.0 * 1e-4
        )
        patch = _patch_indices(damaged, out)
        self.assertGreater(len(patch), 0)
        patch_vertices = out.vertices[np.unique(out.faces[patch])]
        self.assertGreaterEqual(float(patch_vertices[:, 2].min()), -1.0 - 1e-9)
        self.assertLessEqual(float(patch_vertices[:, 2].max()), 1e-9)
        self.assertAlmostEqual(
            0.5 - float(patch_vertices[:, 2].max()), 0.5, delta=1e-9
        )
        top_src = {
            _face_key(damaged.vertices, face)
            for face in damaged.faces
            if np.all(damaged.vertices[face, 2] >= 0.5 - 1e-9)
        }
        top_out = {
            _face_key(out.vertices, face)
            for face in out.faces
            if np.all(out.vertices[face, 2] >= 0.5 - 1e-9)
        }
        self.assertEqual(len(top_src), 12)
        self.assertEqual(top_src, top_out)
        tri_z = out.vertices[out.faces][:, :, 2]
        self.assertFalse(
            bool(
                np.any(
                    (tri_z.min(axis=1) <= 1e-9)
                    & (tri_z.max(axis=1) >= 0.5 - 1e-9)
                )
            )
        )

    def test_t17_gap_too_small_is_rejected(self):
        damaged, _ = fixtures.two_wall_gap_fixture(0.01)
        out, closed = core.fill_holes(damaged)
        self.assertEqual(closed, 0)
        self.assertTrue(np.array_equal(out.vertices, damaged.vertices))
        self.assertTrue(np.array_equal(out.faces, damaged.faces))

    def test_candidate_intersecting_mesh_is_rejected(self):
        damaged, _ = fixtures.plane_cut_fixture()
        block = trimesh.creation.box(extents=(0.4, 0.4, 2.0))
        blocked = core.Mesh(
            np.vstack([damaged.vertices, np.asarray(block.vertices, float)]),
            np.vstack(
                [
                    damaged.faces,
                    np.asarray(block.faces, np.int64) + len(damaged.vertices),
                ]
            ),
        )
        out, closed = core.fill_holes(blocked)
        self.assertEqual(closed, 0)
        self.assertTrue(np.array_equal(out.vertices, blocked.vertices))
        self.assertTrue(np.array_equal(out.faces, blocked.faces))

    def test_t17_recess_reports_reason_and_thick_wall_keeps_shape(self):
        cup, _ = fixtures.cup_with_ragged_recess()
        loops = core.boundary_loops(cup.faces, len(cup.vertices))
        holes = core.classify_holes(cup.vertices, cup.faces, loops)
        self.assertTrue(
            any(
                h.decision == "review" and h.decision_reason == "invalid_boundary"
                for h in holes
            )
        )
        params = core.RepairParams(
            max_hole_diameter=100.0,
            smooth=False,
            simplify=False,
            weld=False,
            remove_fragments=False,
            repair_non_manifold=False,
        )
        fixed, report = core.repair(cup, params)
        self.assertEqual(report.status, "unchanged")
        self.assertEqual(report.holes_closed, 0)
        self.assertEqual(report.hole_skips.get("invalid_boundary"), 1)
        self.assertTrue(np.array_equal(fixed.vertices, cup.vertices))
        self.assertTrue(np.array_equal(fixed.faces, cup.faces))
        filled_cup, count = core.fill_holes(cup)
        self.assertEqual(count, 1)
        diag_cup = core.diagnose(filled_cup)
        self.assertTrue(diag_cup.watertight, diag_cup)
        top = filled_cup.vertices[filled_cup.faces][:, :, 2] > 3.9
        self.assertGreater(int(top.all(axis=1).sum()), 0)

        thick, base_volume = fixtures.thick_ring_with_ragged_hole()
        filled, count = core.fill_holes(thick)
        self.assertEqual(count, 1)
        diag = core.diagnose(filled)
        self.assertTrue(diag.watertight, diag)
        self.assertAlmostEqual(
            diag.volume, base_volume, delta=base_volume * 0.05
        )
        patch = _patch_indices(thick, filled)
        patch_z = filled.vertices[np.unique(filled.faces[patch])][:, 2]
        self.assertLess(float(patch_z.min()), 0.5)
        self.assertGreater(float(patch_z.max()), 2.5)


if __name__ == "__main__":
    unittest.main()

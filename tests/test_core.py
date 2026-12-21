import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meshfix import core  # noqa: E402


from fixtures import (
    box,
    cup_with_ragged_recess,
    defective_sphere,
    folded_fan_with_twisted_rim,
    open_tube,
    overlapping_boxes,
    plate_with_ragged_hole,
    subdivided_box,
    thick_ring_with_ragged_hole,
)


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
        self.assertEqual(d.components, 2)
        self.assertEqual(d.holes, [])
        self.assertGreater(d.volume, 3.0)
        self.assertLess(d.volume, 5.0)
        self.assertEqual(report.removed_components, 0)
        self.assertEqual(
            [r["reason"] for r in report.component_decisions],
            ["main", "closed"],
        )
        self.assertTrue(report.component_decisions[1]["closed"])
        self.assertGreater(report.holes_closed, 0)
        self.assertTrue(report.steps)
        self.assertEqual(report.skipped, [])
        body = core.diagnose(core.keep_largest_component(fixed))
        self.assertEqual(body.components, 1)
        self.assertTrue(body.watertight)
        self.assertGreater(body.volume, 3.0)
        self.assertLess(body.volume, 5.0)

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

    def test_classify_holes_pipe_ends_are_openings(self):
        d = core.diagnose(open_tube())
        self.assertEqual(len(d.hole_info), 2)
        self.assertTrue(all(h.kind == "opening" for h in d.hole_info), d.hole_info)
        for h in d.hole_info:
            self.assertAlmostEqual(h.diameter, 20.0, delta=0.5)
            self.assertGreater(h.circularity, 0.9)
            self.assertLess(h.planarity, 0.02)
            self.assertLess(h.tube, 0.2)

    def test_hole_info_exposes_ambiguous_flag(self):
        d = core.diagnose(open_tube())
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
        tube = open_tube()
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
    def test_diagnose_new_defects(self):
        cube = core.diagnose(box())
        self.assertEqual(cube.self_intersections, 0)
        self.assertEqual(cube.non_manifold_vertices, 0)
        self.assertEqual(cube.spikes, 0)
        self.assertEqual(cube.rough_faces, 0)
        two = core.diagnose(overlapping_boxes())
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

    def test_self_intersections_ignore_coplanar_neighbours(self):
        cube = box(10.0)
        a = np.array([4.9, 1.0, 0.0])
        b = np.array([4.82, 1.3, 0.0])
        chord = b - a
        up = np.array([0.0, 0.0, 1.0])

        def pt(u: float, z: float) -> np.ndarray:
            return a + u * chord + z * up

        def with_triangles(*tris: np.ndarray) -> core.Mesh:
            base = len(cube.vertices)
            faces = [list(map(list, cube.faces))]
            for _ in tris:
                faces[0].append([base, base + 1, base + 2])
                base += 3
            return core.Mesh(np.vstack([cube.vertices, *tris]), np.array(faces[0], dtype=np.int32))

        def refined(mesh: core.Mesh) -> int:
            mask = np.zeros(len(mesh.faces), dtype=bool)
            mask[-2:] = True
            return int(core._refine_self_intersection_mask(mesh, mask).sum())

        wall = np.array([pt(0.0, 0.0), pt(1.0, 0.0), pt(1.0, 1.0)])
        disjoint = with_triangles(wall, np.array([pt(0.0, 0.5), pt(1.0, 3.0), pt(0.0, 2.0)]))
        self.assertEqual(refined(disjoint), 0)
        self.assertEqual(core.diagnose(disjoint).self_intersections, 0)
        overlap = with_triangles(wall, np.array([pt(0.1, 0.1), pt(0.9, 0.1), pt(0.9, 0.5)]))
        self.assertEqual(refined(overlap), 2)
        tilted = with_triangles(
            wall,
            np.array(
                [
                    pt(0.5, 0.0) + np.array([0.05, 0.2, 0.0]),
                    pt(0.5, 0.6),
                    pt(0.5, 0.0) + np.array([-0.05, -0.2, 0.0]),
                ]
            ),
        )
        self.assertEqual(refined(tilted), 2)
        touching = with_triangles(
            wall,
            np.array([pt(0.0, 0.0), pt(0.0, 1.0), pt(-1.0, 1.0)]),
        )
        self.assertEqual(refined(touching), 0)

    def test_selection_masks(self):
        two = overlapping_boxes()
        self.assertGreater(int(core.self_intersection_mask(two).sum()), 0)
        cube = box()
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
        outer = box()
        inner = box(10.0)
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
        cube = box()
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
        cube = box()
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
        fixed = core.meshfix_repair(overlapping_boxes())
        d = core.diagnose(fixed)
        self.assertTrue(d.watertight)
        self.assertEqual(d.self_intersections, 0)
        self.assertGreater(len(fixed.faces), 0)

    def test_fix_normals_reorients_coherently(self):
        cube = box()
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
        cube = box()
        v = cube.vertices.copy()
        v[0] += np.array([40.0, 40.0, 40.0])
        spiky = core.Mesh(v, cube.faces)
        self.assertEqual(int(core.spike_vertex_mask(spiky).sum()), 1)
        fixed, moved = core.remove_spikes(spiky)
        self.assertEqual(moved, 1)
        self.assertEqual(core.diagnose(fixed).spikes, 0)
        self.assertTrue(core.diagnose(fixed).watertight)

    def test_diagnose_reports_median_edge(self):
        cube = core.diagnose(box())
        self.assertAlmostEqual(cube.median_edge, 20.0, places=3)
        remeshed = core.remesh_isotropic(box(), target_edge=5.0)
        self.assertLess(core.diagnose(remeshed).median_edge, 10.0)

    def test_remesh_isotropic(self):
        cube = box()
        remeshed = core.remesh_isotropic(cube, target_edge=3.0)
        d = core.diagnose(remeshed)
        self.assertGreater(len(remeshed.faces), len(cube.faces))
        self.assertTrue(d.watertight)
        self.assertAlmostEqual(d.volume, 8000.0, delta=40.0)
    def test_decimate_selected_keeps_unselected_faces(self):
        mesh = trimesh.creation.icosphere(subdivisions=4)
        src = core.Mesh(
            np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32)
        )
        centers = src.vertices[src.faces].mean(axis=1)
        mask = centers[:, 2] > 0.5
        selected = int(mask.sum())
        out = core.decimate_selected(src, mask, selected // 2)
        self.assertLess(len(out.faces), len(src.faces))
        self.assertGreater(len(out.faces), len(src.faces) - selected // 2 - 5)
        rest = {
            tuple(sorted(tuple(np.round(src.vertices[i], 6)) for i in face))
            for face in src.faces[~mask]
        }
        new = {
            tuple(sorted(tuple(np.round(out.vertices[i], 6)) for i in face))
            for face in out.faces
        }
        self.assertTrue(rest <= new)
        with self.assertRaises(ValueError):
            core.decimate_selected(src, mask[:-1], 10)

    def test_remesh_selected_keeps_unselected_faces(self):
        mesh = trimesh.creation.icosphere(subdivisions=4)
        src = core.Mesh(
            np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int32)
        )
        centers = src.vertices[src.faces].mean(axis=1)
        mask = centers[:, 2] > 0.5
        out = core.remesh_selected(src, mask, target_edge=0.04)
        self.assertNotEqual(len(out.faces), len(src.faces))
        self.assertTrue(np.isfinite(out.vertices).all())
        rest = {
            tuple(sorted(tuple(np.round(src.vertices[i], 6)) for i in face))
            for face in src.faces[~mask]
        }
        new = {
            tuple(sorted(tuple(np.round(out.vertices[i], 6)) for i in face))
            for face in out.faces
        }
        self.assertTrue(rest <= new)
        empty = np.zeros_like(mask)
        self.assertEqual(len(core.remesh_selected(src, empty, None).faces), len(src.faces))

    def test_surface_deviation_measures_distance_to_reference(self):
        base = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        ref = core.Mesh(
            np.asarray(base.vertices, float), np.asarray(base.faces, np.int32)
        )
        same = core.surface_deviation(ref, ref)
        self.assertEqual(len(same), len(ref.vertices))
        self.assertLess(float(same.max()), 1e-6)
        grown = trimesh.creation.icosphere(subdivisions=3, radius=1.1)
        out = core.surface_deviation(
            core.Mesh(
                np.asarray(grown.vertices, float),
                np.asarray(grown.faces, np.int32),
            ),
            ref,
        )
        self.assertAlmostEqual(float(out.mean()), 0.1, delta=0.01)
        self.assertLess(float(out.max()), 0.2)
        with self.assertRaises(ValueError):
            core.surface_deviation(
                ref, core.Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int32))
            )

    def test_ray_exit_distance_hits_far_wall(self):
        base = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        sphere = core.Mesh(
            np.asarray(base.vertices, float), np.asarray(base.faces, np.int32)
        )
        hit = core.ray_exit_distance(sphere, np.zeros(3), np.array([1.0, 0.0, 0.0]))
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit, 1.0, delta=0.05)
        miss = core.ray_exit_distance(
            sphere, np.array([5.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
        )
        self.assertIsNone(miss)
        empty = core.Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int32))
        self.assertIsNone(core.ray_exit_distance(empty, np.zeros(3), np.ones(3)))

    def test_transform_mesh_move_rotate_scale(self):
        verts = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ],
            float,
        )
        faces = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
            np.int32,
        )
        box = core.Mesh(verts, faces)
        moved = core.transform_mesh(box, offset=(1.0, 2.0, 3.0))
        np.testing.assert_allclose(moved.vertices.mean(axis=0), [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(moved.faces, faces)
        rotated = core.transform_mesh(box, rotation=(0.0, 0.0, 90.0))
        np.testing.assert_allclose(rotated.vertices[1], [1.0, 1.0, -1.0], atol=1e-9)
        scaled = core.transform_mesh(box, scale=2.0)
        np.testing.assert_allclose(scaled.vertices.max(axis=0), [2.0, 2.0, 2.0])
        np.testing.assert_allclose(scaled.vertices.min(axis=0), [-2.0, -2.0, -2.0])
        with self.assertRaises(ValueError):
            core.transform_mesh(box, scale=0.0)
        with self.assertRaises(ValueError):
            core.transform_mesh(box, offset=(0.0, 0.0, float("nan")))
    def test_diagnose_and_repair_report_progress(self):
        mesh = defective_sphere()
        seen = []
        diag = core.diagnose(mesh, progress=lambda f, s: seen.append((f, s)))
        self.assertFalse(diag.watertight)
        self.assertEqual(seen[-1], (1.0, "Done"))
        fractions = [f for f, _ in seen]
        self.assertEqual(fractions, sorted(fractions))
        self.assertTrue(all(stage for _, stage in seen))
        self.assertGreaterEqual(len(seen), 5)
        self.assertEqual(core.diagnose(mesh).watertight, diag.watertight)

        steps = []
        fixed, report = core.repair(mesh, progress=lambda f, s: steps.append((f, s)))
        self.assertTrue(report.after.watertight)
        self.assertTrue(fixed.faces.size > 0)
        self.assertEqual(steps[-1], (1.0, "Done"))
        self.assertEqual([f for f, _ in steps], sorted(f for f, _ in steps))
        stages = [stage for _, stage in steps]
        self.assertIn("Diagnosing", stages)
        self.assertIn("Repairing topology", stages)
        self.assertIn("Checking result", stages)


if __name__ == "__main__":
    unittest.main()

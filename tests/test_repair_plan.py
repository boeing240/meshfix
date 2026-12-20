import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pymeshlab
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "benchmarks"))

from meshfix import actions, ai, core  # noqa: E402
from fixtures import (  # noqa: E402
    box,
    branched_boundary,
    cup_with_ragged_recess,
    folded_fan_with_twisted_rim,
    noisy_sphere,
    open_tube,
    oval_tube,
    overlapping_boxes,
    pipe_wall_defect,
    pipe_wall_hole,
    plate_with_ragged_hole,
    thick_ring_with_ragged_hole,
)
import repair as bench  # noqa: E402


def two_boxes_shared_vertex() -> core.Mesh:
    a = box(10.0, (0.0, 0.0, 0.0))
    b = box(10.0, (10.0, 10.0, 10.0))
    return core.weld_exact(
        np.vstack([a.vertices, b.vertices]),
        np.vstack([a.faces, b.faces + len(a.vertices)]),
    )


def cube_with_zero_area_face() -> core.Mesh:
    m = box(10.0)
    v = m.vertices.copy()
    f = [tuple(int(x) for x in tri) for tri in m.faces]
    top = [
        i
        for i, tri in enumerate(f)
        if all(abs(v[k, 2] - 5.0) < 1e-9 for k in tri)
    ]
    idx = top[0]
    a, b, c = f[idx]
    p = len(v)
    v = np.vstack([v, (v[a] + v[b] + v[c]) / 3.0])
    v[p] = (v[a] + v[b]) / 2.0
    f[idx : idx + 1] = [(a, b, p), (b, c, p), (c, a, p)]
    return core.Mesh(v, np.asarray(f, dtype=np.int32))


def nested_cubes(cavity_inward: bool = True) -> core.Mesh:
    outer = box(20.0)
    inner = box(10.0)
    inner_faces = inner.faces[:, ::-1] if cavity_inward else inner.faces
    return core.Mesh(
        np.vstack([outer.vertices, inner.vertices]),
        np.vstack([outer.faces, inner_faces + len(outer.vertices)]),
    )


class _FailingSelfIntersections:
    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def compute_selection_by_self_intersections_per_face(self):
        raise RuntimeError("forced self-intersection failure")


class RepairPlanBaselineTests(unittest.TestCase):
    def test_b1_small_open_tube_ends_are_preserved(self):
        fixed, report = core.repair(open_tube(1.0, 4.0), core.RepairParams())
        self.assertEqual(report.holes_closed, 0)
        self.assertEqual(report.holes_left, 2)
        self.assertEqual(len(core.diagnose(fixed).holes), 2)
        self.assertEqual(report.hole_skips, {"protected_opening": 2})

    def test_b2_large_tube_ends_are_preserved_under_limit(self):
        fixed, report = core.repair(
            open_tube(10.0, 40.0), core.RepairParams(max_hole_diameter=21.0)
        )
        self.assertEqual(report.holes_closed, 0)
        self.assertEqual(report.holes_left, 2)
        self.assertEqual(len(core.diagnose(fixed).holes), 2)
        self.assertEqual(report.hole_skips, {"protected_opening": 2})

    def test_b1_b2_through_auto_repair_action(self):
        for mesh, limit in (
            (open_tube(1.0, 4.0), 3.0),
            (open_tube(10.0, 40.0), 21.0),
        ):
            opts = actions.default_opts()
            opts["settings"]["hole_size"] = limit
            opts["settings"]["smooth"] = False
            opts["settings"]["simplify"] = False
            opts["diag"] = core.diagnose(mesh)
            action = ai.AISuggestion(
                action="auto_repair",
                label="Auto Repair",
                params={"hole_size": limit},
            )
            fixed, diag, summary, closed, left = actions.run_action_core(
                action, mesh, opts
            )
            self.assertEqual(closed, 0)
            self.assertEqual(left, 2)
            self.assertEqual(len(diag.holes), 2)
            self.assertIn("closed 0 hole(s), 2 left", summary)
            self.assertEqual(len(fixed.faces), len(mesh.faces))

    def test_b3_overlapping_boxes_are_not_print_ready(self):
        d = core.diagnose(overlapping_boxes())
        self.assertEqual(d.self_intersections, 12)
        self.assertFalse(d.print_ready)
        self.assertFalse(d.volume_reliable)
        self.assertTrue(
            any("self-intersections" in r for r in d.print_ready_reasons)
        )

    def test_b4_health_keeps_first_result_when_second_check_fails(self):
        mesh = two_boxes_shared_vertex()
        real = pymeshlab.MeshSet()
        real.add_mesh(
            pymeshlab.Mesh(
                mesh.vertices.astype(np.float64), mesh.faces.astype(np.int32)
            )
        )
        fake = _FailingSelfIntersections(real)
        with mock.patch.object(core, "_to_ms", return_value=fake):
            result = core._pymeshlab_health(mesh)
        self.assertEqual(result.self_intersections, 0)
        self.assertEqual(result.non_manifold_vertices, 1)
        self.assertEqual(result.status["self_intersections"], "failed")
        self.assertEqual(result.status["non_manifold_vertices"], "ok")
        self.assertIn("forced", result.errors["self_intersections"])


class DiagnosticsReadinessTests(unittest.TestCase):
    def test_t01_only_clean_cube_is_print_ready(self):
        clean = core.diagnose(box(10.0))
        self.assertTrue(clean.print_ready)
        self.assertEqual(clean.print_ready_reasons, [])
        self.assertTrue(clean.volume_reliable)
        empty = core.diagnose(core.Mesh(np.zeros((0, 3)), np.zeros((0, 3), int)))
        self.assertFalse(empty.print_ready)
        self.assertIn("empty mesh", empty.print_ready_reasons)
        zero_face = core.diagnose(cube_with_zero_area_face())
        self.assertFalse(zero_face.print_ready)
        self.assertTrue(
            any("degenerate" in r for r in zero_face.print_ready_reasons)
        )
        shared = core.diagnose(two_boxes_shared_vertex())
        self.assertFalse(shared.print_ready)
        self.assertTrue(
            any("non-manifold vertices" in r for r in shared.print_ready_reasons)
        )
        dup_mesh = box(10.0)
        dup = core.Mesh(
            dup_mesh.vertices.copy(),
            np.vstack([dup_mesh.faces, dup_mesh.faces[:1]]).astype(np.int32),
        )
        dup_diag = core.diagnose(dup)
        self.assertFalse(dup_diag.print_ready)
        self.assertTrue(
            any("duplicate faces" in r for r in dup_diag.print_ready_reasons)
        )

    def test_t02_nested_cubes_volume_and_orientation(self):
        self.assertFalse(core.diagnose(overlapping_boxes()).print_ready)
        cavity = core.diagnose(nested_cubes(cavity_inward=True))
        self.assertTrue(cavity.print_ready, cavity.print_ready_reasons)
        self.assertTrue(cavity.volume_reliable)
        self.assertAlmostEqual(cavity.volume, 7000.0, delta=7000.0 * 1e-6)
        both_outward = core.diagnose(nested_cubes(cavity_inward=False))
        self.assertFalse(both_outward.print_ready)
        self.assertFalse(both_outward.volume_reliable)
        self.assertTrue(
            any(
                "cavities oriented outward" in r
                for r in both_outward.print_ready_reasons
            )
        )
        fixed = core.orient_outward(nested_cubes(cavity_inward=False))
        fixed_diag = core.diagnose(fixed)
        self.assertTrue(fixed_diag.print_ready, fixed_diag.print_ready_reasons)
        self.assertAlmostEqual(fixed_diag.volume, 7000.0, delta=7000.0 * 1e-6)
        open_mesh = core.diagnose(open_tube(10.0, 20.0))
        self.assertFalse(open_mesh.volume_reliable)
        self.assertFalse(open_mesh.print_ready)

    def test_t03_unavailable_health_check_marks_status_and_blocks_ready(
        self,
    ):
        mesh = box(10.0)
        self.assertTrue(core.diagnose(mesh).print_ready)
        with mock.patch.object(
            core,
            "_measure_self_intersections",
            side_effect=AttributeError("disabled"),
        ):
            d = core.diagnose(mesh)
        self.assertEqual(d.check_status["self_intersections"], "unavailable")
        self.assertEqual(d.check_status["non_manifold_vertices"], "ok")
        self.assertEqual(d.non_manifold_vertices, 0)
        self.assertEqual(d.vertices, 8)
        self.assertTrue(d.watertight)
        self.assertFalse(d.print_ready)
        self.assertTrue(
            any("self_intersections" in r for r in d.print_ready_reasons)
        )
        overlap = overlapping_boxes()
        with mock.patch.object(
            core,
            "_measure_non_manifold_vertices",
            side_effect=AttributeError("disabled"),
        ):
            d = core.diagnose(overlap)
        self.assertEqual(d.check_status["non_manifold_vertices"], "unavailable")
        self.assertEqual(d.check_status["self_intersections"], "ok")
        self.assertEqual(d.self_intersections, 12)
        self.assertFalse(d.print_ready)
        with mock.patch.object(
            core,
            "_measure_non_manifold_vertices",
            side_effect=AttributeError("disabled"),
        ), mock.patch.object(
            core,
            "_measure_self_intersections",
            side_effect=RuntimeError("boom"),
        ):
            d = core.diagnose(mesh)
        self.assertEqual(d.check_status["non_manifold_vertices"], "unavailable")
        self.assertEqual(d.check_status["self_intersections"], "failed")
        self.assertFalse(d.print_ready)

    def test_masks_raise_instead_of_reporting_no_defects(self):
        mesh = box(10.0)
        with mock.patch.object(
            core, "_to_ms", side_effect=RuntimeError("engine missing")
        ):
            with self.assertRaises(core.HealthCheckError):
                core.self_intersection_mask(mesh)
            with self.assertRaises(core.HealthCheckError):
                core.non_manifold_vertex_mask(mesh)


class HoleClassificationTests(unittest.TestCase):
    def test_t04_tube_ends_are_openings_at_any_size_and_angle(self):
        rot = trimesh.transformations.rotation_matrix(0.6, [0.3, 0.7, 0.2])
        for radius in (1.0, 1.5, 2.0, 5.0, 10.0):
            for sections in (32, 64):
                for rotate in (False, True):
                    mesh = open_tube(
                        radius=radius, height=4.0 * radius, sections=sections
                    )
                    if rotate:
                        mesh = core.Mesh(
                            trimesh.transform_points(mesh.vertices, rot),
                            mesh.faces.copy(),
                        )
                    loops = core.boundary_loops(mesh.faces, len(mesh.vertices))
                    info = core.classify_holes(
                        mesh.vertices,
                        mesh.faces,
                        loops,
                        max_diameter=1.1 * 2.0 * radius,
                    )
                    self.assertEqual(len(loops), 2, (radius, sections, rotate))
                    self.assertEqual(len(info), 2)
                    for h in info:
                        self.assertEqual(h.kind, "opening", h)
                        self.assertFalse(h.ambiguous, h)
                        self.assertTrue(h.valid, h)
                        self.assertEqual(h.decision, "preserve", h)
                        self.assertEqual(h.decision_reason, "opening", h)

    def test_t05_ragged_side_cut_is_a_defect_while_ends_are_openings(self):
        _, defect, _ = pipe_wall_defect(
            radius=10.0, height=40.0, sections=64, rows=41, defect_radius=1.0
        )
        loops = core.boundary_loops(defect.faces, len(defect.vertices))
        info = core.classify_holes(
            defect.vertices, defect.faces, loops, max_diameter=3.0
        )
        self.assertEqual(len(loops), 3)
        self.assertEqual(len(info), 3)
        openings = [h for h in info if h.decision == "preserve"]
        fills = [h for h in info if h.decision == "fill"]
        self.assertEqual(len(openings), 2)
        self.assertTrue(all(h.kind == "opening" for h in openings))
        self.assertTrue(all(abs(h.diameter - 19.98) < 0.5 for h in openings))
        self.assertEqual(len(fills), 1)
        self.assertFalse(fills[0].ambiguous)
        self.assertLess(fills[0].diameter, 3.0)
        self.assertGreater(fills[0].tube, 0.8)

    def test_t06_oval_branched_and_undefined_boundaries_are_not_auto_filled(self):
        oval = oval_tube()
        info = core.classify_holes(oval.vertices, oval.faces)
        self.assertEqual(len(info), 2)
        for h in info:
            self.assertEqual(h.kind, "opening", h)
            self.assertEqual(h.decision, "preserve", h)
            self.assertFalse(h.ambiguous, h)
            self.assertLess(h.ellipse, 0.1)
            self.assertAlmostEqual(h.diameter, 14.14, delta=0.3)
        fan = branched_boundary()
        loops = core.boundary_loops(fan.faces, len(fan.vertices))
        self.assertEqual(len(loops), 1)
        counts: dict[tuple[int, int], int] = {}
        for tri in fan.faces.tolist():
            for a, b in ((0, 1), (1, 2), (2, 0)):
                key = (min(tri[a], tri[b]), max(tri[a], tri[b]))
                counts[key] = counts.get(key, 0) + 1
        boundary = {k for k, c in counts.items() if c == 1}
        for loop in loops:
            for i in range(len(loop)):
                a, b = loop[i], loop[(i + 1) % len(loop)]
                self.assertIn((min(a, b), max(a, b)), boundary)
        info = core.classify_holes(fan.vertices, fan.faces, loops)
        self.assertTrue(info)
        for h in info:
            self.assertFalse(h.valid, h)
            self.assertTrue(h.ambiguous, h)
            self.assertEqual(h.decision, "review", h)
            self.assertEqual(h.decision_reason, "invalid_boundary", h)
            self.assertTrue(h.reason)
        folded = folded_fan_with_twisted_rim()
        info = core.classify_holes(folded.vertices, folded.faces)
        self.assertEqual(len(info), 1)
        self.assertFalse(info[0].measured)
        self.assertLess(info[0].diameter, 1e-3)
        self.assertEqual(info[0].decision, "review")
        self.assertEqual(info[0].decision_reason, "invalid_boundary")
        cup, _ = cup_with_ragged_recess()
        info = core.classify_holes(cup.vertices, cup.faces)
        self.assertTrue(info)
        self.assertTrue(all(h.decision == "review" for h in info), info)
        self.assertTrue(all(h.decision_reason for h in info), info)

    def test_decision_order_protection_ambiguity_opening_limit_defect(self):
        tube = open_tube(radius=10.0, height=40.0)
        loops = core.boundary_loops(tube.faces, len(tube.vertices))
        info = core.classify_holes(tube.vertices, tube.faces, loops, protected={0})
        self.assertEqual(info[0].decision, "preserve")
        self.assertEqual(info[0].decision_reason, "protected")
        self.assertEqual(info[1].decision_reason, "opening")
        ring, _ = thick_ring_with_ragged_hole()
        loops = core.boundary_loops(ring.faces, len(ring.vertices))
        info = core.classify_holes(
            ring.vertices, ring.faces, loops, max_diameter=10.0
        )
        self.assertEqual(info[0].decision, "fill")
        self.assertEqual(info[0].decision_reason, "defect")
        info = core.classify_holes(
            ring.vertices, ring.faces, loops, max_diameter=2.0
        )
        self.assertEqual(info[0].decision, "review")
        self.assertEqual(info[0].decision_reason, "size_limit")
        info = core.classify_holes(
            ring.vertices, ring.faces, loops, max_diameter=10.0, protected={0}
        )
        self.assertEqual(info[0].decision, "preserve")
        self.assertEqual(info[0].decision_reason, "protected")
        cup, _ = cup_with_ragged_recess()
        loops = core.boundary_loops(cup.faces, len(cup.vertices))
        info = core.classify_holes(
            cup.vertices, cup.faces, loops, max_diameter=100.0
        )
        self.assertEqual(info[0].decision, "review")
        self.assertEqual(info[0].decision_reason, "invalid_boundary")

    def test_pinched_boundary_with_shared_vertex_is_not_auto_filled(self):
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
        keep = np.ones(len(faces), dtype=bool)
        keep[list(pair)] = False
        src = core.weld_exact(mesh.vertices, faces[keep])
        loops = core.boundary_loops(src.faces, len(src.vertices))
        self.assertEqual(len(loops), 1)
        info = core.classify_holes(src.vertices, src.faces, loops)
        self.assertFalse(info[0].valid)
        self.assertTrue(info[0].ambiguous)
        self.assertEqual(info[0].decision, "review")
        self.assertEqual(info[0].decision_reason, "invalid_boundary")

    def test_b1_classification_keeps_small_tube_ends_as_openings(self):
        mesh = open_tube(1.0, 4.0)
        d = core.diagnose(mesh)
        self.assertEqual(len(d.hole_info), 2)
        for h in d.hole_info:
            self.assertEqual(h.kind, "opening", h)
            self.assertEqual(h.decision, "preserve", h)
            self.assertFalse(h.ambiguous, h)


def _loops_summary(mesh: core.Mesh) -> list[tuple[float, float, float, float]]:
    out = []
    for lp in core.boundary_loops(mesh.faces, len(mesh.vertices)):
        pts = mesh.vertices[np.asarray(lp)]
        c = pts.mean(axis=0)
        out.append(
            (
                round(float(c[0]), 4),
                round(float(c[1]), 4),
                round(float(c[2]), 4),
                round(core.loop_diameter(mesh.vertices, lp), 4),
            )
        )
    return sorted(out)


def _rim_kept(mesh: core.Mesh, points: np.ndarray) -> bool:
    return all(
        float(np.min(np.linalg.norm(mesh.vertices - p, axis=1))) < 1e-6
        for p in points
    )


class RepairExecutionTests(unittest.TestCase):
    def test_t07_same_size_opening_kept_and_wall_defect_filled(self):
        mesh = pipe_wall_hole(hole_radius=10.0)
        info = core.classify_holes(mesh.vertices, mesh.faces)
        ends = [h for h in info if h.decision == "preserve"]
        defects = [h for h in info if h.decision == "fill"]
        self.assertEqual(len(ends), 2)
        self.assertEqual(len(defects), 1)
        self.assertAlmostEqual(
            ends[0].diameter, defects[0].diameter, delta=1.5
        )
        fixed, report = core.repair(
            mesh, core.RepairParams(max_hole_diameter=30.0, smooth=False)
        )
        self.assertEqual(report.holes_closed, 1)
        self.assertEqual(report.holes_left, 2)
        self.assertEqual(report.hole_skips, {"protected_opening": 2})
        self.assertTrue(
            any("Filled holes: 1" in step for step in report.steps)
        )
        self.assertFalse(
            any("Large holes" in step for step in report.steps)
        )
        after = core.classify_holes(fixed.vertices, fixed.faces)
        self.assertEqual(len(after), 2)
        self.assertTrue(all(h.decision == "preserve" for h in after))
        for h in ends:
            self.assertTrue(
                _rim_kept(fixed, mesh.vertices[np.asarray(h.loop)]), h
            )

    def test_t07_trim_and_second_pass_keep_protected_ends(self):
        mesh = pipe_wall_hole(hole_radius=10.0)
        info = core.classify_holes(mesh.vertices, mesh.faces)
        defect = next(h for h in info if h.decision == "fill")
        ends = [h for h in info if h.decision == "preserve"]
        fixed, count = core.fill_holes(
            mesh, trim_mm=0.5, allowed_loops=[list(defect.loop)]
        )
        self.assertEqual(count, 1)
        self.assertEqual(
            len(core.boundary_loops(fixed.faces, len(fixed.vertices))), 2
        )
        for h in ends:
            self.assertTrue(
                _rim_kept(fixed, mesh.vertices[np.asarray(h.loop)]), h
            )
        fixed2, report = core.repair(
            fixed, core.RepairParams(max_hole_diameter=30.0, smooth=False)
        )
        self.assertEqual(report.holes_closed, 0)
        self.assertEqual(report.holes_left, 2)
        self.assertEqual(report.hole_skips, {"protected_opening": 2})
        self.assertEqual(len(core.diagnose(fixed2).holes), 2)
        for h in ends:
            self.assertTrue(
                _rim_kept(fixed2, mesh.vertices[np.asarray(h.loop)]), h
            )

    def test_t07_replaced_protected_boundary_is_detected_and_rolled_back(self):
        mesh = pipe_wall_hole(hole_radius=10.0)
        info = core.classify_holes(mesh.vertices, mesh.faces)
        defect = next(h for h in info if h.decision == "fill")
        ends = [h for h in info if h.decision == "preserve"]
        filled, count = core.fill_holes(mesh, allowed_loops=[list(defect.loop)])
        self.assertEqual(count, 1)
        filled_loops = core.boundary_loops(filled.faces, len(filled.vertices))
        self.assertEqual(len(filled_loops), 2)
        ring = np.asarray(
            max(
                filled_loops,
                key=lambda lp: filled.vertices[np.asarray(lp)][:, 2].mean(),
            ),
            dtype=np.int64,
        )
        v = filled.vertices.copy()
        f = filled.faces.astype(np.int64).copy()
        cid = len(v)
        v = np.vstack([v, v[ring].mean(axis=0)])
        fan = np.array(
            [
                [int(ring[i]), int(ring[(i + 1) % len(ring)]), cid]
                for i in range(len(ring))
            ],
            dtype=np.int64,
        )
        f = np.vstack([f, fan])
        centers = v[f].mean(axis=1)
        low_hole = (
            np.linalg.norm(centers - np.array([-10.0, 0.0, 10.0]), axis=1)
            < 6.0
        )
        f = f[~low_hole]
        candidate = core.Mesh(v, f.astype(np.int32))
        loops = core.boundary_loops(candidate.faces, len(candidate.vertices))
        self.assertEqual(len(loops), 2)
        snaps = [core._loop_snapshot(mesh.vertices, list(h.loop)) for h in ends]
        self.assertFalse(core._protected_kept(candidate, snaps))
        params = core.RepairParams(max_hole_diameter=30.0, smooth=False)

        def fake_fill(work, allowed_loops=None, **kwargs):
            return candidate, 1

        with mock.patch.object(core, "fill_holes", side_effect=fake_fill):
            fixed, report = core.repair(mesh, params)
        self.assertEqual(report.holes_closed, 0)
        self.assertTrue(
            any("rolled back" in s for s in report.skipped), report.skipped
        )
        self.assertEqual(
            len(core.boundary_loops(fixed.faces, len(fixed.vertices))), 3
        )
        self.assertEqual(report.holes_left, 3)
        self.assertEqual(
            report.hole_skips, {"protected_opening": 2, "fill_failed": 1}
        )
        for h in ends:
            self.assertTrue(
                _rim_kept(fixed, mesh.vertices[np.asarray(h.loop)]), h
            )

    def test_t08_limit_boundaries_and_manual_controls(self):
        mesh, _ = plate_with_ragged_hole()
        info = core.classify_holes(mesh.vertices, mesh.faces)
        self.assertEqual(len(info), 1)
        self.assertEqual(info[0].decision, "fill")
        d = info[0].diameter
        below, rep = core.repair(
            mesh, core.RepairParams(max_hole_diameter=d - 0.2, smooth=False)
        )
        self.assertEqual(rep.holes_closed, 0)
        self.assertEqual(rep.holes_left, 1)
        self.assertEqual(rep.hole_skips, {"size_limit": 1})
        self.assertEqual(len(core.diagnose(below).holes), 1)
        at, rep = core.repair(
            mesh, core.RepairParams(max_hole_diameter=d, smooth=False)
        )
        self.assertEqual(rep.holes_closed, 1)
        self.assertEqual(rep.holes_left, 0)
        above, rep = core.repair(
            mesh, core.RepairParams(max_hole_diameter=d + 0.2, smooth=False)
        )
        self.assertEqual(rep.holes_closed, 1)
        self.assertEqual(rep.holes_left, 0)
        kept, count = core.fill_holes(
            mesh, face_mask=np.zeros(len(mesh.faces), dtype=bool)
        )
        self.assertEqual(count, 0)
        self.assertTrue(np.array_equal(kept.faces, mesh.faces))
        self.assertTrue(np.array_equal(kept.vertices, mesh.vertices))
        before = _loops_summary(mesh)
        off, rep = core.repair(
            mesh,
            core.RepairParams(fill_holes=False, smooth=False, simplify=False),
        )
        self.assertEqual(rep.holes_closed, 0)
        self.assertEqual(rep.holes_left, 1)
        self.assertIn("Fill holes", rep.skipped)
        self.assertEqual(_loops_summary(off), before)
        zero, rep = core.repair(
            mesh, core.RepairParams(max_hole_diameter=0, smooth=False)
        )
        self.assertEqual(rep.holes_closed, 0)
        self.assertEqual(rep.holes_left, 1)
        self.assertIn("Fill holes", rep.skipped)
        self.assertEqual(rep.hole_skips, {})
        self.assertEqual(_loops_summary(zero), before)
        all_holes, count = core.fill_holes(mesh)
        self.assertEqual(count, 1)
        self.assertEqual(
            len(core.boundary_loops(all_holes.faces, len(all_holes.vertices))), 0
        )
        tube_filled, count = core.fill_holes(open_tube(1.0, 4.0))
        self.assertEqual(count, 2)
        self.assertEqual(
            len(
                core.boundary_loops(
                    tube_filled.faces, len(tube_filled.vertices)
                )
            ),
            0,
        )
        for bad in (-1.0, float("nan"), "abc", None):
            with self.assertRaises(ValueError):
                core.repair(
                    mesh, core.RepairParams(max_hole_diameter=bad, smooth=False)
                )
        for bad in (-1.0, float("nan"), "abc"):
            with self.assertRaises(ValueError):
                core.fill_holes(mesh, max_diameter=bad)


class FixturesTests(unittest.TestCase):
    def test_noisy_sphere_keeps_clean_reference_and_is_deterministic(self):
        clean, noisy = noisy_sphere()
        self.assertEqual(len(clean.faces), len(noisy.faces))
        self.assertFalse(np.array_equal(clean.vertices, noisy.vertices))
        self.assertTrue(np.allclose(np.linalg.norm(clean.vertices, axis=1), 20.0))
        _, noisy2 = noisy_sphere()
        self.assertTrue(np.array_equal(noisy.vertices, noisy2.vertices))

    def test_pipe_wall_defect_keeps_clean_reference_and_removed_faces(self):
        clean, defect, removed = pipe_wall_defect()
        self.assertEqual(len(clean.faces), len(defect.faces) + len(removed))
        self.assertGreater(len(removed), 0)
        kinds = [h.kind for h in core.diagnose(defect).hole_info]
        self.assertEqual(kinds.count("opening"), 2)
        self.assertGreaterEqual(kinds.count("defect"), 1)


class BenchmarkTests(unittest.TestCase):
    def test_scenario_run_is_repeatable(self):
        scenario = bench.build_scenarios(42)[0]
        first = bench.run_scenario(scenario)
        second = bench.run_scenario(scenario)
        self.assertEqual(first["after"], second["after"])
        self.assertEqual(first["report"], second["report"])
        self.assertEqual(first["name"], "b1_tube_default")

    def test_suite_has_fixed_scenarios(self):
        names = [s.name for s in bench.build_scenarios(42)]
        self.assertIn("b1_tube_default", names)
        self.assertIn("b2_tube_limit_21", names)
        self.assertIn("b3_overlap_diagnose", names)
        self.assertIn("noisy_sphere_smooth", names)

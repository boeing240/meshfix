import unittest

import numpy as np

from meshfix import core  # noqa: E402
import fixtures  # noqa: E402


def folded_box() -> core.Mesh:
    box = fixtures.subdivided_box(10.0, 1.0)
    v = box.vertices.copy()
    top = int(
        np.argmin(np.linalg.norm(v - np.array([0.0, 0.0, 5.0]), axis=1))
    )
    v[top] = (v[top][0], v[top][1], -6.0)
    return core.Mesh(v, box.faces.copy())


def nested_cubes(cavity_inward: bool = True) -> core.Mesh:
    outer = fixtures.box(20.0)
    inner = fixtures.box(10.0)
    inner_faces = inner.faces[:, ::-1] if cavity_inward else inner.faces
    return core.Mesh(
        np.vstack([outer.vertices, inner.vertices]),
        np.vstack([outer.faces, inner_faces + len(outer.vertices)]),
    )


def hollow_box_with_fold() -> core.Mesh:
    outer = fixtures.subdivided_box(20.0, 1.0)
    inner = fixtures.box(10.0)
    v = np.vstack([outer.vertices, inner.vertices]).copy()
    f = np.vstack([outer.faces, inner.faces[:, ::-1] + len(outer.vertices)])
    top = int(
        np.argmin(
            np.linalg.norm(outer.vertices - np.array([0.0, 0.0, 10.0]), axis=1)
        )
    )
    v[top] = (v[top][0], v[top][1], -12.0)
    return core.Mesh(v, f)


class IntersectionRepairTests(unittest.TestCase):
    def test_si_groups_are_localized(self):
        fold = folded_box()
        groups = core.self_intersection_groups(fold)
        self.assertEqual(len(groups), 1)
        g = groups[0]
        self.assertEqual(g.components, [0])
        self.assertLessEqual(len(g.faces), 24)
        self.assertLess(len(g.region), len(fold.faces) // 10)
        self.assertGreaterEqual(g.diameter, 10.0)
        self.assertLess(g.diameter, 15.0)
        self.assertGreater(g.bbox_max[2], 4.0)
        self.assertLess(g.bbox_min[2], -5.0)
        boxes = fixtures.overlapping_boxes()
        gb = core.self_intersection_groups(boxes)
        self.assertEqual(len(gb), 1)
        self.assertEqual(gb[0].components, [0, 1])
        self.assertEqual(len(gb[0].faces), 12)

    def test_t18_local_fold_repaired_without_new_defects(self):
        fold = folded_box()
        v_before = fold.vertices.copy()
        f_before = fold.faces.copy()
        self.assertEqual(core.diagnose(fold).self_intersections, 12)
        fixed, rep = core.repair_self_intersections(fold)
        self.assertTrue(rep.resolved)
        self.assertEqual(rep.approach, "local")
        self.assertEqual(rep.before, 12)
        self.assertEqual(rep.after, 0)
        d = core.diagnose(fixed)
        self.assertEqual(d.self_intersections, 0)
        self.assertTrue(d.watertight)
        self.assertEqual(d.components, 1)
        self.assertEqual(d.non_manifold_edges, 0)
        self.assertEqual(d.non_manifold_vertices, 0)
        self.assertEqual(d.boundary_edges, 0)
        self.assertAlmostEqual(d.volume, 1000.0, delta=1e-6)
        self.assertTrue(d.print_ready)
        self.assertTrue(np.array_equal(fold.vertices, v_before))
        self.assertTrue(np.array_equal(fold.faces, f_before))

    def test_t18_repair_fixes_local_fold(self):
        fold = folded_box()
        fixed, report = core.repair(fold)
        self.assertEqual(report.self_intersections_before, 12)
        self.assertEqual(report.self_intersections_after, 0)
        self.assertEqual(report.intersection_approach, "local")
        self.assertTrue(report.intersection_resolved)
        self.assertFalse(report.intersection_conflicts)
        self.assertTrue(report.goal_met)
        self.assertEqual(report.status, "success")
        d = report.after
        self.assertEqual(d.self_intersections, 0)
        self.assertTrue(d.watertight)
        self.assertAlmostEqual(d.volume, 1000.0, delta=1e-3)
        self.assertTrue(d.print_ready)
        self.assertEqual(core.diagnose(fixed).self_intersections, 0)

    def test_t18_separate_bodies_are_not_merged(self):
        boxes = fixtures.overlapping_boxes()
        v_before = boxes.vertices.copy()
        f_before = boxes.faces.copy()
        fixed, rep = core.repair_self_intersections(boxes)
        self.assertEqual(rep.approach, "none")
        self.assertFalse(rep.resolved)
        self.assertEqual(rep.reason, "unresolved_conflict")
        self.assertEqual(len(rep.conflicts), 1)
        self.assertEqual(rep.conflicts[0]["type"], "separate_bodies")
        self.assertEqual(rep.conflicts[0]["components"], [0, 1])
        self.assertEqual(rep.after, 12)
        self.assertTrue(np.array_equal(fixed.vertices, boxes.vertices))
        self.assertTrue(np.array_equal(fixed.faces, boxes.faces))
        d = core.diagnose(fixed)
        self.assertEqual(d.components, 2)
        self.assertEqual(d.self_intersections, 12)
        self.assertFalse(d.print_ready)
        self.assertTrue(
            any("self-intersections" in r for r in d.print_ready_reasons)
        )
        self.assertTrue(np.array_equal(boxes.vertices, v_before))
        self.assertTrue(np.array_equal(boxes.faces, f_before))

    def test_t18_repair_reports_conflict_and_keeps_geometry(self):
        boxes = fixtures.overlapping_boxes()
        repaired, report = core.repair(boxes)
        self.assertEqual(report.self_intersections_before, 12)
        self.assertEqual(report.self_intersections_after, 12)
        self.assertEqual(report.intersection_approach, "none")
        self.assertFalse(report.intersection_resolved)
        self.assertTrue(report.intersection_conflicts)
        self.assertFalse(report.goal_met)
        self.assertEqual(report.status, "unchanged")
        self.assertEqual(report.reason, "unresolved_conflict")
        self.assertTrue(any("unresolved conflict" in s for s in report.steps))
        self.assertTrue(np.array_equal(repaired.vertices, boxes.vertices))
        self.assertTrue(np.array_equal(repaired.faces, boxes.faces))
        d = core.diagnose(repaired)
        self.assertEqual(d.components, 2)
        self.assertEqual(d.self_intersections, 12)
        self.assertFalse(d.print_ready)

    def test_t02_nested_cubes_cavity_preserved(self):
        nested = nested_cubes()
        d = core.diagnose(nested)
        self.assertTrue(d.print_ready)
        self.assertTrue(d.volume_reliable)
        self.assertEqual(d.components, 2)
        self.assertAlmostEqual(d.volume, 7000.0, delta=7000.0 * 1e-6)
        fixed, report = core.repair(nested)
        d2 = core.diagnose(fixed)
        self.assertEqual(d2.components, 2)
        self.assertTrue(d2.watertight)
        self.assertAlmostEqual(d2.volume, 7000.0, delta=7000.0 * 1e-6)
        self.assertTrue(d2.print_ready)
        self.assertEqual(report.self_intersections_before, 0)
        self.assertEqual(report.intersection_approach, "none")

    def test_hollow_box_keeps_cavity_when_fold_is_repaired(self):
        hollow = hollow_box_with_fold()
        before = core.diagnose(hollow)
        self.assertEqual(before.components, 2)
        self.assertGreater(before.self_intersections, 0)
        self.assertFalse(before.print_ready)
        fixed, rep = core.repair_self_intersections(hollow)
        self.assertTrue(rep.resolved)
        self.assertEqual(rep.approach, "local")
        self.assertTrue(any("meshfix" in r for r in rep.rejected))
        d = core.diagnose(fixed)
        self.assertEqual(d.components, 2)
        self.assertTrue(d.watertight)
        self.assertEqual(d.self_intersections, 0)
        self.assertTrue(d.volume_reliable)
        self.assertAlmostEqual(d.volume, 7000.0, delta=7000.0 * 1e-6)
        self.assertTrue(d.print_ready)

    def test_meshfix_candidate_rejected_for_open_boundary(self):
        fan = fixtures.folded_fan_with_twisted_rim(40)
        v_before = fan.vertices.copy()
        f_before = fan.faces.copy()
        fixed, rep = core.repair_self_intersections(fan)
        self.assertFalse(rep.resolved)
        self.assertEqual(rep.approach, "none")
        self.assertEqual(rep.reason, "unresolved_self_intersections")
        self.assertEqual(rep.after, 2)
        self.assertTrue(any("boundaries changed" in r for r in rep.rejected))
        self.assertTrue(np.array_equal(fixed.vertices, fan.vertices))
        self.assertTrue(np.array_equal(fixed.faces, fan.faces))
        self.assertTrue(np.array_equal(fan.vertices, v_before))
        self.assertTrue(np.array_equal(fan.faces, f_before))
        self.assertEqual(core.diagnose(fixed).self_intersections, 2)

    def test_poisson_assessment_measures_channels_and_deviation(self):
        tube = fixtures.open_tube(radius=10.0, height=40.0)
        same = core.assess_reconstruction(tube, tube)
        self.assertTrue(same.acceptable)
        self.assertEqual(same.channels_before, 2)
        self.assertEqual(same.channels_blocked, 0)
        self.assertLess(same.surface_max, 1e-6)
        loops = core.real_loops(tube.faces, len(tube.vertices))
        capped, filled = core.fill_holes(tube, allowed_loops=loops)
        self.assertEqual(filled, 2)
        blocked = core.assess_reconstruction(tube, capped)
        self.assertFalse(blocked.acceptable)
        self.assertEqual(blocked.channels_before, 2)
        self.assertEqual(blocked.channels_blocked, 2)
        self.assertTrue(any("channel" in r for r in blocked.reasons))
        self.assertIn(
            "channels blocked 2/2", core.reconstruction_summary(blocked)
        )

    def test_poisson_rebuild_is_assessed_not_automatic(self):
        tube = fixtures.open_tube(radius=10.0, height=40.0)
        fixed, report = core.repair(tube)
        self.assertFalse(report.after.watertight)
        self.assertEqual(report.holes_closed, 0)
        self.assertFalse(report.intersection_resolved)
        rebuilt = core.reconstruct_poisson(tube, depth=8)
        assessment = core.assess_reconstruction(tube, rebuilt)
        self.assertEqual(len(assessment.size_before), 3)
        self.assertEqual(len(assessment.size_after), 3)
        self.assertEqual(assessment.channels_before, 2)
        self.assertEqual(assessment.channels_blocked, 0)
        self.assertLess(assessment.surface_p95, 1.0)
        self.assertFalse(assessment.acceptable)
        self.assertTrue(assessment.reasons)
        self.assertIn(
            "channels blocked 0/2", core.reconstruction_summary(assessment)
        )


if __name__ == "__main__":
    unittest.main()

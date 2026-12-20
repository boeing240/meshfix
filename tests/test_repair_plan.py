import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pymeshlab

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "benchmarks"))

from meshfix import core  # noqa: E402
from fixtures import (  # noqa: E402
    box,
    noisy_sphere,
    open_tube,
    overlapping_boxes,
    pipe_wall_defect,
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
    @unittest.expectedFailure
    def test_b1_small_open_tube_ends_are_preserved(self):
        fixed, report = core.repair(open_tube(1.0, 4.0), core.RepairParams())
        self.assertEqual(report.holes_closed, 0)
        self.assertEqual(report.holes_left, 2)
        self.assertEqual(len(core.diagnose(fixed).holes), 2)

    @unittest.expectedFailure
    def test_b2_large_tube_ends_are_preserved_under_limit(self):
        fixed, report = core.repair(
            open_tube(10.0, 40.0), core.RepairParams(max_hole_diameter=21.0)
        )
        self.assertEqual(report.holes_closed, 0)
        self.assertEqual(report.holes_left, 2)
        self.assertEqual(len(core.diagnose(fixed).holes), 2)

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

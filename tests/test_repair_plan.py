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

    @unittest.expectedFailure
    def test_b3_overlapping_boxes_are_not_print_ready(self):
        d = core.diagnose(overlapping_boxes())
        self.assertEqual(d.self_intersections, 12)
        self.assertFalse(d.print_ready)

    @unittest.expectedFailure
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
            self_int, nm_vertices = core._pymeshlab_health(mesh)
        self.assertEqual(self_int, 0)
        self.assertEqual(nm_vertices, 1)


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

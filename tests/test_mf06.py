import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from meshfix import core  # noqa: E402
from meshfix import steps as msteps  # noqa: E402
from fixtures import (  # noqa: E402
    box,
    defective_sphere,
    pipe_wall_hole,
    plate_with_ragged_hole,
    subdivided_box,
)


def _grid_sheet(n=7, size=3.0, z=0.0):
    xs = np.linspace(0.0, size, n)
    verts = np.array([[x, y, z] for y in xs for x in xs], dtype=np.float64)
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b = a + 1
            c = a + n
            d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    return verts, np.asarray(faces, dtype=np.int32)


def _two_close_sheets(gap=0.3):
    v1, f1 = _grid_sheet(z=0.0)
    v2, f2 = _grid_sheet(z=gap)
    v = np.vstack([v1, v2])
    f = np.vstack([f1, f2 + len(v1)])
    return core.Mesh(v, f), len(v1)


def _shift(mesh, dx):
    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) + np.array(
        [dx, 0.0, 0.0]
    )
    return mesh


def _boundaries_hook(m):
    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.faces, dtype=np.int64)
    loops = core.real_loops(f, len(v))
    info = core.classify_holes(v, f, loops)
    return [(msteps.snapshot_loop(v, lp), h.decision) for lp, h in zip(loops, info)]


class LocalStepTests(unittest.TestCase):
    def test_t09_local_edit_keeps_second_sheet_and_outside_region(self):
        mesh, split = _two_close_sheets(0.3)
        source_v = mesh.vertices.copy()
        source_f = mesh.faces.copy()
        v = mesh.vertices
        allowed = np.zeros(len(v), dtype=bool)
        region = (
            (v[:, 2] < 0.01)
            & (v[:, 0] > 0.9)
            & (v[:, 0] < 2.1)
            & (v[:, 1] > 0.9)
            & (v[:, 1] < 2.1)
        )
        allowed[region] = True
        self.assertGreater(int(allowed.sum()), 0)
        policy = msteps.RepairPolicy(
            allowed_vertex_mask=allowed, transition_band=0.1
        )
        ex = msteps.StepExecutor(
            mesh,
            policy=policy,
            hooks={"intersection_mask": core.self_intersection_mask},
        )

        def local_edit(m):
            pts = m.vertices.copy()
            pts[allowed, 2] += 0.08
            m.vertices = pts
            return m

        self.assertTrue(ex.run("Local edit", local_edit, local=True))
        rec = ex.records[-1]
        self.assertEqual(rec["status"], "applied")
        result = ex.finish()
        self.assertTrue(np.array_equal(result.vertices[split:], source_v[split:]))
        self.assertTrue(
            np.array_equal(result.vertices[~allowed], source_v[~allowed])
        )
        moved = np.linalg.norm(result.vertices[allowed] - source_v[allowed], axis=1)
        self.assertTrue(np.allclose(moved, 0.08))
        self.assertTrue(np.array_equal(mesh.vertices, source_v))
        self.assertTrue(np.array_equal(mesh.faces, source_f))

        def move_second_sheet(m):
            pts = m.vertices.copy()
            pts[split, 2] += 0.05
            m.vertices = pts
            return m

        self.assertFalse(ex.run("Edit second sheet", move_second_sheet, local=True))
        self.assertEqual(ex.records[-1]["status"], "rolled_back")
        self.assertIn("outside allowed region", ex.records[-1]["reason"])
        self.assertTrue(
            np.array_equal(ex.current.vertices[split:], source_v[split:])
        )

        def crash_into_second_sheet(m):
            pts = m.vertices.copy()
            pts[allowed, 2] += 0.3
            m.vertices = pts
            return m

        self.assertFalse(
            ex.run("Cross second sheet", crash_into_second_sheet, local=True)
        )
        self.assertEqual(ex.records[-1]["status"], "rolled_back")
        self.assertIn("self-intersections", ex.records[-1]["reason"])
        self.assertTrue(
            np.array_equal(ex.current.vertices[split:], source_v[split:])
        )

    def test_t09_invalid_mask_and_nan_rejected_before_native_call(self):
        mesh, split = _two_close_sheets(0.3)
        calls = {"n": 0}

        def fn(m):
            calls["n"] += 1
            return m

        bad_len = np.zeros(len(mesh.vertices) + 1, dtype=bool)
        with self.assertRaises(ValueError):
            msteps.StepExecutor(
                mesh, policy=msteps.RepairPolicy(allowed_vertex_mask=bad_len)
            )
        nan_mask = np.zeros(len(mesh.vertices), dtype=np.float64)
        nan_mask[0] = np.nan
        with self.assertRaises(ValueError):
            msteps.StepExecutor(
                mesh, policy=msteps.RepairPolicy(allowed_vertex_mask=nan_mask)
            )
        frac_mask = np.zeros(len(mesh.vertices), dtype=np.float64)
        frac_mask[0] = 0.5
        with self.assertRaises(ValueError):
            msteps.StepExecutor(
                mesh, policy=msteps.RepairPolicy(allowed_vertex_mask=frac_mask)
            )
        self.assertEqual(calls["n"], 0)

        with mock.patch.object(core, "diagnose", side_effect=AssertionError("native")):
            with self.assertRaises(ValueError):
                core.repair(
                    mesh,
                    core.RepairParams(
                        policy=msteps.RepairPolicy(allowed_vertex_mask=bad_len)
                    ),
                )

        bad = mesh.copy()
        bad.vertices[0, 0] = np.nan
        with self.assertRaises(ValueError):
            msteps.StepExecutor(bad)
        with self.assertRaises(ValueError):
            core.repair(bad)
        self.assertTrue(np.isfinite(mesh.vertices).all())

        ex = msteps.StepExecutor(mesh)

        def nan_candidate(m):
            m.vertices[0, 2] = np.nan
            return m

        self.assertFalse(ex.run("NaN candidate", nan_candidate))
        self.assertEqual(ex.records[-1]["status"], "rolled_back")
        self.assertIn("invalid candidate", ex.records[-1]["reason"])
        self.assertTrue(np.array_equal(ex.current.vertices, mesh.vertices))


class StepExecutorTests(unittest.TestCase):
    def test_t10_error_on_second_step_keeps_first_result(self):
        mesh = box(10.0)
        source_v = mesh.vertices.copy()
        source_f = mesh.faces.copy()
        ex = msteps.StepExecutor(mesh, policy=msteps.RepairPolicy(tolerance=0.1))
        self.assertTrue(ex.run("Shift 1", lambda m: _shift(m, 0.06)))
        first_v = ex.current.vertices.copy()

        def broken(m):
            m.vertices[:] = m.vertices + 5.0
            raise RuntimeError("boom")

        self.assertFalse(ex.run("Shift 2", broken))
        rec = ex.records[-1]
        self.assertEqual(rec["status"], "failed")
        self.assertIn("RuntimeError", rec["reason"])
        self.assertIn("boom", rec["reason"])
        self.assertTrue(np.array_equal(ex.current.vertices, first_v))
        result = ex.finish()
        self.assertTrue(np.array_equal(result.vertices, first_v))
        self.assertTrue(np.array_equal(mesh.vertices, source_v))
        self.assertTrue(np.array_equal(mesh.faces, source_f))

    def test_t10_cumulative_shift_beyond_tolerance_rolled_back(self):
        mesh = box(10.0)
        source_v = mesh.vertices.copy()
        ex = msteps.StepExecutor(mesh, policy=msteps.RepairPolicy(tolerance=0.1))
        self.assertTrue(ex.run("Shift 1", lambda m: _shift(m, 0.06)))
        first_v = ex.current.vertices.copy()
        self.assertFalse(ex.run("Shift 2", lambda m: _shift(m, 0.06)))
        rec = ex.records[-1]
        self.assertEqual(rec["status"], "rolled_back")
        self.assertIn("tolerance exceeded", rec["reason"])
        self.assertIn("0.12", rec["reason"])
        self.assertTrue(np.array_equal(ex.current.vertices, first_v))
        self.assertTrue(np.array_equal(ex.source.vertices, source_v))
        self.assertTrue(np.array_equal(mesh.vertices, source_v))
        self.assertTrue(np.array_equal(ex.finish().vertices, first_v))

    def test_final_check_rejection_returns_source_copy(self):
        mesh = box(10.0)
        source_v = mesh.vertices.copy()
        ex = msteps.StepExecutor(mesh, policy=msteps.RepairPolicy(tolerance=1.0))
        self.assertTrue(ex.run("Shift", lambda m: _shift(m, 0.5)))
        result = ex.finish(lambda m: "forced final rejection")
        self.assertEqual(ex.final_reason, "forced final rejection")
        self.assertTrue(np.array_equal(result.vertices, source_v))
        self.assertEqual(ex.records[-1]["name"], "Final check")
        self.assertEqual(ex.records[-1]["status"], "rolled_back")

        ex2 = msteps.StepExecutor(mesh, policy=msteps.RepairPolicy(tolerance=1.0))
        self.assertTrue(ex2.run("Shift", lambda m: _shift(m, 0.5)))

        def broken_check(m):
            raise RuntimeError("check crashed")

        result2 = ex2.finish(broken_check)
        self.assertIn("final check failed", ex2.final_reason)
        self.assertIn("check crashed", ex2.final_reason)
        self.assertTrue(np.array_equal(result2.vertices, source_v))

    def test_new_defect_at_new_location_rejected(self):
        mesh = subdivided_box(10.0, 1.0)
        top = [
            i
            for i, tri in enumerate(mesh.faces)
            if all(abs(mesh.vertices[k, 2] - 5.0) < 1e-9 for k in tri)
        ]
        faces = np.delete(mesh.faces, [top[0]], axis=0)
        holed = core.Mesh(mesh.vertices.copy(), faces)
        ex = msteps.StepExecutor(
            holed,
            hooks={
                "boundaries": _boundaries_hook,
                "intersection_mask": core.self_intersection_mask,
                "components": lambda m: len(
                    core.components(m.faces, len(m.vertices))[1]
                ),
            },
        )

        def move_hole(m):
            filled, count = core.fill_holes(m)
            self.assertEqual(count, 1)
            top_now = [
                i
                for i, tri in enumerate(filled.faces)
                if all(abs(filled.vertices[k, 2] - 5.0) < 1e-9 for k in tri)
            ]
            f = np.delete(filled.faces, [top_now[20]], axis=0)
            return core.Mesh(filled.vertices.copy(), f)

        self.assertFalse(ex.run("Move hole", move_hole, allow_closed_loops=True))
        rec = ex.records[-1]
        self.assertEqual(rec["status"], "rolled_back")
        self.assertIn("new defect", rec["reason"])
        self.assertTrue(np.array_equal(ex.current.faces, holed.faces))
        self.assertTrue(np.array_equal(ex.current.vertices, holed.vertices))

    def test_deviation_and_section_measurements(self):
        mesh = box(10.0)
        shifted = core.Mesh(mesh.vertices + np.array([0.5, 0.0, 0.0]), mesh.faces.copy())
        dev = msteps.measure_rebuild_deviation(mesh, shifted)
        self.assertAlmostEqual(dev["source_to_candidate_max"], 0.5, places=6)
        self.assertAlmostEqual(dev["candidate_to_source_max"], 0.5, places=6)
        sections = [((1.0, 0.0, 0.0), 0.0)]
        dist = msteps.section_distance(mesh, shifted, sections)
        self.assertAlmostEqual(dist[0]["distance"], 0.5, places=6)
        self.assertTrue(msteps.geometrically_equal(mesh, mesh.copy()))
        self.assertFalse(msteps.geometrically_equal(mesh, shifted))
        perm = np.random.default_rng(1).permutation(len(mesh.vertices))
        inv = np.empty_like(perm)
        inv[perm] = np.arange(len(perm))
        renumbered = core.Mesh(mesh.vertices[perm], inv[mesh.faces])
        self.assertTrue(msteps.geometrically_equal(mesh, renumbered))


class RepairReportTests(unittest.TestCase):
    def test_t14_repeat_repair_on_clean_model_no_changes(self):
        clean = box(10.0)
        first, rep1 = core.repair(clean)
        self.assertEqual(rep1.status, "unchanged")
        self.assertTrue(rep1.goal_met)
        self.assertEqual(rep1.removed_components, 0)
        self.assertEqual(rep1.holes_closed, 0)
        self.assertEqual(rep1.remaining_target_defects, 0)
        self.assertFalse(any("Filled" in s or "Removed" in s for s in rep1.steps))
        self.assertTrue(all(o["status"] == "skipped" for o in rep1.operations))
        self.assertTrue(
            all(o["reason"] == "no change" for o in rep1.operations)
        )
        self.assertTrue(np.array_equal(first.vertices, clean.vertices))
        second, rep2 = core.repair(first)
        self.assertEqual(rep2.status, "unchanged")
        self.assertEqual(rep2.removed_components, 0)
        self.assertEqual(rep2.holes_closed, 0)
        self.assertEqual(rep2.remaining_target_defects, 0)
        self.assertTrue(all(o["status"] != "applied" for o in rep2.operations))
        self.assertTrue(np.array_equal(second.vertices, first.vertices))
        self.assertTrue(np.array_equal(second.faces, first.faces))

    def test_t14_repeat_repair_on_repaired_models_no_changes(self):
        pipe = pipe_wall_hole(10.0)
        params = core.RepairParams(max_hole_diameter=30.0, smooth=False)
        fixed, rep1 = core.repair(pipe, params)
        self.assertEqual(rep1.holes_closed, 1)
        again, rep2 = core.repair(fixed, params)
        self.assertEqual(rep2.status, "unchanged")
        self.assertEqual(rep2.removed_components, 0)
        self.assertEqual(rep2.holes_closed, 0)
        self.assertEqual(rep2.remaining_target_defects, 0)
        self.assertTrue(all(o["status"] != "applied" for o in rep2.operations))
        self.assertTrue(np.array_equal(again.vertices, fixed.vertices))
        self.assertTrue(np.array_equal(again.faces, fixed.faces))

        plate, _ = plate_with_ragged_hole()
        pparams = core.RepairParams(max_hole_diameter=8.0)
        pfixed, prep1 = core.repair(plate, pparams)
        self.assertEqual(prep1.holes_closed, 1)
        pagain, prep2 = core.repair(pfixed, pparams)
        self.assertEqual(prep2.status, "unchanged")
        self.assertEqual(prep2.removed_components, 0)
        self.assertEqual(prep2.holes_closed, 0)
        self.assertEqual(prep2.remaining_target_defects, 0)
        self.assertTrue(all(o["status"] != "applied" for o in prep2.operations))
        self.assertTrue(np.array_equal(pagain.vertices, pfixed.vertices))
        self.assertTrue(np.array_equal(pagain.faces, pfixed.faces))

    def test_t14_all_flags_off_returns_identical_copy(self):
        params = core.RepairParams(
            weld=False,
            remove_fragments=False,
            repair_non_manifold=False,
            fill_holes=False,
            smooth=False,
            simplify=False,
            repair_intersections=False,
        )
        for mesh, remaining in ((box(10.0), 0), (defective_sphere(), 1)):
            fixed, rep = core.repair(mesh, params)
            self.assertTrue(np.array_equal(fixed.vertices, mesh.vertices))
            self.assertTrue(np.array_equal(fixed.faces, mesh.faces))
            self.assertEqual(rep.status, "unchanged")
            self.assertEqual(rep.removed_components, 0)
            self.assertEqual(rep.holes_closed, 0)
            self.assertEqual(rep.remaining_target_defects, remaining)
            self.assertTrue(
                all(o["status"] == "skipped" for o in rep.operations)
            )
            self.assertTrue(
                all(o["reason"] == "disabled" for o in rep.operations)
            )
            self.assertEqual(
                rep.skipped,
                [
                    "Clean up",
                    "Remove small fragments",
                    "Repair topology",
                    "Fill holes",
                    "Repair self-intersections",
                    "Smooth",
                    "Simplify",
                ],
            )

    def test_rolled_back_step_excluded_from_report_counters(self):
        pipe = pipe_wall_hole(10.0)
        params = core.RepairParams(
            max_hole_diameter=30.0,
            smooth=True,
            smooth_iterations=10,
            policy=msteps.RepairPolicy(tolerance=1e-4),
        )
        fixed, rep = core.repair(pipe, params)
        self.assertEqual(rep.holes_closed, 1)
        fill_ops = [o for o in rep.operations if o["name"] == "Fill holes"]
        self.assertEqual(fill_ops[-1]["status"], "applied")
        smooth_ops = [o for o in rep.operations if o["name"] == "Smooth"]
        self.assertTrue(smooth_ops)
        self.assertEqual(smooth_ops[-1]["status"], "rolled_back")
        self.assertIn("tolerance exceeded", smooth_ops[-1]["reason"])
        self.assertFalse(any("smoothing" in s for s in rep.steps))
        self.assertTrue(any("Smooth: rolled back" in s for s in rep.skipped))
        loops_left = core.real_loops(fixed.faces, len(fixed.vertices))
        info_left = core.classify_holes(
            fixed.vertices, fixed.faces, loops_left, max_diameter=30.0
        )
        self.assertEqual(len(loops_left), 2)
        self.assertFalse(any(h.decision == "fill" for h in info_left))
        self.assertEqual(rep.remaining_target_defects, 0)
        again, rep2 = core.repair(fixed, params)
        self.assertEqual(rep2.holes_closed, 0)
        self.assertTrue(np.array_equal(again.vertices, fixed.vertices))


if __name__ == "__main__":
    unittest.main()

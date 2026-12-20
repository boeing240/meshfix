import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from meshfix import core, steps  # noqa: E402
from fixtures import channel_body, subdivided_box  # noqa: E402


def _diameters(mesh, zs):
    result = []
    for z in zs:
        pts = steps.section_points(
            mesh.vertices, mesh.faces, np.array([0.0, 0.0, 1.0]), float(z)
        )
        radius = np.linalg.norm(pts[:, :2], axis=1)
        inner = radius[radius < 2.0]
        if len(inner) == 0:
            result.append(0.0)
        else:
            result.append(float(2.0 * inner.max()))
    return result


def _max_deviation(src, dst):
    dev = steps.measure_rebuild_deviation(src, dst)
    return max(dev["source_to_candidate_max"], dev["candidate_to_source_max"])


class SimplifyToleranceTests(unittest.TestCase):
    def test_t13_subdivided_cube_reaches_half_faces(self):
        cube = subdivided_box(10.0, 0.5)
        target = len(cube.faces) // 2
        info = {}
        out = core.decimate(cube, target, tolerance=0.05, info=info)
        self.assertEqual(len(out.faces), target)
        self.assertEqual(info["requested_faces"], target)
        self.assertEqual(info["actual_faces"], len(out.faces))
        self.assertEqual(info["stop_reason"], "target reached")
        self.assertLessEqual(info["attempts"], info["max_attempts"])
        self.assertTrue(core.diagnose(out).watertight)
        self.assertLessEqual(_max_deviation(cube, out), 0.05)

    def test_t13_channel_body_preserves_channel_and_diameter(self):
        body = channel_body()
        before = core.diagnose(body)
        self.assertTrue(before.watertight)
        target = len(body.faces) // 2
        info = {}
        out = core.decimate(body, target, tolerance=0.05, info=info)
        after = core.diagnose(out)
        self.assertEqual(info["requested_faces"], target)
        self.assertEqual(info["actual_faces"], len(out.faces))
        self.assertEqual(info["stop_reason"], "target reached")
        self.assertLessEqual(len(out.faces), target)
        self.assertTrue(after.watertight)
        self.assertEqual(after.non_manifold_edges, 0)
        self.assertEqual(after.components, 1)
        self.assertLessEqual(_max_deviation(body, out), 0.05)
        zs = [1.25, 2.5, 3.75, 5.0, 6.25]
        for diameter in _diameters(out, zs):
            self.assertGreater(diameter, 0.0)
            self.assertLessEqual(abs(diameter - 2.0), 0.1)
        for z in zs:
            pts = steps.section_points(
                out.vertices, out.faces, np.array([0.0, 0.0, 1.0]), float(z)
            )
            radius = np.linalg.norm(pts[:, :2], axis=1)
            self.assertGreater(float(radius.min()), 0.95)

    def test_t13_repair_uses_tolerance_and_records_simplify(self):
        body = channel_body()
        target = len(body.faces) // 2
        params = core.RepairParams(
            weld=False,
            remove_fragments=False,
            repair_non_manifold=False,
            fill_holes=False,
            smooth=False,
            simplify=True,
            decimate_threshold=1000,
            decimate_target=target,
            policy=steps.RepairPolicy(tolerance=0.05),
        )
        fixed, report = core.repair(body, params)
        if len(fixed.faces) != target:
            print("DBG skipped", report.skipped)
            for o in report.operations:
                print("DBG op", o["name"], o["status"], o.get("reason"), o.get("after"))
            info = {}
            direct = core.decimate(body, target, tolerance=0.05, info=info)
            d = core.diagnose(direct)
            print(
                "DBG direct", len(direct.faces), info, d.watertight, d.components,
                d.boundary_edges, d.self_intersections, d.non_manifold_edges,
                d.non_manifold_vertices,
            )
            print("DBG dev", steps.measure_rebuild_deviation(body, direct))
            print("DBG mask", int(core.self_intersection_mask(body).sum()), int(core.self_intersection_mask(direct).sum()))
            mask = core.self_intersection_mask(direct)
            idx = np.flatnonzero(mask)
            print("DBG si_faces", idx.tolist())
            dv = np.asarray(direct.vertices, dtype=np.float64)
            df = np.asarray(direct.faces, dtype=np.int64)
            for fi in idx[:8]:
                tri = dv[df[fi]]
                area = 0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
                print("DBG face", int(fi), np.round(tri, 6).tolist(), "area", float(area))
            print("DBG verts_sum", float(np.round(dv, 9).sum()), "faces_sum", int(df.sum()))
            ms = core._to_ms(body)
            ms.set_selection_none()
            ms.meshing_decimation_quadric_edge_collapse(
                targetfacenum=int(target), preserveboundary=True, preservetopology=True,
                qualitythr=0.1, optimalplacement=False, autoclean=True,
            )
            plain = core._from_ms(ms, body.source)
            print("DBG plain", len(plain.faces), int(core.self_intersection_mask(plain).sum()))
            ms2 = core._to_ms(body)
            ms2.set_selection_none()
            ms2.meshing_decimation_quadric_edge_collapse(
                targetfacenum=int(target), preserveboundary=True, preservetopology=True,
                qualitythr=0.1, optimalplacement=True, autoclean=True,
            )
            opt = core._from_ms(ms2, body.source)
            print("DBG opt", len(opt.faces), int(core.self_intersection_mask(opt).sum()))
            ms3 = core._to_ms(body)
            ms3.set_selection_none()
            ms3.meshing_decimation_quadric_edge_collapse(
                targetfacenum=int(target), preserveboundary=True, preservetopology=True,
                qualitythr=0.1, optimalplacement=False, autoclean=True,
            )
            ms3.meshing_repair_non_manifold_edges()
            ms3.meshing_repair_non_manifold_vertices()
            ms3.meshing_remove_unreferenced_vertices()
            ms3.compute_selection_by_self_intersections_per_face()
            sel = np.asarray(ms3.current_mesh().face_selection_array(), dtype=bool)
            print("DBG ms3", ms3.current_mesh().face_number(), int(sel.sum()), sel.shape, int(sel[:len(df)].sum()))
        self.assertEqual(len(fixed.faces), target)
        self.assertTrue(core.diagnose(fixed).watertight)
        self.assertTrue(any("Simplified:" in step for step in report.steps))
        simplify = [op for op in report.operations if op["name"] == "Simplify"]
        self.assertEqual(len(simplify), 1)
        op = simplify[0]
        self.assertEqual(op["status"], "applied")
        self.assertEqual(op["params"]["requested_faces"], target)
        self.assertEqual(op["params"]["actual_faces"], target)
        self.assertEqual(op["params"]["stop_reason"], "target reached")
        self.assertEqual(op["after"]["faces"], target)

    def test_simplify_disabled_does_not_decimate(self):
        cube = subdivided_box(10.0, 0.5)
        params = core.RepairParams(
            weld=False,
            remove_fragments=False,
            repair_non_manifold=False,
            fill_holes=False,
            smooth=False,
            simplify=False,
            decimate_threshold=1000,
            decimate_target=1000,
        )
        fixed, report = core.repair(cube, params)
        self.assertEqual(len(fixed.faces), len(cube.faces))
        self.assertIn("Simplify", report.skipped)
        simplify = [op for op in report.operations if op["name"] == "Simplify"]
        self.assertEqual(len(simplify), 1)
        self.assertEqual(simplify[0]["status"], "skipped")
        self.assertEqual(simplify[0]["reason"], "disabled")

    def test_tolerance_falls_back_to_denser_mesh(self):
        sphere = trimesh.creation.icosphere(subdivisions=4)
        src = core.Mesh(
            np.asarray(sphere.vertices, float), np.asarray(sphere.faces, np.int32)
        )
        info = {}
        out = core.decimate(src, 200, tolerance=0.01, max_attempts=6, info=info)
        self.assertLess(len(out.faces), len(src.faces))
        self.assertGreater(len(out.faces), 200)
        self.assertLessEqual(_max_deviation(src, out), 0.01)
        self.assertEqual(info["requested_faces"], 200)
        self.assertEqual(info["actual_faces"], len(out.faces))
        self.assertIn("denser", info["stop_reason"])
        self.assertLessEqual(info["attempts"], info["max_attempts"])
        self.assertTrue(core.diagnose(out).watertight)

    def test_tolerance_violation_returns_original_and_limits_attempts(self):
        sphere = trimesh.creation.icosphere(subdivisions=4)
        src = core.Mesh(
            np.asarray(sphere.vertices, float), np.asarray(sphere.faces, np.int32)
        )
        info = {}
        out = core.decimate(src, 100, tolerance=1e-4, max_attempts=3, info=info)
        self.assertEqual(len(out.faces), len(src.faces))
        self.assertEqual(info["actual_faces"], len(src.faces))
        self.assertEqual(info["attempts"], 3)
        self.assertIn("tolerance exceeded", info["stop_reason"])
        self.assertIn("original", info["stop_reason"])

    def test_repair_keeps_denser_result_without_error(self):
        sphere = trimesh.creation.icosphere(subdivisions=4)
        src = core.Mesh(
            np.asarray(sphere.vertices, float), np.asarray(sphere.faces, np.int32)
        )
        params = core.RepairParams(
            weld=False,
            remove_fragments=False,
            repair_non_manifold=False,
            fill_holes=False,
            smooth=False,
            simplify=True,
            decimate_threshold=1000,
            decimate_target=200,
            policy=steps.RepairPolicy(tolerance=0.01),
        )
        fixed, report = core.repair(src, params)
        self.assertGreater(len(fixed.faces), 200)
        self.assertLess(len(fixed.faces), len(src.faces))
        self.assertEqual(report.status, "success")
        op = [op for op in report.operations if op["name"] == "Simplify"][0]
        self.assertEqual(op["status"], "applied")
        self.assertIn("denser", op["reason"])
        self.assertEqual(op["params"]["requested_faces"], 200)
        self.assertEqual(op["params"]["actual_faces"], len(fixed.faces))
        self.assertTrue(any("requested 200" in step for step in report.steps))

    def test_decimate_preserves_open_boundaries(self):
        n = 20
        xs = np.linspace(-5.0, 5.0, n + 1)
        verts = np.array([[x, y, 0.0] for x in xs for y in xs])
        faces = []
        for i in range(n):
            for j in range(n):
                a = i * (n + 1) + j
                b = a + 1
                c = a + (n + 1)
                d = c + 1
                faces.append((a, b, d))
                faces.append((a, d, c))
        sheet = core.Mesh(verts, np.asarray(faces, dtype=np.int32))
        before = core.diagnose(sheet)
        self.assertGreater(before.boundary_edges, 0)
        out = core.decimate(sheet, len(sheet.faces) // 2)
        after = core.diagnose(out)
        self.assertLess(len(out.faces), len(sheet.faces))
        self.assertEqual(after.boundary_edges, before.boundary_edges)
        self.assertEqual(after.components, before.components)
        self.assertEqual(after.non_manifold_edges, 0)

    def test_section_points_include_vertices_on_plane(self):
        body = channel_body()
        pts = steps.section_points(
            body.vertices, body.faces, np.array([0.0, 0.0, 1.0]), 5.0
        )
        self.assertGreater(len(pts), 0)
        radius = np.linalg.norm(pts[:, :2], axis=1)
        self.assertAlmostEqual(float(radius.min()), 1.0, delta=1e-6)
        self.assertAlmostEqual(float(radius.max()), 5.0, delta=1e-6)
        out = core.decimate(body, len(body.faces) // 2, tolerance=0.05)
        dist = steps.section_distance(
            body, out, [(np.array([0.0, 0.0, 1.0]), 5.0)], contour=True
        )
        self.assertTrue(np.isfinite(dist[0]["distance"]))
        self.assertLessEqual(dist[0]["distance"], 0.05)


if __name__ == "__main__":
    unittest.main()

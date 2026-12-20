import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from meshfix import core  # noqa: E402
from meshfix.steps import RepairPolicy  # noqa: E402
from fixtures import box, subdivided_box  # noqa: E402


def _plate(cx, cy, cz, size, max_edge, flip=False):
    n = int(round(size / max_edge))
    xs = np.linspace(-size / 2.0, size / 2.0, n + 1)
    verts = [[cx + y, cy, cz + z] for y in xs for z in xs]
    faces = []
    for i in range(n):
        for j in range(n):
            a = i * (n + 1) + j
            b = a + 1
            c = a + (n + 1)
            d = c + 1
            if flip:
                faces.append((a, d, b))
                faces.append((a, c, d))
            else:
                faces.append((a, b, d))
                faces.append((a, d, c))
    return np.asarray(verts, float), np.asarray(faces, int)


def _two_plates(gap, flip=False, size=4.0, max_edge=0.5):
    v1, f1 = _plate(0.0, 0.0, 0.0, size, max_edge)
    v2, f2 = _plate(0.0, 0.0, gap, size, max_edge, flip=flip)
    return core.Mesh(
        np.vstack([v1, v2]),
        np.vstack([f1, f2 + len(v1)]).astype(np.int32),
    )


def _triangle(cx, cy, side=0.4):
    pts = np.array(
        [
            [cx - side / 2.0, cy, 0.0],
            [cx + side / 2.0, cy, 0.0],
            [cx, cy + side / 2.0, 0.0],
        ]
    )
    return pts, np.array([[0, 1, 2]], dtype=np.int32)


def _merge(parts):
    verts = []
    faces = []
    offset = 0
    for v, f in parts:
        verts.append(np.asarray(v, float))
        faces.append(np.asarray(f, int) + offset)
        offset += len(v)
    return core.Mesh(
        np.vstack(verts), np.vstack(faces).astype(np.int32)
    )


def _t11_mesh(density):
    max_edge = 2.0 if density == 1 else 1.0
    body = subdivided_box(extent=20.0, max_edge=max_edge)
    detail = box(0.6, (15.0, 0.0, 0.0))
    va, fa = _plate(0.0, 14.9, 0.0, 8.0, 1.0)
    vb, fb = _plate(0.0, 15.1, 0.0, 8.0, 1.0)
    tris = [
        _triangle(0.0, -15.0),
        _triangle(15.0, -15.0),
        _triangle(-15.0, 0.0),
    ]
    parts = [
        (body.vertices, body.faces),
        (detail.vertices, detail.faces),
        (va, fa),
        (vb, fb),
    ] + tris
    return _merge(parts)


def _off_params(**kwargs):
    base = dict(
        fill_holes=False,
        smooth=False,
        simplify=False,
        repair_non_manifold=False,
    )
    base.update(kwargs)
    return core.RepairParams(**base)


class WeldTests(unittest.TestCase):
    def test_weld_distance_units_on_known_model(self):
        mesh = box(10.0)
        diag = float(np.linalg.norm(mesh.vertices.max(0) - mesh.vertices.min(0)))
        self.assertAlmostEqual(diag, np.sqrt(300.0), places=6)
        self.assertAlmostEqual(
            core.weld_distance(mesh.vertices, 1.0), diag * 1e-4, places=10
        )
        self.assertAlmostEqual(
            core.weld_distance(mesh.vertices, 100.0), diag * 1e-2, places=10
        )
        self.assertAlmostEqual(
            core.weld_distance(mesh.vertices, 1e-5), diag * 1e-9, places=12
        )
        self.assertEqual(core.weld_distance(mesh.vertices, 0.0), 0.0)
        for bad in (-1.0, float("nan"), float("inf"), "x", None, True):
            with self.assertRaises(ValueError):
                core.weld_distance(mesh.vertices, bad)

    def test_seam_weld_uses_distance_threshold(self):
        mesh = _two_plates(0.0005)
        diag = float(np.linalg.norm(mesh.vertices.max(0) - mesh.vertices.min(0)))
        d_lo = core.weld_distance(mesh.vertices, 0.5)
        d_hi = core.weld_distance(mesh.vertices, 1.0)
        self.assertLess(d_lo, 0.0005)
        self.assertGreater(d_hi, 0.0005)
        self.assertAlmostEqual(d_hi, diag * 1e-4, places=10)
        kept = core.clean_duplicates(core.weld_seams(core.clean_duplicates(mesh), d_lo))
        self.assertEqual(core.diagnose(kept).components, 2)
        self.assertEqual(len(kept.vertices), len(mesh.vertices))
        merged = core.clean_duplicates(core.weld_seams(core.clean_duplicates(mesh), d_hi))
        self.assertEqual(core.diagnose(merged).components, 1)
        self.assertLess(len(merged.vertices), len(mesh.vertices))
        closer = _two_plates(0.0002)
        merged_lo = core.clean_duplicates(
            core.weld_seams(core.clean_duplicates(closer), core.weld_distance(closer.vertices, 0.5))
        )
        self.assertEqual(core.diagnose(merged_lo).components, 1)

    def test_seam_weld_protects_slit_thin_wall_and_opposite_sheets(self):
        slit = _two_plates(0.2)
        wd = core.weld_distance(slit.vertices, 1000.0)
        self.assertGreater(wd, 0.2)
        out = core.clean_duplicates(core.weld_seams(core.clean_duplicates(slit), wd))
        self.assertEqual(core.diagnose(out).components, 2)
        self.assertEqual(len(out.vertices), len(slit.vertices))
        self.assertEqual(len(out.faces), len(slit.faces))
        flipped = _two_plates(0.0005, flip=True)
        wd_flip = core.weld_distance(flipped.vertices, 1000.0)
        out_flip = core.clean_duplicates(
            core.weld_seams(core.clean_duplicates(flipped), wd_flip)
        )
        self.assertEqual(core.diagnose(out_flip).components, 2)
        wall = _merge(
            [
                (box(4.0, (-2.1, 0.0, 0.0)).vertices, box(4.0, (-2.1, 0.0, 0.0)).faces),
                (box(4.0, (2.1, 0.0, 0.0)).vertices, box(4.0, (2.1, 0.0, 0.0)).faces),
            ]
        )
        wd_wall = core.weld_distance(wall.vertices, 1000.0)
        self.assertGreater(wd_wall, 0.2)
        out_wall = core.clean_duplicates(
            core.weld_seams(core.clean_duplicates(wall), wd_wall)
        )
        self.assertEqual(core.diagnose(out_wall).components, 2)
        self.assertEqual(len(out_wall.faces), len(wall.faces))

    def test_clean_duplicates_index_control(self):
        base = box(10.0)
        v = np.vstack([base.vertices, base.vertices])
        f = np.vstack([base.faces, base.faces + len(base.vertices)])
        v = np.vstack([v, [[100.0, 100.0, 100.0]]])
        extra = len(v)
        v = np.vstack([v, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
        f = np.vstack([f, [[extra, extra + 1, extra + 2]]])
        cleaned = core.clean_duplicates(core.Mesh(v, f))
        self.assertEqual(len(cleaned.vertices), 8)
        self.assertEqual(len(cleaned.faces), 12)
        self.assertTrue(np.all(cleaned.faces >= 0))
        self.assertTrue(np.all(cleaned.faces < len(cleaned.vertices)))
        self.assertEqual(len(np.unique(cleaned.faces)), len(cleaned.vertices))
        coords = np.unique(cleaned.vertices, axis=0)
        self.assertEqual(len(coords), len(cleaned.vertices))
        def keys(mesh):
            tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
            rows = []
            for t in tri:
                rows.append(
                    tuple(sorted(tuple(np.round(p, 6)) for p in t))
                )
            return set(rows)
        self.assertEqual(keys(cleaned), keys(base))

    def test_repair_rejects_bad_weld_and_fragment_params(self):
        mesh = box(10.0)
        for params in (
            core.RepairParams(weld_percent=-1.0),
            core.RepairParams(weld_percent=float("nan")),
            core.RepairParams(weld_percent="x"),
            core.RepairParams(min_component_fraction=-0.1),
            core.RepairParams(min_component_fraction=1.5),
            core.RepairParams(keep_components="some"),
        ):
            with self.assertRaises(ValueError):
                core.repair(mesh, params)


class FragmentTests(unittest.TestCase):
    def test_t11_only_scatter_removed_at_two_densities(self):
        tables = []
        for density in (1, 4):
            mesh = _t11_mesh(density)
            self.assertEqual(core.diagnose(mesh).components, 7)
            fixed, report = core.repair(mesh, _off_params())
            self.assertEqual(report.after.components, 4)
            self.assertEqual(report.removed_components, 3)
            self.assertEqual(len(fixed.faces), len(mesh.faces) - 3)
            rows = report.component_decisions
            self.assertEqual(len(rows), 7)
            reasons = [row["reason"] for row in rows]
            self.assertEqual(reasons[0], "main")
            self.assertEqual(reasons[1:3], ["large", "large"])
            self.assertEqual(reasons[3], "closed")
            self.assertEqual(reasons[4:], ["debris", "debris", "debris"])
            self.assertTrue(all(row["decision"] == "keep" for row in rows[:4]))
            self.assertTrue(all(row["decision"] == "remove" for row in rows[4:]))
            self.assertTrue(rows[3]["closed"])
            self.assertFalse(rows[1]["closed"])
            self.assertGreater(rows[1]["distance"], 0.0)
            self.assertGreater(rows[4]["distance"], rows[4]["bbox_diagonal"])
            tables.append(rows)
            ys = fixed.vertices[:, 1]
            low = ys[(ys > 14.85) & (ys < 14.95)]
            high = ys[(ys > 15.05) & (ys < 15.15)]
            between = ys[(ys > 14.95) & (ys < 15.05)]
            self.assertGreater(len(low), 0)
            self.assertGreater(len(high), 0)
            self.assertEqual(len(between), 0)
            gap = np.abs(ys[(ys > 14.0) & (ys < 16.0)] - 15.0).min()
            self.assertAlmostEqual(gap, 0.1, places=6)
            sizes = sorted(
                core.components(fixed.faces, len(fixed.vertices))[1].tolist()
            )
            self.assertEqual(sizes, [12, 128, 128, len(fixed.faces) - 268])
        first, second = tables
        for a, b in zip(first[1:], second[1:]):
            for key in ("faces", "closed", "decision", "reason"):
                self.assertEqual(a[key], b[key])
            self.assertAlmostEqual(a["area"], b["area"], places=6)
            self.assertAlmostEqual(a["distance"], b["distance"], places=6)
            self.assertAlmostEqual(a["bbox_diagonal"], b["bbox_diagonal"], places=6)

    def test_slit_not_welded_with_huge_weld_percent(self):
        mesh = _t11_mesh(1)
        fixed, report = core.repair(mesh, _off_params(weld_percent=1000.0))
        self.assertEqual(report.after.components, 4)
        self.assertEqual(report.removed_components, 3)
        ys = fixed.vertices[:, 1]
        self.assertGreater(len(ys[(ys > 14.85) & (ys < 14.95)]), 0)
        self.assertGreater(len(ys[(ys > 15.05) & (ys < 15.15)]), 0)
        self.assertEqual(len(ys[(ys > 14.95) & (ys < 15.05)]), 0)
        self.assertAlmostEqual(np.abs(ys[(ys > 14.0) & (ys < 16.0)] - 15.0).min(), 0.1, places=6)

    def test_closed_detail_kept_and_real_debris_removed(self):
        body = subdivided_box(extent=20.0, max_edge=2.0)
        detail = box(0.6, (15.0, 0.0, 0.0))
        tri = _triangle(0.0, -15.0)
        mesh = _merge(
            [(body.vertices, body.faces), (detail.vertices, detail.faces), tri]
        )
        fixed, report = core.repair(mesh, _off_params())
        self.assertEqual(report.after.components, 2)
        self.assertEqual(report.removed_components, 1)
        self.assertEqual(len(fixed.faces), len(mesh.faces) - 1)
        reasons = [row["reason"] for row in report.component_decisions]
        self.assertEqual(reasons, ["main", "closed", "debris"])
        self.assertEqual(report.large_components, [len(body.faces)])
        self.assertIn("Removed small fragments: 1", report.steps)

    def test_open_small_component_near_body_is_ambiguous(self):
        body = subdivided_box(extent=20.0, max_edge=2.0)
        pts = np.array(
            [
                [-0.2, -0.2, 10.05],
                [0.2, -0.2, 10.05],
                [0.0, 0.2, 10.05],
            ]
        )
        tri = (pts, np.array([[0, 1, 2]], dtype=np.int32))
        mesh = _merge([(body.vertices, body.faces), tri])
        fixed, report = core.repair(mesh, _off_params())
        self.assertEqual(report.after.components, 2)
        self.assertEqual(report.removed_components, 0)
        rows = report.component_decisions
        self.assertEqual(rows[1]["decision"], "keep")
        self.assertEqual(rows[1]["reason"], "ambiguous")
        self.assertAlmostEqual(rows[1]["distance"], 0.05, places=6)
        self.assertLessEqual(rows[1]["distance"], rows[1]["bbox_diagonal"])

    def test_protected_component_kept(self):
        body = subdivided_box(extent=20.0, max_edge=2.0)
        tri = _triangle(0.0, -15.0)
        mesh = _merge([(body.vertices, body.faces), tri])
        params = _off_params(policy=RepairPolicy(protected_components=[1]))
        fixed, report = core.repair(mesh, params)
        self.assertEqual(report.after.components, 2)
        self.assertEqual(report.removed_components, 0)
        rows = report.component_decisions
        self.assertEqual((rows[1]["decision"], rows[1]["reason"]), ("keep", "protected"))

    def test_keep_components_largest_matches_explicit_command(self):
        body = subdivided_box(extent=20.0, max_edge=2.0)
        detail = box(0.6, (15.0, 0.0, 0.0))
        tri = _triangle(0.0, -15.0)
        mesh = _merge(
            [(body.vertices, body.faces), (detail.vertices, detail.faces), tri]
        )
        fixed_all, report_all = core.repair(mesh, _off_params())
        self.assertEqual(report_all.after.components, 2)
        self.assertEqual(report_all.removed_components, 1)
        fixed_one, report_one = core.repair(
            mesh, _off_params(keep_components="largest")
        )
        self.assertEqual(report_one.after.components, 1)
        self.assertEqual(report_one.removed_components, 2)
        self.assertEqual(report_one.large_components, [len(body.faces)])
        self.assertTrue(
            any(s.startswith("Kept largest component: removed 1 shells") for s in report_one.steps)
        )
        explicit = core.keep_largest_component(mesh)
        self.assertEqual(core.diagnose(explicit).components, 1)
        self.assertEqual(len(explicit.faces), len(body.faces))
        self.assertEqual(len(fixed_one.faces), len(explicit.faces))
        self.assertAlmostEqual(
            core.diagnose(fixed_one).volume, core.diagnose(explicit).volume, places=6
        )
        self.assertNotEqual(len(fixed_all.faces), len(fixed_one.faces))
        kept, shells, faces = core.remove_loose_parts(mesh)
        self.assertEqual(shells, 2)
        self.assertEqual(core.diagnose(kept).components, 1)


if __name__ == "__main__":
    unittest.main()

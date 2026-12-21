import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import trimesh

from meshfix import core
from meshfix import problems as problems_mod


def square():
    v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    )
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return core.Mesh(v, f)


def diag(**kw):
    base = dict(
        vertices=4,
        faces=2,
        boundary_edges=4,
        non_manifold_edges=0,
        inconsistent_edges=0,
        watertight=False,
        components=1,
        component_sizes=[2],
        holes=[4],
        volume=0.0,
        bbox_min=np.zeros(3),
        bbox_max=np.ones(3),
    )
    base.update(kw)
    return core.Diagnostics(**base)


def hole(decision="fill", reason="ragged rim", **kw):
    base = dict(
        diameter=2.0,
        edges=4,
        circularity=0.8,
        planarity=0.01,
        tube=0.9,
        kind="defect",
        reason=reason,
        decision=decision,
        decision_reason="defect" if decision == "fill" else decision,
        loop=(0, 1, 2, 3),
        center=(0.5, 0.5, 0.0),
    )
    base.update(kw)
    return core.HoleInfo(**base)


class ProblemsTests(unittest.TestCase):
    def test_hole_groups_follow_classification(self):
        mesh = square()
        d = diag(
            hole_info=[
                hole(decision="fill"),
                hole(decision="review", reason="rim and wall do not clearly say"),
                hole(decision="preserve", reason="smooth rim with the wall"),
            ]
        )
        items = problems_mod.build_problems(d, mesh)
        self.assertEqual([p.group for p in items], ["fix", "decide", "keep"])
        self.assertEqual([p.action for p in items], ["fill", "review", "keep"])
        self.assertIn("Hole #1", items[0].title)
        self.assertIn("2.0 mm", items[0].title)
        self.assertIn("Contour #2", items[1].title)
        self.assertIn("Opening #3", items[2].title)
        for p in items:
            self.assertTrue(p.localizable)
            self.assertEqual(p.faces.tolist(), [0, 1])

    def test_protected_contour_stays_in_keep_group(self):
        mesh = square()
        snap = core.snapshot_loop(mesh.vertices, [0, 1, 2, 3])
        d = diag(hole_info=[hole(decision="fill")])
        items = problems_mod.build_problems(d, mesh, protected=[snap])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].group, "keep")
        self.assertTrue(items[0].protected)
        self.assertIn("Protected", items[0].title)
        self.assertEqual(problems_mod.stale_snapshots(mesh, [snap]), [])
        moved = square()
        moved.vertices = moved.vertices * 2.0
        self.assertEqual(len(problems_mod.stale_snapshots(moved, [snap])), 1)

    def test_aggregate_defects_are_listed_with_actions(self):
        mesh = square()
        d = diag(
            non_manifold_edges=2,
            non_manifold_vertices=1,
            inconsistent_edges=3,
            components=2,
            component_sizes=[2, 1],
            hole_info=[],
        )
        items = problems_mod.build_problems(d, mesh)
        by_key = {p.key: p for p in items}
        self.assertEqual(
            set(by_key),
            {"nm_edges", "nm_vertices", "normals", "fragments"},
        )
        self.assertEqual(by_key["nm_edges"].action, "repair_topology")
        self.assertFalse(by_key["nm_edges"].localizable)
        self.assertEqual(by_key["normals"].action, "fix_normals")
        self.assertEqual(by_key["fragments"].action, "remove_fragments")
        self.assertEqual(problems_mod.summarize(items)["fix"], 4)
        self.assertIn("Can fix: 4", problems_mod.summary_text(items))
        self.assertIn("Next:", problems_mod.recommendation(items))

    def test_clean_mesh_has_no_problems(self):
        m = trimesh.creation.icosphere(subdivisions=2)
        mesh = core.Mesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32))
        d = core.diagnose(mesh)
        items = problems_mod.build_problems(d, mesh)
        self.assertEqual(items, [])
        self.assertEqual(problems_mod.summary_text(items), "No problems found")
        self.assertEqual(problems_mod.recommendation(items), "")


if __name__ == "__main__":
    unittest.main()

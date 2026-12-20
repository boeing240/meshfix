import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from meshfix import core  # noqa: E402
from meshfix import steps as msteps  # noqa: E402
from fixtures import box, open_tube, overlapping_boxes, subdivided_box  # noqa: E402


def _spiked_box() -> core.Mesh:
    mesh = subdivided_box(10.0, 1.0)
    v = mesh.vertices.copy()
    top = int(
        np.argmin(np.linalg.norm(v - np.array([0.0, 0.0, 5.0]), axis=1))
    )
    v[top] = (v[top][0], v[top][1], 12.0)
    return core.Mesh(v, mesh.faces.copy())


class Mf12CacheTests(unittest.TestCase):
    def test_mesh_key_tracks_geometry_content(self):
        mesh = box(10.0)
        key = core._mesh_key(mesh)
        self.assertEqual(key, core._mesh_key(mesh.copy()))
        moved = mesh.copy()
        moved.vertices[0] = moved.vertices[0] + np.array([0.5, 0.0, 0.0])
        self.assertNotEqual(key, core._mesh_key(moved))
        refaced = mesh.copy()
        refaced.faces[0] = refaced.faces[0][::-1]
        self.assertNotEqual(key, core._mesh_key(refaced))

    def test_mesh_key_ignores_cache_state(self):
        mesh = box(10.0)
        key = core._mesh_key(mesh)
        core.spike_vertex_mask(mesh)
        core.self_intersection_mask(mesh)
        self.assertTrue(mesh._cache)
        self.assertEqual(key, core._mesh_key(mesh))

    def test_memo_keeps_bounded_entries_and_promotes_hits(self):
        memo = core._Memo(2)
        memo.put("a", 1)
        memo.put("b", 2)
        self.assertEqual(memo.get("a"), 1)
        memo.put("c", 3)
        self.assertEqual(len(memo.data), 2)
        self.assertIsNone(memo.get("b"))
        self.assertEqual(memo.get("a"), 1)
        self.assertEqual(memo.get("c"), 3)

    def test_edge_neighbors_cache_returns_detached_copies(self):
        mesh = box(10.0)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        keys, fids = core._edge_neighbors(faces, len(mesh.vertices))
        keys[0] = -1
        fids[0] = -1
        again_keys, again_fids = core._edge_neighbors(faces, len(mesh.vertices))
        self.assertTrue(np.all(again_keys >= 0))
        self.assertTrue(np.all(again_fids >= 0))

    def test_edge_neighbors_cache_is_bounded(self):
        core._EDGE_CACHE.data.clear()
        for size in (2.0, 3.0, 4.0, 5.0):
            mesh = box(size)
            core._edge_neighbors(
                np.asarray(mesh.faces, dtype=np.int64), len(mesh.vertices)
            )
        self.assertLessEqual(len(core._EDGE_CACHE.data), core._EDGE_CACHE.limit)

    def test_spike_mask_updates_after_vertex_move(self):
        mesh = _spiked_box()
        self.assertGreater(int(core.spike_vertex_mask(mesh).sum()), 0)
        self.assertGreater(int(core.spike_vertex_mask(mesh).sum()), 0)
        top = int(np.argmax(mesh.vertices[:, 2]))
        mesh.vertices[top, 2] = 5.0
        self.assertEqual(int(core.spike_vertex_mask(mesh).sum()), 0)

    def test_self_intersection_mask_updates_after_face_edit(self):
        mesh = overlapping_boxes()
        self.assertGreater(int(core.self_intersection_mask(mesh).sum()), 0)
        self.assertGreater(int(core.self_intersection_mask(mesh).sum()), 0)
        half = len(mesh.faces) // 2
        trimmed = core.Mesh(mesh.vertices.copy(), mesh.faces[:half].copy())
        self.assertEqual(int(core.self_intersection_mask(trimmed).sum()), 0)

    def test_self_intersection_mask_reuses_native_meshset(self):
        mesh = box(10.0)
        with mock.patch.object(core, "_to_ms", wraps=core._to_ms) as spy:
            core.self_intersection_mask(mesh)
            core.self_intersection_mask(mesh)
            self.assertEqual(spy.call_count, 1)
            mesh.vertices[0] = mesh.vertices[0] + np.array([0.25, 0.0, 0.0])
            core.self_intersection_mask(mesh)
            self.assertEqual(spy.call_count, 2)

    def test_health_reuses_native_meshset_between_checks(self):
        mesh = box(10.0)
        with mock.patch.object(core, "_to_ms", wraps=core._to_ms) as spy:
            core._pymeshlab_health(mesh)
            self.assertEqual(spy.call_count, 1)

    def test_diagnose_is_stable_and_invalidates_on_edit(self):
        mesh = open_tube(radius=10.0, height=40.0)
        first = core.diagnose(mesh)
        second = core.diagnose(mesh)
        self.assertEqual(first.faces, second.faces)
        self.assertEqual(first.holes, second.holes)
        self.assertEqual(first.volume, second.volume)
        self.assertEqual(first.spikes, second.spikes)
        self.assertEqual(first.rough_faces, second.rough_faces)
        self.assertEqual(first.self_intersections, second.self_intersections)
        edited = core.Mesh(mesh.vertices.copy(), mesh.faces[:-4].copy())
        third = core.diagnose(edited)
        self.assertNotEqual(first.faces, third.faces)
        self.assertNotEqual(first.boundary_edges, third.boundary_edges)

    def test_point_to_surface_cache_follows_vertex_changes(self):
        mesh = box(10.0)
        pts = np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 5.0]], dtype=np.float64)
        v = np.asarray(mesh.vertices, dtype=np.float64)
        f = np.asarray(mesh.faces, dtype=np.int64)
        before = msteps.point_to_surface(pts, v, f)
        again = msteps.point_to_surface(pts, v, f)
        self.assertTrue(np.array_equal(before, again))
        moved = v.copy()
        moved[:, 0] += 20.0
        after = msteps.point_to_surface(pts, moved, f)
        self.assertFalse(np.allclose(before, after))

    def test_array_signature_detects_edits(self):
        arr = np.arange(12, dtype=np.float64).reshape(4, 3)
        sig = msteps.array_signature(arr)
        self.assertEqual(sig, msteps.array_signature(arr.copy()))
        changed = arr.copy()
        changed[2, 1] = 99.0
        self.assertNotEqual(sig, msteps.array_signature(changed))

    def test_repair_result_unchanged_by_warm_cache(self):
        mesh = open_tube(radius=10.0, height=40.0, sections=32)
        warm = mesh.copy()
        core.diagnose(warm)
        core.spike_vertex_mask(warm)
        out_cold, rep_cold = core.repair(mesh.copy(), core.RepairParams())
        out_warm, rep_warm = core.repair(warm, core.RepairParams())
        self.assertEqual(rep_cold.status, rep_warm.status)
        self.assertEqual(len(out_cold.faces), len(out_warm.faces))
        self.assertEqual(rep_cold.holes_closed, rep_warm.holes_closed)
        self.assertTrue(
            np.array_equal(
                np.asarray(out_cold.vertices), np.asarray(out_warm.vertices)
            )
        )

    def test_caches_do_not_mix_meshes(self):
        small = box(10.0)
        big = box(20.0)
        self.assertEqual(int(core.spike_vertex_mask(small).sum()), 0)
        self.assertEqual(int(core.spike_vertex_mask(big).sum()), 0)
        d_small = core.diagnose(small)
        d_big = core.diagnose(big)
        self.assertAlmostEqual(d_small.volume, 1000.0, places=6)
        self.assertAlmostEqual(d_big.volume, 8000.0, places=6)


if __name__ == "__main__":
    unittest.main()

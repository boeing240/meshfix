import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meshfix import core  # noqa: E402
from meshfix.ui_state import DocumentState  # noqa: E402


def tetra(offset: float = 0.0) -> core.Mesh:
    v = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float
    ) + offset
    f = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.int64)
    return core.Mesh(v, f)


def mask(flags) -> np.ndarray:
    return np.array(flags, dtype=bool)


class DocumentStateTests(unittest.TestCase):
    def test_load_starts_clean_at_version_zero(self):
        doc = DocumentState()
        mesh = tetra()
        doc.load(mesh, "part.stl", "C:/part.stl")
        self.assertIs(doc.mesh, mesh)
        self.assertIsNot(doc.original, mesh)
        self.assertEqual(doc.version, 0)
        self.assertFalse(doc.dirty)
        self.assertEqual(doc.file_name, "part.stl")
        self.assertEqual(doc.state_label, "Original")
        self.assertFalse(doc.can_undo)
        self.assertFalse(doc.can_redo)

    def test_apply_change_bumps_version_and_marks_dirty(self):
        doc = DocumentState().load(tetra())
        doc.apply_change(tetra(1.0), "Smooth")
        self.assertEqual(doc.version, 1)
        self.assertTrue(doc.dirty)
        self.assertEqual(doc.state_label, "Smooth")
        self.assertTrue(doc.can_undo)
        self.assertFalse(doc.can_redo)
        self.assertIsNone(doc.diag)

    def test_undo_redo_restore_states_labels_and_dirty(self):
        doc = DocumentState().load(tetra())
        first = tetra(1.0)
        second = tetra(2.0)
        doc.apply_change(first, "Smooth")
        doc.apply_change(second, "Simplify")
        self.assertEqual(doc.state_label, "Simplify")

        restored = doc.undo()
        self.assertIsNotNone(restored)
        np.testing.assert_array_equal(doc.mesh.vertices, first.vertices)
        self.assertEqual(doc.version, 1)
        self.assertEqual(doc.state_label, "Smooth")
        self.assertTrue(doc.can_redo)

        back = doc.redo()
        self.assertIsNotNone(back)
        np.testing.assert_array_equal(doc.mesh.vertices, second.vertices)
        self.assertEqual(doc.version, 2)
        self.assertEqual(doc.state_label, "Simplify")
        self.assertFalse(doc.can_redo)

        doc.undo()
        doc.undo()
        np.testing.assert_array_equal(doc.mesh.vertices, doc.original.vertices)
        self.assertEqual(doc.version, 0)
        self.assertEqual(doc.state_label, "Original")
        self.assertFalse(doc.dirty)

    def test_apply_change_clears_redo_branch(self):
        doc = DocumentState().load(tetra())
        doc.apply_change(tetra(1.0), "A")
        doc.undo()
        self.assertTrue(doc.can_redo)
        doc.apply_change(tetra(2.0), "B")
        self.assertFalse(doc.can_redo)
        self.assertEqual(doc.state_label, "B")

    def test_export_marks_current_version_and_undo_reports_dirty(self):
        doc = DocumentState().load(tetra())
        doc.apply_change(tetra(1.0), "Smooth")
        self.assertTrue(doc.dirty)
        doc.mark_exported()
        self.assertFalse(doc.dirty)
        doc.apply_change(tetra(2.0), "Simplify")
        self.assertTrue(doc.dirty)
        doc.undo()
        self.assertFalse(doc.dirty)
        doc.undo()
        self.assertTrue(doc.dirty)

    def test_history_items_include_original_and_exported(self):
        doc = DocumentState().load(tetra())
        doc.apply_change(tetra(1.0), "Smooth")
        doc.apply_change(tetra(2.0), "Simplify")
        doc.mark_exported()
        items = doc.history_items()
        self.assertEqual([i["label"] for i in items], ["Original", "Smooth", "Simplify"])
        self.assertFalse(items[0]["exported"])
        self.assertFalse(items[1]["exported"])
        self.assertTrue(items[2]["exported"])
        self.assertTrue(items[2]["current"])
        self.assertIs(doc.mesh_for_version(1), items[1]["mesh"])
        doc.undo()
        doc.mark_exported()
        items = doc.history_items()
        self.assertTrue(items[1]["exported"])
        self.assertFalse(items[0]["exported"])

    def test_preview_keeps_history_and_cancel_restores_document(self):
        doc = DocumentState().load(tetra())
        base = doc.mesh
        doc.selection = mask([True, False, False, False])
        doc.sel_history = [mask([False, True, False, False])]
        preview = doc.stage_preview(tetra(3.0), "Smooth", "smoothed")
        self.assertIsNotNone(preview)
        self.assertEqual(doc.version, 1)
        self.assertTrue(doc.dirty)
        self.assertEqual(doc.state_label, "Original")
        self.assertFalse(doc.can_undo)
        self.assertEqual(doc.preview.label, "Smooth")
        self.assertIsNone(doc.selection)
        self.assertEqual(doc.sel_history, [])

        cancelled = doc.cancel_preview()
        self.assertIs(cancelled, preview)
        self.assertIs(doc.mesh, base)
        self.assertEqual(doc.version, 0)
        self.assertFalse(doc.dirty)
        self.assertEqual(doc.state_label, "Original")
        self.assertTrue(doc.selection.tolist() == [True, False, False, False])
        self.assertEqual(len(doc.sel_history), 1)

    def test_preview_apply_pushes_history_and_clears_redo(self):
        doc = DocumentState().load(tetra())
        doc.apply_change(tetra(1.0), "Smooth")
        doc.undo()
        self.assertTrue(doc.can_redo)
        candidate = tetra(4.0)
        doc.stage_preview(candidate, "Fill Hole")
        self.assertIsNotNone(doc.preview)
        applied = doc.apply_preview()
        self.assertIsNotNone(applied)
        self.assertIsNone(doc.preview)
        self.assertIs(doc.mesh, candidate)
        self.assertEqual(doc.state_label, "Fill Hole")
        self.assertEqual(doc.version, 1)
        self.assertTrue(doc.can_undo)
        self.assertFalse(doc.can_redo)
        self.assertEqual(doc.undo_stack[-1].label, "Original")
        self.assertEqual(doc.undo_stack[-1].version, 0)

    def test_preview_replace_keeps_original_base_and_takes_new_label(self):
        doc = DocumentState().load(tetra())
        base = doc.mesh
        doc.selection = mask([False, True, False, False])
        doc.stage_preview(tetra(1.0), "Repair", "first")
        replaced = doc.stage_preview(tetra(2.0), "Poisson", "second", replace=True)
        self.assertIsNotNone(replaced)
        self.assertIs(replaced.base, base)
        self.assertEqual(replaced.base_version, 0)
        self.assertEqual(replaced.label, "Poisson")
        self.assertEqual(replaced.summary, "second")
        self.assertEqual(doc.version, 1)
        kept = doc.stage_preview(tetra(3.0), "", "", replace=True)
        self.assertEqual(kept.label, "Poisson")
        self.assertEqual(kept.summary, "second")
        doc.apply_preview()
        self.assertEqual(doc.state_label, "Poisson")
        self.assertEqual(len(doc.undo_stack), 1)
        self.assertEqual(doc.undo_stack[-1].version, 0)

    def test_second_preview_without_replace_is_rejected(self):
        doc = DocumentState().load(tetra())
        doc.stage_preview(tetra(1.0), "Repair")
        self.assertIsNone(doc.stage_preview(tetra(2.0), "Smooth"))
        self.assertEqual(doc.version, 1)

    def test_undo_and_redo_are_blocked_during_preview(self):
        doc = DocumentState().load(tetra())
        doc.apply_change(tetra(1.0), "Smooth")
        doc.stage_preview(tetra(2.0), "Simplify")
        self.assertFalse(doc.can_undo)
        self.assertIsNone(doc.undo())
        self.assertIsNone(doc.redo())

    def test_preview_blocks_new_operations_unless_allowed(self):
        doc = DocumentState().load(tetra())
        doc.stage_preview(tetra(1.0), "Repair")
        self.assertIsNone(doc.begin_op("Smooth"))
        token = doc.begin_op("Poisson", allow_preview=True)
        self.assertIsNotNone(token)
        self.assertTrue(doc.busy)
        self.assertEqual(doc.finish_op(token), "accepted")
        self.assertFalse(doc.busy)

    def test_operation_token_rejects_stale_and_cancelled_results(self):
        doc = DocumentState().load(tetra())
        first = doc.begin_op("Repair")
        self.assertIsNone(doc.begin_op("Smooth"))
        self.assertEqual(doc.finish_op(first), "accepted")
        self.assertIsNone(doc.finish_op(first))

        second = doc.begin_op("Smooth")
        self.assertTrue(doc.request_cancel())
        self.assertEqual(doc.finish_op(second), "cancelled")
        self.assertFalse(doc.busy)

        third = doc.begin_op("Simplify")
        self.assertIsNone(doc.finish_op(second))
        self.assertTrue(doc.busy)
        self.assertEqual(doc.finish_op(third), "accepted")

    def test_diag_tokens_ignore_stale_results(self):
        doc = DocumentState().load(tetra())
        first = doc.begin_diag()
        self.assertTrue(doc.analyzing)
        second = doc.begin_diag()
        self.assertIsNone(doc.finish_diag(first))
        self.assertTrue(doc.analyzing)
        self.assertEqual(doc.finish_diag(second), "accepted")
        self.assertFalse(doc.analyzing)

    def test_new_branch_after_undo_is_dirty_despite_reused_version(self):
        doc = DocumentState().load(tetra())
        doc.apply_change(tetra(1.0), "Smooth")
        doc.mark_exported()
        doc.undo()
        self.assertTrue(doc.dirty)
        doc.apply_change(tetra(2.0), "Simplify")
        self.assertEqual(doc.version, 1)
        self.assertTrue(doc.dirty)
        items = doc.history_items()
        self.assertFalse(any(item["exported"] for item in items))

    def test_load_invalidates_running_diagnosis(self):
        doc = DocumentState().load(tetra())
        token = doc.begin_diag()
        doc.load(tetra(5.0), "other.stl")
        self.assertFalse(doc.analyzing)
        self.assertIsNone(doc.finish_diag(token))


if __name__ == "__main__":
    unittest.main()

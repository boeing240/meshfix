import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import trimesh
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, QSize, QThread, Qt
from PySide6.QtGui import QCloseEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from meshfix import ai, core, settings as settings_store, ui_theme
from meshfix.ui import MainWindow, _settings

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import (
    cup_with_ragged_recess,
    pipe_wall_hole,
    plate_with_ragged_hole,
)


def sphere(subdivisions=2):
    m = trimesh.creation.icosphere(subdivisions=subdivisions)
    return core.Mesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32))


def clip_count(mapper):
    planes = mapper.GetClippingPlanes()
    return 0 if planes is None else planes.GetNumberOfItems()


class DummyWorker:
    def __init__(self, running=False):
        self.running = running
        self.waited = False

    def isRunning(self):
        return self.running

    def wait(self, ms=None):
        self.waited = True
        return True

    def terminate(self):
        self.running = False


class MainWindowWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(
            QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls.tmp.name
        )
        cls.app = QApplication.instance() or QApplication(sys.argv)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.win = MainWindow()
        self.win.show()
        self.pump(0.05)
        self.load(sphere(2))

    def tearDown(self):
        saved = QMessageBox.exec
        saved_q = QMessageBox.question
        QMessageBox.exec = lambda self: QMessageBox.Discard
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
        try:
            self.win.close()
        finally:
            QMessageBox.exec = saved
            QMessageBox.question = saved_q
        self.win.deleteLater()
        self.pump(0.02)

    def pump(self, seconds=0.02):
        end = time.time() + seconds
        while time.time() < end:
            self.app.processEvents()
            time.sleep(0.005)

    def wait_idle(self, timeout=30.0):
        end = time.time() + timeout
        while time.time() < end:
            self.app.processEvents()
            if (
                self.win._worker is None
                and not self.win._busy
                and not self.win._analyzing
                and not self.win._ai_workers
            ):
                self.pump(0.05)
                return True
            time.sleep(0.01)
        return False

    def load(self, mesh):
        self.win.doc.load(mesh, "part.stl")
        self.win._refresh_after_change()
        self.assertTrue(self.wait_idle())

    def stage(self, label, summary="preview"):
        self.win._pending_label = label
        self.win._stage_result(sphere(3), summary)
        self.assertTrue(self.wait_idle())

    def agent(self, actions):
        self.win._ai_agent = {
            "actions": list(actions),
            "index": 0,
            "results": [],
            "round": 0,
            "progress": False,
            "single_round": True,
            "question": "",
        }

    def test_ai_action_during_preview_replaces_preview_and_keeps_base(self):
        base_mesh = self.win.mesh
        self.win.doc.apply_change(sphere(3), "Base")
        self.win._refresh_after_change()
        self.assertTrue(self.wait_idle())
        self.stage("Repair")
        self.assertIsNotNone(self.win.doc.preview)
        self.assertEqual(self.win.doc.preview.label, "Repair")
        self.assertEqual(len(self.win.doc.undo_stack), 1)
        action = ai.AISuggestion("smooth", "Smooth", {})
        self.agent([action])
        self.win._ai_execute_action(action)
        self.assertTrue(self.wait_idle())
        preview = self.win.doc.preview
        self.assertIsNotNone(preview)
        self.assertEqual(preview.label, "Smooth")
        self.assertEqual(preview.base_version, 1)
        self.assertEqual(preview.base_label, "Base")
        self.assertIn("Smooth", preview.summary)
        self.assertEqual(len(self.win.doc.undo_stack), 1)
        self.assertEqual(self.win.doc.undo_stack[-1].label, "Original")
        self.assertEqual(self.win.doc.version, 2)
        self.assertIsNone(self.win._ai_agent)
        self.assertIsNone(self.win._worker)
        self.win._accept_preview()
        self.assertIsNone(self.win.doc.preview)
        self.assertEqual(self.win.doc.version, 2)
        self.assertEqual(self.win.doc.state_label, "Smooth")
        self.assertEqual(len(self.win.doc.undo_stack), 2)
        self.assertEqual(self.win.doc.undo_stack[-1].label, "Base")
        self.assertIsNot(self.win.mesh, base_mesh)

    def test_ai_suggestion_is_blocked_during_preview(self):
        self.stage("Repair")
        self.win._set_ai_suggestion(ai.AISuggestion("smooth", "Smooth", {}))
        self.win._update_buttons()
        self.assertFalse(self.win.ai_suggest_btn.isVisible())
        self.assertFalse(self.win.ai_send_btn.isEnabled())
        self.assertTrue(all(not b.isEnabled() for b in self.win.ai_quick_btns))
        self.win._apply_ai_suggestion()
        self.pump(0.1)
        self.assertIsNotNone(self.win._ai_suggestion)
        self.assertIsNotNone(self.win.doc.preview)
        self.assertEqual(self.win.doc.preview.label, "Repair")
        self.assertIsNone(self.win._worker)

    def test_preview_lock_matrix_and_release(self):
        self.win.ai_enabled_check.setChecked(True)
        self.stage("Repair")
        self.win._update_buttons()
        self.assertFalse(self.win.repair_btn.isEnabled())
        self.assertFalse(self.win.model_apply_btn.isEnabled())
        self.assertFalse(self.win.save_btn.isEnabled())
        self.assertFalse(self.win.reset_btn.isEnabled())
        self.assertTrue(all(not b.isEnabled() for b in self.win.tool_buttons.values()))
        self.assertFalse(self.win.undo_btn.isEnabled())
        self.assertFalse(self.win.redo_btn.isEnabled())
        self.assertFalse(self.win.hole_size_spin.isEnabled())
        self.assertFalse(self.win.fill_check.isEnabled())
        self.assertFalse(self.win.ai_send_btn.isEnabled())
        self.assertTrue(all(not b.isEnabled() for b in self.win.ai_quick_btns))
        self.assertTrue(self.win.apply_preview_btn.isEnabled())
        self.assertTrue(self.win.cancel_preview_btn.isEnabled())
        self.win._cancel_preview()
        self.assertTrue(self.wait_idle())
        self.assertIsNone(self.win.doc.preview)
        self.assertTrue(self.win.repair_btn.isEnabled())
        self.assertTrue(self.win.hole_size_spin.isEnabled())
        self.assertTrue(self.win.ai_send_btn.isEnabled())

    def test_history_click_restores_state_with_clean_label(self):
        self.win.doc.apply_change(sphere(3), "A")
        self.win.doc.apply_change(sphere(2), "B")
        self.win._refresh_after_change()
        self.assertTrue(self.wait_idle())
        self.win._update_buttons()
        items = self.win.doc.history_items()
        target = next(i for i in items if i["version"] == 1)
        entry = next(
            self.win.history_list.item(k)
            for k in range(self.win.history_list.count())
            if self.win.history_list.item(k).data(Qt.ItemDataRole.UserRole) == 1
        )
        self.win._on_history_item_clicked(entry)
        self.assertTrue(self.wait_idle())
        self.assertEqual(self.win.doc.version, 3)
        self.assertEqual(self.win.doc.state_label, "A")
        self.assertEqual(len(self.win.doc.undo_stack), 3)
        self.assertEqual(self.win.doc.undo_stack[-1].label, "B")
        self.assertTrue(
            np.allclose(
                self.win.mesh.vertices, target["mesh"].vertices
            )
        )
        self.win._update_buttons()
        self.assertIn("Back: B (Ctrl+Z)", self.win.undo_btn.toolTip())

    def test_history_click_ignored_during_preview(self):
        self.win.doc.apply_change(sphere(3), "A")
        self.win._refresh_after_change()
        self.assertTrue(self.wait_idle())
        self.stage("Repair")
        entry = self.win.history_list.item(self.win.history_list.count() - 1)
        version = self.win.doc.version
        self.win._on_history_item_clicked(entry)
        self.pump(0.1)
        self.assertEqual(self.win.doc.version, version)
        self.assertEqual(self.win.doc.preview.label, "Repair")

    def test_ai_action_done_identity_and_cancelled_status(self):
        action = ai.AISuggestion("smooth", "Smooth", {})
        self.agent([action])
        token = self.win.doc.begin_op("AI: Smooth", allow_preview=True)
        worker = DummyWorker()
        other = DummyWorker()
        self.win._worker = worker
        self.win._ai_action_done(token, other, action, None, None)
        self.assertIs(self.win._worker, worker)
        self.assertIsNone(self.win._ai_agent)
        self.assertFalse(worker.waited)

    def test_ai_action_done_cancelled_clears_agent_and_worker(self):
        action = ai.AISuggestion("smooth", "Smooth", {})
        self.agent([action])
        token = self.win.doc.begin_op("AI: Smooth", allow_preview=True)
        self.assertTrue(self.win.doc.request_cancel())
        worker = DummyWorker()
        self.win._worker = worker
        self.win._ai_action_done(token, worker, action, None, None)
        self.assertIsNone(self.win._worker)
        self.assertIsNone(self.win._ai_agent)
        self.assertTrue(worker.waited)
        self.assertFalse(self.win.doc.busy)

    def test_stale_ai_reply_timeout_and_stop_series(self):
        win = self.win
        win.ai_url_edit.setText("http://10.0.0.5:8080/v1")
        win.ai_key_edit.setText("sk-secret")
        win.ai_enabled_check.setChecked(False)
        win.ai_enabled_check.setChecked(True)
        self.pump(0.05)
        log = win.report.toPlainText()
        self.assertIn("AI assistant on", log)
        self.assertNotIn("10.0.0.5", log)
        self.assertNotIn("sk-secret", log)
        action = ai.AISuggestion("smooth", "Smooth", {})
        gen = win._ai_gen
        old_stamp = (id(win.doc.mesh), win.doc.version, win.doc.revision)
        self.agent([action])
        self.load(sphere(3))
        worker = DummyWorker()
        win._ai_workers.append(worker)
        win._finish_ai(
            worker, "fix it", ai.AIReply("do smooth", [action]), None, gen, old_stamp
        )
        self.assertIsNone(win._ai_agent)
        self.assertIsNone(win._ai_suggestion)
        self.assertIsNone(win.doc.preview)
        self.assertEqual(win.doc.version, 0)
        self.assertNotIn(worker, win._ai_workers)
        self.assertIn("Stale reply ignored", win.ai_chat.toPlainText())
        self.assertIn("AI reply ignored", win.report.toPlainText())
        self.agent([action])
        timeout_worker = DummyWorker()
        win._ai_workers.append(timeout_worker)
        current = (id(win.doc.mesh), win.doc.version, win.doc.revision)
        win._finish_ai(
            timeout_worker, "fix it", None, "Cannot reach the AI server: timed out",
            win._ai_gen, current,
        )
        self.assertIsNone(win._ai_agent)
        self.assertIsNone(win.doc.preview)
        self.assertEqual(win.doc.version, 0)
        self.assertIn("Cannot reach the AI server", win.report.toPlainText())
        self.assertNotIn("10.0.0.5", win.report.toPlainText())
        self.agent([action])
        running = DummyWorker(running=True)
        win._ai_workers.append(running)
        win._ai_stop()
        self.assertEqual(win._ai_gen, gen + 1)
        self.assertIsNone(win._ai_agent)
        self.assertIsNone(win.doc.preview)
        self.assertIsNone(win._ai_suggestion)
        late = (id(win.doc.mesh), win.doc.version, win.doc.revision)
        win._finish_ai(
            running, "fix it", ai.AIReply("do smooth", [action]), None, gen, late
        )
        self.assertIsNone(win._ai_agent)
        self.assertIsNone(win._ai_suggestion)
        self.assertIsNone(win.doc.preview)
        self.assertEqual(win.doc.version, 0)
        self.assertNotIn(running, win._ai_workers)
        self.assertIn("Stopped by user", win.ai_chat.toPlainText())

    def test_close_flow_preview_dirty_and_discard(self):
        saved_q = QMessageBox.question
        saved_e = QMessageBox.exec
        try:
            self.stage("Repair")
            QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.No)
            ev = QCloseEvent()
            self.win.closeEvent(ev)
            self.assertFalse(ev.isAccepted())
            self.assertIsNotNone(self.win.doc.preview)
            self.win._cancel_preview()
            self.assertTrue(self.wait_idle())
            self.win.doc.apply_change(sphere(3), "Edit")
            self.win._refresh_after_change()
            self.assertTrue(self.wait_idle())
            self.assertTrue(self.win.doc.dirty)
            QMessageBox.exec = lambda self: QMessageBox.Cancel
            ev = QCloseEvent()
            self.win.closeEvent(ev)
            self.assertFalse(ev.isAccepted())
            self.assertTrue(self.win.doc.dirty)
            QMessageBox.exec = lambda self: QMessageBox.Discard
            ev = QCloseEvent()
            self.win.closeEvent(ev)
            self.assertTrue(ev.isAccepted())
        finally:
            QMessageBox.question = saved_q
            QMessageBox.exec = saved_e

    def test_close_stops_workers_before_prompts(self):
        self.win.doc.apply_change(sphere(3), "Edit")
        self.win._refresh_after_change()
        self.assertTrue(self.wait_idle())
        worker = DummyWorker(running=True)
        self.win._worker = worker
        saved_q = QMessageBox.question
        saved_e = QMessageBox.exec
        calls = []
        try:
            def question(*a, **k):
                calls.append("question")
                return QMessageBox.Yes

            def exec_(box):
                calls.append("save")
                return QMessageBox.Discard

            QMessageBox.question = staticmethod(question)
            QMessageBox.exec = exec_
            ev = QCloseEvent()
            self.win.closeEvent(ev)
            self.assertTrue(ev.isAccepted())
            self.assertTrue(worker.waited)
            self.assertFalse(worker.running)
            self.assertEqual(calls[0], "question")
        finally:
            QMessageBox.question = saved_q
            QMessageBox.exec = saved_e
    def test_repair_settings_include_intersections_toggle(self):
        self.win.intersections_check.setChecked(True)
        self.assertTrue(self.win._repair_settings()["intersections"])
        self.assertIn("self-intersections", self.win.repair_summary.text())
        self.win.intersections_check.setChecked(False)
        self.assertFalse(self.win._repair_settings()["intersections"])
        self.assertNotIn("self-intersections", self.win.repair_summary.text())

    def test_do_repair_passes_intersections_and_reports_stages(self):
        captured = {}
        real = core.repair

        def wrapped(mesh, params=None, progress=None):
            captured["params"] = params
            return real(mesh, params, progress=progress)

        saved_q = QMessageBox.question
        asked = []

        def question(*args, **kwargs):
            asked.append(args[2] if len(args) > 2 else "")
            return QMessageBox.No

        try:
            QMessageBox.question = staticmethod(question)
            with mock.patch.object(core, "repair", wrapped):
                self.win.intersections_check.setChecked(False)
                self.win.do_repair()
                self.assertTrue(self.wait_idle())
        finally:
            QMessageBox.question = saved_q
        self.assertFalse(captured["params"].repair_intersections)
        self.assertTrue(self.win._last_repair_summary.startswith("Stages:"))
        self.assertTrue(all("Poisson" not in text for text in asked))
        self.assertIsNotNone(self.win.doc.preview)

    def test_poisson_requires_confirmation_and_blocks_during_preview(self):
        self.stage("Repair")
        self.win._update_buttons()
        saved_q = QMessageBox.question
        calls = []
        try:
            QMessageBox.question = staticmethod(
                lambda *a, **k: (calls.append(1), QMessageBox.No)[1]
            )
            self.win.do_poisson()
            self.pump(0.05)
            self.assertEqual(calls, [])
            self.assertIsNone(self.win._worker)
            self.assertEqual(self.win.doc.preview.label, "Repair")
            self.win._cancel_preview()
            self.assertTrue(self.wait_idle())
            self.win.do_poisson()
            self.pump(0.05)
            self.assertEqual(len(calls), 1)
            self.assertIsNone(self.win._worker)
            self.assertIsNone(self.win.doc.preview)
        finally:
            QMessageBox.question = saved_q

    def test_diagnostics_report_marks_failed_checks_as_not_checked(self):
        d = core.diagnose(sphere(2))
        d.check_status["self_intersections"] = "error"
        d.check_errors["self_intersections"] = "boom"
        d.self_intersections = 0
        self.win._diag = d
        self.win.update_status()
        html = self.win.status_label.text()
        self.assertIn("not checked", html)
        self.assertIn("boom", html)
    def test_repair_tab_holds_auto_repair_and_old_tabs(self):
        titles = [
            self.win.inspector_tabs.tabText(i)
            for i in range(self.win.inspector_tabs.count())
        ]
        self.assertEqual(
            titles, ["File", "Repair", "Select", "Model", "History", "Log"]
        )
        self.assertEqual(self.win.repair_btn.text(), "AUTO REPAIR")
        self.assertEqual(self.win.repair_btn.minimumHeight(), 48)
        self.assertTrue(self.win.repair_settings_header is not None)
        self.assertFalse(hasattr(self.win, "ribbon_stack"))
        self.assertFalse(hasattr(self.win, "category_bar"))
        self.assertFalse(hasattr(self.win, "ai_btn"))
        self.assertFalse(hasattr(self.win, "scope_sel_btn"))
        self.assertEqual(self.win.inspector_tabs.currentIndex(), 1)

    def test_inspector_panel_sits_left_of_view(self):
        splitter = self.win.splitter
        self.assertIs(splitter.widget(0), self.win.inspector_scroll)
        self.assertIs(splitter.widget(1), self.win.view_area)
        self.win.resize(1400, 800)
        self.win.inspector_btn.setChecked(True)
        self.pump(0.1)
        left = self.win.inspector_scroll.mapTo(
            self.win, self.win.inspector_scroll.rect().topLeft()
        ).x()
        view = self.win.view_area.mapTo(
            self.win, self.win.view_area.rect().topLeft()
        ).x()
        self.assertLess(left, view)
        self.assertGreaterEqual(self.win.inspector_scroll.width(), 280)
        self.win.inspector_btn.setChecked(False)
        self.pump(0.05)
        self.assertTrue(self.win.inspector_scroll.isHidden())
        self.assertFalse(self.win.view_area.isHidden())
        self.win.inspector_btn.setChecked(True)
        self.pump(0.05)
        self.assertFalse(self.win.inspector_scroll.isHidden())
        self.assertGreaterEqual(self.win.inspector_scroll.width(), 280)

    def test_header_shows_elided_model_name_and_tooltip(self):
        name = "very_long_scanned_part_name_from_the_workshop_2026_12_21_final_v2.stl"
        path = "D:/scans/" + name
        self.win.doc.load(sphere(2), name, path)
        self.win._refresh_after_change()
        self.assertTrue(self.wait_idle())
        self.pump(0.05)
        self.assertEqual(self.win.file_label.fullText(), name)
        self.assertEqual(self.win.file_label.toolTip(), path)
        self.assertIn("…", self.win.file_label.text())
        self.assertLess(len(self.win.file_label.text()), len(name))
        self.assertTrue(self.win.empty_hint.isHidden())
        self.win.doc.clear()
        self.win._update_document_ui()
        self.assertEqual(self.win.file_label.fullText(), "")
        self.assertEqual(self.win.file_label.toolTip(), "")
        self.assertFalse(self.win.empty_hint.isHidden())

    def test_file_tab_lists_actions_and_recent_files(self):
        win = self.win
        file_page = win.inspector_tabs.widget(win._tab_keys.index("file"))
        self.assertIs(win.open_btn.parentWidget(), file_page)
        self.assertIs(win.save_btn.parentWidget(), file_page)
        self.assertEqual(win.close_model_btn.text(), "Close model")
        self.assertEqual(win.exit_btn.text(), "Exit")
        win._clear_recent()
        self.assertEqual(win.recent_list.count(), 1)
        self.assertFalse(win.clear_recent_btn.isEnabled())
        path = "D:/scans/pipe_a.stl"
        with mock.patch.object(core, "load_mesh", return_value=sphere(2)):
            win.open_path(path)
            self.assertTrue(self.wait_idle())
        self.assertEqual(
            [
                win.recent_list.item(i).toolTip()
                for i in range(win.recent_list.count())
            ],
            [path],
        )
        self.assertTrue(win.clear_recent_btn.isEnabled())
        extras = [f"D:/scans/part_{i}.stl" for i in range(5)]
        for extra in extras:
            with mock.patch.object(core, "load_mesh", return_value=sphere(2)):
                win.open_path(extra)
                self.assertTrue(self.wait_idle())
        tips = [
            win.recent_list.item(i).toolTip()
            for i in range(win.recent_list.count())
        ]
        self.assertEqual(tips, list(reversed(extras)))
        self.assertNotIn(path, tips)
        with mock.patch.object(core, "load_mesh", return_value=sphere(2)):
            win.recent_list.itemClicked.emit(win.recent_list.item(0))
            self.assertTrue(self.wait_idle())
        self.assertEqual(win.doc.file_name, "part_4.stl")
        win._clear_recent()
        self.assertEqual(win.recent_list.count(), 1)
        self.assertEqual(win.recent_list.item(0).flags(), Qt.ItemFlag.NoItemFlags)
        self.assertFalse(win.clear_recent_btn.isEnabled())
        self.assertEqual(settings_store.recent_files(_settings()), [])

    def test_close_model_returns_to_file_tab_and_clears_scene(self):
        win = self.win
        repair_index = win._tab_keys.index("repair")
        self.assertEqual(win.inspector_tabs.currentIndex(), repair_index)
        win.close_model()
        self.assertIsNone(win.mesh)
        self.assertNotIn("mesh", win.plotter.actors)
        self.assertEqual(
            win.inspector_tabs.currentIndex(), win._tab_keys.index("file")
        )
        self.assertFalse(win.empty_hint.isHidden())
        self.assertEqual(win.file_label.fullText(), "")
        self.assertFalse(win.close_model_btn.isEnabled())
        self.assertFalse(win.save_btn.isEnabled())

    def test_report_overlay_floats_over_scene_without_resizing_it(self):
        win = self.win
        win.inspector_btn.setChecked(False)
        self.pump(0.1)
        plot_before = win.plotter.geometry()
        self.assertTrue(win.report_panel.isHidden())
        win.report_btn.setChecked(True)
        self.pump(0.1)
        self.assertFalse(win.report_panel.isHidden())
        self.assertEqual(win.plotter.geometry(), plot_before)
        self.assertIs(win.report_panel.parentWidget(), win.view_area)
        plot = win.plotter.geometry()
        panel = win.report_panel.geometry()
        self.assertGreaterEqual(panel.left(), plot.left())
        self.assertLessEqual(panel.right(), plot.right())
        self.assertGreaterEqual(panel.top(), plot.top())
        self.assertLessEqual(panel.top(), plot.top() + 16)
        win.report_btn.setChecked(False)
        self.pump(0.05)
        self.assertTrue(win.report_panel.isHidden())

    def test_progress_banner_tracks_stage_percent_and_summary(self):
        win = self.win
        win.resize(1400, 800)
        self.pump(0.1)
        win.splitter.setSizes([320, 1100])
        self.pump(0.1)
        self.assertEqual(win.busy_label.text(), "Analysis done: Watertight")
        self.assertFalse(win.busy_frame.isHidden())
        self.assertTrue(win._banner_timer.isActive())
        self.pump(0.05)
        self.assertGreater(win.busy_frame.mapTo(win, QPoint(0, 0)).y(), 0)
        self.assertLess(
            win.busy_frame.mapTo(win, QPoint(0, 0)).y(),
            win.plotter.mapTo(win, QPoint(0, 0)).y(),
        )
        win._banner_timer.stop()
        win._hide_banner_summary()
        self.assertTrue(win.busy_frame.isHidden())

        def work(report):
            report(0.4, "Smoothing")
            time.sleep(0.4)
            return "ok"

        seen = {}
        win._run_bg(
            work,
            lambda r: seen.setdefault("r", r),
            "Repairing model",
            progress=True,
        )
        end = time.time() + 5
        while time.time() < end and win.busy_bar.value() != 40:
            self.pump(0.02)
        self.assertEqual(win.busy_bar.maximum(), 100)
        self.assertEqual(win.busy_bar.value(), 40)
        self.assertIn("Repairing model", win.busy_label.text())
        self.assertIn("Smoothing", win.busy_label.text())
        self.assertIn("Smoothing", win.sb_mode.text())
        self.assertFalse(win.busy_frame.isHidden())
        self.assertFalse(win.cancel_task_btn.isHidden())
        self.assertTrue(win.busy_elapsed.text().endswith(" s"))
        self.assertTrue(self.wait_idle())
        self.assertEqual(seen["r"], "ok")
        self.assertEqual(win.busy_label.text(), "Repairing model — finished")
        self.assertEqual(win.busy_bar.value(), 100)
        self.assertTrue(win.cancel_task_btn.isHidden())
        self.assertTrue(win.busy_spin.isHidden())
        self.assertFalse(win.busy_frame.isHidden())
        self.assertTrue(win._banner_timer.isActive())
        win._banner_timer.stop()
        win._hide_banner_summary()
        self.assertTrue(win.busy_frame.isHidden())

    def test_progress_banner_reports_analysis_stages_and_indeterminate_ops(self):
        win = self.win
        token = win.doc.begin_diag()
        win._begin_progress()
        win._on_diag_progress(0.5, "Holes")
        self.assertIn("Analyzing model", win.busy_label.text())
        self.assertIn("Holes", win.busy_label.text())
        self.assertEqual(win.sb_mode.text(), "Analyzing model — Holes…")
        self.assertEqual(win.busy_bar.value(), 50)
        win.doc.finish_diag(token)

        def work():
            time.sleep(0.4)
            return 1

        win._banner_timer.stop()
        win._hide_banner_summary()
        win._run_bg(work, None, "Removing loose parts")
        self.pump(0.05)
        self.assertEqual(win.busy_bar.minimum(), 0)
        self.assertEqual(win.busy_bar.maximum(), 0)
        self.assertIn("Removing loose parts", win.busy_label.text())
        self.assertTrue(self.wait_idle())
        self.assertEqual(win.busy_label.text(), "Removing loose parts — finished")
        self.assertIn("Removing loose parts…", win.report.toPlainText())

    def test_progress_banner_shows_cancel_and_error_results(self):
        win = self.win
        win._banner_timer.stop()
        win._hide_banner_summary()

        def slow():
            time.sleep(1.0)
            return 1

        win._run_bg(slow, None, "Smoothing model")
        self.pump(0.05)
        win._cancel_task()
        self.assertIn("Stopping", win.busy_label.text())
        self.assertFalse(win.cancel_task_btn.isEnabled())
        self.assertTrue(self.wait_idle())
        self.assertEqual(win.busy_label.text(), "Cancelled")
        self.assertFalse(win.busy_frame.isHidden())
        self.assertIn("Cancelled — late result discarded", win.report.toPlainText())

        def boom():
            raise RuntimeError("kaboom")

        saved = QMessageBox.warning
        warned = []
        QMessageBox.warning = staticmethod(lambda *a, **k: warned.append(a))
        try:
            win._run_bg(boom, None, "Removing spikes")
            self.assertTrue(self.wait_idle())
        finally:
            QMessageBox.warning = saved
        self.assertEqual(len(warned), 1)
        self.assertEqual(win.busy_label.text(), "Error: kaboom")
        self.assertFalse(win.busy_frame.isHidden())
        self.assertIn("Error: kaboom", win.report.toPlainText())

    def test_history_arrows_are_round_icon_buttons(self):
        win = self.win
        self.assertEqual(ui_theme.ARROW_SIZE, 36)
        self.assertEqual(ui_theme.ARROW_RADIUS, 18)
        for btn, name in ((win.undo_btn, "Back"), (win.redo_btn, "Forward")):
            self.assertEqual(btn.size(), QSize(36, 36))
            self.assertEqual(btn.minimumSize(), QSize(36, 36))
            self.assertEqual(btn.maximumSize(), QSize(36, 36))
            self.assertEqual(btn.text(), "")
            self.assertFalse(btn.icon().isNull())
            self.assertEqual(btn.styleSheet(), "")
            self.assertEqual(btn.objectName(), "history_arrow")
            self.assertEqual(btn.accessibleName(), name)
        qss = win.styleSheet()
        self.assertIn("QPushButton#history_arrow", qss)
        self.assertIn("border-radius: 18px", qss)
        self.assertFalse(ui_theme.chevron_icon("back").isNull())
        self.assertFalse(ui_theme.chevron_icon("forward").isNull())

    def test_theme_styles_surfaces_once(self):
        win = self.win
        qss = win.styleSheet()
        for selector in (
            "QPushButton#repair_btn",
            "QPushButton#save_btn",
            "QFrame#topbar",
            "QFrame#busybar",
            "QFrame#aipanel",
            "QFrame#toolstrip",
            "QFrame#reportpanel",
            "QTabBar::tab",
            "QLineEdit",
            "QListWidget",
            "QProgressBar::chunk",
        ):
            self.assertIn(selector, qss)
        self.assertEqual(win.repair_btn.styleSheet(), "")
        self.assertEqual(win.repair_btn.objectName(), "repair_btn")
        self.assertEqual(win.save_btn.objectName(), "save_btn")
        for widget in (
            win.busy_frame,
            win.ai_panel,
            win.report_panel,
            win.empty_hint,
            win.inspector_tabs,
            win.recent_list,
            win.history_list,
            win.ai_conn_toggle,
            win.ai_header,
        ):
            self.assertEqual(widget.styleSheet(), "")
        self.assertTrue(win.problems_hint.property("hint"))
        self.assertTrue(win.busy_elapsed.property("hint"))
        self.assertTrue(win.measure_label.property("warn"))
        self.assertTrue(win.sb_through.property("statuswarn"))
        self.assertTrue(win.sb_view.property("statuswarn"))
        self.assertIn("#f7f9fb", qss)

    def test_old_tabs_expose_all_actions(self):
        model_labels = [
            self.win.model_action_combo.itemText(i)
            for i in range(self.win.model_action_combo.count())
        ]
        for expected in (
            "Fill Holes",
            "Close Ends",
            "Make Wall",
            "Reconstruct Surface (Poisson)",
            "Remove Loose Parts",
            "Smooth Model",
            "Simplify",
            "Move",
            "Rotate",
            "Scale",
            "Place on Ground",
            "Cut by Plane + Cap",
            "Remesh (isotropic)",
            "Fix Normals",
            "Fix with MeshFix",
            "Remove Spikes",
        ):
            self.assertIn(expected, model_labels)
        sel_labels = [
            self.win.sel_action_combo.itemText(i)
            for i in range(self.win.sel_action_combo.count())
        ]
        for expected in (
            "Fill Hole",
            "Close End",
            "Make Wall",
            "Smooth Selected",
            "Simplify Selected",
            "Remesh Selected",
            "Delete Selected Faces",
        ):
            self.assertIn(expected, sel_labels)
        self.assertEqual(
            [b.text() for b in self.win.view_buttons],
            ["Fit view", "Ortho", "Ghost", "Section", "Reset view"],
        )
        self.assertEqual(
            [b.text() for b in self.win.measure_buttons.values()],
            ["Distance", "Angle", "Diameter", "Thickness"],
        )
        self.assertEqual(self.win.brush_spin.value(), self.win.brush_px)

    def test_action_buttons_follow_preview_lock(self):
        for btn in (self.win.repair_btn, self.win.model_apply_btn):
            self.assertTrue(btn.isEnabled())
        self.stage("Repair")
        self.win._update_buttons()
        for btn in (self.win.repair_btn, self.win.model_apply_btn):
            self.assertFalse(btn.isEnabled())
        self.win._cancel_preview()
        self.assertTrue(self.wait_idle())
        for btn in (self.win.repair_btn, self.win.model_apply_btn):
            self.assertTrue(btn.isEnabled())

    def test_ai_panel_lives_in_footer_collapsed_by_default(self):
        win = self.win
        self.assertIs(win.ai_panel.parentWidget(), win.centralWidget())
        self.assertFalse(win.view_area.isAncestorOf(win.ai_panel))
        self.assertFalse(win.ai_header.isChecked())
        self.assertTrue(win.ai_content.isHidden())
        self.assertFalse(win.ai_panel.isHidden())
        self.assertFalse(hasattr(win, "_position_ai_overlay"))
        win.inspector_btn.setChecked(False)
        self.pump(0.1)
        plot_before = win.plotter.geometry()
        win.ai_header.setChecked(True)
        self.pump(0.1)
        self.assertFalse(win.ai_content.isHidden())
        plot_after = win.plotter.geometry()
        self.assertLess(plot_after.height(), plot_before.height())
        self.assertLessEqual(
            win.ai_panel.mapTo(win, QPoint(0, 0)).y(),
            win.plotter.mapTo(win, QPoint(0, plot_after.height())).y(),
        )
        win.ai_header.setChecked(False)
        self.pump(0.1)
        self.assertTrue(win.ai_content.isHidden())
        self.assertEqual(win.plotter.geometry(), plot_before)
        win.inspector_btn.setChecked(True)
        self.pump(0.1)

    def test_tool_buttons_mirror_active_tool(self):
        self.win.set_tool("brush")
        self.assertTrue(self.win.tool_buttons["brush"].isChecked())
        self.win.set_tool("measure_distance")
        self.assertTrue(self.win.measure_buttons["measure_distance"].isChecked())
        self.assertFalse(self.win.tool_buttons["brush"].isChecked())
        self.win.set_tool("orbit")
        self.assertFalse(self.win.measure_buttons["measure_distance"].isChecked())

    def test_select_and_model_tabs_keep_both_scopes(self):
        self.assertFalse(self.win.sel_actions_group.isHidden())
        self.assertFalse(self.win.model_group.isHidden())
        self.assertTrue(self.win.sel_actions_body.isHidden())
        self.assertIn("(whole model)", self.win.model_apply_btn.text())
        mask = np.zeros(len(self.win.mesh.faces), dtype=bool)
        mask[:10] = True
        self.win._apply_selection_mask(mask)
        self.pump(0.05)
        self.assertFalse(self.win.sel_actions_body.isHidden())
        self.assertIn("(selection)", self.win.sel_apply_btn.text())
    def test_context_menu_lists_scope_actions(self):
        menu = self.win._context_menu()
        texts = [a.text() for a in menu.actions() if a.text()]
        self.assertIn("Auto Repair", texts)
        self.assertIn("MeshFix", texts)
        self.assertIn("Reconstruct Surface (Poisson)", texts)
        self.assertNotIn("Fill Hole", texts)
        mask = np.zeros(len(self.win.mesh.faces), dtype=bool)
        mask[:10] = True
        self.win._apply_selection_mask(mask)
        self.pump(0.05)
        with mock.patch.object(self.win, "sel_fill") as fill:
            menu = self.win._context_menu()
            actions = {a.text(): a for a in menu.actions() if a.text()}
            self.assertIn("Selection: 10 faces", actions)
            self.assertFalse(actions["Selection: 10 faces"].isEnabled())
            self.assertIn("Fill Hole", actions)
            self.assertIn("Simplify Selected", actions)
            self.assertIn("Remesh Selected", actions)
            self.assertTrue(actions["Fill Hole"].isEnabled())
            actions["Fill Hole"].trigger()
            fill.assert_called_once()

    def test_right_click_opens_menu_only_without_drag(self):
        def mouse(kind, x, y):
            return QMouseEvent(
                kind,
                QPointF(x, y),
                QPointF(x, y),
                Qt.MouseButton.RightButton,
                Qt.MouseButton.RightButton,
                Qt.KeyboardModifier.NoModifier,
            )

        with mock.patch.object(self.win, "_show_context_menu") as menu:
            self.win.set_tool("orbit")
            self.win._selection_event(
                mouse(QEvent.Type.MouseButtonPress, 40, 40)
            )
            self.win._selection_event(
                mouse(QEvent.Type.MouseButtonRelease, 40, 40)
            )
            menu.assert_called_once()
            menu.reset_mock()
            self.win.set_tool("brush")
            self.win._selection_event(
                mouse(QEvent.Type.MouseButtonPress, 40, 40)
            )
            self.assertTrue(self.win._orbiting)
            self.win._selection_event(
                mouse(QEvent.Type.MouseButtonRelease, 90, 40)
            )
            self.assertFalse(self.win._orbiting)
            menu.assert_not_called()
    def test_brush_size_and_fit_shortcuts(self):
        self.assertEqual(self.win.brush_spin.value(), self.win.brush_px)
        self.win.brush_spin.setValue(40)
        self.assertEqual(self.win.brush_px, 40)
        self.win._step_brush(4)
        self.assertEqual(self.win.brush_px, 44)
        self.win._step_brush(-1000)
        self.assertEqual(self.win.brush_px, 4)
        cam = self.win.plotter.renderer.GetActiveCamera()
        self.win._fit_view(False)
        whole = tuple(cam.GetPosition())
        mask = np.zeros(len(self.win.mesh.faces), dtype=bool)
        mask[:8] = True
        self.win._apply_selection_mask(mask)
        self.pump(0.05)
        self.win._fit_view(True)
        self.assertNotEqual(tuple(cam.GetPosition()), whole)

    def test_accessibility_numeric_fields_and_help(self):
        win = self.win
        win.set_tool("brush")
        spin = win.hole_size_spin
        self.assertEqual(spin.value(), 3.0)
        spin.setFocus()
        self.pump(0.05)
        edit = spin.lineEdit()
        edit.selectAll()
        QTest.keyClicks(edit, "9.5")
        self.pump(0.05)
        self.assertEqual(spin.value(), 9.5)
        QTest.keyClick(edit, Qt.Key.Key_Escape)
        self.pump(0.05)
        self.assertEqual(spin.value(), 3.0)
        self.assertEqual(win.tool, "brush")
        edit.selectAll()
        QTest.keyClicks(edit, "1,5")
        self.pump(0.05)
        QTest.keyClick(edit, Qt.Key.Key_Return)
        self.pump(0.05)
        self.assertEqual(spin.value(), 1.5)
        self.assertEqual(win.tool, "brush")
        self.assertEqual(win.doc.version, 0)
        self.assertIsNone(win.doc.preview)
        win.ai_enabled_check.setChecked(True)
        self.pump(0.05)
        win.ai_input.setFocus()
        self.pump(0.05)
        QTest.keyClicks(win.ai_input, "BRHP 2.5")
        self.pump(0.05)
        self.assertEqual(win.tool, "brush")
        self.assertEqual(win.ai_input.text(), "BRHP 2.5")
        keys = {sc.key().toString() for sc in win._shortcuts}
        for seq in ("F1", "Ctrl+O", "Ctrl+Return", "Esc", "Ctrl+Shift+Z"):
            self.assertIn(seq, keys)
        with mock.patch.object(QMessageBox, "exec", return_value=0) as shown:
            win._show_help()
        self.assertEqual(shown.call_count, 1)

    def test_shift_right_drag_pans_without_opening_menu(self):
        def mouse(kind, x, y, mods=Qt.KeyboardModifier.NoModifier):
            return QMouseEvent(
                kind,
                QPointF(x, y),
                QPointF(x, y),
                Qt.MouseButton.RightButton,
                Qt.MouseButton.RightButton,
                mods,
            )

        self.win.set_tool("brush")
        cam = self.win.plotter.renderer.GetActiveCamera()
        before = tuple(cam.GetPosition())
        with mock.patch.object(self.win, "_show_context_menu") as menu:
            self.win._selection_event(
                mouse(
                    QEvent.Type.MouseButtonPress,
                    60,
                    60,
                    Qt.KeyboardModifier.ShiftModifier,
                )
            )
            self.assertTrue(self.win._panning)
            self.assertFalse(self.win._orbiting)
            self.win._selection_event(mouse(QEvent.Type.MouseMove, 100, 80))
            self.assertNotEqual(tuple(cam.GetPosition()), before)
            self.win._selection_event(
                mouse(
                    QEvent.Type.MouseButtonRelease,
                    100,
                    80,
                    Qt.KeyboardModifier.ShiftModifier,
                )
            )
            self.assertFalse(self.win._panning)
            menu.assert_not_called()
    def test_through_mode_indicator_and_brush_cursor(self):
        self.win.front_only_check.setChecked(True)
        self.assertTrue(self.win.sb_through.isHidden())
        self.win.front_only_check.setChecked(False)
        self.assertFalse(self.win.sb_through.isHidden())
        self.win.front_only_check.setChecked(True)
        self.assertTrue(self.win.sb_through.isHidden())
        self.win.set_tool("brush")
        self.assertEqual(
            self.win.plotter.cursor().shape(), Qt.CursorShape.BitmapCursor
        )
        self.win.brush_spin.setValue(64)
        self.win.set_tool("orbit")
        self.assertEqual(
            self.win.plotter.cursor().shape(), Qt.CursorShape.ArrowCursor
        )

    def test_wheel_zooms_toward_cursor(self):
        ren = self.win.plotter.renderer
        cam = ren.GetActiveCamera()
        self.win._fit_view(False)
        focal0 = np.array(cam.GetFocalPoint())
        pos0 = np.array(cam.GetPosition())
        dist0 = float(np.linalg.norm(pos0 - focal0))
        with (
            mock.patch.object(ren, "GetSize", return_value=(800, 600)),
            mock.patch.object(self.win.plotter, "devicePixelRatioF", return_value=1.0),
            mock.patch.object(self.win.plotter, "render"),
        ):
            self.assertTrue(self.win._zoom_to_cursor(QPointF(400, 300), 120))
            dist1 = float(
                np.linalg.norm(
                    np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())
                )
            )
            self.assertAlmostEqual(dist1, dist0 / 1.12, places=4)
            self.assertTrue(np.allclose(cam.GetFocalPoint(), focal0, atol=1e-6))
            self.assertTrue(self.win._zoom_to_cursor(QPointF(650, 300), 120))
            focal2 = np.array(cam.GetFocalPoint())
            self.assertFalse(np.allclose(focal2, focal0, atol=1e-6))
            self.assertTrue(self.win._zoom_to_cursor(QPointF(650, 300), -240))
            dist3 = float(
                np.linalg.norm(
                    np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())
                )
            )
            self.assertGreater(dist3, dist1)
    def test_local_actions_preview_and_empty_mask_blocks(self):
        win = self.win
        base = sphere(3)
        centers = base.vertices[base.faces].mean(axis=1)
        opened = core.delete_faces(base, centers[:, 2] > 0.8)
        self.load(opened)
        mesh = win.mesh
        f = mesh.faces
        edges = np.sort(
            np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1
        )
        uniq, counts = np.unique(edges, axis=0, return_counts=True)
        boundary_verts = np.unique(uniq[counts == 1])
        rim = np.isin(f, boundary_verts).any(axis=1)
        self.assertTrue(rim.any())
        side = np.zeros(len(f), dtype=bool)
        side[:40] = True
        for name, mask in (
            ("sel_fill", rim),
            ("sel_close_end", rim),
            ("sel_make_wall", side),
            ("sel_smooth", side),
            ("sel_delete", side),
        ):
            win._apply_selection_mask(mask)
            self.pump(0.05)
            getattr(win, name)()
            self.assertTrue(self.wait_idle())
            self.assertIsNotNone(win.doc.preview, name)
            win._cancel_preview()
            self.assertTrue(self.wait_idle())
        for name in (
            "sel_fill",
            "sel_close_end",
            "sel_make_wall",
            "sel_smooth",
            "sel_delete",
        ):
            win.sel_clear()
            self.pump(0.05)
            version = win.doc.version
            getattr(win, name)()
            self.pump(0.05)
            self.assertIsNone(win.doc.preview, name)
            self.assertEqual(win.doc.version, version, name)

    def test_reset_is_history_step_and_patch_params_independent(self):
        win = self.win
        self.load(sphere(3))
        original = win.mesh.vertices.copy()
        win.smooth_combo.setCurrentIndex(2)
        win.do_smooth()
        self.assertTrue(self.wait_idle())
        win._accept_preview()
        self.assertTrue(self.wait_idle())
        self.assertEqual(win.doc.version, 1)
        win.reset()
        self.assertEqual(win.doc.version, 2)
        self.assertEqual(win.doc.state_label, "Reset")
        win.undo()
        self.assertEqual(win.doc.version, 1)
        self.assertEqual(win.doc.state_label, "Smooth")
        win.redo()
        self.assertEqual(win.doc.version, 2)
        self.assertEqual(win.doc.state_label, "Reset")
        np.testing.assert_allclose(win.mesh.vertices, original, atol=1e-9)
        win.fill_all_max_spin.setValue(12.0)
        win.hole_size_spin.setValue(3.0)
        self.assertEqual(win.fill_all_max_spin.value(), 12.0)
        self.assertEqual(win.hole_size_spin.value(), 3.0)
        win.fill_all_fair_check.setChecked(True)
        self.assertFalse(win.fair_check.isChecked())
        win.hole_size_spin.setValue(7.0)
        self.assertEqual(win.fill_all_max_spin.value(), 12.0)

    def test_local_simplify_and_remesh_selected(self):
        self.load(sphere(3))
        mesh = self.win.mesh
        mask = np.zeros(len(mesh.faces), dtype=bool)
        mask[: len(mask) // 2] = True
        self.win._apply_selection_mask(mask)
        self.pump(0.05)
        before = len(mesh.faces)
        self.win.decimate_spin.setValue(1000)
        self.win.sel_simplify()
        self.assertTrue(self.wait_idle())
        self.assertLess(len(self.win.mesh.faces), before)
        self.win._accept_preview()
        self.assertTrue(self.wait_idle())
        mesh = self.win.mesh
        mask = np.zeros(len(mesh.faces), dtype=bool)
        mask[: len(mask) // 2] = True
        self.win._apply_selection_mask(mask)
        self.pump(0.05)
        before = len(mesh.faces)
        self.win.remesh_spin.setValue(0.05)
        self.win.sel_remesh()
        self.assertTrue(self.wait_idle())
        self.assertNotEqual(len(self.win.mesh.faces), before)
        self.win._accept_preview()
        self.assertTrue(self.wait_idle())
        self.assertFalse(self.win.selected.any())

    def test_preview_deviation_map_colors_after_view(self):
        self.load(sphere(3))
        mesh = self.win.mesh
        grown = core.Mesh(mesh.vertices * 1.05, mesh.faces.copy())
        self.win._stage_result(grown, "Test edit")
        self.assertTrue(self.wait_idle())
        self.assertTrue(self.win.deviation_btn.isEnabled())
        self.assertFalse(self.win.deviation_btn.isChecked())
        self.win.deviation_btn.setChecked(True)
        self.pump(0.05)
        scalars = self.win._deviation_scalars
        self.assertIsNotNone(scalars)
        self.assertEqual(len(scalars), len(mesh.vertices))
        self.assertGreater(float(np.mean(scalars)), 0.03)
        self.assertIn("deviation to before", self.win.preview_label.text())
        self.assertIn("mm", self.win.preview_label.text())
        self.assertIn("Deviation, mm", self.win.plotter.scalar_bars)
        self.win.preview_before_btn.setChecked(True)
        self.pump(0.05)
        self.assertNotIn("deviation to before", self.win.preview_label.text())
        self.win.preview_after_btn.setChecked(True)
        self.pump(0.05)
        self.assertIn("deviation to before", self.win.preview_label.text())
        self.win._cancel_preview()
        self.assertTrue(self.wait_idle())
        self.assertFalse(self.win.deviation_btn.isChecked())
        self.assertIsNone(self.win._deviation_scalars)
        self.assertFalse(self.win.deviation_btn.isEnabled())
        self.assertEqual(len(self.win.plotter.scalar_bars), 0)

    def test_cancel_preview_reuses_cached_diagnosis(self):
        calls = []
        real = core.diagnose

        def counted(mesh, progress=None):
            calls.append(len(mesh.faces))
            return real(mesh, progress=progress)

        with mock.patch.object(core, "diagnose", side_effect=counted):
            self.load(sphere(3))
            self.assertEqual(len(calls), 1)
            threads_before = len(self.win.findChildren(QThread))
            mesh = self.win.mesh
            grown = core.Mesh(mesh.vertices * 1.05, mesh.faces.copy())
            self.win._stage_result(grown, "Test edit")
            self.assertTrue(self.wait_idle())
            self.assertEqual(len(calls), 2)
            self.win._cancel_preview()
            self.assertTrue(self.wait_idle())
            self.assertEqual(len(calls), 2)
            self.assertIsNotNone(self.win._diag)
            self.assertFalse(self.win._analyzing)
            self.assertEqual(self.win._diag_workers, [])
            self.assertEqual(len(self.win.findChildren(QThread)), threads_before)

    def test_preview_deviation_reports_unmeasured(self):
        self.load(sphere(2))
        mesh = self.win.mesh
        grown = core.Mesh(mesh.vertices * 1.05, mesh.faces.copy())
        self.win._stage_result(grown, "Test edit")
        self.assertTrue(self.wait_idle())
        with mock.patch.object(
            core, "surface_deviation", side_effect=RuntimeError("boom")
        ):
            self.win.deviation_btn.setChecked(True)
            self.pump(0.05)
        self.assertIsNone(self.win._deviation_scalars)
        self.assertIn("Deviation not measured", self.win.preview_label.text())
        self.assertEqual(len(self.win.plotter.scalar_bars), 0)

    def select_problem(self, key):
        tree = self.win.problems_tree
        for i in range(tree.topLevelItemCount()):
            top = tree.topLevelItem(i)
            for j in range(top.childCount()):
                child = top.child(j)
                if child.data(0, Qt.ItemDataRole.UserRole) == key:
                    tree.setCurrentItem(child)
                    self.pump(0.05)
                    return child
        return None

    def test_problem_list_groups_highlight_show_select(self):
        mesh, _ = plate_with_ragged_hole()
        self.load(mesh)
        fix = [
            p
            for p in self.win._problems
            if p.group == "fix" and p.kind == "hole"
        ]
        self.assertTrue(fix)
        self.assertIn("Can fix", self.win.problems_summary.text())
        self.assertIn("Next:", self.win.problems_summary.text())
        child = self.select_problem(fix[0].key)
        self.assertIsNotNone(child)
        self.assertIn("problem", self.win.plotter.actors)
        self.assertTrue(self.win.problem_show_btn.isEnabled())
        self.assertTrue(self.win.problem_select_btn.isEnabled())
        self.assertTrue(self.win.problem_back_btn.isHidden())
        self.win._problem_show()
        self.assertFalse(self.win.problem_back_btn.isHidden())
        self.win._problem_back()
        self.assertTrue(self.win.problem_back_btn.isHidden())
        self.win._problem_select()
        self.assertIsNotNone(self.win.selected)
        self.assertEqual(int(self.win.selected.sum()), len(fix[0].faces))

    def test_auto_repair_expectations_and_remaining_summary(self):
        mesh = pipe_wall_hole()
        self.load(mesh)
        self.win.hole_size_spin.setValue(25.0)
        expect = self.win.repair_expect.text()
        self.assertIn("Expected:", expect)
        self.assertIn("fill 1 hole", expect)
        self.assertIn("keep 2 opening(s)", expect)
        self.win.do_repair()
        self.assertTrue(self.wait_idle())
        preview = self.win.doc.preview
        self.assertIsNotNone(preview)
        self.assertTrue(self.win._last_repair_summary.startswith("Stages:"))
        self.assertIn("Remaining:", preview.summary)
        self.assertIn("2 kept", preview.summary)

    def test_decide_contour_can_be_filled_or_kept(self):
        mesh, _ = cup_with_ragged_recess()
        self.load(mesh)
        decide = [
            p
            for p in self.win._problems
            if p.group == "decide" and p.kind == "hole"
        ]
        self.assertTrue(decide)
        self.select_problem(decide[0].key)
        self.assertFalse(self.win.problem_fill_btn.isHidden())
        self.assertTrue(self.win.problem_fill_btn.isEnabled())
        self.win._problem_fill()
        self.assertTrue(self.wait_idle())
        self.assertIsNotNone(self.win.doc.preview)
        preview = self.win.doc.preview
        loops = core.real_loops(preview.mesh.faces, len(preview.mesh.vertices))
        self.assertLess(len(loops), len(core.real_loops(mesh.faces, len(mesh.vertices))))
        self.win._cancel_preview()
        self.assertTrue(self.wait_idle())
        self.select_problem(decide[0].key)
        self.win._problem_toggle_protect()
        self.pump(0.05)
        self.assertEqual(len(self.win._protected), 1)
        self.assertEqual(self.win._find_problem(decide[0].key).group, "keep")
        self.assertTrue(self.win.problem_fill_btn.isHidden())
        self.assertEqual(self.win.problem_protect_btn.text(), "Allow fixing")
        with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            self.win._problem_toggle_protect()
        self.pump(0.05)
        self.assertEqual(len(self.win._protected), 0)

    def test_protected_contour_kept_by_auto_repair(self):
        mesh = pipe_wall_hole()
        self.load(mesh)
        fix = [
            p
            for p in self.win._problems
            if p.group == "fix" and p.kind == "hole"
        ]
        keep = [p for p in self.win._problems if p.group == "keep"]
        self.assertEqual(len(fix), 1)
        self.assertEqual(len(keep), 2)
        self.select_problem(fix[0].key)
        self.win._problem_toggle_protect()
        self.pump(0.05)
        self.assertIn("Protected contours: 1", self.win.protection_label.text())
        self.assertEqual(self.win._find_problem(fix[0].key).group, "keep")
        self.win.do_repair()
        self.assertTrue(self.wait_idle())
        preview = self.win.doc.preview
        self.assertIsNotNone(preview)
        loops = core.real_loops(preview.mesh.faces, len(preview.mesh.vertices))
        self.assertEqual(len(loops), 3)
        self.win._cancel_preview()
        self.assertTrue(self.wait_idle())
        self.assertEqual(len(self.win._protected), 1)

    def test_stale_protection_requires_recheck_before_auto_repair(self):
        mesh, _ = plate_with_ragged_hole()
        self.load(mesh)
        fix = [
            p
            for p in self.win._problems
            if p.group == "fix" and p.kind == "hole"
        ]
        self.select_problem(fix[0].key)
        self.win._problem_toggle_protect()
        self.pump(0.05)
        self.win.doc.apply_change(sphere(2), "Other")
        self.win._refresh_after_change()
        self.assertTrue(self.wait_idle())
        self.assertIn("re-check", self.win.protection_label.text())
        self.assertFalse(self.win.recheck_protect_btn.isHidden())
        with mock.patch.object(QMessageBox, "information") as info:
            self.win.do_repair()
            self.assertTrue(self.wait_idle())
        self.assertTrue(info.called)
        self.assertIsNone(self.win.doc.preview)
        self.win._recheck_protection()
        self.pump(0.05)
        self.assertEqual(len(self.win._protected), 0)
        self.assertTrue(self.win.recheck_protect_btn.isHidden())
        self.assertEqual(self.win.protection_label.text(), "Protected contours: none")

    def test_orthographic_projection_is_view_only(self):
        win = self.win
        cam = win.plotter.renderer.GetActiveCamera()
        self.assertFalse(cam.GetParallelProjection())
        faces = win.mesh.faces.copy()
        win.ortho_btn.setChecked(True)
        self.pump(0.05)
        self.assertTrue(cam.GetParallelProjection())
        self.assertGreater(cam.GetParallelScale(), 0.0)
        self.assertIn("Ortho", win.sb_view.text())
        win.ortho_btn.setChecked(False)
        self.pump(0.05)
        self.assertFalse(cam.GetParallelProjection())
        self.assertEqual(win.sb_view.text(), "")
        np.testing.assert_array_equal(win.mesh.faces, faces)

    def test_section_view_clips_display_only_and_shows_full(self):
        win = self.win
        win.section_btn.setChecked(True)
        self.pump(0.05)
        self.assertTrue(win.section_btn.isChecked())
        self.assertIn("Section view", win.sb_view.text())
        self.assertIn("X =", win.sb_view.text())
        self.assertTrue(win.section_pos_spin.isEnabled())
        mapper = win.plotter.actors["mesh"].GetMapper()
        self.assertEqual(clip_count(mapper), 1)
        win.section_axis_combo.setCurrentIndex(2)
        self.pump(0.05)
        self.assertIn("Z =", win.sb_view.text())
        pos = win.section_pos_spin.value()
        win._flip_section()
        normal = win._section_plane.GetNormal()
        self.assertAlmostEqual(normal[2], -1.0)
        self.assertAlmostEqual(win._section_plane.GetOrigin()[2], pos, places=4)
        faces = win.mesh.faces.copy()
        verts = win.mesh.vertices.copy()
        win.show_full_model()
        self.pump(0.05)
        self.assertFalse(win.section_btn.isChecked())
        self.assertEqual(win.sb_view.text(), "")
        mapper = win.plotter.actors["mesh"].GetMapper()
        self.assertEqual(clip_count(mapper), 0)
        self.assertFalse(win.section_pos_spin.isEnabled())
        np.testing.assert_array_equal(win.mesh.faces, faces)
        np.testing.assert_array_equal(win.mesh.vertices, verts)
        win.section_btn.setChecked(True)
        self.pump(0.05)
        win._refresh_after_change()
        self.pump(0.05)
        mapper = win.plotter.actors["mesh"].GetMapper()
        self.assertEqual(clip_count(mapper), 1)

    def test_ghost_translucency_is_view_only(self):
        win = self.win
        self.assertEqual(win.plotter.actors["mesh"].prop.opacity, 1.0)
        win.ghost_btn.setChecked(True)
        self.pump(0.05)
        self.assertAlmostEqual(win.plotter.actors["mesh"].prop.opacity, 0.45, places=2)
        win.edges_check.setChecked(True)
        self.pump(0.05)
        self.assertAlmostEqual(win.plotter.actors["mesh"].prop.opacity, 0.45, places=2)
        win.ghost_btn.setChecked(False)
        self.pump(0.05)
        self.assertEqual(win.plotter.actors["mesh"].prop.opacity, 1.0)

    def test_measure_distance_angle_and_diameter(self):
        win = self.win
        pts = [
            np.array([0.0, 0.0, 0.0]),
            np.array([3.0, 0.0, 0.0]),
            np.array([3.0, 4.0, 0.0]),
        ]
        picks = iter([(0, pts[0]), (0, pts[1]), (0, pts[2])])
        with mock.patch.object(win, "_pick", side_effect=lambda x, y: next(picks)):
            win.measure_buttons["measure_distance"].click()
            self.assertEqual(win.tool, "measure_distance")
            win._selection_press(10, 10)
            self.assertEqual(win.measure_label.text(), "1/2 points")
            win._selection_press(20, 10)
        self.assertEqual(win.measure_label.text(), "Distance: 3.000 mm")
        self.assertIn("measure_pts", win.plotter.actors)
        self.assertIn("measure_line", win.plotter.actors)
        self.assertIsNotNone(win._measure_text_actor)
        picks = iter([(0, pts[0]), (0, pts[1]), (0, pts[2])])
        with mock.patch.object(win, "_pick", side_effect=lambda x, y: next(picks)):
            win.set_tool("measure_angle")
            for _ in range(3):
                win._selection_press(10, 10)
        self.assertEqual(win.measure_label.text(), "Angle: 90.0°")
        picks = iter([(0, pts[0]), (0, pts[1]), (0, pts[2])])
        with mock.patch.object(win, "_pick", side_effect=lambda x, y: next(picks)):
            win.set_tool("measure_diameter")
            for _ in range(3):
                win._selection_press(10, 10)
        self.assertEqual(win.measure_label.text(), "Diameter: 5.000 mm")
        win.clear_measurements()
        self.assertNotIn("measure_pts", win.plotter.actors)
        self.assertIsNone(win._measure_text_actor)
        self.assertEqual(win.measure_label.text(), "")
        with mock.patch.object(win, "_pick", return_value=(None, None)):
            win.set_tool("measure_distance")
            win._selection_press(10, 10)
        self.assertEqual(win.measure_label.text(), "No surface under the cursor")
        picks = iter([(0, pts[0]), (0, pts[1])])
        with mock.patch.object(win, "_pick", side_effect=lambda x, y: next(picks)):
            win.set_tool("measure_distance")
            win._selection_press(10, 10)
            win._selection_press(20, 10)
        self.assertIn("measure_pts", win.plotter.actors)
        self.load(sphere(2))
        self.assertNotIn("measure_pts", win.plotter.actors)
        self.assertIsNone(win._measure_text_actor)
        self.assertEqual(win.measure_label.text(), "")

    def test_measure_thickness_uses_inward_ray(self):
        win = self.win
        mesh = win.mesh
        v = mesh.vertices
        f = mesh.faces
        centers = v[f].mean(axis=1)
        cell = int(np.argmax(centers[:, 2]))
        tri = v[f[cell]]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        normal = normal / float(np.linalg.norm(normal))
        if float(np.dot(normal, centers[cell])) < 0:
            normal = -normal
        pos = centers[cell]
        expected = core.ray_exit_distance(mesh, pos, -normal)
        self.assertIsNotNone(expected)
        with mock.patch.object(win, "_pick", return_value=(cell, pos)):
            win.set_tool("measure_thickness")
            win._selection_press(10, 10)
        self.assertIn("Thickness ≈", win.measure_label.text())
        self.assertIn("approximate", win.measure_label.text())
        self.assertIn(f"{expected:.3f}", win.measure_label.text())

    def test_transform_commands_preview_and_apply(self):
        win = self.win
        start = win.mesh.vertices.mean(axis=0).copy()
        win.move_x_spin.setValue(2.0)
        win.do_move()
        self.assertTrue(self.wait_idle())
        self.assertIsNotNone(win.doc.preview)
        moved = win.doc.preview.mesh.vertices.mean(axis=0)
        np.testing.assert_allclose(moved - start, [2.0, 0.0, 0.0], atol=1e-6)
        win._cancel_preview()
        self.assertIsNone(win.doc.preview)
        np.testing.assert_allclose(win.mesh.vertices.mean(axis=0), start, atol=1e-6)
        win.rot_z_spin.setValue(90.0)
        win.do_rotate()
        self.assertTrue(self.wait_idle())
        self.assertIsNotNone(win.doc.preview)
        win._accept_preview()
        self.assertIsNone(win.doc.preview)
        self.assertAlmostEqual(float(win.mesh.vertices[:, 0].max()), 1.0, places=5)
        win.scale_spin.setValue(200.0)
        win.do_scale()
        self.assertTrue(self.wait_idle())
        self.assertIsNotNone(win.doc.preview)
        self.assertAlmostEqual(
            float(win.doc.preview.mesh.vertices[:, 0].max()), 2.0, places=5
        )
        labels = [
            win.model_action_combo.itemText(i)
            for i in range(win.model_action_combo.count())
        ]
        for name in ("Move", "Rotate", "Scale", "Place on Ground"):
            self.assertIn(name, labels)

    def test_escape_rolls_back_gesture_before_exiting_tool(self):
        self.win.set_tool("rect")
        mask = np.zeros(len(self.win.mesh.faces), dtype=bool)
        mask[:5] = True
        self.win._apply_selection_mask(mask)
        before = self.win.selected.copy()
        self.assertTrue(
            self.win._selection_press(10, 10, Qt.KeyboardModifier.NoModifier)
        )
        self.win._escape()
        self.assertEqual(self.win.tool, "rect")
        self.assertTrue(np.array_equal(self.win.selected, before))
        self.win._escape()
        self.assertEqual(self.win.tool, "orbit")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor
from scipy.spatial import cKDTree
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import vtkCellPicker

from . import core

MODEL_FILTER = "3D модели (*.stl *.obj *.ply *.3mf);;Все файлы (*)"
MODEL_SUFFIXES = {".stl", ".obj", ".ply", ".3mf"}
SMOOTH_PRESETS = [("Слабое (5)", 5), ("Среднее (10)", 10), ("Сильное (20)", 20)]
MESH_COLOR = "#c8d3dc"
SELECTION_COLOR = "#ff7043"


class Worker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self):
        try:
            result = self._fn()
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.done.emit(result)


class SelectionStyle(vtkInteractorStyleTrackballCamera):
    def __init__(self, on_down, on_move, on_up):
        super().__init__()
        self._on_down = on_down
        self._on_move = on_move
        self._on_up = on_up
        self._active = False
        self._dragging = False

    def set_active(self, active: bool):
        self._active = active

    def OnLeftButtonDown(self):
        if self._active:
            self._dragging = True
            self._on_down()
        else:
            super().OnLeftButtonDown()

    def OnLeftButtonUp(self):
        if self._active:
            self._dragging = False
            self._on_up()
        else:
            super().OnLeftButtonUp()

    def OnMouseMove(self):
        if self._active and self._dragging:
            self._on_move()
        else:
            super().OnMouseMove()

    def OnRightButtonDown(self):
        if self._active:
            self._active = False
            super().OnLeftButtonDown()
            self._active = True
        else:
            super().OnRightButtonDown()

    def OnRightButtonUp(self):
        if self._active:
            self._active = False
            super().OnLeftButtonUp()
            self._active = True
        else:
            super().OnRightButtonUp()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("meshfix — починка мешей для 3D-печати")
        self.resize(1440, 900)
        self.setAcceptDrops(True)

        self.mesh: core.Mesh | None = None
        self.original: core.Mesh | None = None
        self.undo_stack: list[core.Mesh] = []
        self.redo_stack: list[core.Mesh] = []
        self.selected: np.ndarray | None = None
        self.tool = "orbit"
        self.brush_px = 28
        self._centers: np.ndarray | None = None
        self._tree: cKDTree | None = None
        self._picking = False
        self._rect_start: tuple[float, float] | None = None
        self._worker: Worker | None = None
        self._busy = False
        self._mesh_actor = None

        self._build_ui()
        self._build_plotter()
        self._update_buttons()

    def _build_ui(self):
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        panel = QWidget()
        panel.setFixedWidth(390)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("meshfix")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        subtitle = QLabel("Починка мешей после 3D-скана")
        subtitle.setStyleSheet("color: #666;")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        self.open_btn = QPushButton("Открыть модель…")
        self.open_btn.clicked.connect(self.open_dialog)
        layout.addWidget(self.open_btn)
        hint = QLabel("или перетащите файл STL / OBJ / PLY в окно")
        hint.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(hint)

        self.file_label = QLabel("Модель не загружена")
        self.file_label.setWordWrap(True)
        layout.addWidget(self.file_label)

        self.repair_btn = QPushButton("ПОЧИНИТЬ")
        self.repair_btn.setMinimumHeight(48)
        self.repair_btn.setStyleSheet(
            "QPushButton { background: #2e7d32; color: white; font-size: 16px;"
            " font-weight: 700; border-radius: 6px; }"
            "QPushButton:hover { background: #388e3c; }"
            "QPushButton:disabled { background: #9e9e9e; }"
        )
        self.repair_btn.clicked.connect(self.do_repair)
        layout.addWidget(self.repair_btn)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.RichText)
        self.status_label.setFrameShape(QFrame.StyledPanel)
        self.status_label.setStyleSheet(
            "padding: 8px; background: #f7f9fb; color: #1f2933; border-radius: 4px;"
        )
        layout.addWidget(self.status_label)

        sel_group = QGroupBox("Выделение области")
        sel_layout = QVBoxLayout(sel_group)
        tools_row = QHBoxLayout()
        self.tool_buttons: dict[str, QPushButton] = {}
        for key, text in (("brush", "Кисть"), ("rect", "Рамка"), ("hole", "Дыра")):
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.clicked.connect(
                lambda checked, k=key: self.set_tool(k if checked else "orbit")
            )
            tools_row.addWidget(btn)
            self.tool_buttons[key] = btn
        sel_layout.addLayout(tools_row)

        self.sel_info = QLabel("Ничего не выделено")
        self.sel_info.setStyleSheet("color: #aaaaaa;")
        sel_layout.addWidget(self.sel_info)

        actions_row = QHBoxLayout()
        self.fill_btn = QPushButton("Зашить дыру")
        self.fill_btn.clicked.connect(self.sel_fill)
        self.sel_smooth_btn = QPushButton("Сгладить")
        self.sel_smooth_btn.clicked.connect(self.sel_smooth)
        self.delete_btn = QPushButton("Удалить")
        self.delete_btn.clicked.connect(self.sel_delete)
        actions_row.addWidget(self.fill_btn)
        actions_row.addWidget(self.sel_smooth_btn)
        actions_row.addWidget(self.delete_btn)
        sel_layout.addLayout(actions_row)

        self.sel_poisson_btn = QPushButton("Реконструировать (Poisson)")
        self.sel_poisson_btn.setToolTip(
            "Пересобрать поверхность по точкам — закрывает большие дыры"
        )
        self.sel_poisson_btn.clicked.connect(self.do_poisson)
        sel_layout.addWidget(self.sel_poisson_btn)

        sel_tools_row = QHBoxLayout()
        self.clear_sel_btn = QPushButton("Очистить")
        self.clear_sel_btn.clicked.connect(self.sel_clear)
        self.invert_sel_btn = QPushButton("Инвертировать")
        self.invert_sel_btn.clicked.connect(self.sel_invert)
        sel_tools_row.addWidget(self.clear_sel_btn)
        sel_tools_row.addWidget(self.invert_sel_btn)
        sel_layout.addLayout(sel_tools_row)
        layout.addWidget(sel_group)

        adv = QGroupBox("Дополнительно")
        adv.setCheckable(True)
        adv.setChecked(False)
        adv_layout = QVBoxLayout(adv)
        adv_content = QWidget()
        content = QVBoxLayout(adv_content)
        content.setContentsMargins(0, 0, 0, 0)

        smooth_row = QHBoxLayout()
        smooth_row.addWidget(QLabel("Сглаживание:"))
        self.smooth_combo = QComboBox()
        for label, steps in SMOOTH_PRESETS:
            self.smooth_combo.addItem(label, steps)
        self.smooth_combo.setCurrentIndex(1)
        smooth_row.addWidget(self.smooth_combo, 1)
        self.smooth_btn = QPushButton("Применить")
        self.smooth_btn.clicked.connect(self.do_smooth)
        smooth_row.addWidget(self.smooth_btn)
        content.addLayout(smooth_row)

        dec_row = QHBoxLayout()
        dec_row.addWidget(QLabel("Упростить до:"))
        self.decimate_spin = QSpinBox()
        self.decimate_spin.setRange(1000, 5_000_000)
        self.decimate_spin.setSingleStep(10_000)
        self.decimate_spin.setValue(300_000)
        self.decimate_spin.setSuffix(" треуг.")
        self.decimate_spin.valueChanged.connect(self._update_decimate_preview)
        dec_row.addWidget(self.decimate_spin, 1)
        self.decimate_btn = QPushButton("Упростить")
        self.decimate_btn.clicked.connect(self.do_decimate)
        dec_row.addWidget(self.decimate_btn)
        content.addLayout(dec_row)

        self.decimate_preview = QLabel("")
        self.decimate_preview.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        content.addWidget(self.decimate_preview)

        self.poisson_btn = QPushButton("Реконструировать поверхность (Poisson)")
        self.poisson_btn.clicked.connect(self.do_poisson)
        content.addWidget(self.poisson_btn)

        self.place_btn = QPushButton("Поставить на стол (центр XY, низ Z=0)")
        self.place_btn.clicked.connect(self.do_place)
        content.addWidget(self.place_btn)

        self.edges_check = QCheckBox("Показать рёбра")
        self.edges_check.toggled.connect(lambda _: self.render_mesh(False))
        content.addWidget(self.edges_check)

        adv_layout.addWidget(adv_content)
        adv_content.setVisible(False)
        adv.toggled.connect(adv_content.setVisible)
        layout.addWidget(adv)

        history_row = QHBoxLayout()
        self.undo_btn = QPushButton("↶ Отменить")
        self.undo_btn.clicked.connect(self.undo)
        self.redo_btn = QPushButton("↷ Повторить")
        self.redo_btn.clicked.connect(self.redo)
        self.reset_btn = QPushButton("Сброс")
        self.reset_btn.clicked.connect(self.reset)
        history_row.addWidget(self.undo_btn)
        history_row.addWidget(self.redo_btn)
        history_row.addWidget(self.reset_btn)
        layout.addLayout(history_row)

        self.save_btn = QPushButton("Сохранить STL…")
        self.save_btn.setMinimumHeight(38)
        self.save_btn.setStyleSheet(
            "QPushButton { background: #1565c0; color: white; font-weight: 700;"
            " border-radius: 6px; }"
            "QPushButton:hover { background: #1976d2; }"
            "QPushButton:disabled { background: #9e9e9e; }"
        )
        self.save_btn.clicked.connect(self.do_save)
        layout.addWidget(self.save_btn)

        report_label = QLabel("Отчёт:")
        report_label.setStyleSheet("color: #aaaaaa;")
        layout.addWidget(report_label)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMinimumHeight(140)
        layout.addWidget(self.report, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setFixedWidth(410)
        scroll.setFrameShape(QFrame.NoFrame)
        root.addWidget(scroll)

        self.plotter = QtInteractor(self)
        root.addWidget(self.plotter, 1)
        self.setCentralWidget(central)

    def _build_plotter(self):
        self.plotter.set_background("#eef2f5")
        self.plotter.add_axes()
        self._style = SelectionStyle(
            self._selection_down, self._selection_move, self._selection_up
        )
        self.plotter.iren.interactor.SetInteractorStyle(self._style)

    def log(self, text: str):
        self.report.appendPlainText(text)

    def _set_busy(self, busy: bool):
        self._busy = busy
        self._update_buttons()

    def _update_buttons(self):
        has_mesh = self.mesh is not None
        idle = has_mesh and not self._busy
        for btn in (
            self.repair_btn,
            self.smooth_btn,
            self.decimate_btn,
            self.poisson_btn,
            self.place_btn,
            self.save_btn,
            self.reset_btn,
            self.sel_poisson_btn,
        ):
            btn.setEnabled(idle)
        for btn in self.tool_buttons.values():
            btn.setEnabled(idle)
        has_sel = idle and self.selected is not None and bool(self.selected.any())
        for btn in (
            self.fill_btn,
            self.sel_smooth_btn,
            self.delete_btn,
            self.clear_sel_btn,
            self.invert_sel_btn,
        ):
            btn.setEnabled(has_sel)
        self.undo_btn.setEnabled(idle and bool(self.undo_stack))
        self.redo_btn.setEnabled(idle and bool(self.redo_stack))
        self.decimate_spin.setEnabled(idle)
        self.smooth_combo.setEnabled(idle)

    def _run_bg(self, fn, on_done, label: str):
        if self._busy:
            return
        self._set_busy(True)
        self.log(label + "…")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        worker = Worker(fn, self)
        worker.done.connect(lambda result: self._finish_bg(result, on_done, None))
        worker.failed.connect(lambda msg: self._finish_bg(None, None, msg))
        self._worker = worker
        worker.start()

    def _finish_bg(self, result, on_done, error):
        QApplication.restoreOverrideCursor()
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.wait(2000)
        self._busy = False
        if error is not None:
            self.log(f"Ошибка: {error}")
            QMessageBox.warning(self, "meshfix", f"Операция не удалась:\n{error}")
        elif on_done is not None:
            on_done(result)
        self._update_buttons()

    def push_undo(self):
        if self.mesh is None:
            return
        self.undo_stack.append(self.mesh.copy())
        if len(self.undo_stack) > 10:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _refresh_after_change(self, reset_camera: bool = False):
        self.render_mesh(reset_camera)
        self.update_status()
        self._update_decimate_preview()
        self._update_buttons()

    def set_mesh(self, mesh: core.Mesh, reset_camera: bool = False):
        self.mesh = mesh
        self._refresh_after_change(reset_camera)

    def _apply_result(self, mesh: core.Mesh, message: str):
        self.log(message)
        self.set_mesh(mesh)

    def render_mesh(self, reset_camera: bool = False):
        if self.mesh is None:
            return
        m = self.mesh
        faces_pv = np.hstack(
            [np.full((len(m.faces), 1), 3, dtype=np.int64), m.faces.astype(np.int64)]
        ).ravel()
        poly = pv.PolyData(m.vertices.astype(np.float32), faces_pv)
        for name in ("mesh", "selection"):
            if name in self.plotter.actors:
                self.plotter.remove_actor(name, render=False)
        self._mesh_actor = self.plotter.add_mesh(
            poly,
            color=MESH_COLOR,
            smooth_shading=True,
            show_edges=self.edges_check.isChecked(),
            edge_color="#7a8791",
            reset_camera=False,
            name="mesh",
        )
        if reset_camera:
            self.plotter.reset_camera()
        self._tree = None
        self._centers = None
        self.selected = np.zeros(len(m.faces), dtype=bool)
        self.sel_info.setText("Ничего не выделено")
        self.plotter.render()

    def update_status(self):
        if self.mesh is None:
            self.status_label.setText("")
            return
        d = core.diagnose(self.mesh)

        def mark(ok: bool) -> str:
            color = "#2e7d32" if ok else "#c62828"
            return f"<span style='color:{color}'>{'✓' if ok else '✗'}</span>"

        holes = str(len(d.holes))
        if d.holes:
            shown = ", ".join(str(h) for h in d.holes[:4])
            more = "…" if len(d.holes) > 4 else ""
            holes += f" ({shown}{more} рёбер)"
        if d.print_ready:
            banner = (
                "<div style='background:#e8f5e9;color:#1b5e20;padding:4px 8px;"
                "border-radius:4px;font-weight:700'>ГОТОВО К ПЕЧАТИ</div>"
            )
        else:
            banner = (
                "<div style='background:#fff3e0;color:#e65100;padding:4px 8px;"
                "border-radius:4px;font-weight:700'>ЕСТЬ ЗАМЕЧАНИЯ</div>"
            )
        size = d.size
        html = f"""{banner}
<table cellspacing='4'>
<tr><td>{mark(d.watertight)} Герметичность</td><td>{'да' if d.watertight else 'нет'}</td></tr>
<tr><td>{mark(d.components == 1)} Оболочек</td><td>{d.components}</td></tr>
<tr><td>{mark(not d.holes)} Дыр</td><td>{holes}</td></tr>
<tr><td>{mark(d.non_manifold_edges == 0)} Нон-манифолд рёбер</td><td>{d.non_manifold_edges}</td></tr>
<tr><td>Треугольников</td><td>{d.faces:,}</td></tr>
<tr><td>Объём</td><td>{d.volume:,.1f} мм³</td></tr>
<tr><td>Габариты</td><td>{size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f} мм</td></tr>
</table>"""
        self.status_label.setText(html.replace(",", " "))

    def _update_decimate_preview(self):
        if self.mesh is None:
            self.decimate_preview.setText("")
            return
        target = int(self.decimate_spin.value())
        before = len(self.mesh.faces)
        after = min(target, before)
        self.decimate_preview.setText(f"Было {before:,} → станет {after:,}".replace(",", " "))

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть модель", "", MODEL_FILTER)
        if path:
            self.open_path(path)

    def open_path(self, path: str):
        if self._busy:
            return

        def work():
            return core.load_mesh(path)

        def done(mesh: core.Mesh):
            self.original = mesh.copy()
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.file_label.setText(f"<b>{Path(path).name}</b>")
            self.decimate_spin.setValue(min(300_000, max(1000, len(mesh.faces))))
            self.set_mesh(mesh, reset_camera=True)
            self.log(f"Загружено: {Path(path).name} ({len(mesh.faces):,} треуг.)".replace(",", " "))
            self.update_status()

        self._run_bg(work, done, f"Загрузка {Path(path).name}")

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if any(Path(u.toLocalFile()).suffix.lower() in MODEL_SUFFIXES for u in urls):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if Path(path).suffix.lower() in MODEL_SUFFIXES:
                self.open_path(path)
                break

    def do_repair(self):
        if self.mesh is None or self._busy:
            return
        self.push_undo()
        mesh = self.mesh

        def work():
            return core.repair(mesh, core.RepairParams())

        def done(result):
            fixed, report = result
            self.log("— Починка —")
            for step in report.steps:
                self.log("  • " + step)
            if len(report.large_components) > 1:
                sizes = ", ".join(str(s) for s in report.large_components[:6])
                answer = QMessageBox.question(
                    self,
                    "meshfix",
                    f"Найдено крупных оболочек: {len(report.large_components)} ({sizes} треуг.).\n"
                    "Оставить только самую большую?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer == QMessageBox.Yes:
                    fixed = core.keep_largest_component(fixed)
                    self.log("  • Оставлена только самая большая оболочка")
            self.set_mesh(fixed)
            if report.holes_left > 0:
                answer = QMessageBox.question(
                    self,
                    "meshfix",
                    f"Осталось крупных дыр: {report.holes_left} (обычно это отверстия детали).\n"
                    "Закрыть их реконструкцией поверхности (Poisson)?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if answer == QMessageBox.Yes:
                    self.do_poisson()

        self._run_bg(work, done, "Починка модели")

    def do_smooth(self):
        if self.mesh is None or self._busy:
            return
        iterations = int(self.smooth_combo.currentData())
        self.push_undo()
        mesh = self.mesh

        def work():
            return core.taubin_smooth(mesh, iterations=iterations)

        self._run_bg(
            work,
            lambda res: self._apply_result(
                res, f"Сглаживание Taubin: {iterations} шагов"
            ),
            "Сглаживание",
        )

    def do_decimate(self):
        if self.mesh is None or self._busy:
            return
        target = int(self.decimate_spin.value())
        if len(self.mesh.faces) <= target:
            self.log("Упрощение не требуется: треугольников уже меньше цели")
            return
        self.push_undo()
        mesh = self.mesh
        before = len(mesh.faces)

        def work():
            return core.decimate(mesh, target)

        self._run_bg(
            work,
            lambda res: self._apply_result(
                res,
                f"Упрощение: {before:,} → {len(res.faces):,} треугольников".replace(",", " "),
            ),
            "Упрощение",
        )

    def do_poisson(self):
        if self.mesh is None or self._busy:
            return
        self.push_undo()
        mesh = self.mesh

        def work():
            return core.reconstruct_poisson(mesh, depth=8)

        self._run_bg(
            work,
            lambda res: self._apply_result(
                res, f"Реконструкция Poisson: {len(res.faces):,} треугольников".replace(",", " ")
            ),
            "Реконструкция поверхности (Poisson)",
        )

    def do_place(self):
        if self.mesh is None or self._busy:
            return
        self.push_undo()
        self._apply_result(core.place_on_bed(self.mesh), "Модель поставлена на стол")
        self.plotter.reset_camera()
        self.plotter.render()

    def _apply_fill(self, result):
        mesh, count = result
        if count == 0:
            if self.undo_stack:
                self.undo_stack.pop()
            self.log("Дыр в выделенной области не найдено")
            self._update_buttons()
            return
        self._apply_result(mesh, f"Зашито дыр: {count}")

    def sel_fill(self):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        mask = self.selected.copy()
        mesh = self.mesh
        self.push_undo()
        self._run_bg(
            lambda: core.fill_holes(mesh, face_mask=mask),
            self._apply_fill,
            "Зашивка дыры",
        )

    def sel_smooth(self):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        mask = self.selected.copy()
        mesh = self.mesh
        iterations = int(self.smooth_combo.currentData())
        self.push_undo()
        self._run_bg(
            lambda: core.smooth_selected(mesh, mask, iterations=iterations),
            lambda res: self._apply_result(res, f"Сглажено выделение: {iterations} шагов"),
            "Сглаживание выделения",
        )

    def sel_delete(self):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        mask = self.selected.copy()
        mesh = self.mesh
        self.push_undo()
        self._run_bg(
            lambda: core.delete_faces(mesh, mask),
            lambda res: self._apply_result(res, f"Удалено граней: {int(mask.sum()):,}".replace(",", " ")),
            "Удаление выделенных граней",
        )

    def sel_clear(self):
        if self.mesh is None:
            return
        self.selected[:] = False
        self._update_selection()

    def sel_invert(self):
        if self.mesh is None or self.selected is None:
            return
        self.selected = ~self.selected
        self._update_selection()

    def undo(self):
        if self._busy or not self.undo_stack:
            return
        self.redo_stack.append(self.mesh.copy())
        self.mesh = self.undo_stack.pop()
        self._refresh_after_change()
        self.log("Отменено")

    def redo(self):
        if self._busy or not self.redo_stack:
            return
        self.undo_stack.append(self.mesh.copy())
        self.mesh = self.redo_stack.pop()
        self._refresh_after_change()
        self.log("Повторено")

    def reset(self):
        if self._busy or self.original is None:
            return
        self.push_undo()
        self.mesh = self.original.copy()
        self._refresh_after_change(True)
        self.log("Сброс к исходной модели")

    def do_save(self):
        if self.mesh is None:
            return
        src = Path(self.mesh.source) if self.mesh.source else Path("model.stl")
        default = src.with_name(src.stem + "_fixed.stl")
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить STL", str(default), "STL (*.stl)"
        )
        if not path:
            return
        if not path.lower().endswith(".stl"):
            path += ".stl"
        d = core.diagnose(self.mesh)
        if not d.print_ready:
            answer = QMessageBox.question(
                self,
                "meshfix",
                "Модель не готова к печати (есть замечания). Всё равно сохранить?",
            )
            if answer != QMessageBox.Yes:
                return
        try:
            core.save_stl(self.mesh, path)
        except Exception as exc:
            QMessageBox.warning(self, "meshfix", f"Не удалось сохранить: {exc}")
            return
        self.log(f"Сохранено: {path}")

    def set_tool(self, tool: str):
        self.tool = tool
        for key, btn in self.tool_buttons.items():
            btn.setChecked(key == tool)
        self._style.set_active(tool != "orbit")
        self.plotter.setCursor(Qt.CrossCursor if tool != "orbit" else Qt.ArrowCursor)

    def _ensure_tree(self):
        if self._tree is None and self.mesh is not None:
            v = self.mesh.vertices
            f = self.mesh.faces
            self._centers = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0
            self._tree = cKDTree(self._centers)

    def _pick(self, x: float, y: float):
        picker = vtkCellPicker()
        picker.SetTolerance(0.001)
        if self._mesh_actor is not None:
            picker.AddPickList(self._mesh_actor)
            picker.PickFromListOn()
        picker.Pick(x, y, 0, self.plotter.renderer)
        cell = picker.GetCellId()
        if cell < 0:
            return None, None
        return cell, np.array(picker.GetPickPosition(), dtype=float)

    def _brush_world_radius(self) -> float:
        cam = self.plotter.renderer.GetActiveCamera()
        _, height = self.plotter.render_window.GetSize()
        dist = cam.GetDistance()
        view_angle = np.radians(cam.GetViewAngle())
        world_per_px = 2.0 * dist * np.tan(view_angle / 2.0) / max(height, 1)
        return self.brush_px * world_per_px

    def _selection_down(self):
        if self.mesh is None or self._busy:
            return
        if self.tool == "rect":
            self._rect_start = self.plotter.iren.get_event_position()
            return
        if self.tool == "brush":
            self._picking = True
            self._paint_brush()
        elif self.tool == "hole":
            self._pick_hole()

    def _selection_move(self):
        if self.tool == "brush" and self._picking:
            self._paint_brush()

    def _selection_up(self):
        if self.tool == "rect" and self._rect_start is not None:
            x1, y1 = self.plotter.iren.get_event_position()
            x0, y0 = self._rect_start
            self._rect_start = None
            self._select_rect(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self._picking = False

    def _paint_brush(self):
        x, y = self.plotter.iren.get_event_position()
        cell, pos = self._pick(x, y)
        if cell is None:
            return
        self._ensure_tree()
        idx = self._tree.query_ball_point(pos, self._brush_world_radius())
        if not idx:
            return
        if self.selected is None:
            self.selected = np.zeros(len(self.mesh.faces), dtype=bool)
        self.selected[np.asarray(idx, dtype=np.int64)] = True
        self._update_selection()

    def _select_rect(self, x0: float, y0: float, x1: float, y1: float):
        self._ensure_tree()
        ren = self.plotter.renderer
        width, height = self.plotter.render_window.GetSize()
        cam = ren.GetActiveCamera()
        mat = cam.GetCompositeProjectionTransformMatrix(width / height, -1, 1)
        matrix = np.array(
            [[mat.GetElement(r, c) for c in range(4)] for r in range(4)]
        )
        points = np.column_stack(
            [self._centers, np.ones(len(self._centers))]
        ) @ matrix.T
        w = points[:, 3]
        safe = np.where(np.abs(w) < 1e-12, 1e-12, w)
        xd = (points[:, 0] / safe * 0.5 + 0.5) * width
        yd = (points[:, 1] / safe * 0.5 + 0.5) * height
        mask = (w > 0) & (xd >= x0) & (xd <= x1) & (yd >= y0) & (yd <= y1)
        self.selected = mask
        self._update_selection()

    def _pick_hole(self):
        x, y = self.plotter.iren.get_event_position()
        cell, pos = self._pick(x, y)
        if cell is None:
            return
        loops = core.boundary_loops(self.mesh.faces, len(self.mesh.vertices))
        if not loops:
            self.log("Дыр не найдено")
            return
        best = min(
            loops,
            key=lambda loop: float(
                np.min(np.linalg.norm(self.mesh.vertices[loop] - pos, axis=1))
            ),
        )
        mask = np.isin(self.mesh.faces, best).any(axis=1)
        self.selected = mask
        self._update_selection()

    def _update_selection(self):
        count = int(self.selected.sum()) if self.selected is not None else 0
        self.sel_info.setText(f"Выбрано граней: {count:,}".replace(",", " ") if count else "Ничего не выделено")
        if "selection" in self.plotter.actors:
            self.plotter.remove_actor("selection", render=False)
        if count:
            faces = self.mesh.faces[self.selected]
            faces_pv = np.hstack(
                [np.full((len(faces), 1), 3, dtype=np.int64), faces.astype(np.int64)]
            ).ravel()
            poly = pv.PolyData(self.mesh.vertices.astype(np.float32), faces_pv)
            self.plotter.add_mesh(
                poly,
                color=SELECTION_COLOR,
                lighting=False,
                pickable=False,
                name="selection",
                reset_camera=False,
                render=False,
            )
        self.plotter.render()
        self._update_buttons()

    def closeEvent(self, event):
        try:
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(event)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    args = [a for a in sys.argv[1:] if Path(a).suffix.lower() in MODEL_SUFFIXES]
    if args:
        QTimer.singleShot(100, lambda: window.open_path(args[0]))
    sys.exit(app.exec())

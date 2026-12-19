from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6.QtCore import QEvent, QPointF, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor
from scipy.spatial import cKDTree
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkRenderingCore import (
    vtkActor2D,
    vtkCellPicker,
    vtkCoordinate,
    vtkPolyDataMapper2D,
)

from . import core

MODEL_FILTER = "3D models (*.stl *.obj *.ply *.3mf);;All files (*)"
MODEL_SUFFIXES = {".stl", ".obj", ".ply", ".3mf"}
SMOOTH_PRESETS = [("Light (5)", 5), ("Medium (10)", 10), ("Strong (20)", 20)]
MESH_COLOR = "#c8d3dc"
SELECTION_COLOR = "#ff7043"
RECT_COLORS = {
    "replace": (1.0, 0.44, 0.26),
    "add": (0.30, 0.69, 0.31),
    "subtract": (0.90, 0.22, 0.21),
}
SPINNER = "◐◓◑◒"
SETTINGS_ORG = "meshfix"
SETTINGS_APP = "meshfix"
REPAIR_DEFAULTS = {
    "weld": True,
    "fragments": True,
    "fragment_fraction": 1.0,
    "topology": True,
    "fill": True,
    "hole_size": 3.0,
    "smooth": True,
    "smooth_steps": 10,
    "simplify": True,
    "decimate_threshold": 300_000,
    "decimate_target": 300_000,
}
TOOL_HINTS = {
    "orbit": "View: drag to rotate, wheel to zoom",
    "brush": "Brush: drag over the model · Ctrl adds · Alt removes · right-drag rotates",
    "rect": "Box: drag a rectangle · Ctrl adds · Alt removes · right-drag rotates",
    "hole": "Hole: click a hole · Ctrl adds · Alt removes · right-drag rotates",
    "part": "Part: click a face to select its smooth piece · Ctrl adds · Alt removes",
}
SEL_ACTION_LABELS = {
    "fill": "Fill Hole",
    "close_end": "Close End",
    "wall": "Make Wall",
    "smooth": "Smooth Selected",
    "delete": "Delete Selected Faces",
}
SEL_ACTION_HINTS = {
    "fill": "Fill the hole touched by the selection flush with the surface",
    "close_end": "Extrude the selected opening by the end length and cap it",
    "wall": "Turn the selected faces into a closed wall of the chosen thickness",
    "smooth": "Smooth only the selected faces; keeps sharp edges, size and shape",
    "delete": "Delete the selected faces (Undo restores them)",
}
MODEL_ACTION_LABELS = {
    "poisson": "Reconstruct Surface",
    "loose": "Remove Loose Parts",
    "smooth": "Smooth Model",
    "simplify": "Simplify",
    "place": "Place on Bed",
}
MODEL_ACTION_HINTS = {
    "poisson": "Rebuild the surface from the mesh — closes large holes and bad scans",
    "loose": "Removes all floating shells except the largest one. Undo restores them.",
    "smooth": "Smooth the whole model; keeps sharp edges, size and shape",
    "simplify": "Reduce the triangle count to the target; keeps shape and watertightness",
    "place": "Center the model on the bed: center XY, bottom at Z = 0",
}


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


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("meshfix — mesh repair for 3D printing")
        self.resize(1440, 900)
        self.setAcceptDrops(True)

        self.mesh: core.Mesh | None = None
        self.original: core.Mesh | None = None
        self.undo_stack: list[tuple[core.Mesh, str]] = []
        self.redo_stack: list[tuple[core.Mesh, str]] = []
        self.selected: np.ndarray | None = None
        self.tool = "orbit"
        self.brush_px = 28
        self._centers: np.ndarray | None = None
        self._tree: cKDTree | None = None
        self._normals: np.ndarray | None = None
        self._part_index: core.PartIndex | None = None
        self._picking = False
        self._rect_start: tuple[float, float] | None = None
        self._rect_actor = None
        self._rect_points = None
        self._rect_poly = None
        self._gesture_mode = "replace"
        self._gesture_before: np.ndarray | None = None
        self._brush_touched = False
        self._sel_history: list[np.ndarray] = []
        self._orbiting = False
        self._orbit_pos = (0.0, 0.0)
        self._worker: Worker | None = None
        self._op_label = ""
        self._diag_workers: list[tuple[int, Worker]] = []
        self._diag_token = 0
        self._diag: core.Diagnostics | None = None
        self._spin_index = 0
        self._mesh_actor = None

        self._build_ui()
        self._on_sel_action_changed()
        self._on_model_action_changed()
        self._build_plotter()
        self._build_shortcuts()
        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(120)
        self._spin_timer.timeout.connect(self._spin_tick)
        self._update_busy_ui()
        self._update_buttons()

    @property
    def _busy(self) -> bool:
        return self._worker is not None

    @property
    def _analyzing(self) -> bool:
        return bool(self._diag_workers)

    @property
    def _idle(self) -> bool:
        return not self._busy and not self._analyzing

    def _build_ui(self):
        check_icon = self._write_check_icon()
        self.setStyleSheet(
            "QPushButton:pressed { background-color: #1565c0; color: white; }"
            "QPushButton:checked { background-color: #1976d2; color: white;"
            " border: 1px solid #0d47a1; }"
            "QPushButton:checked:hover { background-color: #1e88e5; }"
            "QPushButton:checked:disabled, QPushButton:pressed:disabled {"
            " background-color: #9e9e9e; color: #eeeeee; }"
            "QCheckBox::indicator { width: 14px; height: 14px;"
            " border: 1px solid #6b7785; border-radius: 3px; background: #2b2b2b; }"
            "QCheckBox::indicator:checked { background: #1976d2;"
            f" border-color: #0d47a1; image: url(\"{check_icon}\"); }}"
            "QCheckBox::indicator:checked:disabled { background: #607d8b;"
            f" border-color: #455a64; image: url(\"{check_icon}\"); }}"
            "QCheckBox::indicator:disabled { border-color: #555555;"
            " background: #333333; }"
        )
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        panel = QWidget()
        panel.setFixedWidth(380)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        title = QLabel("meshfix")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        subtitle = QLabel("Mesh repair for 3D printing")
        subtitle.setStyleSheet("color: #999;")
        header_row.addWidget(title)
        header_row.addWidget(subtitle, 0, Qt.AlignmentFlag.AlignBottom)
        header_row.addStretch(1)
        layout.addLayout(header_row)

        self.open_btn = QPushButton("Open Model…")
        self.open_btn.clicked.connect(self.open_dialog)
        layout.addWidget(self.open_btn)

        self.file_label = QLabel("No model loaded — drop an STL / OBJ / PLY file here")
        self.file_label.setWordWrap(True)
        self.file_label.setStyleSheet("color: #999;")
        layout.addWidget(self.file_label)

        self.repair_header, self.repair_content, repair_layout = self._collapsible(
            "Auto Repair"
        )
        self.repair_btn = QPushButton("AUTO REPAIR")
        self.repair_btn.setMinimumHeight(48)
        self.repair_btn.setStyleSheet(
            "QPushButton { background: #2e7d32; color: white; font-size: 16px;"
            " font-weight: 700; border-radius: 6px; }"
            "QPushButton:hover { background: #388e3c; }"
            "QPushButton:pressed { background: #1b5e20; }"
            "QPushButton:disabled { background: #9e9e9e; }"
        )
        self.repair_btn.clicked.connect(self.do_repair)
        repair_layout.addWidget(self.repair_btn)

        self.repair_summary = QLabel("")
        self.repair_summary.setWordWrap(True)
        self.repair_summary.setStyleSheet("color: #9aa4ad; font-size: 11px;")
        repair_layout.addWidget(self.repair_summary)

        (
            self.repair_settings_header,
            self.repair_settings_content,
            repair_settings_layout,
        ) = self._collapsible("Settings", expanded=False)

        self.weld_check = QCheckBox("Clean up mesh (weld duplicates, bad faces)")
        self.weld_check.setToolTip(
            "Merge duplicate vertices, drop duplicate and empty faces"
        )
        repair_settings_layout.addWidget(self.weld_check)

        self.fragments_check = QCheckBox("Remove small fragments")
        self.fragments_check.setToolTip(
            "Delete tiny detached shells (scan debris)"
        )
        repair_settings_layout.addWidget(self.fragments_check)
        fragment_row = QHBoxLayout()
        fragment_row.addWidget(QLabel("Smaller than:"))
        self.fragment_spin = QDoubleSpinBox()
        self.fragment_spin.setRange(0.1, 50.0)
        self.fragment_spin.setDecimals(1)
        self.fragment_spin.setSingleStep(0.1)
        self.fragment_spin.setValue(REPAIR_DEFAULTS["fragment_fraction"])
        self.fragment_spin.setSuffix(" %")
        self.fragment_spin.setToolTip(
            "Shells smaller than this percent of the largest shell are removed"
        )
        fragment_row.addWidget(self.fragment_spin, 1)
        fragment_row.addWidget(QLabel("of largest"))
        repair_settings_layout.addLayout(fragment_row)

        self.topology_check = QCheckBox("Repair topology (non-manifold, normals)")
        self.topology_check.setToolTip(
            "Fix non-manifold edges and vertices and point normals outward"
        )
        repair_settings_layout.addWidget(self.topology_check)

        self.fill_check = QCheckBox("Fill holes up to")
        self.fill_check.setToolTip(
            "Fill holes smaller than the limit; larger holes stay open"
        )
        repair_settings_layout.addWidget(self.fill_check)
        hole_row = QHBoxLayout()
        hole_row.addWidget(QLabel("Limit:"))
        self.hole_size_spin = QDoubleSpinBox()
        self.hole_size_spin.setRange(0.1, 1000.0)
        self.hole_size_spin.setDecimals(1)
        self.hole_size_spin.setSingleStep(0.5)
        self.hole_size_spin.setValue(REPAIR_DEFAULTS["hole_size"])
        self.hole_size_spin.setSuffix(" mm")
        self.hole_size_spin.setToolTip(
            "Holes larger than this diameter are treated as real openings "
            "and left open by Auto Repair"
        )
        hole_row.addWidget(self.hole_size_spin, 1)
        repair_settings_layout.addLayout(hole_row)

        self.smooth_check = QCheckBox("Smooth surface")
        self.smooth_check.setToolTip(
            "Shape-preserving smoothing: keeps sharp edges, size and shape"
        )
        repair_settings_layout.addWidget(self.smooth_check)
        smooth_steps_row = QHBoxLayout()
        smooth_steps_row.addWidget(QLabel("Steps:"))
        self.smooth_steps_spin = QSpinBox()
        self.smooth_steps_spin.setRange(1, 100)
        self.smooth_steps_spin.setValue(REPAIR_DEFAULTS["smooth_steps"])
        self.smooth_steps_spin.setToolTip(
            "Number of smoothing steps (10 ≈ medium, 20 ≈ strong)"
        )
        smooth_steps_row.addWidget(self.smooth_steps_spin, 1)
        repair_settings_layout.addLayout(smooth_steps_row)

        self.simplify_check = QCheckBox("Simplify large meshes")
        self.simplify_check.setToolTip(
            "Reduce triangle count only when the model is above the threshold"
        )
        repair_settings_layout.addWidget(self.simplify_check)
        simplify_row = QHBoxLayout()
        simplify_row.addWidget(QLabel("Over:"))
        self.decimate_thresh_spin = QSpinBox()
        self.decimate_thresh_spin.setRange(1000, 5_000_000)
        self.decimate_thresh_spin.setSingleStep(10_000)
        self.decimate_thresh_spin.setValue(REPAIR_DEFAULTS["decimate_threshold"])
        self.decimate_thresh_spin.setSuffix(" tris")
        simplify_row.addWidget(self.decimate_thresh_spin, 1)
        simplify_row.addWidget(QLabel("to"))
        self.decimate_target_spin = QSpinBox()
        self.decimate_target_spin.setRange(1000, 5_000_000)
        self.decimate_target_spin.setSingleStep(10_000)
        self.decimate_target_spin.setValue(REPAIR_DEFAULTS["decimate_target"])
        self.decimate_target_spin.setSuffix(" tris")
        simplify_row.addWidget(self.decimate_target_spin, 1)
        repair_settings_layout.addLayout(simplify_row)

        self.repair_reset_btn = QPushButton("Reset defaults")
        self.repair_reset_btn.setToolTip("Restore the recommended Auto Repair settings")
        self.repair_reset_btn.clicked.connect(self._reset_repair_settings)
        repair_settings_layout.addWidget(self.repair_reset_btn)

        repair_layout.addWidget(self.repair_settings_header)
        repair_layout.addWidget(self.repair_settings_content)

        repair_hint = QLabel(
            "Cleans debris, fills small holes, smooths and simplifies. "
            "Turn steps on or off under Settings."
        )
        repair_hint.setWordWrap(True)
        repair_hint.setStyleSheet("color: #888; font-size: 11px;")
        repair_layout.addWidget(repair_hint)

        for check in (
            self.weld_check,
            self.fragments_check,
            self.topology_check,
            self.fill_check,
            self.smooth_check,
            self.simplify_check,
        ):
            check.toggled.connect(self._on_repair_setting_changed)
        for spin in (
            self.fragment_spin,
            self.hole_size_spin,
            self.smooth_steps_spin,
            self.decimate_thresh_spin,
            self.decimate_target_spin,
        ):
            spin.valueChanged.connect(self._on_repair_setting_changed)
        self._load_repair_settings()
        layout.addWidget(self.repair_header)
        layout.addWidget(self.repair_content)

        self.busy_frame = QFrame()
        busy_layout = QVBoxLayout(self.busy_frame)
        busy_layout.setContentsMargins(0, 2, 0, 2)
        busy_layout.setSpacing(4)
        busy_row = QHBoxLayout()
        busy_row.setSpacing(8)
        self.busy_spin = QLabel(SPINNER[0])
        self.busy_spin.setStyleSheet("font-size: 18px;")
        self.busy_label = QLabel("Working…")
        busy_row.addWidget(self.busy_spin)
        busy_row.addWidget(self.busy_label, 1)
        busy_layout.addLayout(busy_row)
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedHeight(6)
        busy_layout.addWidget(self.busy_bar)
        layout.addWidget(self.busy_frame)

        self.status_header, self.status_content, status_layout = self._collapsible(
            "Model report"
        )
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.RichText)
        self.status_label.setFrameShape(QFrame.StyledPanel)
        self.status_label.setStyleSheet(
            "padding: 8px; background: #f7f9fb; color: #1f2933; border-radius: 4px;"
        )
        status_layout.addWidget(self.status_label)
        layout.addWidget(self.status_header)
        layout.addWidget(self.status_content)

        tools_group = QGroupBox("Tool")
        tools_layout = QVBoxLayout(tools_group)
        tools_layout.setSpacing(6)
        self.tool_combo = QComboBox()
        for key, text in (
            ("orbit", "View"),
            ("brush", "Brush"),
            ("rect", "Box"),
            ("hole", "Hole"),
            ("part", "Part"),
        ):
            self.tool_combo.addItem(text, key)
        self.tool_combo.setToolTip(
            "View (V): rotate and zoom · Brush (B): paint faces · Box (R): drag a rectangle · "
            "Hole (H): click a hole · Part (P): click a smooth piece"
        )
        self.tool_combo.currentIndexChanged.connect(self._on_tool_combo_changed)
        tools_layout.addWidget(self.tool_combo)
        self.tool_hint = QLabel(TOOL_HINTS["orbit"])
        self.tool_hint.setWordWrap(True)
        self.tool_hint.setMinimumHeight(32)
        self.tool_hint.setStyleSheet("color: #888; font-size: 11px;")
        tools_layout.addWidget(self.tool_hint)
        layout.addWidget(tools_group)

        sel_group = QGroupBox("Selection")
        sel_layout = QVBoxLayout(sel_group)
        sel_layout.setSpacing(6)
        self.sel_info = QLabel("Nothing selected")
        self.sel_info.setStyleSheet("color: #aaaaaa;")
        sel_layout.addWidget(self.sel_info)
        sel_buttons = QHBoxLayout()
        self.undo_sel_btn = QPushButton("Undo Sel")
        self.undo_sel_btn.setToolTip(
            "Undo the last selection change only — does not change the model"
        )
        self.undo_sel_btn.clicked.connect(self.sel_undo)
        sel_buttons.addWidget(self.undo_sel_btn)
        self.clear_sel_btn = QPushButton("Clear")
        self.clear_sel_btn.clicked.connect(self.sel_clear)
        sel_buttons.addWidget(self.clear_sel_btn)
        self.invert_sel_btn = QPushButton("Invert")
        self.invert_sel_btn.clicked.connect(self.sel_invert)
        sel_buttons.addWidget(self.invert_sel_btn)
        sel_layout.addLayout(sel_buttons)
        self.front_only_check = QCheckBox("Front side only")
        self.front_only_check.setChecked(True)
        self.front_only_check.setToolTip(
            "Select only the side facing the camera; the far side of the model is ignored"
        )
        sel_layout.addWidget(self.front_only_check)
        sel_hint = QLabel(
            "Ctrl adds an area, Alt removes one. Undo Sel reverts only the "
            "selection, not the model."
        )
        sel_hint.setWordWrap(True)
        sel_hint.setStyleSheet("color: #888; font-size: 11px;")
        sel_layout.addWidget(sel_hint)
        layout.addWidget(sel_group)

        self.sel_actions_group = QGroupBox("Selected faces")
        sel_actions_layout = QVBoxLayout(self.sel_actions_group)
        sel_actions_layout.setSpacing(6)
        self.sel_actions_hint = QLabel(
            "Select faces on the model to enable actions."
        )
        self.sel_actions_hint.setWordWrap(True)
        self.sel_actions_hint.setStyleSheet("color: #888; font-size: 11px;")
        sel_actions_layout.addWidget(self.sel_actions_hint)

        self.sel_actions_body = QWidget()
        sel_body_layout = QVBoxLayout(self.sel_actions_body)
        sel_body_layout.setContentsMargins(0, 0, 0, 0)
        sel_body_layout.setSpacing(6)
        sel_actions_layout.addWidget(self.sel_actions_body)

        sel_action_row = QHBoxLayout()
        sel_action_row.addWidget(QLabel("Action:"))
        self.sel_action_combo = QComboBox()
        for key, text in (
            ("fill", "Fill Hole"),
            ("close_end", "Close End"),
            ("wall", "Make Wall"),
            ("smooth", "Smooth Selected"),
            ("delete", "Delete Selected Faces"),
        ):
            self.sel_action_combo.addItem(text, key)
        sel_action_row.addWidget(self.sel_action_combo, 1)
        sel_body_layout.addLayout(sel_action_row)

        self.smooth_edge_check = QCheckBox("Smooth edge (even out ragged rim)")
        self.smooth_edge_check.setToolTip(
            "Even out a ragged edge before filling or closing it"
        )
        sel_body_layout.addWidget(self.smooth_edge_check)

        self._sel_pages: dict[str, QWidget] = {}

        fill_page = QWidget()
        fill_layout = QVBoxLayout(fill_page)
        fill_layout.setContentsMargins(0, 0, 0, 0)
        fill_layout.setSpacing(6)
        trim_row = QHBoxLayout()
        trim_row.addWidget(QLabel("Trim rim:"))
        self.trim_spin = QDoubleSpinBox()
        self.trim_spin.setRange(0.0, 100.0)
        self.trim_spin.setDecimals(1)
        self.trim_spin.setSingleStep(0.5)
        self.trim_spin.setValue(0.0)
        self.trim_spin.setSuffix(" mm")
        self.trim_spin.setToolTip(
            "Cut a band around the hole before filling (0 = off): "
            "removes ragged vertices at different heights"
        )
        trim_row.addWidget(self.trim_spin, 1)
        fill_layout.addLayout(trim_row)
        fill_layout.addWidget(
            self._hint_label(
                "Fills the hole touched by the selection flush with the surface."
            )
        )
        self._sel_pages["fill"] = fill_page

        close_page = QWidget()
        close_layout = QVBoxLayout(close_page)
        close_layout.setContentsMargins(0, 0, 0, 0)
        close_layout.setSpacing(6)
        end_row = QHBoxLayout()
        end_row.addWidget(QLabel("End length:"))
        self.close_end_spin = QDoubleSpinBox()
        self.close_end_spin.setRange(0.0, 1000.0)
        self.close_end_spin.setDecimals(1)
        self.close_end_spin.setSingleStep(1.0)
        self.close_end_spin.setValue(0.0)
        self.close_end_spin.setSuffix(" mm")
        self.close_end_spin.setToolTip(
            "How far to extrude the selected opening outward before closing it "
            "(0 = cap flush)"
        )
        end_row.addWidget(self.close_end_spin, 1)
        close_layout.addLayout(end_row)
        close_layout.addWidget(
            self._hint_label(
                "Extrudes the rim by the end length and caps it (0 = flush)."
            )
        )
        self._sel_pages["close_end"] = close_page

        wall_page = QWidget()
        wall_layout = QVBoxLayout(wall_page)
        wall_layout.setContentsMargins(0, 0, 0, 0)
        wall_layout.setSpacing(6)
        wall_row = QHBoxLayout()
        wall_row.addWidget(QLabel("Thickness:"))
        self.wall_spin = QDoubleSpinBox()
        self.wall_spin.setRange(0.1, 1000.0)
        self.wall_spin.setDecimals(1)
        self.wall_spin.setSingleStep(0.5)
        self.wall_spin.setValue(2.0)
        self.wall_spin.setSuffix(" mm")
        self.wall_spin.setToolTip("Wall thickness")
        wall_row.addWidget(self.wall_spin, 1)
        self.wall_dir_combo = QComboBox()
        self.wall_dir_combo.addItem("Outward", "outward")
        self.wall_dir_combo.addItem("Inward", "inward")
        self.wall_dir_combo.addItem("Both", "both")
        self.wall_dir_combo.setToolTip(
            "Direction the wall grows from the selected faces"
        )
        wall_row.addWidget(self.wall_dir_combo, 1)
        wall_layout.addLayout(wall_row)
        wall_layout.addWidget(
            self._hint_label(
                "Outward / Inward / Both sets which way the wall grows from the selected faces."
            )
        )
        self._sel_pages["wall"] = wall_page

        smooth_sel_page = QWidget()
        smooth_sel_layout = QVBoxLayout(smooth_sel_page)
        smooth_sel_layout.setContentsMargins(0, 0, 0, 0)
        smooth_sel_layout.setSpacing(6)
        smooth_sel_row = QHBoxLayout()
        smooth_sel_row.addWidget(QLabel("Strength:"))
        self.sel_smooth_combo = QComboBox()
        for label, steps in SMOOTH_PRESETS:
            self.sel_smooth_combo.addItem(label, steps)
        self.sel_smooth_combo.setCurrentIndex(1)
        smooth_sel_row.addWidget(self.sel_smooth_combo, 1)
        smooth_sel_layout.addLayout(smooth_sel_row)
        smooth_sel_layout.addWidget(
            self._hint_label(
                "Smooths only the selected faces; keeps sharp edges, size and shape."
            )
        )
        self._sel_pages["smooth"] = smooth_sel_page

        delete_page = QWidget()
        delete_layout = QVBoxLayout(delete_page)
        delete_layout.setContentsMargins(0, 0, 0, 0)
        delete_layout.setSpacing(6)
        delete_layout.addWidget(
            self._hint_label("Deletes the selected faces. Undo restores them.")
        )
        self._sel_pages["delete"] = delete_page

        for page in self._sel_pages.values():
            sel_body_layout.addWidget(page)

        self.sel_apply_btn = QPushButton("Fill Hole")
        self.sel_apply_btn.setMinimumHeight(32)
        self.sel_apply_btn.clicked.connect(self._apply_selected_action)
        sel_body_layout.addWidget(self.sel_apply_btn)
        self.sel_action_combo.currentIndexChanged.connect(
            self._on_sel_action_changed
        )
        layout.addWidget(self.sel_actions_group)

        model_group = QGroupBox("Whole model")
        model_layout = QVBoxLayout(model_group)
        model_layout.setSpacing(6)
        model_action_row = QHBoxLayout()
        model_action_row.addWidget(QLabel("Action:"))
        self.model_action_combo = QComboBox()
        for key, text in (
            ("poisson", "Reconstruct Surface (Poisson)"),
            ("loose", "Remove Loose Parts"),
            ("smooth", "Smooth Model"),
            ("simplify", "Simplify"),
            ("place", "Place on Bed"),
        ):
            self.model_action_combo.addItem(text, key)
        model_action_row.addWidget(self.model_action_combo, 1)
        model_layout.addLayout(model_action_row)

        self._model_pages: dict[str, QWidget] = {}

        poisson_page = QWidget()
        poisson_layout = QVBoxLayout(poisson_page)
        poisson_layout.setContentsMargins(0, 0, 0, 0)
        poisson_layout.setSpacing(6)
        poisson_layout.addWidget(
            self._hint_label(
                "Rebuilds the surface from the mesh — closes large holes and bad scans."
            )
        )
        self._model_pages["poisson"] = poisson_page

        loose_page = QWidget()
        loose_layout = QVBoxLayout(loose_page)
        loose_layout.setContentsMargins(0, 0, 0, 0)
        loose_layout.setSpacing(6)
        loose_layout.addWidget(
            self._hint_label(
                "Removes all floating shells except the largest one. Undo restores them."
            )
        )
        self._model_pages["loose"] = loose_page

        smooth_page = QWidget()
        smooth_layout = QVBoxLayout(smooth_page)
        smooth_layout.setContentsMargins(0, 0, 0, 0)
        smooth_layout.setSpacing(6)
        smooth_row = QHBoxLayout()
        smooth_row.addWidget(QLabel("Strength:"))
        self.smooth_combo = QComboBox()
        for label, steps in SMOOTH_PRESETS:
            self.smooth_combo.addItem(label, steps)
        self.smooth_combo.setCurrentIndex(1)
        smooth_row.addWidget(self.smooth_combo, 1)
        smooth_layout.addLayout(smooth_row)
        smooth_layout.addWidget(
            self._hint_label(
                "Smooths the whole model; keeps sharp edges, size and shape."
            )
        )
        self._model_pages["smooth"] = smooth_page

        simplify_page = QWidget()
        simplify_layout = QVBoxLayout(simplify_page)
        simplify_layout.setContentsMargins(0, 0, 0, 0)
        simplify_layout.setSpacing(6)
        dec_row = QHBoxLayout()
        dec_row.addWidget(QLabel("Simplify to:"))
        self.decimate_spin = QSpinBox()
        self.decimate_spin.setRange(1000, 5_000_000)
        self.decimate_spin.setSingleStep(10_000)
        self.decimate_spin.setValue(300_000)
        self.decimate_spin.setSuffix(" tris")
        self.decimate_spin.valueChanged.connect(self._update_decimate_preview)
        dec_row.addWidget(self.decimate_spin, 1)
        simplify_layout.addLayout(dec_row)
        self.decimate_preview = QLabel("")
        self.decimate_preview.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        simplify_layout.addWidget(self.decimate_preview)
        self._model_pages["simplify"] = simplify_page

        place_page = QWidget()
        place_layout = QVBoxLayout(place_page)
        place_layout.setContentsMargins(0, 0, 0, 0)
        place_layout.setSpacing(6)
        place_layout.addWidget(
            self._hint_label(
                "Centers the model on the bed: center XY, bottom at Z = 0."
            )
        )
        self._model_pages["place"] = place_page

        for page in self._model_pages.values():
            model_layout.addWidget(page)

        self.model_apply_btn = QPushButton("Reconstruct Surface")
        self.model_apply_btn.setMinimumHeight(32)
        self.model_apply_btn.clicked.connect(self._apply_model_action)
        model_layout.addWidget(self.model_apply_btn)
        self.model_action_combo.currentIndexChanged.connect(
            self._on_model_action_changed
        )
        layout.addWidget(model_group)

        self.save_btn = QPushButton("Save STL…")
        self.save_btn.setMinimumHeight(38)
        self.save_btn.setStyleSheet(
            "QPushButton { background: #1565c0; color: white; font-weight: 700;"
            " border-radius: 6px; }"
            "QPushButton:hover { background: #1976d2; }"
            "QPushButton:pressed { background: #0d47a1; }"
            "QPushButton:disabled { background: #9e9e9e; }"
        )
        self.save_btn.clicked.connect(self.do_save)
        layout.addWidget(self.save_btn)

        self.log_header, self.log_content, log_layout = self._collapsible(
            "Log", expanded=False
        )
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMinimumHeight(140)
        log_layout.addWidget(self.report)
        layout.addWidget(self.log_header)
        layout.addWidget(self.log_content, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setFixedWidth(400)
        scroll.setFrameShape(QFrame.NoFrame)
        root.addWidget(scroll)

        view_area = QWidget()
        view_layout = QVBoxLayout(view_area)
        view_layout.setContentsMargins(0, 0, 0, 0)
        view_layout.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("topbar")
        topbar.setStyleSheet(
            "#topbar { background: #262626; border-bottom: 1px solid #3c3c3c; }"
        )
        bar = QHBoxLayout(topbar)
        bar.setContentsMargins(8, 6, 10, 6)
        bar.setSpacing(6)
        arrow_qss = (
            "QPushButton { font-size: 18px; font-weight: 700; padding: 0;"
            " min-width: 34px; max-width: 34px; min-height: 28px; max-height: 28px; }"
        )
        self.undo_btn = QPushButton("←")
        self.undo_btn.setStyleSheet(arrow_qss)
        self.undo_btn.setToolTip("Back (Ctrl+Z)")
        self.undo_btn.clicked.connect(self.undo)
        bar.addWidget(self.undo_btn)
        self.redo_btn = QPushButton("→")
        self.redo_btn.setStyleSheet(arrow_qss)
        self.redo_btn.setToolTip("Forward (Ctrl+Y)")
        self.redo_btn.clicked.connect(self.redo)
        bar.addWidget(self.redo_btn)
        self.history_label = QLabel("Original model")
        self.history_label.setStyleSheet("color: #9aa4ad;")
        bar.addWidget(self.history_label)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("Revert to the original model")
        self.reset_btn.clicked.connect(self.reset)
        bar.addWidget(self.reset_btn)
        bar.addStretch(1)
        self.edges_check = QCheckBox("Show edges")
        self.edges_check.toggled.connect(lambda _: self.render_mesh(False))
        bar.addWidget(self.edges_check)
        view_layout.addWidget(topbar)

        self.plotter = QtInteractor(view_area)
        view_layout.addWidget(self.plotter, 1)
        root.addWidget(view_area, 1)
        self.setCentralWidget(central)

    def _collapsible(self, title: str, expanded: bool = True):
        header = QPushButton()
        header.setCheckable(True)
        header.setChecked(expanded)
        header.setStyleSheet(
            "QPushButton { text-align: left; font-weight: 600; color: #999;"
            " background: transparent; border: none; padding: 2px 0; }"
            "QPushButton:hover { color: #ccc; }"
            "QPushButton:pressed { background: transparent; color: #fff; }"
            "QPushButton:checked { background: transparent; color: #ccc;"
            " border: none; }"
            "QPushButton:checked:hover { background: transparent; color: #fff; }"
        )
        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(6)

        def apply(checked: bool):
            content.setVisible(checked)
            header.setText(("▾ " if checked else "▸ ") + title)

        header.toggled.connect(apply)
        apply(expanded)
        return header, content, body

    def _hint_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet("color: #888; font-size: 11px;")
        return label

    @staticmethod
    def _write_check_icon() -> str:
        path = Path(tempfile.gettempdir()) / "meshfix_ui" / "check.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        img = QImage(14, 14, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor("#ffffff"))
        pen.setWidthF(2.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawLine(QPointF(3.0, 7.2), QPointF(5.8, 10.0))
        painter.drawLine(QPointF(5.8, 10.0), QPointF(11.0, 4.0))
        painter.end()
        img.save(str(path))
        return path.as_posix()

    def _on_tool_combo_changed(self, *_):
        tool = self.tool_combo.currentData()
        if tool:
            self.set_tool(tool)

    def _on_sel_action_changed(self, *_):
        action = self.sel_action_combo.currentData()
        if not action:
            return
        for key, page in self._sel_pages.items():
            page.setVisible(key == action)
        self.smooth_edge_check.setVisible(action in ("fill", "close_end"))
        self.sel_apply_btn.setText(SEL_ACTION_LABELS[action])
        self.sel_apply_btn.setToolTip(SEL_ACTION_HINTS[action])

    def _apply_selected_action(self):
        action = self.sel_action_combo.currentData()
        {
            "fill": self.sel_fill,
            "close_end": self.sel_close_end,
            "wall": self.sel_make_wall,
            "smooth": self.sel_smooth,
            "delete": self.sel_delete,
        }[action]()

    def _on_model_action_changed(self, *_):
        action = self.model_action_combo.currentData()
        if not action:
            return
        for key, page in self._model_pages.items():
            page.setVisible(key == action)
        self.model_apply_btn.setText(MODEL_ACTION_LABELS[action])
        self.model_apply_btn.setToolTip(MODEL_ACTION_HINTS[action])

    def _apply_model_action(self):
        action = self.model_action_combo.currentData()
        {
            "poisson": self.do_poisson,
            "loose": self.do_remove_loose_parts,
            "smooth": self.do_smooth,
            "simplify": self.do_decimate,
            "place": self.do_place,
        }[action]()

    def _build_shortcuts(self):
        def shortcut(seq, handler):
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(handler)
            return sc

        self._shortcuts = [
            shortcut(QKeySequence.StandardKey.Undo, self.undo),
            shortcut(QKeySequence.StandardKey.Redo, self.redo),
            shortcut("Ctrl+Shift+Z", self.redo),
            shortcut(QKeySequence(Qt.Key.Key_Escape), self._escape),
            shortcut("V", lambda: self.set_tool("orbit")),
            shortcut("B", lambda: self.set_tool("brush")),
            shortcut("R", lambda: self.set_tool("rect")),
            shortcut("H", lambda: self.set_tool("hole")),
            shortcut("P", lambda: self.set_tool("part")),
        ]

    def _repair_controls(self) -> dict[str, QWidget]:
        return {
            "weld": self.weld_check,
            "fragments": self.fragments_check,
            "fragment_fraction": self.fragment_spin,
            "topology": self.topology_check,
            "fill": self.fill_check,
            "hole_size": self.hole_size_spin,
            "smooth": self.smooth_check,
            "smooth_steps": self.smooth_steps_spin,
            "simplify": self.simplify_check,
            "decimate_threshold": self.decimate_thresh_spin,
            "decimate_target": self.decimate_target_spin,
        }

    def _repair_settings(self) -> dict:
        return {
            "weld": self.weld_check.isChecked(),
            "fragments": self.fragments_check.isChecked(),
            "fragment_fraction": float(self.fragment_spin.value()),
            "topology": self.topology_check.isChecked(),
            "fill": self.fill_check.isChecked(),
            "hole_size": float(self.hole_size_spin.value()),
            "smooth": self.smooth_check.isChecked(),
            "smooth_steps": int(self.smooth_steps_spin.value()),
            "simplify": self.simplify_check.isChecked(),
            "decimate_threshold": int(self.decimate_thresh_spin.value()),
            "decimate_target": int(self.decimate_target_spin.value()),
        }

    def _apply_repair_settings(self, values: dict):
        controls = self._repair_controls()
        for key, value in values.items():
            widget = controls[key]
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            else:
                widget.setValue(value)
        self._on_repair_setting_changed()

    def _load_repair_settings(self):
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        values = {}
        for key, default in REPAIR_DEFAULTS.items():
            if isinstance(default, bool):
                values[key] = settings.value(f"repair/{key}", default, type=bool)
            elif isinstance(default, int):
                values[key] = settings.value(f"repair/{key}", default, type=int)
            else:
                values[key] = settings.value(f"repair/{key}", default, type=float)
        self._apply_repair_settings(values)

    def _save_repair_settings(self):
        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        for key, value in self._repair_settings().items():
            settings.setValue(f"repair/{key}", value)
        settings.sync()

    def _on_repair_setting_changed(self, *_):
        self._update_repair_controls()
        self._update_repair_summary()
        self._save_repair_settings()

    def _reset_repair_settings(self):
        self._apply_repair_settings(REPAIR_DEFAULTS)
        self.log("Auto Repair settings reset to defaults")

    def _update_repair_controls(self):
        free = self._idle
        self.fragment_spin.setEnabled(free and self.fragments_check.isChecked())
        self.hole_size_spin.setEnabled(free and self.fill_check.isChecked())
        self.smooth_steps_spin.setEnabled(free and self.smooth_check.isChecked())
        self.decimate_thresh_spin.setEnabled(free and self.simplify_check.isChecked())
        self.decimate_target_spin.setEnabled(free and self.simplify_check.isChecked())
        for widget in (
            self.weld_check,
            self.fragments_check,
            self.topology_check,
            self.fill_check,
            self.smooth_check,
            self.simplify_check,
            self.repair_reset_btn,
        ):
            widget.setEnabled(free)

    def _update_repair_summary(self):
        parts = []
        if self.weld_check.isChecked():
            parts.append("cleanup")
        if self.fragments_check.isChecked():
            parts.append(f"fragments <{self.fragment_spin.value():g}%")
        if self.topology_check.isChecked():
            parts.append("topology")
        if self.fill_check.isChecked():
            parts.append(f"holes ≤{self.hole_size_spin.value():g} mm")
        if self.smooth_check.isChecked():
            parts.append(f"smooth {int(self.smooth_steps_spin.value())}")
        if self.simplify_check.isChecked():
            parts.append(
                "simplify >"
                + f"{int(self.decimate_thresh_spin.value()):,}".replace(",", " ")
            )
        self.repair_summary.setText(" · ".join(parts) if parts else "All steps off")

    def _build_plotter(self):
        self.plotter.set_background("#eef2f5")
        self.plotter.add_axes()
        self.plotter.installEventFilter(self)
        pts = vtkPoints()
        pts.SetNumberOfPoints(5)
        for i in range(5):
            pts.SetPoint(i, 0.0, 0.0, 0.0)
        lines = vtkCellArray()
        lines.InsertNextCell(5)
        for i in range(5):
            lines.InsertCellPoint(i)
        poly = vtkPolyData()
        poly.SetPoints(pts)
        poly.SetLines(lines)
        coord = vtkCoordinate()
        coord.SetCoordinateSystemToDisplay()
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(poly)
        mapper.SetTransformCoordinate(coord)
        actor = vtkActor2D()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*RECT_COLORS["replace"])
        actor.GetProperty().SetLineWidth(2)
        actor.SetVisibility(0)
        self.plotter.renderer.AddViewProp(actor)
        self._rect_points = pts
        self._rect_poly = poly
        self._rect_actor = actor

    def log(self, text: str):
        self.report.appendPlainText(text)

    def _spin_tick(self):
        self._spin_index = (self._spin_index + 1) % len(SPINNER)
        self.busy_spin.setText(SPINNER[self._spin_index])

    def _update_busy_ui(self):
        active = self._busy or self._analyzing
        if active:
            text = self._op_label if self._busy and self._op_label else "Analyzing model"
            self.busy_label.setText(text + "…")
            if not self._spin_timer.isActive():
                self._spin_timer.start()
            self.busy_frame.setVisible(True)
        else:
            self._spin_timer.stop()
            self.busy_frame.setVisible(False)

    def _update_buttons(self):
        has_mesh = self.mesh is not None
        idle = has_mesh and self._idle
        for btn in (
            self.repair_btn,
            self.model_apply_btn,
            self.save_btn,
            self.reset_btn,
        ):
            btn.setEnabled(idle)
        self.tool_combo.setEnabled(idle)
        self.model_action_combo.setEnabled(idle)
        has_sel = idle and self.selected is not None and bool(self.selected.any())
        for btn in (
            self.sel_apply_btn,
            self.clear_sel_btn,
            self.invert_sel_btn,
        ):
            btn.setEnabled(has_sel)
        self.undo_btn.setEnabled(idle and bool(self.undo_stack))
        self.redo_btn.setEnabled(idle and bool(self.redo_stack))
        undo_label = self.undo_stack[-1][1] if self.undo_stack else ""
        redo_label = self.redo_stack[-1][1] if self.redo_stack else ""
        self.undo_btn.setToolTip(
            f"Back: {undo_label} (Ctrl+Z)" if undo_label else "Back (Ctrl+Z)"
        )
        self.redo_btn.setToolTip(
            f"Forward: {redo_label} (Ctrl+Y)" if redo_label else "Forward (Ctrl+Y)"
        )
        self.history_label.setText(undo_label or "Original model")
        self.undo_sel_btn.setEnabled(idle and bool(self._sel_history))
        self.sel_actions_body.setVisible(has_sel)
        self.sel_actions_hint.setVisible(not has_sel)
        self.sel_action_combo.setEnabled(has_sel)
        self.decimate_spin.setEnabled(idle)
        self.smooth_combo.setEnabled(idle)
        self.sel_smooth_combo.setEnabled(idle)
        self.trim_spin.setEnabled(idle)
        self.close_end_spin.setEnabled(idle)
        self.wall_spin.setEnabled(idle)
        self.wall_dir_combo.setEnabled(idle)
        self.smooth_edge_check.setEnabled(idle)
        self.front_only_check.setEnabled(idle)
        self._update_repair_controls()

    def _run_bg(self, fn, on_done, label: str):
        if self._busy:
            return
        self._op_label = label
        self.log(label + "…")
        worker = Worker(fn, self)
        worker.done.connect(lambda result: self._finish_bg(result, on_done, None))
        worker.failed.connect(lambda msg: self._finish_bg(None, None, msg))
        self._worker = worker
        self._update_busy_ui()
        self._update_buttons()
        worker.start()

    def _finish_bg(self, result, on_done, error):
        worker, self._worker = self._worker, None
        self._op_label = ""
        if worker is not None:
            worker.wait(2000)
        if error is not None:
            self.log(f"Error: {error}")
            QMessageBox.warning(self, "meshfix", f"Operation failed:\n{error}")
        elif on_done is not None:
            on_done(result)
        self._update_busy_ui()
        self._update_buttons()

    def _start_diagnose(self):
        self._diag_token += 1
        token = self._diag_token
        self._diag = None
        mesh = self.mesh
        if mesh is None:
            return
        worker = Worker(lambda: core.diagnose(mesh), self)
        worker.done.connect(lambda result: self._finish_diagnose(token, worker, result))
        worker.failed.connect(lambda msg: self._finish_diagnose(token, worker, None))
        self._diag_workers.append((token, worker))
        self._update_busy_ui()
        self._update_buttons()
        worker.start()

    def _finish_diagnose(self, token, worker, result):
        worker.wait(2000)
        self._diag_workers = [(t, w) for t, w in self._diag_workers if w is not worker]
        if token == self._diag_token and result is not None:
            self._diag = result
        self.update_status()
        self._update_busy_ui()
        self._update_buttons()

    def push_undo(self, label: str = ""):
        if self.mesh is None:
            return
        self.undo_stack.append((self.mesh.copy(), label))
        if len(self.undo_stack) > 10:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _refresh_after_change(self, reset_camera: bool = False):
        self.render_mesh(reset_camera)
        self._diag = None
        self.update_status()
        self._update_decimate_preview()
        self._update_buttons()
        self._start_diagnose()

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
        self._normals = None
        self._part_index = None
        self.selected = np.zeros(len(m.faces), dtype=bool)
        self._sel_history.clear()
        self._gesture_mode = "replace"
        self._gesture_before = None
        self._rect_start = None
        self._hide_rect()
        self.sel_info.setText("Nothing selected")
        self.sel_info.setStyleSheet("color: #aaaaaa;")
        self.plotter.render()

    def update_status(self):
        if self.mesh is None:
            self.status_label.setText("")
            return
        d = self._diag
        if d is None:
            self.status_label.setText(
                "<div style='color:#555'>Analyzing model…</div>"
            )
            return

        def mark(ok: bool) -> str:
            color = "#2e7d32" if ok else "#c62828"
            return f"<span style='color:{color}'>{'✓' if ok else '✗'}</span>"

        holes = str(len(d.holes))
        if d.holes:
            shown = ", ".join(f"{h:.1f}" for h in d.hole_diameters[:4])
            more = "…" if len(d.holes) > 4 else ""
            holes += f" ({shown}{more} mm)"
        if d.print_ready:
            banner = (
                "<div style='background:#e8f5e9;color:#1b5e20;padding:4px 8px;"
                "border-radius:4px;font-weight:700'>PRINT READY</div>"
            )
        else:
            banner = (
                "<div style='background:#fff3e0;color:#e65100;padding:4px 8px;"
                "border-radius:4px;font-weight:700'>NEEDS ATTENTION</div>"
            )
        size = d.size
        html = f"""{banner}
<table cellspacing='4'>
<tr><td>{mark(d.watertight)} Watertight</td><td>{'yes' if d.watertight else 'no'}</td></tr>
<tr><td>{mark(d.components == 1)} Shells</td><td>{d.components}</td></tr>
<tr><td>{mark(not d.holes)} Holes</td><td>{holes}</td></tr>
<tr><td>{mark(d.non_manifold_edges == 0)} Non-manifold edges</td><td>{d.non_manifold_edges}</td></tr>
<tr><td>Triangles</td><td>{d.faces:,}</td></tr>
<tr><td>Volume</td><td>{d.volume:,.1f} mm³</td></tr>
<tr><td>Size</td><td>{size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f} mm</td></tr>
</table>"""
        self.status_label.setText(html.replace(",", " "))

    def _update_decimate_preview(self):
        if self.mesh is None:
            self.decimate_preview.setText("")
            return
        target = int(self.decimate_spin.value())
        before = len(self.mesh.faces)
        after = min(target, before)
        self.decimate_preview.setText(
            f"Before {before:,} → after {after:,}".replace(",", " ")
        )

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Model", "", MODEL_FILTER)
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
            self.log(
                f"Loaded: {Path(path).name} ({len(mesh.faces):,} triangles)".replace(
                    ",", " "
                )
            )

        self._run_bg(work, done, "Loading file")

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
        self.push_undo("Repair")
        mesh = self.mesh
        s = self._repair_settings()
        limit = s["hole_size"]
        fill_enabled = s["fill"]
        params = core.RepairParams(
            min_component_fraction=s["fragment_fraction"] / 100.0,
            max_hole_diameter=limit,
            smooth_iterations=int(s["smooth_steps"]),
            decimate_threshold=int(s["decimate_threshold"]),
            decimate_target=int(s["decimate_target"]),
            weld=s["weld"],
            remove_fragments=s["fragments"],
            repair_non_manifold=s["topology"],
            fill_holes=s["fill"],
            smooth=s["smooth"],
            simplify=s["simplify"],
        )

        def work():
            return core.repair(mesh, params)

        def done(result):
            fixed, report = result
            self.log("— Auto Repair —")
            for step in report.steps:
                self.log("  • " + step)
            if report.skipped:
                self.log("  • Skipped (off): " + ", ".join(report.skipped))
            if len(report.large_components) > 1:
                sizes = ", ".join(str(n) for n in report.large_components[:6])
                answer = QMessageBox.question(
                    self,
                    "meshfix",
                    f"Large shells found: {len(report.large_components)} ({sizes} triangles).\n"
                    "Keep only the largest shell?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer == QMessageBox.Yes:
                    fixed = core.keep_largest_component(fixed)
                    self.log("  • Kept only the largest shell")
            self.set_mesh(fixed)
            if fill_enabled and report.holes_left > 0:
                answer = QMessageBox.question(
                    self,
                    "meshfix",
                    f"Holes larger than {limit:g} mm left open: {report.holes_left}.\n"
                    "Close them with surface reconstruction (Poisson)?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if answer == QMessageBox.Yes:
                    self.do_poisson()

        self._run_bg(work, done, "Repairing model")

    def do_smooth(self):
        if self.mesh is None or self._busy:
            return
        iterations = int(self.smooth_combo.currentData())
        self.push_undo("Smooth")
        mesh = self.mesh

        def work():
            return core.taubin_smooth(mesh, iterations=iterations)

        self._run_bg(
            work,
            lambda res: self._apply_result(
                res, f"Smoothed: shape kept, {iterations} steps"
            ),
            "Smoothing (shape kept)",
        )

    def do_decimate(self):
        if self.mesh is None or self._busy:
            return
        target = int(self.decimate_spin.value())
        if len(self.mesh.faces) <= target:
            self.log("Simplification is not needed: triangle count is already below the target")
            return
        self.push_undo("Simplify")
        mesh = self.mesh
        before = len(mesh.faces)

        def work():
            return core.decimate(mesh, target)

        self._run_bg(
            work,
            lambda res: self._apply_result(
                res,
                f"Simplified: {before:,} → {len(res.faces):,} triangles".replace(",", " "),
            ),
            "Simplifying mesh",
        )

    def do_poisson(self):
        if self.mesh is None or self._busy:
            return
        self.push_undo("Poisson")
        mesh = self.mesh

        def work():
            return core.reconstruct_poisson(mesh, depth=8)

        self._run_bg(
            work,
            lambda res: self._apply_result(
                res,
                f"Reconstructed: {len(res.faces):,} triangles".replace(",", " "),
            ),
            "Reconstructing surface (Poisson)",
        )

    def do_place(self):
        if self.mesh is None or self._busy:
            return
        self.push_undo("Place")
        self._apply_result(core.place_on_bed(self.mesh), "Model placed on bed")
        self.plotter.reset_camera()
        self.plotter.render()

    def do_remove_loose_parts(self):
        if self.mesh is None or self._busy:
            return
        self.push_undo("Loose Parts")
        mesh = self.mesh

        def work():
            return core.remove_loose_parts(mesh)

        def done(result):
            fixed, shells, faces = result
            if shells == 0:
                if self.undo_stack:
                    self.undo_stack.pop()
                self.log("No loose parts found")
                self._update_buttons()
                return
            self._apply_result(
                fixed,
                f"Removed loose parts: {shells} shells ({faces:,} triangles)".replace(
                    ",", " "
                ),
            )

        self._run_bg(work, done, "Removing loose parts")

    def _apply_fill(self, result):
        mesh, count = result
        if count == 0:
            if self.undo_stack:
                self.undo_stack.pop()
            self.log("No holes found in the selected area")
            self._update_buttons()
            return
        self._apply_result(mesh, f"Filled holes: {count}")

    def sel_fill(self):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        mask = self.selected.copy()
        mesh = self.mesh
        trim = float(self.trim_spin.value())
        smooth = self.smooth_edge_check.isChecked()
        self.push_undo("Fill Hole")
        self._run_bg(
            lambda: core.fill_holes(
                mesh, face_mask=mask, trim_mm=trim, smooth_edge=smooth
            ),
            self._apply_fill,
            "Filling holes",
        )

    def sel_close_end(self):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        mask = self.selected.copy()
        mesh = self.mesh
        length = float(self.close_end_spin.value())
        smooth = self.smooth_edge_check.isChecked()
        self.push_undo("Close End")
        self._run_bg(
            lambda: core.close_end(
                mesh, face_mask=mask, length=length, smooth_edge=smooth
            ),
            lambda res: self._apply_close_end(res, length),
            "Closing end",
        )

    def _apply_close_end(self, result, length: float):
        mesh, count = result
        if count == 0:
            if self.undo_stack:
                self.undo_stack.pop()
            self.log("No open boundary found in the selected area")
            self._update_buttons()
            return
        self._apply_result(mesh, f"Closed ends: {count} (extended {length:g} mm)")

    def sel_make_wall(self):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        mask = self.selected.copy()
        mesh = self.mesh
        thickness = float(self.wall_spin.value())
        direction = self.wall_dir_combo.currentData()
        self.push_undo("Make Wall")
        self._run_bg(
            lambda: core.make_wall(
                mesh, mask, thickness=thickness, direction=direction
            ),
            lambda res: self._apply_result(
                res,
                f"Wall: {thickness:g} mm {direction} ({int(mask.sum())} faces)",
            ),
            "Making wall",
        )

    def sel_smooth(self):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        mask = self.selected.copy()
        mesh = self.mesh
        iterations = int(self.sel_smooth_combo.currentData())
        self.push_undo("Smooth Sel")
        self._run_bg(
            lambda: core.smooth_selected(mesh, mask, iterations=iterations),
            lambda res: self._apply_result(
                res, f"Selection smoothed: shape kept, {iterations} steps"
            ),
            "Smoothing selection",
        )

    def sel_delete(self):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        mask = self.selected.copy()
        mesh = self.mesh
        self.push_undo("Delete Faces")
        self._run_bg(
            lambda: core.delete_faces(mesh, mask),
            lambda res: self._apply_result(
                res, f"Deleted faces: {int(mask.sum()):,}".replace(",", " ")
            ),
            "Deleting faces",
        )

    def sel_undo(self):
        if self.mesh is None or not self._sel_history:
            return
        self.selected = self._sel_history.pop()
        self._update_selection()

    def sel_clear(self):
        if self.mesh is None or self.selected is None:
            return
        if self.selected.any():
            self._push_sel_history(self.selected)
        self.selected[:] = False
        self._update_selection()

    def sel_invert(self):
        if self.mesh is None or self.selected is None:
            return
        self._push_sel_history(self.selected)
        self.selected = ~self.selected
        self._update_selection()

    def undo(self):
        if self._busy or not self.undo_stack:
            return
        mesh, label = self.undo_stack.pop()
        self.redo_stack.append((self.mesh.copy(), label))
        self.mesh = mesh
        self._refresh_after_change()
        self.log(f"Undo: {label}" if label else "Undo")

    def redo(self):
        if self._busy or not self.redo_stack:
            return
        mesh, label = self.redo_stack.pop()
        self.undo_stack.append((self.mesh.copy(), label))
        self.mesh = mesh
        self._refresh_after_change()
        self.log(f"Redo: {label}" if label else "Redo")

    def reset(self):
        if self._busy or self.original is None:
            return
        self.push_undo("Reset")
        self.mesh = self.original.copy()
        self._refresh_after_change(True)
        self.log("Reset to original model")

    def do_save(self):
        if self.mesh is None or self._busy:
            return
        src = Path(self.mesh.source) if self.mesh.source else Path("model.stl")
        default = src.with_name(src.stem + "_fixed.stl")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save STL", str(default), "STL (*.stl)"
        )
        if not path:
            return
        if not path.lower().endswith(".stl"):
            path += ".stl"
        d = self._diag or core.diagnose(self.mesh)
        if not d.print_ready:
            answer = QMessageBox.question(
                self,
                "meshfix",
                "The model is not print-ready (see issues above). Save anyway?",
            )
            if answer != QMessageBox.Yes:
                return
        try:
            core.save_stl(self.mesh, path)
        except Exception as exc:
            QMessageBox.warning(self, "meshfix", f"Could not save:\n{exc}")
            return
        self.log(f"Saved: {path}")

    def set_tool(self, tool: str):
        if self._busy:
            return
        self.tool = tool
        idx = self.tool_combo.findData(tool)
        if idx >= 0 and self.tool_combo.currentIndex() != idx:
            self.tool_combo.blockSignals(True)
            self.tool_combo.setCurrentIndex(idx)
            self.tool_combo.blockSignals(False)
        self.tool_hint.setText(TOOL_HINTS.get(tool, ""))
        if tool != "brush":
            self._picking = False
        self._rect_start = None
        self._hide_rect()
        self._orbiting = False
        self.plotter.setCursor(Qt.CrossCursor if tool != "orbit" else Qt.ArrowCursor)

    def _escape(self):
        self._picking = False
        self._rect_start = None
        self._hide_rect()
        self._orbiting = False
        self._gesture_before = None
        if self.tool != "orbit":
            self.set_tool("orbit")

    @staticmethod
    def _mode_from_modifiers(modifiers) -> str:
        if modifiers & Qt.ControlModifier:
            return "add"
        if modifiers & Qt.AltModifier:
            return "subtract"
        return "replace"

    def _push_sel_history(self, mask: np.ndarray):
        self._sel_history.append(mask.copy())
        if len(self._sel_history) > 30:
            self._sel_history.pop(0)

    def _commit_selection_gesture(self):
        before, self._gesture_before = self._gesture_before, None
        if before is None or self.selected is None:
            return
        if not np.array_equal(before, self.selected):
            self._push_sel_history(before)
            self._update_buttons()

    def _apply_selection_mask(self, mask: np.ndarray):
        if self.selected is None:
            self.selected = np.zeros(len(self.mesh.faces), dtype=bool)
        if self._gesture_mode == "replace":
            self.selected = mask.copy()
        elif self._gesture_mode == "add":
            self.selected = self.selected | mask
        else:
            self.selected = self.selected & ~mask
        self._commit_selection_gesture()
        self._update_selection()

    def _ensure_tree(self):
        if self._tree is None and self.mesh is not None:
            v = self.mesh.vertices
            f = self.mesh.faces
            self._centers = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0
            self._tree = cKDTree(self._centers)
            tri = v[f]
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            lengths = np.linalg.norm(cross, axis=1, keepdims=True)
            self._normals = np.divide(cross, np.where(lengths > 0, lengths, 1.0))

    def _camera_view(self) -> tuple[bool, np.ndarray]:
        cam = self.plotter.renderer.GetActiveCamera()
        if cam.GetParallelProjection():
            return True, np.array(cam.GetDirectionOfProjection(), dtype=float)
        return False, np.array(cam.GetPosition(), dtype=float)

    def _front_mask(self, mask: np.ndarray) -> np.ndarray:
        if not self.front_only_check.isChecked():
            return mask
        parallel, vec = self._camera_view()
        if parallel:
            return core.front_facing(self.mesh, mask, view_dir=vec)
        return core.front_facing(self.mesh, mask, eye=vec)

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
        return self.brush_px * self.plotter.devicePixelRatioF() * world_per_px

    def _vtk_pos(self, pos) -> tuple[int, int]:
        scale = self.plotter.devicePixelRatioF()
        return (
            round(pos.x() * scale),
            round((self.plotter.height() - pos.y() - 1) * scale),
        )

    def eventFilter(self, obj, event):
        if obj is self.plotter and self._selection_event(event):
            return True
        return super().eventFilter(obj, event)

    def _selection_event(self, event) -> bool:
        et = event.type()
        if et in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
            if event.button() == Qt.LeftButton:
                return self._selection_press(
                    *self._vtk_pos(event.position()), event.modifiers()
                )
            if event.button() == Qt.RightButton and self.tool != "orbit":
                self._orbiting = True
                self._orbit_pos = event.position()
                return True
            return False
        if et == QEvent.MouseMove:
            pos = event.position()
            if self._orbiting:
                dx = pos.x() - self._orbit_pos.x()
                dy = pos.y() - self._orbit_pos.y()
                self._orbit_pos = pos
                self._orbit(dx, dy)
                return True
            if self.tool == "brush" and self._picking:
                self._paint_brush(*self._vtk_pos(pos))
                return True
            if self.tool == "rect" and self._rect_start is not None:
                x0, y0 = self._rect_start
                x, y = self._vtk_pos(pos)
                self._show_rect(x0, y0, x, y, self._gesture_mode)
                return True
            return False
        if et == QEvent.MouseButtonRelease:
            if event.button() == Qt.LeftButton:
                return self._selection_release(*self._vtk_pos(event.position()))
            if event.button() == Qt.RightButton and self._orbiting:
                self._orbiting = False
                return True
        return False

    def _selection_press(self, x: int, y: int, modifiers=Qt.NoModifier) -> bool:
        if self.mesh is None or self._busy or self.tool == "orbit":
            return False
        self._gesture_mode = self._mode_from_modifiers(modifiers)
        self._gesture_before = (
            self.selected.copy()
            if self.selected is not None
            else np.zeros(len(self.mesh.faces), dtype=bool)
        )
        if self.tool == "rect":
            self._rect_start = (x, y)
        elif self.tool == "brush":
            self._picking = True
            self._brush_touched = False
            self._paint_brush(x, y)
        elif self.tool == "hole":
            self._pick_hole(x, y)
        elif self.tool == "part":
            self._pick_part(x, y)
        return True

    def _selection_release(self, x: int, y: int) -> bool:
        if self.mesh is None or self.tool == "orbit":
            return False
        if self.tool == "rect" and self._rect_start is not None:
            x0, y0 = self._rect_start
            self._rect_start = None
            self._hide_rect()
            self._select_rect(min(x0, x), min(y0, y), max(x0, x), max(y0, y))
        elif self.tool == "brush" and self._picking:
            self._commit_selection_gesture()
        self._picking = False
        return True

    def _orbit(self, dx: float, dy: float):
        ren = self.plotter.renderer
        cam = ren.GetActiveCamera()
        cam.Azimuth(-dx * 0.35)
        cam.Elevation(dy * 0.35)
        cam.OrthogonalizeViewUp()
        ren.ResetCameraClippingRange()
        self.plotter.render()

    def _show_rect(self, x0: float, y0: float, x1: float, y1: float, mode: str):
        if self._rect_actor is None:
            return
        pts = self._rect_points
        pts.SetPoint(0, x0, y0, 0.0)
        pts.SetPoint(1, x1, y0, 0.0)
        pts.SetPoint(2, x1, y1, 0.0)
        pts.SetPoint(3, x0, y1, 0.0)
        pts.SetPoint(4, x0, y0, 0.0)
        pts.Modified()
        self._rect_poly.Modified()
        color = RECT_COLORS.get(mode, RECT_COLORS["replace"])
        self._rect_actor.GetProperty().SetColor(*color)
        self._rect_actor.SetVisibility(1)
        self.plotter.render()

    def _hide_rect(self):
        if self._rect_actor is not None and self._rect_actor.GetVisibility():
            self._rect_actor.SetVisibility(0)
            self.plotter.render()

    def _paint_brush(self, x: int, y: int):
        cell, pos = self._pick(x, y)
        if cell is None:
            return
        self._ensure_tree()
        idx = np.asarray(
            self._tree.query_ball_point(pos, self._brush_world_radius()), dtype=np.int64
        )
        if not len(idx):
            return
        if self.front_only_check.isChecked():
            parallel, vec = self._camera_view()
            if parallel:
                dots = self._normals[idx] @ (-vec)
            else:
                dots = np.einsum(
                    "ij,ij->i", self._normals[idx], vec - self._centers[idx]
                )
            idx = idx[dots > 0.0]
            if not len(idx):
                return
        if self.selected is None:
            self.selected = np.zeros(len(self.mesh.faces), dtype=bool)
        if self._gesture_mode == "replace":
            if not self._brush_touched:
                self.selected[:] = False
                self._brush_touched = True
            self.selected[idx] = True
        elif self._gesture_mode == "add":
            self.selected[idx] = True
        else:
            self.selected[idx] = False
        self._update_selection()

    def _select_rect(self, x0: float, y0: float, x1: float, y1: float):
        if x1 - x0 < 2 and y1 - y0 < 2:
            self._gesture_before = None
            return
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
        self._apply_selection_mask(self._front_mask(mask))

    def _pick_hole(self, x: int, y: int):
        cell, pos = self._pick(x, y)
        if cell is None:
            self._gesture_before = None
            return
        loops = core.boundary_loops(self.mesh.faces, len(self.mesh.vertices))
        if not loops:
            self._gesture_before = None
            self.log("No holes found")
            return
        best = min(
            loops,
            key=lambda loop: float(
                np.min(np.linalg.norm(self.mesh.vertices[loop] - pos, axis=1))
            ),
        )
        mask = np.isin(self.mesh.faces, best).any(axis=1)
        self._apply_selection_mask(mask)

    def _pick_part(self, x: int, y: int):
        cell, pos = self._pick(x, y)
        if cell is None:
            self._gesture_before = None
            return
        if self._part_index is None or self._part_index.mesh is not self.mesh:
            self._part_index = core.PartIndex(self.mesh)
        mask = self._part_index.region(int(cell))
        self._apply_selection_mask(self._front_mask(mask))

    def _update_selection(self):
        count = int(self.selected.sum()) if self.selected is not None else 0
        if count:
            self.sel_info.setText(f"Selected faces: {count:,}".replace(",", " "))
            self.sel_info.setStyleSheet("color: #ff8a65; font-weight: 600;")
        else:
            self.sel_info.setText("Nothing selected")
            self.sel_info.setStyleSheet("color: #aaaaaa;")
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
        for _, worker in list(self._diag_workers):
            worker.wait(2000)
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
    try:
        import pyi_splash
    except ImportError:
        pass
    else:
        pyi_splash.close()
    args = [a for a in sys.argv[1:] if Path(a).suffix.lower() in MODEL_SUFFIXES]
    if args:
        QTimer.singleShot(100, lambda: window.open_path(args[0]))
    sys.exit(app.exec())

from __future__ import annotations

import sys
import tempfile
from html import escape
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6.QtCore import (
    QEvent,
    QPointF,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor
from scipy.spatial import cKDTree
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPlane, vtkPolyData
from vtkmodules.vtkRenderingCore import (
    vtkActor2D,
    vtkCellPicker,
    vtkCoordinate,
    vtkPolyDataMapper2D,
)

from . import actions, ai, core, problems as problems_mod, settings as settings_store
from .ui_state import DocumentState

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
class DecimalSpinBox(QDoubleSpinBox):
    @staticmethod
    def _fix(text: str) -> str:
        if "," in text and "." not in text:
            return text.replace(",", ".")
        return text

    def validate(self, text, pos):
        return super().validate(self._fix(text), pos)

    def valueFromText(self, text):
        return super().valueFromText(self._fix(text))

    def fixup(self, text):
        return super().fixup(self._fix(text))


SETTINGS_ORG = "meshfix"
SETTINGS_APP = "meshfix"


def _settings() -> QSettings:
    return QSettings(
        QSettings.defaultFormat(),
        QSettings.Scope.UserScope,
        SETTINGS_ORG,
        SETTINGS_APP,
    )
NARROW_WIDTH = 1200
REPLACE_WIDTH = 840
TOOL_STATUS = {
    "orbit": "Inspect · drag to rotate",
    "brush": "Brush · drag to paint",
    "rect": "Box · drag to select",
    "hole": "Hole · click a hole",
    "part": "Part · click a face",
    "measure_distance": "Measure · click two points",
    "measure_angle": "Measure · click three points",
    "measure_diameter": "Measure · click three points",
    "measure_thickness": "Measure · click the outer surface",
}
REPAIR_DEFAULTS = {
    "weld": True,
    "fragments": True,
    "fragment_fraction": 1.0,
    "topology": True,
    "intersections": True,
    "fill": True,
    "hole_size": 3.0,
    "smooth": True,
    "smooth_steps": 10,
    "simplify": True,
    "decimate_threshold": 300_000,
    "decimate_target": 300_000,
}
def repair_stage_summary(report) -> str:
    ops = [
        op
        for op in (getattr(report, "operations", None) or [])
        if isinstance(op, dict)
    ]
    applied = [op for op in ops if op.get("status") == "applied"]
    skipped = [op for op in ops if op.get("status") == "skipped"]
    rolled = [op for op in ops if op.get("status") == "rolled_back"]
    failed = [op for op in ops if op.get("status") == "failed"]
    parts = [f"{len(applied)} applied"]
    if skipped:
        parts.append(f"{len(skipped)} skipped")
    if rolled:
        parts.append(f"{len(rolled)} rolled back")
    if failed:
        parts.append(f"{len(failed)} failed")
    summary = "Stages: " + ", ".join(parts)
    before = getattr(report, "before", None)
    after = getattr(report, "after", None)
    if before is not None and after is not None:
        summary += (
            f"; triangles {before.faces} → {after.faces}"
            f"; holes {len(before.holes)} → {len(after.holes)}"
            f"; self-intersections {before.self_intersections} → "
            f"{after.self_intersections}"
        )
    not_applied = [
        str(op.get("name")) for op in rolled + failed if op.get("name")
    ]
    if not_applied:
        summary += "; not applied: " + ", ".join(not_applied)
    return summary


TOOL_HINTS = {
    "orbit": "No selection mode: drag to rotate, Shift+right-drag or middle-drag to pan, wheel zooms to the cursor. Pick a mode above; Esc clears it.",
    "brush": "Brush: drag over the model · [ ] size · Ctrl adds · Alt removes · right-drag rotates · Shift+right-drag pans",
    "rect": "Box: drag a rectangle · Ctrl adds · Alt removes · right-drag rotates · Shift+right-drag pans",
    "hole": "Hole: click a hole · Ctrl adds · Alt removes · right-drag rotates · Shift+right-drag pans",
    "part": "Part: click a face to select its smooth piece · Ctrl adds · Alt removes · right-drag rotates",
    "measure_distance": "Distance: click two points on the surface. View only; not a manufacturing control.",
    "measure_angle": "Angle: click three points; the second one is the vertex. View only; not a manufacturing control.",
    "measure_diameter": "Diameter: click three points on a circular edge. View only; not a manufacturing control.",
    "measure_thickness": "Thickness: click the outer surface; the distance to the first exit along the inward normal is approximate. Not a manufacturing control.",
}
TOOL_TIPS = {
    "brush": "Brush (B): paint faces under the cursor",
    "rect": "Box (R): drag a rectangle to select faces",
    "hole": "Hole (H): click a hole to select its rim",
    "part": "Part (P): click a face to select its smooth piece",
}
MEASURE_TOOLS = {
    "measure_distance": ("Distance", "Distance: click two points on the surface"),
    "measure_angle": ("Angle", "Angle: click three points, the second is the vertex"),
    "measure_diameter": ("Diameter", "Diameter: click three points on a circular edge"),
    "measure_thickness": (
        "Thickness",
        "Thickness: click the outer surface to measure to the first exit along the inward normal (approximate)",
    ),
}
RIBBON_CATEGORIES = (
    ("edit", "Editing"),
    ("select", "Selection"),
    ("transform", "Transform"),
    ("measure", "Measure"),
    ("view", "View"),
)
RIBBON_EDIT_GROUPS = (
    (
        "Restore",
        (
            ("Fill holes", "Fill all holes up to the size limit", "do_fill_holes_all"),
            ("Close ends", "Close open ends and pipes", "do_close_ends_all"),
            ("MeshFix", "Fix intersections and damaged topology", "do_meshfix"),
            ("Poisson", "Reconstruct the whole surface (closes openings)", "do_poisson"),
        ),
    ),
    (
        "Surface",
        (
            ("Smooth", "Shape-preserving smoothing", "do_smooth"),
            ("Simplify", "Reduce the triangle count", "do_decimate"),
            ("Remesh", "Rebuild the mesh with a new edge length", "do_remesh"),
        ),
    ),
    (
        "Geometry",
        (
            ("Make wall", "Give the surface a thickness", "do_make_wall_all"),
            ("Cut", "Cut with a plane and cap the section", "do_plane_cut"),
            ("Delete faces", "Delete the selected faces", "sel_delete"),
        ),
    ),
    (
        "Cleanup",
        (
            ("Loose parts", "Keep only the largest shell", "do_remove_loose_parts"),
            ("Spikes", "Pull single spikes back to the surface", "do_remove_spikes"),
            ("Fix normals", "Make normals consistent and outward", "do_fix_normals"),
        ),
    ),
)
SEL_ACTION_LABELS = {
    "fill": "Fill Hole",
    "close_end": "Close End",
    "wall": "Make Wall",
    "smooth": "Smooth Selected",
    "simplify": "Simplify Selected",
    "remesh": "Remesh Selected",
    "delete": "Delete Selected Faces",
}
SEL_ACTION_HINTS = {
    "fill": "Fill the hole touched by the selection flush with the surface",
    "close_end": "Extrude the selected opening by the end length and cap it",
    "wall": "Turn the selected faces into a closed wall of the chosen thickness",
    "smooth": "Smooth only the selected faces; keeps sharp edges, size and shape",
    "simplify": "Simplify only the selected faces; the rest of the mesh stays untouched",
    "remesh": "Rebuild only the selected faces with the target edge length",
    "delete": "Delete the selected faces (Undo restores them)",
}
MODEL_ACTION_LABELS = {
    "fill_all": "Fill Holes",
    "close_all": "Close Ends",
    "wall_all": "Make Wall",
    "poisson": "Reconstruct Surface",
    "loose": "Remove Loose Parts",
    "smooth": "Smooth Model",
    "simplify": "Simplify",
    "move": "Move",
    "rotate": "Rotate",
    "scale": "Scale",
    "place": "Place on Ground",
    "plane_cut": "Cut by Plane + Cap",
    "remesh": "Remesh (isotropic)",
    "normals": "Fix Normals",
    "meshfix": "Fix with MeshFix",
    "spikes": "Remove Spikes",
}
MODEL_ACTION_HINTS = {
    "fill_all": "Fill holes in the whole model (no selection needed); Max hole keeps large real openings open",
    "close_all": "Cap every open boundary of the whole model; End length extrudes it first",
    "wall_all": "Turn the whole open surface into a closed wall of the chosen thickness",
    "poisson": "Rebuild the surface from the mesh — closes large holes and bad scans",
    "loose": "Removes all floating shells except the largest one. Undo restores them.",
    "smooth": "Smooth the whole model; keeps sharp edges, size and shape",
    "simplify": "Reduce the triangle count to the target; keeps shape and watertightness",
    "move": "Shift the whole model by the offset in mm along X, Y and Z",
    "rotate": "Rotate the whole model around its bounding-box center: X, then Y, then Z in degrees",
    "scale": "Scale the whole model uniformly around its bounding-box center, in percent",
    "place": "Center the model in XY with its lowest point at Z = 0",
    "plane_cut": "Cut the model with a plane and cap the cut with faces",
    "remesh": "Rebuild the surface with uniform triangles about the target edge length",
    "normals": "Make all faces point consistently outward (fixes inverted normals)",
    "meshfix": "Repair self-intersections and broken topology with MeshFix",
    "spikes": "Pull needle vertices back to their neighbours (removes spikes)",
}
SMART_SELECTS = [
    ("defects", "Defect holes"),
    ("holes", "All holes"),
    ("boundary", "Open boundary"),
    ("sharp", "Sharp edges (rim)"),
    ("planar", "Flat faces"),
    ("planar_largest", "Largest flat face"),
    ("front", "Front side (facing view)"),
    ("outer", "Outer surface"),
    ("inner", "Inner / recessed"),
    ("rough", "Rough scan (noise)"),
    ("spikes", "Spikes"),
    ("selfint", "Self-intersections"),
    ("nonmanifold", "Non-manifold places"),
    ("shell_largest", "Largest shell"),
    ("shell_others", "Other shells"),
]


class Worker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self):
        fn = self._fn
        self._fn = None
        try:
            result = fn()
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.done.emit(result)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("meshfix — mesh repair")
        self.resize(1440, 900)
        self.setAcceptDrops(True)

        self.doc = DocumentState()
        self._pending_label: str | None = None
        self._preview_show_before = False
        self._deviation_scalars: np.ndarray | None = None
        self._deviation_error: str | None = None
        self._deviation_key: tuple | None = None
        self._protected: list[core.LoopSnapshot] = []
        self._problems: list[problems_mod.Problem] = []
        self._problem_camera: tuple | None = None
        self._problem_sel: str | None = None
        self._history_sig: tuple | None = None
        self._measure_pts: list[np.ndarray] = []
        self._measure_result = ""
        self._measure_actors: list = []
        self._measure_text_actor = None
        self._section_flip = False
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
        self._orbiting = False
        self._orbit_pos = (0.0, 0.0)
        self._panning = False
        self._pan_pos = (0.0, 0.0)
        self._worker: Worker | None = None
        self._op_label = ""
        self._diag_workers: list[tuple[int, Worker]] = []
        self._diag_cache: dict[int, core.Diagnostics] = {}
        self._spin_index = 0
        self._mesh_actor = None
        self._last_repair_summary = ""
        self._ai_history: list[dict] = []
        self._ai_workers: list[Worker] = []
        self._ai_suggestion: ai.AISuggestion | None = None
        self._ai_agent: dict | None = None
        self._ai_gen = 0
        self._narrow_params = False
        self._layout_mode = ""
        self._responsive_ready = False

        self._build_ui()
        self._on_sel_action_changed()
        self._on_model_action_changed()
        self._build_plotter()
        self._build_shortcuts()
        for spin in self.findChildren(QDoubleSpinBox):
            spin.installEventFilter(self)
        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(120)
        self._spin_timer.timeout.connect(self._spin_tick)
        self._update_busy_ui()
        self._update_buttons()

    @property
    def _busy(self) -> bool:
        return self.doc.busy

    @property
    def _analyzing(self) -> bool:
        return self.doc.analyzing

    @property
    def _idle(self) -> bool:
        return not self._busy and not self._analyzing

    @property
    def _ai_busy(self) -> bool:
        return bool(self._ai_workers) or self._ai_agent is not None

    @property
    def mesh(self) -> core.Mesh | None:
        return self.doc.mesh

    @mesh.setter
    def mesh(self, value: core.Mesh | None):
        self.doc.mesh = value

    @property
    def original(self) -> core.Mesh | None:
        return self.doc.original

    @original.setter
    def original(self, value: core.Mesh | None):
        self.doc.original = value

    @property
    def selected(self) -> np.ndarray | None:
        return self.doc.selection

    @selected.setter
    def selected(self, value: np.ndarray | None):
        self.doc.selection = value

    @property
    def _sel_history(self) -> list[np.ndarray]:
        return self.doc.sel_history

    @property
    def _diag(self) -> core.Diagnostics | None:
        return self.doc.diag

    @_diag.setter
    def _diag(self, value: core.Diagnostics | None):
        self.doc.diag = value

    @property
    def _file_name(self) -> str:
        return self.doc.file_name

    @_file_name.setter
    def _file_name(self, value: str):
        self.doc.file_name = value

    @property
    def undo_stack(self) -> list[tuple[core.Mesh, str]]:
        return [(step.mesh, step.label) for step in self.doc.undo_stack]

    @property
    def redo_stack(self) -> list[tuple[core.Mesh, str]]:
        return [(step.mesh, step.label) for step in self.doc.redo_stack]

    def _build_ui(self):
        settings_store.migrate(_settings())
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
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        root = QHBoxLayout()
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        outer.addLayout(root, 1)

        panel = QWidget()
        panel.setMinimumWidth(280)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        title = QLabel("meshfix")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        subtitle = QLabel("Mesh repair")
        subtitle.setStyleSheet("color: #999;")
        header_row.addWidget(title)
        header_row.addWidget(subtitle, 0, Qt.AlignmentFlag.AlignBottom)
        header_row.addStretch(1)
        layout.addLayout(header_row)

        self.open_btn = QPushButton("Open Model…")
        self.open_btn.setToolTip("Open a model (Ctrl+O)")
        self.open_btn.clicked.connect(self.open_dialog)

        self.file_label = QLabel("No model loaded — drop an STL / OBJ / PLY file here")
        self.file_label.setWordWrap(True)
        self.file_label.setStyleSheet("color: #999;")
        layout.addWidget(self.file_label)

        self.inspector_tabs = QTabWidget()
        self.inspector_tabs.setDocumentMode(True)
        self.inspector_tabs.setStyleSheet(
            "QTabWidget::pane { border: none; }"
            "QTabBar::tab { padding: 6px 10px; background: transparent;"
            " color: #999; border-bottom: 2px solid transparent; }"
            "QTabBar::tab:selected { color: #fff; border-bottom: 2px solid #1976d2; }"
            "QTabBar::tab:hover { color: #ddd; }"
        )
        layout.addWidget(self.inspector_tabs, 1)

        repair_page_layout = self._add_inspector_tab("diagnostics", "Diagnostics")

        self.problems_header, self.problems_content, problems_layout = (
            self._collapsible("Problems")
        )
        self.problems_summary = QLabel("No analysis yet")
        self.problems_summary.setWordWrap(True)
        self.problems_summary.setStyleSheet("color: #9aa4ad; font-size: 11px;")
        problems_layout.addWidget(self.problems_summary)
        self.problems_tree = QTreeWidget()
        self.problems_tree.setHeaderHidden(True)
        self.problems_tree.setMinimumHeight(120)
        self.problems_tree.currentItemChanged.connect(self._on_problem_selected)
        self.problems_tree.itemDoubleClicked.connect(lambda *_: self._problem_show())
        problems_layout.addWidget(self.problems_tree)
        problem_btns = QHBoxLayout()
        problem_btns.setSpacing(4)
        self.problem_show_btn = QPushButton("Show")
        self.problem_show_btn.setToolTip("Zoom to this problem with a margin")
        self.problem_show_btn.clicked.connect(self._problem_show)
        problem_btns.addWidget(self.problem_show_btn)
        self.problem_back_btn = QPushButton("Back to view")
        self.problem_back_btn.setToolTip("Restore the camera from before Show")
        self.problem_back_btn.clicked.connect(self._problem_back)
        problem_btns.addWidget(self.problem_back_btn)
        self.problem_select_btn = QPushButton("Select")
        self.problem_select_btn.setToolTip(
            "Put this problem's faces into the working selection"
        )
        self.problem_select_btn.clicked.connect(self._problem_select)
        problem_btns.addWidget(self.problem_select_btn)
        problems_layout.addLayout(problem_btns)
        problem_btns2 = QHBoxLayout()
        problem_btns2.setSpacing(4)
        self.problem_protect_btn = QPushButton("Protect")
        self.problem_protect_btn.setToolTip(
            "Keep this contour open: Auto Repair and Fill Holes will not fill it"
        )
        self.problem_protect_btn.clicked.connect(self._problem_toggle_protect)
        problem_btns2.addWidget(self.problem_protect_btn)
        self.problem_fill_btn = QPushButton("Fill this contour")
        self.problem_fill_btn.setToolTip(
            "Fill only this contour with the current trim, smooth edge and fair settings"
        )
        self.problem_fill_btn.clicked.connect(self._problem_fill)
        problem_btns2.addWidget(self.problem_fill_btn)
        problems_layout.addLayout(problem_btns2)
        self.problems_hint = QLabel("")
        self.problems_hint.setWordWrap(True)
        self.problems_hint.setStyleSheet("color: #888; font-size: 11px;")
        problems_layout.addWidget(self.problems_hint)
        protection_row = QHBoxLayout()
        protection_row.setSpacing(4)
        self.protection_label = QLabel("Protected contours: none")
        self.protection_label.setWordWrap(True)
        self.protection_label.setStyleSheet("color: #9aa4ad; font-size: 11px;")
        protection_row.addWidget(self.protection_label, 1)
        self.recheck_protect_btn = QPushButton("Re-check protection")
        self.recheck_protect_btn.setToolTip(
            "Drop protected contours that no longer match any open boundary"
        )
        self.recheck_protect_btn.setVisible(False)
        self.recheck_protect_btn.clicked.connect(self._recheck_protection)
        protection_row.addWidget(self.recheck_protect_btn)
        problems_layout.addLayout(protection_row)
        repair_page_layout.addWidget(self.problems_header)
        repair_page_layout.addWidget(self.problems_content)

        self.repair_header, self.repair_content, repair_layout = self._collapsible(
            "Auto Repair"
        )
        self.repair_summary = QLabel("")
        self.repair_summary.setWordWrap(True)
        self.repair_summary.setStyleSheet("color: #9aa4ad; font-size: 11px;")
        repair_layout.addWidget(self.repair_summary)
        self.repair_expect = QLabel("")
        self.repair_expect.setWordWrap(True)
        self.repair_expect.setStyleSheet("color: #9aa4ad; font-size: 11px;")
        repair_layout.addWidget(self.repair_expect)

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
        self.fragment_spin = DecimalSpinBox()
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

        self.intersections_check = QCheckBox("Fix self-intersections")
        self.intersections_check.setToolTip(
            "Resolve self-intersections; intersecting separate bodies that "
            "cannot be resolved are kept separate"
        )
        repair_settings_layout.addWidget(self.intersections_check)

        self.fill_check = QCheckBox("Fill holes up to")
        self.fill_check.setToolTip(
            "Fill holes smaller than the limit; larger holes stay open"
        )
        repair_settings_layout.addWidget(self.fill_check)
        hole_row = QHBoxLayout()
        hole_row.addWidget(QLabel("Limit:"))
        self.hole_size_spin = DecimalSpinBox()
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
            self.intersections_check,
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
        repair_page_layout.addWidget(self.repair_header)
        repair_page_layout.addWidget(self.repair_content)
        repair_page_layout.addStretch(1)

        select_page_layout = self._add_inspector_tab("params", "Parameters")
        scope_group = QGroupBox("Scope")
        scope_layout = QHBoxLayout(scope_group)
        scope_layout.setSpacing(6)
        self.scope_sel_btn = QPushButton("Selection")
        self.scope_sel_btn.setCheckable(True)
        self.scope_sel_btn.setToolTip("Run the command on the selected faces")
        self.scope_whole_btn = QPushButton("Whole model")
        self.scope_whole_btn.setCheckable(True)
        self.scope_whole_btn.setToolTip("Run the command on the whole model")
        self._scope_btns = QButtonGroup(self)
        self._scope_btns.setExclusive(True)
        self._scope_btns.addButton(self.scope_sel_btn)
        self._scope_btns.addButton(self.scope_whole_btn)
        scope_layout.addWidget(self.scope_sel_btn)
        scope_layout.addWidget(self.scope_whole_btn)
        self.scope_info = QLabel("Whole model")
        self.scope_info.setWordWrap(True)
        self.scope_info.setStyleSheet("color: #9aa4ad; font-size: 11px;")
        scope_layout.addWidget(self.scope_info, 1)
        select_page_layout.addWidget(scope_group)
        self._scope = "whole"
        self._scope_touched = False
        self.scope_whole_btn.setChecked(True)
        self.scope_sel_btn.clicked.connect(lambda: self._set_scope("selection"))
        self.scope_whole_btn.clicked.connect(lambda: self._set_scope("whole"))
        sel_group = QGroupBox("Selection")
        sel_layout = QVBoxLayout(sel_group)
        sel_layout.setSpacing(6)
        self.tool_hint = QLabel(TOOL_HINTS["orbit"])
        self.tool_hint.setWordWrap(True)
        self.tool_hint.setMinimumHeight(32)
        self.tool_hint.setStyleSheet("color: #888; font-size: 11px;")
        sel_layout.addWidget(self.tool_hint)
        smart_row = QHBoxLayout()
        self.smart_sel_combo = QComboBox()
        for key, text in SMART_SELECTS:
            self.smart_sel_combo.addItem(text, key)
        self.smart_sel_combo.setToolTip(
            "Select a region automatically: holes, rim, flat faces, outer/inner "
            "surface, rough scan, spikes, self-intersections, shells"
        )
        smart_row.addWidget(self.smart_sel_combo, 1)
        self.smart_sel_btn = QPushButton("Select")
        self.smart_sel_btn.setToolTip("Select the chosen region on the model")
        self.smart_sel_btn.clicked.connect(self.sel_smart)
        smart_row.addWidget(self.smart_sel_btn)
        sel_layout.addLayout(smart_row)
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
        grow_row = QHBoxLayout()
        self.grow_sel_btn = QPushButton("Grow +")
        self.grow_sel_btn.setToolTip("Add one ring of faces around the selection")
        self.grow_sel_btn.clicked.connect(self.sel_grow)
        grow_row.addWidget(self.grow_sel_btn)
        self.shrink_sel_btn = QPushButton("Shrink −")
        self.shrink_sel_btn.setToolTip("Remove one ring of faces from the selection edge")
        self.shrink_sel_btn.clicked.connect(self.sel_shrink)
        grow_row.addWidget(self.shrink_sel_btn)
        sel_layout.addLayout(grow_row)
        self.front_only_check = QCheckBox("To camera")
        self.front_only_check.setChecked(True)
        self.front_only_check.setToolTip(
            "Select only faces facing the camera; uncheck for through selection "
            "(hidden faces are included)"
        )
        self.front_only_check.toggled.connect(self._on_visibility_mode_changed)
        sel_layout.addWidget(self.front_only_check)
        sel_hint = QLabel(
            "Ctrl adds an area, Alt removes one. Undo Sel reverts only the "
            "selection, not the model."
        )
        sel_hint.setWordWrap(True)
        sel_hint.setStyleSheet("color: #888; font-size: 11px;")
        sel_layout.addWidget(sel_hint)
        select_page_layout.addWidget(sel_group)

        self.sel_actions_group = QGroupBox("Selected faces")
        sel_actions_layout = QVBoxLayout(self.sel_actions_group)
        sel_actions_layout.setSpacing(6)
        self.sel_actions_hint = QLabel(
            "Select faces on the model to enable these actions, or use "
            "Fill Holes / Close Ends / Make Wall in Whole model."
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
            ("simplify", "Simplify Selected"),
            ("remesh", "Remesh Selected"),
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
        self.trim_spin = DecimalSpinBox()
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
        self.fair_check = QCheckBox("Fair patch (smooth large holes)")
        self.fair_check.setToolTip(
            "Relax the filled patch into a smooth surface instead of flat triangles"
        )
        fill_layout.addWidget(self.fair_check)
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
        self.close_end_spin = DecimalSpinBox()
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
        self.wall_spin = DecimalSpinBox()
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
        select_page_layout.addWidget(self.sel_actions_group)

        model_page_layout = select_page_layout
        model_group = QGroupBox("Whole model")
        model_layout = QVBoxLayout(model_group)
        model_layout.setSpacing(6)
        model_action_row = QHBoxLayout()
        model_action_row.addWidget(QLabel("Action:"))
        self.model_action_combo = QComboBox()
        for key, text in (
            ("fill_all", "Fill Holes"),
            ("close_all", "Close Ends"),
            ("wall_all", "Make Wall"),
            ("poisson", "Reconstruct Surface (Poisson)"),
            ("loose", "Remove Loose Parts"),
            ("smooth", "Smooth Model"),
            ("simplify", "Simplify"),
            ("move", "Move"),
            ("rotate", "Rotate"),
            ("scale", "Scale"),
            ("place", "Place on Ground"),
            ("plane_cut", "Cut by Plane + Cap"),
            ("remesh", "Remesh (isotropic)"),
            ("normals", "Fix Normals"),
            ("meshfix", "Fix with MeshFix"),
            ("spikes", "Remove Spikes"),
        ):
            self.model_action_combo.addItem(text, key)
        model_action_row.addWidget(self.model_action_combo, 1)
        model_layout.addLayout(model_action_row)

        self._model_pages: dict[str, QWidget] = {}

        fill_all_page = QWidget()
        fill_all_layout = QVBoxLayout(fill_all_page)
        fill_all_layout.setContentsMargins(0, 0, 0, 0)
        fill_all_layout.setSpacing(6)
        fill_all_row = QHBoxLayout()
        fill_all_row.addWidget(QLabel("Max hole:"))
        self.fill_all_max_spin = DecimalSpinBox()
        self.fill_all_max_spin.setRange(0.0, 1000.0)
        self.fill_all_max_spin.setDecimals(1)
        self.fill_all_max_spin.setSingleStep(1.0)
        self.fill_all_max_spin.setValue(0.0)
        self.fill_all_max_spin.setSuffix(" mm")
        self.fill_all_max_spin.setSpecialValueText("All holes")
        self.fill_all_max_spin.setToolTip(
            "Fill only holes up to this diameter (0 = all holes); "
            "keeps large real openings open"
        )
        fill_all_row.addWidget(self.fill_all_max_spin, 1)
        fill_all_layout.addLayout(fill_all_row)
        trim_all_row = QHBoxLayout()
        trim_all_row.addWidget(QLabel("Trim rim:"))
        self.fill_all_trim_spin = DecimalSpinBox()
        self.fill_all_trim_spin.setRange(0.0, 100.0)
        self.fill_all_trim_spin.setDecimals(1)
        self.fill_all_trim_spin.setSingleStep(0.5)
        self.fill_all_trim_spin.setValue(0.0)
        self.fill_all_trim_spin.setSuffix(" mm")
        self.fill_all_trim_spin.setToolTip(
            "Cut a band around each hole before filling (0 = off)"
        )
        trim_all_row.addWidget(self.fill_all_trim_spin, 1)
        fill_all_layout.addLayout(trim_all_row)
        self.fill_all_fair_check = QCheckBox("Fair patch (smooth large holes)")
        self.fill_all_fair_check.setToolTip(
            "Relax filled patches into a smooth surface instead of flat triangles"
        )
        fill_all_layout.addWidget(self.fill_all_fair_check)
        self.fill_all_smooth_check = QCheckBox("Smooth edge (even out ragged rim)")
        self.fill_all_smooth_check.setToolTip(
            "Even out ragged rims before filling them"
        )
        fill_all_layout.addWidget(self.fill_all_smooth_check)
        fill_all_layout.addWidget(
            self._hint_label(
                "Fills holes in the whole model — no selection needed."
            )
        )
        self._model_pages["fill_all"] = fill_all_page

        close_all_page = QWidget()
        close_all_layout = QVBoxLayout(close_all_page)
        close_all_layout.setContentsMargins(0, 0, 0, 0)
        close_all_layout.setSpacing(6)
        close_all_row = QHBoxLayout()
        close_all_row.addWidget(QLabel("End length:"))
        self.close_all_end_spin = DecimalSpinBox()
        self.close_all_end_spin.setRange(0.0, 1000.0)
        self.close_all_end_spin.setDecimals(1)
        self.close_all_end_spin.setSingleStep(1.0)
        self.close_all_end_spin.setValue(0.0)
        self.close_all_end_spin.setSuffix(" mm")
        self.close_all_end_spin.setToolTip(
            "How far to extrude every opening outward before closing it "
            "(0 = cap flush)"
        )
        close_all_row.addWidget(self.close_all_end_spin, 1)
        close_all_layout.addLayout(close_all_row)
        self.close_all_smooth_check = QCheckBox("Smooth edge (even out ragged rim)")
        close_all_layout.addWidget(self.close_all_smooth_check)
        close_all_layout.addWidget(
            self._hint_label(
                "Caps every open boundary of the whole model — no selection needed."
            )
        )
        self._model_pages["close_all"] = close_all_page

        wall_all_page = QWidget()
        wall_all_layout = QVBoxLayout(wall_all_page)
        wall_all_layout.setContentsMargins(0, 0, 0, 0)
        wall_all_layout.setSpacing(6)
        wall_all_row = QHBoxLayout()
        wall_all_row.addWidget(QLabel("Thickness:"))
        self.wall_all_spin = DecimalSpinBox()
        self.wall_all_spin.setRange(0.1, 1000.0)
        self.wall_all_spin.setDecimals(1)
        self.wall_all_spin.setSingleStep(0.5)
        self.wall_all_spin.setValue(2.0)
        self.wall_all_spin.setSuffix(" mm")
        self.wall_all_spin.setToolTip("Wall thickness")
        wall_all_row.addWidget(self.wall_all_spin, 1)
        self.wall_all_dir_combo = QComboBox()
        self.wall_all_dir_combo.addItem("Outward", "outward")
        self.wall_all_dir_combo.addItem("Inward", "inward")
        self.wall_all_dir_combo.addItem("Both", "both")
        self.wall_all_dir_combo.setToolTip(
            "Direction the wall grows from the whole open surface"
        )
        wall_all_row.addWidget(self.wall_all_dir_combo, 1)
        wall_all_layout.addLayout(wall_all_row)
        wall_all_layout.addWidget(
            self._hint_label(
                "Turns the whole open surface into a closed wall; "
                "needs an open surface (not watertight)."
            )
        )
        self._model_pages["wall_all"] = wall_all_page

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
                "Centers the model in XY with its lowest point at Z = 0."
            )
        )
        self._model_pages["place"] = place_page

        self.move_x_spin, self.move_y_spin, self.move_z_spin = self._xyz_page(
            "move",
            "Offsets in mm along X, Y and Z; the whole model shifts together.",
            ("X:", "Y:", "Z:"),
            -10000.0,
            10000.0,
            0.0,
            0.01,
            1.0,
            " mm",
            "Move offset",
        )
        self.rot_x_spin, self.rot_y_spin, self.rot_z_spin = self._xyz_page(
            "rotate",
            "Angles in degrees around the bounding-box center, applied X, then Y, then Z.",
            ("X:", "Y:", "Z:"),
            -360.0,
            360.0,
            0.0,
            0.01,
            15.0,
            "°",
            "Rotation angle",
        )
        scale_page = QWidget()
        scale_layout = QVBoxLayout(scale_page)
        scale_layout.setContentsMargins(0, 0, 0, 0)
        scale_layout.setSpacing(6)
        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("Scale:"))
        self.scale_spin = DecimalSpinBox()
        self.scale_spin.setRange(1.0, 10000.0)
        self.scale_spin.setDecimals(1)
        self.scale_spin.setSingleStep(10.0)
        self.scale_spin.setValue(100.0)
        self.scale_spin.setSuffix(" %")
        self.scale_spin.setToolTip(
            "Uniform scale in percent around the bounding-box center; 100 % keeps the size"
        )
        scale_row.addWidget(self.scale_spin, 1)
        scale_layout.addLayout(scale_row)
        scale_layout.addWidget(
            self._hint_label(
                "Scales the whole model uniformly around its bounding-box center."
            )
        )
        self._model_pages["scale"] = scale_page

        plane_page = QWidget()
        plane_layout = QVBoxLayout(plane_page)
        plane_layout.setContentsMargins(0, 0, 0, 0)
        plane_layout.setSpacing(6)
        plane_row = QHBoxLayout()
        self.plane_axis_combo = QComboBox()
        self.plane_axis_combo.addItem("X", "x")
        self.plane_axis_combo.addItem("Y", "y")
        self.plane_axis_combo.addItem("Z", "z")
        self.plane_axis_combo.setCurrentIndex(2)
        self.plane_axis_combo.currentIndexChanged.connect(self._update_plane_default)
        plane_row.addWidget(QLabel("Axis:"))
        plane_row.addWidget(self.plane_axis_combo, 1)
        plane_row.addWidget(QLabel("At:"))
        self.plane_at_spin = DecimalSpinBox()
        self.plane_at_spin.setRange(-100000.0, 100000.0)
        self.plane_at_spin.setDecimals(2)
        self.plane_at_spin.setSingleStep(1.0)
        self.plane_at_spin.setValue(0.0)
        self.plane_at_spin.setSuffix(" mm")
        self.plane_at_spin.setToolTip(
            "Coordinate of the cutting plane along the chosen axis"
        )
        plane_row.addWidget(self.plane_at_spin, 1)
        self.plane_keep_combo = QComboBox()
        self.plane_keep_combo.addItem("Keep below", "below")
        self.plane_keep_combo.addItem("Keep above", "above")
        plane_row.addWidget(self.plane_keep_combo, 1)
        plane_layout.addLayout(plane_row)
        plane_layout.addWidget(
            self._hint_label(
                "Cuts the model with a plane and caps the cut with faces."
            )
        )
        self._model_pages["plane_cut"] = plane_page

        remesh_page = QWidget()
        remesh_layout = QVBoxLayout(remesh_page)
        remesh_layout.setContentsMargins(0, 0, 0, 0)
        remesh_layout.setSpacing(6)
        remesh_row = QHBoxLayout()
        remesh_row.addWidget(QLabel("Target edge:"))
        self.remesh_spin = DecimalSpinBox()
        self.remesh_spin.setRange(0.05, 100.0)
        self.remesh_spin.setDecimals(2)
        self.remesh_spin.setSingleStep(0.1)
        self.remesh_spin.setValue(1.0)
        self.remesh_spin.setSuffix(" mm")
        self.remesh_spin.setToolTip(
            "Desired triangle edge length; smaller = finer mesh"
        )
        remesh_row.addWidget(self.remesh_spin, 1)
        remesh_layout.addLayout(remesh_row)
        remesh_layout.addWidget(
            self._hint_label(
                "Rebuilds the surface with near-uniform triangles; keeps the shape."
            )
        )
        self._model_pages["remesh"] = remesh_page

        normals_page = QWidget()
        normals_layout = QVBoxLayout(normals_page)
        normals_layout.setContentsMargins(0, 0, 0, 0)
        normals_layout.setSpacing(6)
        normals_layout.addWidget(
            self._hint_label(
                "Makes all faces point consistently outward (fixes inverted normals)."
            )
        )
        self._model_pages["normals"] = normals_page

        meshfix_page = QWidget()
        meshfix_layout = QVBoxLayout(meshfix_page)
        meshfix_layout.setContentsMargins(0, 0, 0, 0)
        meshfix_layout.setSpacing(6)
        meshfix_layout.addWidget(
            self._hint_label(
                "Repairs self-intersections and broken topology with MeshFix; "
                "may take a few seconds and slightly change the shape."
            )
        )
        self._model_pages["meshfix"] = meshfix_page

        spikes_page = QWidget()
        spikes_layout = QVBoxLayout(spikes_page)
        spikes_layout.setContentsMargins(0, 0, 0, 0)
        spikes_layout.setSpacing(6)
        spikes_layout.addWidget(
            self._hint_label(
                "Pulls needle vertices back to their neighbours (removes spikes)."
            )
        )
        self._model_pages["spikes"] = spikes_page

        for page in self._model_pages.values():
            model_layout.addWidget(page)

        self.model_apply_btn = QPushButton("Reconstruct Surface")
        self.model_apply_btn.setMinimumHeight(32)
        self.model_apply_btn.clicked.connect(self._apply_model_action)
        model_layout.addWidget(self.model_apply_btn)
        self.model_action_combo.currentIndexChanged.connect(
            self._on_model_action_changed
        )
        model_page_layout.addWidget(model_group)
        self.model_group = model_group
        self._set_scope("whole", explicit=False)
        model_page_layout.addStretch(1)

        self.save_btn = QPushButton("Save STL…")
        self.save_btn.setToolTip("Export the current model as STL (Ctrl+S)")
        self.save_btn.setStyleSheet(
            "QPushButton { background: #1565c0; color: white; font-weight: 700;"
            " padding: 4px 10px; border-radius: 4px; }"
            "QPushButton:hover { background: #1976d2; }"
            "QPushButton:pressed { background: #0d47a1; }"
            "QPushButton:disabled { background: #616161; color: #aaaaaa; }"
        )
        self.save_btn.clicked.connect(self.do_save)

        history_page_layout = self._add_inspector_tab("history", "History")
        self.history_list = QListWidget()
        self.history_list.setStyleSheet(
            "QListWidget { background: #232323; border: 1px solid #3c3c3c;"
            " border-radius: 4px; padding: 4px; }"
            "QListWidget::item { padding: 5px 6px; }"
            "QListWidget::item:selected { background: #2c4a6b; }"
        )
        self.history_list.itemClicked.connect(self._on_history_item_clicked)
        history_page_layout.addWidget(self.history_list, 1)
        history_note = QLabel(
            "Click a state to restore it. Current, preview and exported "
            "states are marked."
        )
        history_note.setWordWrap(True)
        history_note.setStyleSheet("color: #888; font-size: 11px;")
        history_page_layout.addWidget(history_note)

        self.log_header, self.log_content, log_layout = self._collapsible(
            "Log", expanded=False
        )
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMinimumHeight(140)
        log_layout.addWidget(self.report)
        history_page_layout.addWidget(self.log_header)
        history_page_layout.addWidget(self.log_content, 1)

        ai_panel = QFrame()
        ai_panel.setObjectName("aipanel")
        ai_panel.setStyleSheet(
            "#aipanel { background: #232323; border: 1px solid #3c3c3c;"
            " border-radius: 6px; }"
        )
        ai_panel_layout = QVBoxLayout(ai_panel)
        ai_panel_layout.setContentsMargins(12, 8, 12, 10)
        ai_panel_layout.setSpacing(6)

        self.ai_header, self.ai_content, ai_layout = self._collapsible(
            "AI Assistant", expanded=True
        )
        self.ai_enabled_check = QCheckBox("Use AI assistant")
        self.ai_enabled_check.setToolTip(
            "Off by default: nothing is sent anywhere. On: your question and the "
            "model state (diagnostics, settings, log tail) go to the server below."
        )
        ai_layout.addWidget(self.ai_enabled_check)
        self.ai_status_label = QLabel("")
        self.ai_status_label.setWordWrap(True)
        self.ai_status_label.setStyleSheet("color: #999; font-size: 11px;")
        ai_layout.addWidget(self.ai_status_label)

        self.ai_body = QWidget()
        ai_body_layout = QVBoxLayout(self.ai_body)
        ai_body_layout.setContentsMargins(0, 0, 0, 0)
        ai_body_layout.setSpacing(6)

        self.ai_conn_toggle = QPushButton("▸ Connection settings")
        self.ai_conn_toggle.setCheckable(True)
        self.ai_conn_toggle.setStyleSheet(
            "QPushButton { text-align: left; font-weight: 600; color: #999;"
            " background: transparent; border: none; padding: 2px 0; }"
            "QPushButton:hover { color: #ccc; }"
            "QPushButton:pressed { background: transparent; color: #fff; }"
            "QPushButton:checked { background: transparent; color: #ccc;"
            " border: none; }"
            "QPushButton:checked:hover { background: transparent; color: #fff; }"
        )
        self.ai_conn_toggle.toggled.connect(lambda _: self._update_ai_ui())
        ai_body_layout.addWidget(self.ai_conn_toggle)

        self.ai_conn_widget = QWidget()
        ai_conn_layout = QVBoxLayout(self.ai_conn_widget)
        ai_conn_layout.setContentsMargins(0, 0, 0, 0)
        ai_conn_layout.setSpacing(6)
        url_row = QHBoxLayout()
        url_row.addWidget(QLabel("Server:"))
        self.ai_url_edit = QLineEdit()
        self.ai_url_edit.setPlaceholderText(ai.DEFAULT_URL)
        self.ai_url_edit.setToolTip(
            "OpenAI-compatible API address: a local llama-server / Ollama / LM Studio "
            "or a cloud provider (OpenAI, OpenRouter, …)"
        )
        url_row.addWidget(self.ai_url_edit, 1)
        ai_conn_layout.addLayout(url_row)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.ai_model_edit = QLineEdit()
        self.ai_model_edit.setPlaceholderText("auto (first model on the server)")
        self.ai_model_edit.setToolTip(
            "Model name sent to the server; leave empty to use the first model "
            "the server lists"
        )
        model_row.addWidget(self.ai_model_edit, 1)
        ai_conn_layout.addLayout(model_row)
        key_row = QHBoxLayout()
        key_row.addWidget(QLabel("API key:"))
        self.ai_key_edit = QLineEdit()
        self.ai_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.ai_key_edit.setPlaceholderText("optional — for cloud servers")
        self.ai_key_edit.setToolTip(
            "Bearer token for cloud servers; leave empty for a local server. "
            "Stored in the local app settings."
        )
        key_row.addWidget(self.ai_key_edit, 1)
        ai_conn_layout.addLayout(key_row)
        test_row = QHBoxLayout()
        self.ai_test_btn = QPushButton("Test connection")
        self.ai_test_btn.clicked.connect(self.ai_test_connection)
        test_row.addWidget(self.ai_test_btn)
        self.ai_conn_label = QLabel("")
        self.ai_conn_label.setWordWrap(True)
        self.ai_conn_label.setStyleSheet("color: #999; font-size: 11px;")
        test_row.addWidget(self.ai_conn_label, 1)
        ai_conn_layout.addLayout(test_row)
        self.ai_hint = self._hint_label(
            "Any OpenAI-compatible server works — local or cloud. Only the "
            "model state text and your question are sent, never the mesh file."
        )
        ai_conn_layout.addWidget(self.ai_hint)
        ai_body_layout.addWidget(self.ai_conn_widget)

        quick_row = QHBoxLayout()
        self.ai_quick_btns: list[QPushButton] = []
        for label, prompt, agent_mode in (
            (
                "What's wrong?",
                "What is wrong with this model?",
                False,
            ),
            (
                "What next?",
                "What should I do next to fix this model?",
                False,
            ),
            (
                "Fix it",
                "Fix the model yourself: run the safe repair steps, then explain what you did.",
                True,
            ),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(
                lambda _=False, p=prompt, a=agent_mode: self._ai_quick(p, a)
            )
            quick_row.addWidget(btn)
            self.ai_quick_btns.append(btn)
        ai_body_layout.addLayout(quick_row)

        self.ai_chat = QPlainTextEdit()
        self.ai_chat.setReadOnly(True)
        self.ai_chat.setMinimumHeight(90)
        self.ai_chat.setMaximumHeight(150)
        self.ai_chat.setPlaceholderText("Ask about the loaded model…")
        ai_body_layout.addWidget(self.ai_chat)

        self.ai_suggest_btn = QPushButton("")
        self.ai_suggest_btn.setToolTip(
            "Run the step suggested by the assistant (Undo reverts it)"
        )
        self.ai_suggest_btn.clicked.connect(self._apply_ai_suggestion)
        self.ai_suggest_btn.setVisible(False)
        ai_body_layout.addWidget(self.ai_suggest_btn)

        ask_row = QHBoxLayout()
        self.ai_input = QLineEdit()
        self.ai_input.setPlaceholderText("Ask the assistant…")
        self.ai_input.returnPressed.connect(lambda: self.ai_ask())
        ask_row.addWidget(self.ai_input, 1)
        self.ai_send_btn = QPushButton("Ask")
        self.ai_send_btn.clicked.connect(lambda: self.ai_ask())
        ask_row.addWidget(self.ai_send_btn)
        self.ai_clear_btn = QPushButton("Clear")
        self.ai_clear_btn.setToolTip("Clear the chat history")
        self.ai_clear_btn.clicked.connect(self._clear_ai_chat)
        ask_row.addWidget(self.ai_clear_btn)
        ai_body_layout.addLayout(ask_row)
        self.ai_busy_label = QLabel("AI is thinking…")
        self.ai_busy_label.setStyleSheet("color: #ffb74d; font-size: 11px;")
        self.ai_busy_label.setVisible(False)
        busy_row = QHBoxLayout()
        busy_row.addWidget(self.ai_busy_label)
        self.ai_stop_btn = QPushButton("Stop")
        self.ai_stop_btn.setToolTip("Stop the AI reply or action series")
        self.ai_stop_btn.setVisible(False)
        self.ai_stop_btn.clicked.connect(self._ai_stop)
        busy_row.addWidget(self.ai_stop_btn)
        busy_row.addStretch(1)
        ai_body_layout.addLayout(busy_row)
        ai_layout.addWidget(self.ai_body)

        ai_panel_layout.addWidget(self.ai_header)
        ai_panel_layout.addWidget(self.ai_content)

        self._load_ai_settings()
        self.ai_enabled_check.toggled.connect(self._on_ai_toggled)
        for edit in (self.ai_url_edit, self.ai_model_edit, self.ai_key_edit):
            edit.editingFinished.connect(self._on_ai_settings_edited)
        self.ai_header.toggled.connect(lambda _: self._update_ai_ui())
        self._update_ai_ui()

        tool_strip = QFrame()
        tool_strip.setObjectName("toolstrip")
        tool_strip.setFixedWidth(52)
        tool_strip.setStyleSheet(
            "#toolstrip { background: #262626; border-right: 1px solid #3c3c3c; }"
        )
        strip_layout = QVBoxLayout(tool_strip)
        strip_layout.setContentsMargins(6, 8, 6, 8)
        strip_layout.setSpacing(6)
        self.tool_buttons: dict[str, QPushButton] = {}
        for key in ("brush", "rect", "hole", "part"):
            btn = QPushButton()
            btn.setCheckable(True)
            btn.setIcon(self._tool_icon(key))
            btn.setIconSize(QSize(22, 22))
            btn.setFixedSize(40, 40)
            btn.setToolTip(TOOL_TIPS[key])
            btn.setAccessibleName(TOOL_TIPS[key].split(":")[0])
            btn.clicked.connect(
                lambda checked=False, k=key: self._on_tool_btn_clicked(k, checked)
            )
            strip_layout.addWidget(btn)
            self.tool_buttons[key] = btn
        strip_layout.addStretch(1)
        root.addWidget(tool_strip)

        view_area = QWidget()
        view_area.setMinimumWidth(480)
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
        repair_group = QHBoxLayout()
        repair_group.setSpacing(2)
        self.repair_btn = QPushButton("Auto Repair")
        self.repair_btn.setToolTip("Run Auto Repair with the current settings")
        self.repair_btn.setStyleSheet(
            "QPushButton { background: #078c7d; color: white; font-weight: 600;"
            " padding: 4px 12px; border-radius: 4px; }"
            "QPushButton:hover { background: #007369; }"
            "QPushButton:disabled { background: #6b6b6b; }"
        )
        self.repair_btn.clicked.connect(self.do_repair)
        repair_group.addWidget(self.repair_btn)
        self.repair_gear_btn = QPushButton("⚙")
        self.repair_gear_btn.setToolTip("Auto Repair settings")
        self.repair_gear_btn.setStyleSheet(
            "QPushButton { background: #078c7d; color: white; font-weight: 600;"
            " padding: 4px 8px; border-radius: 4px; }"
            "QPushButton:hover { background: #007369; }"
        )
        self.repair_gear_btn.clicked.connect(self._open_repair_settings)
        repair_group.addWidget(self.repair_gear_btn)
        bar.addLayout(repair_group)
        bar.addStretch(1)
        bar.addWidget(self.open_btn)
        bar.addWidget(self.save_btn)
        self.view_extra = QWidget()
        extra_row = QHBoxLayout(self.view_extra)
        extra_row.setContentsMargins(0, 0, 0, 0)
        extra_row.setSpacing(6)
        self.edges_check = QCheckBox("Show edges")
        self.edges_check.toggled.connect(lambda _: self.render_mesh(False, clear_selection=False))
        extra_row.addWidget(self.edges_check)
        self.report_btn = QPushButton("▸ Model report")
        self.report_btn.setCheckable(True)
        self.report_btn.setToolTip("Show or hide the model report")
        self.report_btn.toggled.connect(self._on_report_toggled)
        extra_row.addWidget(self.report_btn)
        bar.addWidget(self.view_extra)
        self.more_btn = QPushButton("More ▾")
        self.more_btn.setToolTip("View commands")
        self.more_menu = QMenu(self)
        self.edges_action = QAction("Show edges", self)
        self.edges_action.setCheckable(True)
        self.edges_action.toggled.connect(self.edges_check.setChecked)
        self.edges_check.toggled.connect(self.edges_action.setChecked)
        self.report_action = QAction("Model report", self)
        self.report_action.setCheckable(True)
        self.report_action.toggled.connect(self.report_btn.setChecked)
        self.report_btn.toggled.connect(self.report_action.setChecked)
        self.more_menu.addAction(self.edges_action)
        self.more_menu.addAction(self.report_action)
        self.more_btn.setMenu(self.more_menu)
        self.more_btn.setVisible(False)
        bar.addWidget(self.more_btn)
        self.view_toggle_btn = QPushButton("Show parameters")
        self.view_toggle_btn.setToolTip("Switch between the model and the inspector")
        self.view_toggle_btn.clicked.connect(self._toggle_narrow_pane)
        self.view_toggle_btn.setVisible(False)
        bar.addWidget(self.view_toggle_btn)
        self.ai_btn = QPushButton("AI")
        self.ai_btn.setCheckable(True)
        self.ai_btn.setChecked(True)
        self.ai_btn.setToolTip("Show or hide the AI assistant")
        self.ai_btn.toggled.connect(self._on_ai_btn_toggled)
        bar.addWidget(self.ai_btn)
        self.inspector_btn = QPushButton("▾ Inspector")
        self.inspector_btn.setCheckable(True)
        self.inspector_btn.setChecked(True)
        self.inspector_btn.setToolTip("Show or hide the inspector")
        bar.addWidget(self.inspector_btn)
        outer.insertWidget(0, topbar)
        self._build_ribbon(outer)

        self.compare_bar = QFrame()
        self.compare_bar.setObjectName("comparebar")
        self.compare_bar.setStyleSheet(
            "#comparebar { background: #1f2a36; border-bottom: 1px solid #3c3c3c; }"
        )
        compare_layout = QHBoxLayout(self.compare_bar)
        compare_layout.setContentsMargins(10, 6, 10, 6)
        compare_layout.setSpacing(6)
        self.preview_label = QLabel("")
        self.preview_label.setTextFormat(Qt.RichText)
        self.preview_label.setStyleSheet("color: #d7e0e8;")
        compare_layout.addWidget(self.preview_label, 1)
        self.preview_before_btn = QPushButton("Before")
        self.preview_before_btn.setCheckable(True)
        self.preview_after_btn = QPushButton("After")
        self.preview_after_btn.setCheckable(True)
        self.preview_after_btn.setChecked(True)
        self._preview_group = QButtonGroup(self)
        self._preview_group.setExclusive(True)
        self._preview_group.addButton(self.preview_before_btn)
        self._preview_group.addButton(self.preview_after_btn)
        self.preview_before_btn.toggled.connect(self._on_preview_view_changed)
        compare_layout.addWidget(self.preview_before_btn)
        compare_layout.addWidget(self.preview_after_btn)
        self.deviation_btn = QPushButton("Show changes")
        self.deviation_btn.setCheckable(True)
        self.deviation_btn.setToolTip(
            "Color the After view by distance to Before, in mm"
        )
        self.deviation_btn.toggled.connect(self._on_preview_view_changed)
        compare_layout.addWidget(self.deviation_btn)
        self.apply_preview_btn = QPushButton("Apply")
        self.apply_preview_btn.setToolTip("Keep this result (Ctrl+Enter)")
        self.apply_preview_btn.clicked.connect(self._accept_preview)
        compare_layout.addWidget(self.apply_preview_btn)
        self.cancel_preview_btn = QPushButton("Cancel")
        self.cancel_preview_btn.setToolTip("Discard this preview (Esc)")
        self.cancel_preview_btn.clicked.connect(self._cancel_preview)
        compare_layout.addWidget(self.cancel_preview_btn)
        self.compare_bar.setVisible(False)
        view_layout.addWidget(self.compare_bar)

        self.report_panel = QFrame()
        self.report_panel.setObjectName("reportpanel")
        self.report_panel.setStyleSheet(
            "#reportpanel { background: #f7f9fb; border: 1px solid #c9d3dd;"
            " border-radius: 6px; }"
        )
        report_layout = QVBoxLayout(self.report_panel)
        report_layout.setContentsMargins(8, 8, 8, 8)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.RichText)
        self.status_label.setStyleSheet(
            "padding: 4px; background: transparent; color: #1f2933;"
        )
        report_layout.addWidget(self.status_label)
        self.retry_diag_btn = QPushButton("Retry analysis")
        self.retry_diag_btn.setVisible(False)
        self.retry_diag_btn.clicked.connect(self._start_diagnose)
        report_layout.addWidget(self.retry_diag_btn)
        self.report_panel.setVisible(False)

        self.plotter = QtInteractor(view_area)
        view_layout.addWidget(self.plotter, 1)

        self.view_area = view_area
        self.ai_panel = ai_panel
        self.ai_panel.setParent(view_area)
        self.ai_panel.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.report_panel.setParent(view_area)
        self.report_panel.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        view_area.installEventFilter(self)
        self.ai_panel.installEventFilter(self)
        self.report_panel.installEventFilter(self)

        self.busy_frame = QFrame()
        self.busy_frame.setObjectName("busybar")
        self.busy_frame.setStyleSheet(
            "#busybar { background: #262626; border-top: 1px solid #3c3c3c; }"
        )
        busy_layout = QHBoxLayout(self.busy_frame)
        busy_layout.setContentsMargins(10, 6, 10, 6)
        busy_layout.setSpacing(8)
        self.busy_spin = QLabel(SPINNER[0])
        self.busy_spin.setStyleSheet("font-size: 18px;")
        self.busy_label = QLabel("Working…")
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedHeight(6)
        self.busy_bar.setFixedWidth(240)
        self.cancel_task_btn = QPushButton("Cancel")
        self.cancel_task_btn.setToolTip("Stop the running operation when it finishes")
        self.cancel_task_btn.setVisible(False)
        self.cancel_task_btn.clicked.connect(self._cancel_task)
        busy_layout.addWidget(self.busy_spin)
        busy_layout.addWidget(self.busy_label, 1)
        busy_layout.addWidget(self.busy_bar)
        busy_layout.addWidget(self.cancel_task_btn)
        self.busy_frame.setVisible(False)
        view_layout.addWidget(self.busy_frame)

        self.inspector_scroll = QScrollArea()
        self.inspector_scroll.setWidgetResizable(True)
        self.inspector_scroll.setWidget(panel)
        self.inspector_scroll.setFrameShape(QFrame.NoFrame)
        self.inspector_scroll.setMinimumWidth(settings_store.INSPECTOR_MIN_WIDTH)
        self.inspector_scroll.setMaximumWidth(settings_store.INSPECTOR_MAX_WIDTH)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(view_area)
        self.splitter.addWidget(self.inspector_scroll)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setSizes([1100, 360])
        root.addWidget(self.splitter, 1)
        self.setCentralWidget(central)
        self._build_status_bar()

        self.inspector_btn.toggled.connect(self._on_inspector_toggled)
        settings = _settings()
        self._restore_window_state(settings)
        visible = settings.value("window/inspector_visible", True, type=bool)
        width = settings_store.inspector_width(settings)
        self.splitter.setSizes([max(600, 1440 - width), width])
        self.inspector_btn.setChecked(bool(visible))
        self._on_inspector_toggled(bool(visible))
        self._responsive_ready = True
        self._apply_responsive_layout()
        self._update_document_ui()

    def _restore_window_state(self, settings):
        geo = settings.value("window/geometry")
        if geo is None:
            return
        if not self.restoreGeometry(geo):
            return
        frame = self.frameGeometry()
        screens = QApplication.screens() or []
        if any(s.availableGeometry().intersects(frame) for s in screens):
            return
        primary = QApplication.primaryScreen()
        if primary is not None:
            area = primary.availableGeometry()
            self.move(area.center() - frame.center())

    def _build_ribbon(self, outer):
        self.category_bar = QFrame()
        self.category_bar.setObjectName("categorybar")
        self.category_bar.setStyleSheet(
            "#categorybar { background: #262626; border-bottom: 1px solid #3c3c3c; }"
            "QPushButton { background: transparent; color: #9aa4ad; border: none;"
            " border-bottom: 3px solid transparent; padding: 6px 16px; font-size: 13px; }"
            "QPushButton:hover { color: #e6edf3; }"
            "QPushButton:checked { color: #ffffff; font-weight: 600;"
            " border-bottom: 3px solid #078c7d; }"
        )
        cat_layout = QHBoxLayout(self.category_bar)
        cat_layout.setContentsMargins(8, 0, 8, 0)
        cat_layout.setSpacing(2)
        self.category_buttons: dict[str, QPushButton] = {}
        for key, label in RIBBON_CATEGORIES:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked=False, k=key: self._set_category(k))
            cat_layout.addWidget(btn)
            self.category_buttons[key] = btn
        cat_layout.addStretch(1)

        self.tool_ribbon = QFrame()
        self.tool_ribbon.setObjectName("toolribbon")
        self.tool_ribbon.setStyleSheet(
            "#toolribbon { background: #2c2c2c; border-bottom: 1px solid #3c3c3c; }"
            "#toolribbon QPushButton { background: transparent; color: #d7e0e8;"
            " border: 1px solid transparent; border-radius: 5px; padding: 5px 10px;"
            " min-width: 68px; }"
            "#toolribbon QPushButton:hover { background: #3a3a3a; }"
            "#toolribbon QPushButton:pressed { background: #1f1f1f; }"
            "#toolribbon QPushButton:checked { background: #1f4f4a; color: #ffffff; }"
            "#toolribbon QPushButton:disabled { color: #666; }"
            "QLabel#ribbongroup { color: #7f8c99; font-size: 10px; }"
        )
        ribbon_layout = QHBoxLayout(self.tool_ribbon)
        ribbon_layout.setContentsMargins(8, 4, 8, 4)
        self.ribbon_stack = QStackedWidget()
        self.ribbon_scroll = QScrollArea()
        self.ribbon_scroll.setWidgetResizable(True)
        self.ribbon_scroll.setFrameShape(QFrame.NoFrame)
        self.ribbon_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.ribbon_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.ribbon_scroll.setStyleSheet("QScrollArea { background: transparent; }")
        self.ribbon_scroll.setWidget(self.ribbon_stack)
        ribbon_layout.addWidget(self.ribbon_scroll)
        self.ribbon_pages: dict[str, QWidget] = {}
        self.ribbon_action_buttons: list[QPushButton] = []
        self.ribbon_view_buttons: list[QPushButton] = []
        self.ribbon_sel_buttons: dict[str, QPushButton] = {}
        self.ribbon_tool_buttons: dict[str, QPushButton] = {}

        row = self._ribbon_page("edit")
        for gi, (group_name, tools) in enumerate(RIBBON_EDIT_GROUPS):
            if gi:
                sep = QFrame()
                sep.setFrameShape(QFrame.Shape.VLine)
                sep.setStyleSheet("color: #4a4a4a;")
                row.addWidget(sep)
            column = QVBoxLayout()
            column.setSpacing(2)
            group_row = QHBoxLayout()
            group_row.setSpacing(2)
            for label, tip, handler in tools:
                btn = QPushButton(label)
                btn.setToolTip(tip)
                btn.clicked.connect(getattr(self, handler))
                group_row.addWidget(btn)
                self.ribbon_action_buttons.append(btn)
            column.addLayout(group_row)
            caption = QLabel(group_name)
            caption.setObjectName("ribbongroup")
            caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            column.addWidget(caption)
            row.addLayout(column)
        row.addStretch(1)

        row = self._ribbon_page("select")
        for key in ("brush", "rect", "hole", "part"):
            btn = QPushButton(TOOL_TIPS[key].split(":")[0].split(" (")[0])
            btn.setCheckable(True)
            btn.setToolTip(TOOL_TIPS[key])
            btn.clicked.connect(
                lambda checked=False, k=key: self._on_tool_btn_clicked(k, checked)
            )
            row.addWidget(btn)
            self.ribbon_tool_buttons[key] = btn
        brush_label = QLabel("Brush")
        brush_label.setObjectName("ribbongroup")
        row.addWidget(brush_label)
        self.brush_spin = QSpinBox()
        self.brush_spin.setRange(4, 120)
        self.brush_spin.setSingleStep(4)
        self.brush_spin.setValue(self.brush_px)
        self.brush_spin.setSuffix(" px")
        self.brush_spin.setToolTip("Brush diameter in pixels ([ and ])")
        self.brush_spin.valueChanged.connect(self._on_brush_size_changed)
        row.addWidget(self.brush_spin)
        clear_btn = QPushButton("Clear selection")
        clear_btn.setToolTip("Clear the selection")
        clear_btn.clicked.connect(self.sel_clear)
        row.addWidget(clear_btn)
        invert_btn = QPushButton("Invert selection")
        invert_btn.setToolTip("Select the opposite faces")
        invert_btn.clicked.connect(self.sel_invert)
        row.addWidget(invert_btn)
        self.ribbon_sel_buttons = {"clear": clear_btn, "invert": invert_btn}
        row.addStretch(1)

        row = self._ribbon_page("transform")
        for label, tip, handler in (
            (
                "Move",
                "Shift the whole model by the offset (mm) set in Parameters",
                self.do_move,
            ),
            (
                "Rotate",
                "Rotate the whole model around its center by the angles (degrees) set in Parameters",
                self.do_rotate,
            ),
            (
                "Scale",
                "Scale the whole model uniformly by the percent set in Parameters",
                self.do_scale,
            ),
        ):
            btn = QPushButton(label)
            btn.setToolTip(tip)
            btn.clicked.connect(handler)
            row.addWidget(btn)
            self.ribbon_action_buttons.append(btn)
        place_btn = QPushButton("Place on base")
        place_btn.setToolTip("Center the model in XY and set its lowest point to Z = 0")
        place_btn.clicked.connect(self.do_place)
        row.addWidget(place_btn)
        self.ribbon_action_buttons.append(place_btn)
        transform_hint = QLabel("Whole model: move, rotate, scale, place on base")
        transform_hint.setObjectName("ribbongroup")
        row.addWidget(transform_hint)
        row.addStretch(1)

        row = self._ribbon_page("measure")
        self.measure_buttons: dict[str, QPushButton] = {}
        for key, (label, tip) in MEASURE_TOOLS.items():
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.clicked.connect(
                lambda checked=False, k=key: self._on_tool_btn_clicked(k, checked)
            )
            row.addWidget(btn)
            self.measure_buttons[key] = btn
        self.measure_clear_btn = QPushButton("Clear")
        self.measure_clear_btn.setToolTip("Remove all measurements from the view")
        self.measure_clear_btn.clicked.connect(self.clear_measurements)
        row.addWidget(self.measure_clear_btn)
        self.measure_label = QLabel("")
        self.measure_label.setObjectName("ribbongroup")
        self.measure_label.setStyleSheet("color: #ffb300;")
        row.addWidget(self.measure_label)
        row.addStretch(1)

        row = self._ribbon_page("view")
        fit_btn = QPushButton("Fit view")
        fit_btn.setToolTip("Fit the model in the view (F)")
        fit_btn.clicked.connect(lambda: self._fit_view(False))
        row.addWidget(fit_btn)
        self.ribbon_view_buttons.append(fit_btn)
        edges_btn = QPushButton("Edges")
        edges_btn.setCheckable(True)
        edges_btn.setToolTip("Show mesh edges")
        edges_btn.toggled.connect(self.edges_check.setChecked)
        self.edges_check.toggled.connect(edges_btn.setChecked)
        row.addWidget(edges_btn)
        self.ribbon_view_buttons.append(edges_btn)
        report_btn = QPushButton("Model report")
        report_btn.setCheckable(True)
        report_btn.setToolTip("Show or hide the model report")
        report_btn.toggled.connect(self.report_btn.setChecked)
        self.report_btn.toggled.connect(report_btn.setChecked)
        row.addWidget(report_btn)
        self.ribbon_view_buttons.append(report_btn)
        self.ortho_btn = QPushButton("Ortho")
        self.ortho_btn.setCheckable(True)
        self.ortho_btn.setToolTip("Orthographic projection (view only)")
        self.ortho_btn.toggled.connect(self._set_ortho)
        row.addWidget(self.ortho_btn)
        self.ribbon_view_buttons.append(self.ortho_btn)
        self.ghost_btn = QPushButton("Ghost")
        self.ghost_btn.setCheckable(True)
        self.ghost_btn.setToolTip("Make the surface translucent (view only)")
        self.ghost_btn.toggled.connect(self._set_ghost)
        row.addWidget(self.ghost_btn)
        self.ribbon_view_buttons.append(self.ghost_btn)
        self.section_btn = QPushButton("Section")
        self.section_btn.setCheckable(True)
        self.section_btn.setToolTip(
            "Diagnostic section (view only): hides one side of a plane without changing geometry"
        )
        self.section_btn.toggled.connect(self._on_section_toggled)
        row.addWidget(self.section_btn)
        self.ribbon_view_buttons.append(self.section_btn)
        axis_label = QLabel("Axis")
        axis_label.setObjectName("ribbongroup")
        row.addWidget(axis_label)
        self.section_axis_combo = QComboBox()
        for key, label in (("x", "X"), ("y", "Y"), ("z", "Z")):
            self.section_axis_combo.addItem(label, key)
        self.section_axis_combo.currentIndexChanged.connect(self._on_section_changed)
        row.addWidget(self.section_axis_combo)
        self.section_pos_spin = DecimalSpinBox()
        self.section_pos_spin.setDecimals(2)
        self.section_pos_spin.setRange(-1e6, 1e6)
        self.section_pos_spin.setSuffix(" mm")
        self.section_pos_spin.setKeyboardTracking(False)
        self.section_pos_spin.valueChanged.connect(self._on_section_changed)
        row.addWidget(self.section_pos_spin)
        self.section_flip_btn = QPushButton("Flip side")
        self.section_flip_btn.setToolTip("Show the other side of the section")
        self.section_flip_btn.clicked.connect(self._flip_section)
        row.addWidget(self.section_flip_btn)
        self.section_full_btn = QPushButton("Show full")
        self.section_full_btn.setToolTip("Turn the section off and show the whole model")
        self.section_full_btn.clicked.connect(self.show_full_model)
        row.addWidget(self.section_full_btn)
        reset_view_btn = QPushButton("Reset view")
        reset_view_btn.setToolTip("Reset camera, zoom and projection")
        reset_view_btn.clicked.connect(self.reset_view)
        row.addWidget(reset_view_btn)
        self.ribbon_view_buttons.append(reset_view_btn)
        row.addStretch(1)

        outer.insertWidget(1, self.category_bar)
        outer.insertWidget(2, self.tool_ribbon)
        self.ribbon_scroll.setFixedHeight(self.ribbon_stack.sizeHint().height() + 2)
        self._set_category("edit")

    def _ribbon_page(self, key: str):
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.ribbon_stack.addWidget(page)
        self.ribbon_pages[key] = page
        return row

    def _set_category(self, key: str):
        if key not in self.ribbon_pages:
            return
        self._category = key
        page = self.ribbon_pages[key]
        self.ribbon_stack.setCurrentWidget(page)
        self.ribbon_stack.setMinimumWidth(page.sizeHint().width())
        for k, btn in self.category_buttons.items():
            btn.setChecked(k == key)

    def _open_repair_settings(self):
        self.inspector_btn.setChecked(True)
        self.inspector_tabs.setCurrentIndex(0)
        self.repair_settings_header.setChecked(True)

    def _on_ai_btn_toggled(self, checked: bool):
        self.ai_panel.setVisible(checked)
        if checked:
            self._update_ai_ui()
            self._position_ai_overlay()
            self.ai_panel.raise_()

    def _build_status_bar(self):
        self.status_bar = QStatusBar()
        self.status_bar.setSizeGripEnabled(True)
        self.sb_mode = QLabel("")
        self.sb_info = QLabel("")
        self.sb_state = QLabel("")
        self.sb_cancel_btn = QPushButton("Stop")
        self.sb_cancel_btn.setToolTip("Stop the running operation")
        self.sb_cancel_btn.clicked.connect(self._cancel_task)
        self.sb_cancel_btn.setVisible(False)
        self.sb_through = QLabel("Through selection")
        self.sb_through.setToolTip(
            "Visibility mode: hidden faces are selected too (To camera is off)"
        )
        self.sb_through.setStyleSheet(
            "color: #b45309; font-weight: 600; padding: 0 6px;"
        )
        self.sb_through.setVisible(False)
        self.sb_view = QLabel("")
        self.sb_view.setToolTip("View-only display modes; geometry and export are unchanged")
        self.sb_view.setStyleSheet(
            "color: #b45309; font-weight: 600; padding: 0 6px;"
        )
        self.sb_view.setVisible(False)
        self.status_bar.addWidget(self.sb_mode, 1)
        self.status_bar.addPermanentWidget(self.sb_view)
        self.status_bar.addPermanentWidget(self.sb_through)
        self.status_bar.addPermanentWidget(self.sb_cancel_btn)
        self.status_bar.addPermanentWidget(self.sb_info)
        self.status_bar.addPermanentWidget(self.sb_state)
        self.setStatusBar(self.status_bar)

    def _on_visibility_mode_changed(self, *_):
        if hasattr(self, "sb_through"):
            self.sb_through.setVisible(not self.front_only_check.isChecked())

    def _update_status_bar(self):
        if not hasattr(self, "status_bar"):
            return
        self._on_visibility_mode_changed()
        busy = self._busy
        analyzing = self._analyzing
        if busy:
            label = self._op_label or self.doc.op_label or "Working"
            if self.doc.op_cancelled:
                self.sb_mode.setText(f"Stopping: {label}…")
            else:
                self.sb_mode.setText(f"Working: {label}…")
        elif analyzing:
            self.sb_mode.setText("Analyzing model…")
        else:
            self.sb_mode.setText(TOOL_STATUS.get(self.tool, self.tool))
        if self.mesh is None:
            self.sb_info.setText("No model · mm")
        else:
            self.sb_info.setText(
                f"{len(self.mesh.faces):,} triangles · mm".replace(",", " ")
            )
        if self.mesh is None:
            state = ""
        elif self._diag is None:
            state = "Analysis unavailable" if not analyzing else "Checking…"
        elif self._diag.print_ready:
            state = "Watertight"
        else:
            state = "Needs attention"
        self.sb_state.setText(state)
        view_parts = []
        plotter = getattr(self, "plotter", None)
        if plotter is not None and hasattr(plotter, "renderer"):
            try:
                if plotter.renderer.GetActiveCamera().GetParallelProjection():
                    view_parts.append("Ortho")
            except Exception:
                pass
        if self._section_enabled():
            axis = str(self.section_axis_combo.currentData()).upper()
            view_parts.append(
                f"Section view: {axis} = {self.section_pos_spin.value():.2f} mm"
            )
        if getattr(self, "sb_view", None) is not None:
            self.sb_view.setText(" · ".join(view_parts))
            self.sb_view.setVisible(bool(view_parts))
        self.sb_cancel_btn.setVisible(busy)
        self.sb_cancel_btn.setEnabled(busy and not self.doc.op_cancelled)
        self.sb_cancel_btn.setText("Stopping…" if self.doc.op_cancelled else "Stop")

    def _apply_responsive_layout(self):
        if not self._responsive_ready:
            return
        width = self.width()
        if width < REPLACE_WIDTH:
            mode = "replace"
        elif width < NARROW_WIDTH:
            mode = "compact"
        else:
            mode = "wide"
        if mode == self._layout_mode:
            return
        self._layout_mode = mode
        compact = mode != "wide"
        self.view_extra.setVisible(not compact)
        self.more_btn.setVisible(compact)
        self.view_toggle_btn.setVisible(mode == "replace")
        if mode == "replace":
            self._narrow_params = self.inspector_btn.isChecked()
            self._apply_narrow_pane()
        else:
            self.view_area.setVisible(True)
            self.inspector_scroll.setVisible(self.inspector_btn.isChecked())

    def _apply_narrow_pane(self):
        self.view_area.setVisible(not self._narrow_params)
        self.inspector_scroll.setVisible(self._narrow_params)
        self.view_toggle_btn.setText(
            "Show model" if self._narrow_params else "Show parameters"
        )

    def _toggle_narrow_pane(self):
        self._narrow_params = not self._narrow_params
        self._apply_narrow_pane()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_responsive_layout()

    def _add_inspector_tab(self, key: str, title: str):
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 8, 0, 0)
        page_layout.setSpacing(8)
        self.inspector_tabs.addTab(page, title)
        return page_layout

    def _on_inspector_toggled(self, checked: bool):
        if self._layout_mode == "replace":
            self._narrow_params = checked
            self._apply_narrow_pane()
        else:
            self.inspector_scroll.setVisible(checked)
        self.inspector_btn.setText(("▾ " if checked else "▸ ") + "Inspector")
        if checked and self._layout_mode != "replace":
            total = self.splitter.width()
            width = self.inspector_scroll.width()
            if total > 700 and width >= 280:
                self.splitter.setSizes([max(400, total - width), width])

    def _save_window_state(self):
        settings = _settings()
        settings.setValue("window/geometry", self.saveGeometry())
        settings.setValue("window/inspector_visible", self.inspector_btn.isChecked())
        settings.setValue("window/inspector_width", self.inspector_scroll.width())
        settings.setValue(settings_store.SCHEMA_KEY, settings_store.SETTINGS_VERSION)
        settings.sync()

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
            settings = _settings()
            key = "ui/sections/" + title.strip().lower().replace(" ", "_")
            settings.setValue(key, bool(checked))

        settings = _settings()
        key = "ui/sections/" + title.strip().lower().replace(" ", "_")
        expanded = settings.value(key, expanded, type=bool)
        header.toggled.connect(apply)
        apply(expanded)
        return header, content, body

    def _hint_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet("color: #888; font-size: 11px;")
        return label

    @staticmethod
    def _tool_icon(kind: str) -> QIcon:
        size = 48
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        ink = QColor("#e8edf2")
        pen = QPen(ink, 3.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if kind == "brush":
            p.drawLine(QPointF(37.0, 11.0), QPointF(24.0, 24.0))
            path = QPainterPath()
            path.moveTo(23.0, 23.0)
            path.cubicTo(17.0, 25.0, 12.0, 31.0, 11.0, 38.0)
            path.cubicTo(19.0, 39.0, 28.0, 35.0, 29.0, 26.0)
            path.closeSubpath()
            p.setBrush(ink)
            p.drawPath(path)
        elif kind == "rect":
            dashed = QPen(ink, 3.0, Qt.PenStyle.DashLine)
            dashed.setCapStyle(Qt.PenCapStyle.FlatCap)
            p.setPen(dashed)
            p.drawRect(QRectF(10.0, 12.0, 28.0, 24.0))
            p.setPen(QPen(ink, 3.0))
            p.setBrush(ink)
            for cx, cy in ((10.0, 12.0), (38.0, 12.0), (10.0, 36.0), (38.0, 36.0)):
                p.drawRect(QRectF(cx - 2.5, cy - 2.5, 5.0, 5.0))
        elif kind == "hole":
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.OddEvenFill)
            path.addEllipse(QPointF(24.0, 24.0), 15.0, 15.0)
            path.addEllipse(QPointF(24.0, 24.0), 7.5, 7.5)
            p.setBrush(ink)
            p.drawPath(path)
        elif kind == "part":
            path = QPainterPath()
            path.moveTo(11.0, 17.0)
            path.lineTo(18.0, 17.0)
            path.cubicTo(17.0, 10.0, 31.0, 10.0, 30.0, 17.0)
            path.lineTo(37.0, 17.0)
            path.lineTo(37.0, 23.0)
            path.cubicTo(30.0, 22.0, 30.0, 34.0, 37.0, 33.0)
            path.lineTo(37.0, 39.0)
            path.lineTo(11.0, 39.0)
            path.closeSubpath()
            fill = QColor(ink)
            fill.setAlpha(70)
            p.setBrush(fill)
            p.drawPath(path)
            p.setBrush(ink)
            p.drawEllipse(QPointF(24.0, 17.0), 4.0, 4.0)
        p.end()
        return QIcon(pm)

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

    def _on_tool_btn_clicked(self, key: str, checked: bool):
        self.set_tool(key if checked else "orbit")

    def _sync_tool_buttons(self):
        for key, btn in self.tool_buttons.items():
            btn.setChecked(key == self.tool)
        for key, btn in self.ribbon_tool_buttons.items():
            btn.setChecked(key == self.tool)
        for key, btn in getattr(self, "measure_buttons", {}).items():
            btn.setChecked(key == self.tool)

    def _on_report_toggled(self, checked: bool):
        self.report_panel.setVisible(checked)
        self.report_btn.setText(("▾ " if checked else "▸ ") + "Model report")
        if checked:
            self._position_report_overlay()
            self.report_panel.raise_()

    def _on_sel_action_changed(self, *_):
        action = self.sel_action_combo.currentData()
        if not action:
            return
        for key, page in self._sel_pages.items():
            page.setVisible(key == action)
        self.smooth_edge_check.setVisible(action in ("fill", "close_end"))
        self.sel_apply_btn.setText(SEL_ACTION_LABELS[action] + " (selection)")
        self.sel_apply_btn.setToolTip(SEL_ACTION_HINTS[action])

    def _apply_selected_action(self):
        action = self.sel_action_combo.currentData()
        {
            "fill": self.sel_fill,
            "close_end": self.sel_close_end,
            "wall": self.sel_make_wall,
            "smooth": self.sel_smooth,
            "simplify": self.sel_simplify,
            "remesh": self.sel_remesh,
            "delete": self.sel_delete,
        }[action]()

    def _on_model_action_changed(self, *_):
        action = self.model_action_combo.currentData()
        if not action:
            return
        for key, page in self._model_pages.items():
            page.setVisible(key == action)
        self.model_apply_btn.setText(MODEL_ACTION_LABELS[action] + " (whole model)")
        self.model_apply_btn.setToolTip(MODEL_ACTION_HINTS[action])

    def _set_scope(self, scope: str, explicit: bool = True):
        if explicit:
            self._scope_touched = True
        selected = getattr(self, "selected", None)
        count = int(selected.sum()) if selected is not None else 0
        if scope == "selection" and not count:
            scope = "whole"
        self._scope = scope
        self.scope_sel_btn.setChecked(scope == "selection")
        self.scope_whole_btn.setChecked(scope == "whole")
        self.sel_actions_group.setVisible(scope == "selection")
        self.model_group.setVisible(scope == "whole")
        self._update_scope_info(count)

    def _sync_scope(self, count: int):
        if not self._scope_touched:
            self._set_scope("selection" if count else "whole", explicit=False)
        else:
            self._update_scope_info(count)

    def _update_scope_info(self, count: int | None = None):
        if count is None:
            selected = getattr(self, "selected", None)
            count = int(selected.sum()) if selected is not None else 0
        mesh = getattr(self, "mesh", None)
        if mesh is None:
            text = "No model loaded"
        elif self._scope == "selection" and count:
            text = f"Selection: {count:,} of {len(mesh.faces):,} faces".replace(
                ",", " "
            )
        else:
            text = f"Whole model: {len(mesh.faces):,} faces".replace(",", " ")
            if count:
                text += " — the selection does not limit the command"
        self.scope_info.setText(text)

    def _apply_model_action(self):
        action = self.model_action_combo.currentData()
        {
            "fill_all": self.do_fill_holes_all,
            "close_all": self.do_close_ends_all,
            "wall_all": self.do_make_wall_all,
            "poisson": self.do_poisson,
            "loose": self.do_remove_loose_parts,
            "smooth": self.do_smooth,
            "simplify": self.do_decimate,
            "move": self.do_move,
            "rotate": self.do_rotate,
            "scale": self.do_scale,
            "place": self.do_place,
            "plane_cut": self.do_plane_cut,
            "remesh": self.do_remesh,
            "normals": self.do_fix_normals,
            "meshfix": self.do_meshfix,
            "spikes": self.do_remove_spikes,
        }[action]()

    def _update_plane_default(self, *_):
        if self._diag is None:
            return
        axis = self.plane_axis_combo.currentData()
        index = {"x": 0, "y": 1, "z": 2}.get(axis, 2)
        center = 0.5 * (
            float(self._diag.bbox_min[index]) + float(self._diag.bbox_max[index])
        )
        self.plane_at_spin.setValue(center)

    def _build_shortcuts(self):
        def shortcut(seq, handler):
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(handler)
            return sc

        self._shortcuts = [
            shortcut(QKeySequence.StandardKey.Undo, self.undo),
            shortcut(QKeySequence.StandardKey.Redo, self.redo),
            shortcut("Ctrl+Shift+Z", self.redo),
            shortcut(QKeySequence.StandardKey.Save, self.do_save),
            shortcut(QKeySequence.StandardKey.Open, self.open_dialog),
            shortcut("Ctrl+Return", self._accept_preview),
            shortcut("F1", self._show_help),
            shortcut("Ctrl+Enter", self._accept_preview),
            shortcut(QKeySequence(Qt.Key.Key_Escape), self._escape),
            shortcut("B", lambda: self.set_tool("brush")),
            shortcut("R", lambda: self.set_tool("rect")),
            shortcut("H", lambda: self.set_tool("hole")),
            shortcut("P", lambda: self.set_tool("part")),
            shortcut("F", lambda: self._fit_view(False)),
            shortcut("Shift+F", lambda: self._fit_view(True)),
            shortcut("[", lambda: self._step_brush(-4)),
            shortcut("]", lambda: self._step_brush(4)),
        ]

    def _on_brush_size_changed(self, value: int):
        self.brush_px = int(value)
        if getattr(self, "tool", "orbit") == "brush" and hasattr(self, "plotter"):
            self.plotter.setCursor(self._brush_cursor())

    def _brush_cursor(self) -> QCursor:
        size = max(6, int(self.brush_px))
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0, 200), 3))
        painter.drawEllipse(1, 1, size - 3, size - 3)
        painter.setPen(QPen(QColor(255, 255, 255, 230), 1))
        painter.drawEllipse(2, 2, size - 5, size - 5)
        painter.end()
        return QCursor(pm, size // 2, size // 2)

    def _step_brush(self, delta: int):
        self.brush_spin.setValue(self.brush_spin.value() + delta)

    def _fit_view(self, selection: bool = False):
        if getattr(self, "mesh", None) is None:
            return
        ren = self.plotter.renderer
        if selection and self.selected is not None and self.selected.any():
            self._ensure_tree()
            pts = self._centers[self.selected]
            ren.ResetCamera(
                float(pts[:, 0].min()),
                float(pts[:, 0].max()),
                float(pts[:, 1].min()),
                float(pts[:, 1].max()),
                float(pts[:, 2].min()),
                float(pts[:, 2].max()),
            )
        else:
            ren.ResetCamera()
        self.plotter.render()

    def _repair_controls(self) -> dict[str, QWidget]:
        return {
            "weld": self.weld_check,
            "fragments": self.fragments_check,
            "fragment_fraction": self.fragment_spin,
            "topology": self.topology_check,
            "intersections": self.intersections_check,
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
            "intersections": self.intersections_check.isChecked(),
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
        settings = _settings()
        self._apply_repair_settings(
            settings_store.repair_values(settings, REPAIR_DEFAULTS)
        )

    def _save_repair_settings(self):
        settings = _settings()
        settings_store.save_repair_values(settings, self._repair_settings())
        settings.sync()

    def _on_repair_setting_changed(self, *_):
        self._update_repair_controls()
        self._update_repair_summary()
        self._save_repair_settings()

    def _reset_repair_settings(self):
        self._apply_repair_settings(REPAIR_DEFAULTS)
        self.log("Auto Repair settings reset to defaults")

    def _update_repair_controls(self):
        free = self._idle and self.doc.preview is None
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
        if self.intersections_check.isChecked():
            parts.append("self-intersections")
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
        self._update_repair_expectations()

    def _update_repair_expectations(self):
        label = getattr(self, "repair_expect", None)
        if label is None:
            return
        if not self._problems:
            label.setText("")
            return
        limit = float(self.hole_size_spin.value())
        fill_on = self.fill_check.isChecked()
        fill = [
            p
            for p in self._problems
            if p.kind == "hole"
            and p.group == "fix"
            and fill_on
            and (p.size or 0.0) <= limit
        ]
        keep = [
            p
            for p in self._problems
            if p.kind == "hole" and p.group == "keep"
        ]
        decide = [
            p
            for p in self._problems
            if p.kind == "hole" and p.group == "decide"
        ]
        parts = []
        if fill:
            parts.append(f"fill {len(fill)} hole(s) up to {limit:g} mm")
        if keep:
            parts.append(f"keep {len(keep)} opening(s)")
        if decide:
            parts.append(f"review {len(decide)} contour(s) manually")
        if not fill_on:
            parts.append("hole filling is off")
        label.setText("Expected: " + ", ".join(parts) if parts else "")

    def _load_ai_settings(self):
        settings = _settings()
        self.ai_enabled_check.setChecked(
            settings.value("ai/enabled", False, type=bool)
        )
        self.ai_url_edit.setText(str(settings.value("ai/url", ai.DEFAULT_URL)))
        self.ai_model_edit.setText(str(settings.value("ai/model", "")))
        self.ai_key_edit.setText(str(settings.value("ai/key", "")))
        self.ai_conn_toggle.blockSignals(True)
        self.ai_conn_toggle.setChecked(self._ai_conn_filled())
        self.ai_conn_toggle.blockSignals(False)

    def _ai_conn_filled(self) -> bool:
        url = self.ai_url_edit.text().strip()
        return bool(
            (url and url != ai.DEFAULT_URL)
            or self.ai_model_edit.text().strip()
            or self.ai_key_edit.text().strip()
        )

    def _save_ai_settings(self, *_):
        settings = _settings()
        settings.setValue("ai/enabled", self.ai_enabled_check.isChecked())
        settings.setValue("ai/url", self.ai_url_edit.text().strip())
        settings.setValue("ai/model", self.ai_model_edit.text().strip())
        settings.setValue("ai/key", self.ai_key_edit.text().strip())
        settings.sync()

    def _on_ai_toggled(self, checked: bool):
        self._save_ai_settings()
        if checked:
            self.log(
                "AI assistant on — model state text and questions go to the configured server"
            )
        else:
            self.log("AI assistant off — nothing is sent")
        self._update_ai_ui()

    def _on_ai_settings_edited(self):
        self._save_ai_settings()
        filled = self._ai_conn_filled()
        if self.ai_conn_toggle.isChecked() != filled:
            self.ai_conn_toggle.blockSignals(True)
            self.ai_conn_toggle.setChecked(filled)
            self.ai_conn_toggle.blockSignals(False)
        self._update_ai_ui()

    def _ai_config(self) -> ai.AIConfig:
        return ai.AIConfig(
            base_url=self.ai_url_edit.text().strip(),
            model=self.ai_model_edit.text().strip(),
            api_key=self.ai_key_edit.text().strip(),
        )

    def _relayout_ai(self):
        self.ai_content.layout().activate()
        self.ai_content.adjustSize()
        parent = self.ai_content.parentWidget()
        if parent is not None and parent.layout() is not None:
            parent.layout().activate()
        self._position_ai_overlay()

    def _position_ai_overlay(self):
        if getattr(self, "_positioning_ai", False):
            return
        panel = getattr(self, "ai_panel", None)
        if panel is None or not hasattr(self, "plotter"):
            return
        geo = self.plotter.geometry()
        if geo.width() <= 0 or geo.height() <= 0:
            return
        self._positioning_ai = True
        try:
            layout = panel.layout()
            if layout is not None:
                layout.activate()
            width = min(380, max(240, geo.width() - 16))
            height = panel.sizeHint().height()
            if layout is not None and layout.hasHeightForWidth():
                hfw = layout.heightForWidth(width)
                if hfw > 0:
                    height = hfw
            panel.resize(width, max(height, panel.minimumSizeHint().height()))
            x = geo.x() + geo.width() - width - 8
            y = geo.y() + geo.height() - height - 8
            x = max(geo.x() + 8, x)
            y = max(0, y)
            panel.move(x, y)
            panel.raise_()
            report = getattr(self, "report_panel", None)
            if report is not None and report.isVisible():
                report.raise_()
        finally:
            self._positioning_ai = False

    def _position_report_overlay(self):
        if getattr(self, "_positioning_report", False):
            return
        panel = getattr(self, "report_panel", None)
        if panel is None or not hasattr(self, "plotter"):
            return
        geo = self.plotter.geometry()
        if geo.width() <= 0 or geo.height() <= 0:
            return
        self._positioning_report = True
        try:
            layout = panel.layout()
            if layout is not None:
                layout.activate()
            width = min(360, max(240, geo.width() - 16))
            height = panel.sizeHint().height()
            if layout is not None and layout.hasHeightForWidth():
                hfw = layout.heightForWidth(width)
                if hfw > 0:
                    height = hfw
            panel.resize(width, max(height, panel.minimumSizeHint().height()))
            x = geo.x() + geo.width() - width - 8
            y = geo.y() + 8
            x = max(geo.x() + 8, x)
            y = max(0, y)
            panel.move(x, y)
            panel.raise_()
        finally:
            self._positioning_report = False

    def _update_ai_ui(self):
        enabled = self.ai_enabled_check.isChecked()
        busy = self._ai_busy
        preview = self.doc.preview is not None
        active = enabled and not busy and not preview
        show_suggest = (
            enabled
            and not busy
            and not preview
            and self._ai_suggestion is not None
            and self.mesh is not None
        )
        show_conn = enabled and self.ai_conn_toggle.isChecked()
        state = (enabled, busy, show_suggest, show_conn, preview)
        self.ai_body.setVisible(enabled)
        for btn in self.ai_quick_btns:
            btn.setEnabled(active)
        self.ai_send_btn.setEnabled(active)
        self.ai_input.setEnabled(active)
        self.ai_clear_btn.setEnabled(active)
        self.ai_test_btn.setEnabled(active)
        for edit in (self.ai_url_edit, self.ai_model_edit, self.ai_key_edit):
            edit.setEnabled(enabled)
        working = self._ai_agent is not None and not self._ai_workers
        self.ai_busy_label.setText("AI is working…" if working else "AI is thinking…")
        self.ai_busy_label.setVisible(busy)
        self.ai_stop_btn.setVisible(busy)
        self.ai_suggest_btn.setVisible(show_suggest)
        self.ai_conn_toggle.setVisible(enabled)
        self.ai_conn_widget.setVisible(show_conn)
        conn_text = ("▾ " if self.ai_conn_toggle.isChecked() else "▸ ") + "Connection settings"
        if self.ai_conn_toggle.text() != conn_text:
            self.ai_conn_toggle.setText(conn_text)
        if self._ai_suggestion is not None:
            self.ai_suggest_btn.setText("Apply: " + self._ai_suggestion.label)
        if enabled:
            url = self.ai_url_edit.text().strip() or "server not set"
            status = f"AI is ON — server: {url}"
            style = "color: #66bb6a; font-size: 11px;"
        else:
            status = "AI is OFF — nothing leaves this computer"
            style = "color: #999; font-size: 11px;"
        if self.ai_status_label.text() != status:
            self.ai_status_label.setText(status)
            self.ai_status_label.setStyleSheet(style)
        arrow = "▾ " if self.ai_header.isChecked() else "▸ "
        title = arrow + ("AI Assistant · ON" if enabled else "AI Assistant · off")
        if self.ai_header.text() != title:
            self.ai_header.setText(title)
        if state != getattr(self, "_ai_ui_state", None):
            self._ai_ui_state = state
            self._relayout_ai()
        self._position_ai_overlay()

    @staticmethod
    def _diag_state(d: core.Diagnostics) -> dict:
        return actions.diag_state(d)

    def _hole_loops_info(self):
        if self.mesh is None:
            return [], []
        loops = core.boundary_loops(self.mesh.faces, len(self.mesh.vertices))
        if not loops:
            return [], []
        d = self._diag
        if d is not None and len(d.hole_info) == len(loops):
            info = d.hole_info
        else:
            info = core.classify_holes(self.mesh.vertices, self.mesh.faces, loops)
        return loops, info

    def _selected_hole_info(self, loops=None, info=None) -> list[dict]:
        if (
            self.mesh is None
            or self.selected is None
            or not self.selected.any()
        ):
            return []
        if loops is None or info is None:
            loops, info = self._hole_loops_info()
        if not loops:
            return []
        sel_verts = set(np.unique(self.mesh.faces[self.selected]).tolist())
        out: list[dict] = []
        for i, (loop, hole) in enumerate(zip(loops, info)):
            if any(int(v) in sel_verts for v in loop):
                out.append(
                    {
                        "index": i + 1,
                        "diameter": float(hole.diameter),
                        "kind": hole.kind,
                        "ambiguous": bool(hole.ambiguous),
                        "decision": str(getattr(hole, "decision", "")),
                        "decision_reason": hole.decision_reason,
                        "center": [round(float(c), 2) for c in hole.center],
                    }
                )
        return out

    def _ai_mesh_state(self) -> dict:
        if self.mesh is None or self._diag is None:
            return {}
        state = self._diag_state(self._diag)
        state["triangles"] = len(self.mesh.faces)
        state["geometry_hash"] = ai.mesh_fingerprint(self.mesh)
        return state

    def _ai_state(self) -> dict:
        d = self._diag
        selected = self.selected is not None and bool(self.selected.any())
        state: dict = {
            "loaded": self.mesh is not None,
            "file": self._file_name,
            "settings": self._repair_settings(),
            "last_repair": self._last_repair_summary,
            "selected_faces": (
                int(self.selected.sum()) if self.selected is not None else 0
            ),
            "selected_holes": (
                self._selected_hole_info() if self.mesh is not None and selected else []
            ),
            "log_tail": self.report.toPlainText().splitlines()[-12:],
        }
        if self.mesh is not None:
            state["triangles"] = len(self.mesh.faces)
        if d is not None:
            state.update(self._diag_state(d))
        return state

    def _ai_append(self, who: str, text: str):
        self.ai_chat.appendPlainText(f"{who}: {text}")

    def _ai_show_error(self, message: str):
        self._ai_append("AI error", message)
        self.log("AI error: " + message)

    def _set_ai_suggestion(self, suggestion: ai.AISuggestion | None):
        self._ai_suggestion = suggestion
        if suggestion is not None:
            self.ai_suggest_btn.setText("Apply: " + suggestion.label)
        self.ai_suggest_btn.setVisible(
            suggestion is not None
            and self.ai_enabled_check.isChecked()
            and self.mesh is not None
            and not self._ai_busy
            and self.doc.preview is None
        )

    def _reset_ai_chat(self):
        self._ai_history.clear()
        self._ai_agent = None
        self.ai_chat.clear()
        self._set_ai_suggestion(None)

    def _clear_ai_chat(self):
        if self._ai_busy:
            return
        self._reset_ai_chat()
        self.log("AI chat cleared")
        self._update_ai_ui()

    def _ai_quick(self, prompt: str, agent_mode: bool):
        if agent_mode and self.selected is not None and self.selected.any():
            prompt = (
                "Fix the selected faces yourself: work only on the current "
                "selection with selection actions, then explain what you did."
            )
        self.ai_ask(prompt, agent=agent_mode)

    def ai_ask(self, question: str | None = None, agent: bool = False):
        if not self.ai_enabled_check.isChecked() or self._ai_busy:
            return
        text = (self.ai_input.text() if question is None else question).strip()
        if not text:
            return
        if not agent:
            agent = ai.wants_agent(text)
        if question is None:
            self.ai_input.clear()
        if agent and self._ai_agent is None:
            self._ai_agent = {
                "round": 0,
                "question": text,
                "actions": [],
                "index": 0,
                "results": [],
                "progress": False,
                "selection_only": ai.selection_only(text),
            }
        self._ai_start(text, agent=agent, show_user=True)

    def _ai_start(self, text: str, agent: bool = False, show_user: bool = True):
        config = self._ai_config()
        try:
            ai.chat_endpoint(config.base_url)
        except ai.AIError as exc:
            self._ai_show_error(str(exc))
            self._ai_agent = None
            self._update_ai_ui()
            return
        state = self._ai_state()
        need_diag = self.mesh is not None and self._diag is None
        mesh = self.mesh
        history = list(self._ai_history)
        if show_user:
            self._ai_append("You", text)
        self._set_ai_suggestion(None)

        def work():
            if need_diag:
                d = core.diagnose(mesh)
                state.update(self._diag_state(d))
            messages = ai.build_messages(
                ai.build_state_text(state), history, text, agent=agent,
                structured=True,
            )
            return ai.chat_reply(config, messages, agent=agent, structured=True)

        gen = self._ai_gen
        stamp = (id(self.doc.mesh), self.doc.version, self.doc.revision)
        worker = Worker(work, self)
        worker.done.connect(
            lambda result: self._finish_ai(worker, text, result, None, gen, stamp)
        )
        worker.failed.connect(
            lambda msg: self._finish_ai(worker, text, None, msg, gen, stamp)
        )
        self._ai_workers.append(worker)
        self._update_ai_ui()
        worker.start()

    def _finish_ai(self, worker, question, result, error, gen=None, stamp=None):
        worker.wait(2000)
        self._release_worker(worker)
        self._ai_workers = [w for w in self._ai_workers if w is not worker]
        if gen is not None and gen != self._ai_gen:
            self._update_ai_ui()
            return
        current = (id(self.doc.mesh), self.doc.version, self.doc.revision)
        if stamp is not None and stamp != current:
            self._ai_agent = None
            self._ai_append(
                "AI note",
                "Stale reply ignored: the model changed while the AI was answering",
            )
            self.log("AI reply ignored: the model changed")
            self._update_ai_ui()
            return
        agent = self._ai_agent
        if error is not None:
            self._ai_show_error(error)
            if agent is not None:
                self._ai_agent = None
            self._update_ai_ui()
            return
        if agent is not None:
            if isinstance(result, ai.AIReply):
                answer, actions = result.answer, list(result.actions)
            else:
                answer, actions = ai.parse_actions(str(result))
            if answer:
                self._ai_append("AI", answer)
            self._ai_history.append({"role": "user", "content": question})
            self._ai_history.append(
                {"role": "assistant", "content": answer or "(running actions)"}
            )
            self._ai_history = self._ai_history[-12:]
            state = self._ai_state()
            clean: list[ai.AISuggestion] = list(actions)
            notes: list[str] = []
            inferred = ai.infer_region_selects(question)
            fallback: list[ai.AISuggestion] = []
            if agent["round"] == 0 and not agent.get("selection_only"):
                fallback = ai.fallback_actions(question, state)
            if agent.get("selection_only"):
                dropped = [
                    a for a in clean if a.action not in ai.SELECT_ACTIONS
                ]
                if dropped:
                    clean = [
                        a for a in clean if a.action in ai.SELECT_ACTIONS
                    ]
                    notes.append(
                        "request asked only to select: ignored "
                        + ", ".join(a.label for a in dropped[:3])
                    )
                if not any(a.action in ai.SELECT_ACTIONS for a in clean):
                    if inferred:
                        clean = inferred + clean
                        notes.append("selected region from the request")
            elif inferred and not any(
                a.action in ai.SELECT_ACTIONS for a in clean
            ):
                if any(a.action in ai.SELECTION_ACTIONS for a in clean):
                    clean = inferred + clean
                    notes.append("selected region from the request")
            if fallback:
                fallback_targets = {
                    a.action
                    for a in fallback
                    if a.action not in ai.SELECT_ACTIONS
                }
                clean_targets = {a.action for a in clean}
                if not actions:
                    clean = fallback
                    notes.append(
                        "no actions proposed by the model; running the matching action"
                    )
                    self.log("AI note: " + notes[-1])
                elif fallback_targets and not (
                    fallback_targets & clean_targets
                ):
                    if clean and all(
                        a.action in ai.SELECT_ACTIONS for a in clean
                    ):
                        clean = clean + [
                            a
                            for a in fallback
                            if a.action not in ai.SELECT_ACTIONS
                        ]
                        notes.append("added matching action from the request")
                    else:
                        clean = fallback
                        notes.append("using matching action from the request")
                if clean:
                    agent["single_round"] = True
            elif (
                not actions
                and agent["round"] == 0
                and not agent.get("selection_only")
            ):
                plan = ai.safe_plan(state)
                if plan:
                    clean = plan
                    notes.append(
                        "no actions proposed by the model; running the safe plan"
                    )
                    self.log("AI note: " + notes[-1])
            if notes:
                self._ai_append("AI note", "; ".join(notes))
            if clean and agent["round"] < ai.MAX_AGENT_ROUNDS:
                agent["actions"] = clean
                agent["index"] = 0
                agent["results"] = []
                agent["progress"] = False
                self._ai_run_next_action()
                return
            if clean:
                self._ai_append("AI note", "Stopped: step limit reached")
            self._ai_agent = None
            self._update_ai_ui()
            return
        if isinstance(result, ai.AIReply):
            answer = result.answer
            suggestion = result.actions[0] if result.actions else None
        else:
            answer, suggestion = ai.split_suggestion(str(result))
        suggestion, note = ai.sanitize_action(suggestion, self._ai_state())
        if note:
            self.log("AI note: " + note)
            answer = (answer + "\n" if answer else "") + f"Note: {note}"
        self._ai_append("AI", answer)
        self._ai_history.append({"role": "user", "content": question})
        self._ai_history.append({"role": "assistant", "content": answer})
        self._ai_history = self._ai_history[-12:]
        self._set_ai_suggestion(suggestion)
        self._update_ai_ui()

    def _ai_stop(self):
        self._ai_gen += 1
        if self.doc.op_active:
            self.doc.request_cancel()
        self._ai_agent = None
        self._set_ai_suggestion(None)
        self._ai_append("AI note", "Stopped by user")
        self.log("AI stopped by user")
        self._update_busy_ui()
        self._update_buttons()
        self._update_ai_ui()

    def _ai_run_next_action(self):
        agent = self._ai_agent
        if agent is None:
            return
        if agent["index"] >= len(agent["actions"]):
            results = agent["results"]
            if results:
                self._ai_append("AI ran", "\n".join(f"• {r}" for r in results))
                self._ai_history.append(
                    {
                        "role": "user",
                        "content": "Action results:\n" + "\n".join(results),
                    }
                )
                self._ai_history = self._ai_history[-12:]
            if results and not agent.get("progress"):
                self._ai_append(
                    "AI note", "Stopped automatic repeat: no progress"
                )
                self._ai_agent = None
                self._update_ai_ui()
                return
            agent["round"] += 1
            if agent.get("selection_only") or agent.get("single_round"):
                self._ai_agent = None
                self._update_ai_ui()
                return
            if agent["round"] >= ai.MAX_AGENT_ROUNDS:
                self._ai_agent = None
                self._update_ai_ui()
                return
            self._ai_start(
                "Continue: check the updated model state and either run more "
                "actions with ACTION lines or give the final answer.",
                agent=True,
                show_user=False,
            )
            return
        action = agent["actions"][agent["index"]]
        safe, note = ai.sanitize_action(action, self._ai_state())
        if note:
            self._ai_append("AI note", note)
            self.log("AI note: " + note)
        if safe is None:
            agent["results"].append(f"{action.label}: skipped")
            agent["index"] += 1
            self._update_buttons()
            self._ai_run_next_action()
            return
        self._ai_execute_action(safe)

    def _ai_execute_action(self, action: ai.AISuggestion):
        agent = self._ai_agent
        if agent is None:
            return
        if self.mesh is None or self._busy:
            agent["results"].append(
                f"{action.label}: skipped (another operation is running)"
            )
            agent["index"] += 1
            self._ai_run_next_action()
            return
        if action.action in ai.SELECT_ACTIONS:
            summary = self._ai_run_select_action(action)
            self.log("AI result: " + summary)
            if (
                "skipped" not in summary
                and "did not change" not in summary
                and "failed" not in summary
            ):
                agent["progress"] = True
            agent["results"].append(summary)
            agent["index"] += 1
            self._update_busy_ui()
            self._update_buttons()
            self._ai_run_next_action()
            return
        mesh = self.mesh
        opts = {
            "settings": self._repair_settings(),
            "smooth_steps": int(self.smooth_combo.currentData()),
            "decimate_target": int(self.decimate_spin.value()),
            "diag": self._diag,
            "selection": (
                self.selected.copy()
                if self.selected is not None and self.selected.any()
                else None
            ),
            "trim_mm": float(self.trim_spin.value()),
            "smooth_edge": self.smooth_edge_check.isChecked(),
            "close_length": float(self.close_end_spin.value()),
            "wall_thickness": float(self.wall_spin.value()),
            "wall_dir": self.wall_dir_combo.currentData(),
            "sel_smooth_steps": int(self.sel_smooth_combo.currentData()),
            "fair": self.fair_check.isChecked(),
            "plane_axis": self.plane_axis_combo.currentData(),
            "plane_at": float(self.plane_at_spin.value()),
            "plane_keep": self.plane_keep_combo.currentData(),
            "remesh_target": float(self.remesh_spin.value()),
            "fill_all_max": float(self.fill_all_max_spin.value()),
            "fill_all_trim": float(self.fill_all_trim_spin.value()),
            "fill_all_smooth": self.fill_all_smooth_check.isChecked(),
            "fill_all_fair": self.fill_all_fair_check.isChecked(),
            "close_all_length": float(self.close_all_end_spin.value()),
            "close_all_smooth": self.close_all_smooth_check.isChecked(),
            "wall_all_thickness": float(self.wall_all_spin.value()),
            "wall_all_dir": self.wall_all_dir_combo.currentData(),
        }
        label = action.label
        token = self.doc.begin_op("AI: " + label, allow_preview=True)
        if token is None:
            summary = f"{label}: skipped, another operation is running"
            self.log("AI result: " + summary)
            agent["results"].append(summary)
            agent["index"] += 1
            self._update_buttons()
            self._ai_run_next_action()
            return
        self._op_label = "AI: " + label
        agent["before_state"] = self._ai_mesh_state()
        self.log("AI action: " + label)

        def work():
            return self._ai_run_action_core(action, mesh, opts)

        worker = Worker(work, self)
        worker.done.connect(
            lambda result: self._ai_action_done(token, worker, action, result, None)
        )
        worker.failed.connect(
            lambda msg: self._ai_action_done(token, worker, action, None, msg)
        )
        self._worker = worker
        self._update_busy_ui()
        self._update_buttons()
        worker.start()

    def _ai_run_select_action(self, action: ai.AISuggestion) -> str:
        if self.mesh is None:
            return f"{action.label}: skipped, no model loaded"
        name = action.action
        if name == "select_clear":
            if self.selected is None:
                self.selected = np.zeros(len(self.mesh.faces), dtype=bool)
            elif self.selected.any():
                self._push_sel_history(self.selected)
            self.selected[:] = False
            self._update_selection()
            self.log(f"AI: {action.label}")
            return f"{action.label}: selection cleared"
        if name in ("grow_selection", "shrink_selection"):
            if self.selected is None or not self.selected.any():
                return f"{action.label}: skipped, no faces are selected"
            rings = max(1, int(action.params.get("rings", 1)))
            before = self.selected.copy()
            if name == "grow_selection":
                mask = core.grow_face_mask(self.mesh, before, rings)
            else:
                mask = core.shrink_face_mask(self.mesh, before, rings)
            if np.array_equal(mask, before):
                return f"{action.label}: selection did not change"
            self._push_sel_history(before)
            self._gesture_mode = "replace"
            self.selected = mask
            self._update_selection()
            count = int(mask.sum())
            self.log(f"AI: {action.label} ({count} faces)")
            return f"{action.label}: {count} faces selected"
        key_map = {
            "select_defects": "defects",
            "select_holes": "holes",
            "select_hole": "hole",
            "select_boundary": "boundary",
            "select_sharp": "sharp",
            "select_planar": "planar",
            "select_facing": "facing",
            "select_outer": "outer",
            "select_inner": "inner",
            "select_rough": "rough",
            "select_spikes": "spikes",
            "select_selfint": "selfint",
            "select_nonmanifold": "nonmanifold",
            "select_shell": "shell",
        }
        key = key_map.get(name)
        if key is None:
            return f"{action.label}: unknown selection action"
        camera = self._camera_direction()
        try:
            mask = self._smart_select_mask(
                self.mesh, key, dict(action.params), camera
            )
        except Exception as exc:
            return f"{action.label}: failed — {exc}"
        if not mask.any():
            return f"{action.label}: skipped, nothing matched"
        if self.selected is not None and self.selected.any():
            self._push_sel_history(self.selected)
        self._gesture_mode = "replace"
        self.selected = mask
        self._update_selection()
        count = int(mask.sum())
        self.log(f"AI: {action.label} ({count} faces)")
        return f"{action.label}: selected {count} faces"

    @staticmethod
    def _ai_run_action_core(
        action: ai.AISuggestion, mesh: core.Mesh, opts: dict
    ):
        return actions.run_action_core(action, mesh, opts)

    def _ai_action_done(self, token, worker, action, result, error):
        if self._worker is worker:
            self._worker = None
        self._op_label = ""
        status = self.doc.finish_op(token)
        worker.wait(2000)
        self._release_worker(worker)
        agent = self._ai_agent
        if status != "accepted":
            if agent is not None:
                if status == "cancelled":
                    self.log("Cancelled — late AI result discarded")
                    self._ai_append("AI note", "Stopped by user")
                self._ai_agent = None
            self._update_busy_ui()
            self._update_buttons()
            self._update_ai_ui()
            return
        if error is not None:
            summary = f"{action.label}: failed — {error}"
            self.log("AI action failed: " + error)
        elif result is None:
            summary = f"{action.label}: no change"
        else:
            mesh, diag, summary, closed, left = result
            if mesh is not None:
                before = agent.get("before_state") if agent is not None else None
                after = self._diag_state(diag)
                after["triangles"] = len(mesh.faces)
                after["geometry_hash"] = ai.mesh_fingerprint(mesh)
                ok, reason, delta = ai.verify_action(
                    action,
                    before or {},
                    after,
                    allow_openings=ai.allows_closing_openings(
                        (agent or {}).get("question", "")
                    ),
                )
                if not ok:
                    summary = (
                        f"{action.label}: rolled back — {reason} ({delta})"
                    )
                    self.log("AI rollback: " + summary)
                    if self.selected is not None and self.selected.any():
                        self._push_sel_history(self.selected)
                        self.selected[:] = False
                        self._update_selection()
                else:
                    if delta and delta != "no metric change":
                        summary = f"{summary} ({delta})"
                    self._pending_label = action.label
                    self._stage_result(mesh, summary)
                    if agent is not None:
                        agent["progress"] = True
                    if action.action == "auto_repair" and closed is not None:
                        self._last_repair_summary = (
                            f"closed {closed} hole(s), {left} hole(s) left"
                        )
            self.log("AI result: " + summary)
        if agent is not None:
            agent["results"].append(summary)
            agent["index"] += 1
            self._update_busy_ui()
            self._update_buttons()
            self._ai_run_next_action()
            return
        self._update_busy_ui()
        self._update_buttons()

    def _apply_ai_suggestion(self):
        suggestion = self._ai_suggestion
        if (
            suggestion is None
            or self.mesh is None
            or self._busy
            or self._ai_busy
            or self.doc.preview is not None
        ):
            return
        self._set_ai_suggestion(None)
        self.log("AI suggestion: " + suggestion.label)
        if suggestion.action == "auto_repair":
            if "hole_size" in suggestion.params:
                self.hole_size_spin.setValue(suggestion.params["hole_size"])
            self.do_repair()
        elif suggestion.action == "poisson":
            self.do_poisson()
        elif suggestion.action == "smooth":
            self.do_smooth()
        elif suggestion.action == "simplify":
            self.do_decimate()
        elif suggestion.action == "place":
            self.do_place()
        elif suggestion.action == "loose_parts":
            self.do_remove_loose_parts()
        elif suggestion.action == "fix_normals":
            self.do_fix_normals()
        elif suggestion.action == "meshfix":
            self.do_meshfix()
        elif suggestion.action == "remove_spikes":
            self.do_remove_spikes()
        elif suggestion.action == "plane_cut":
            params = suggestion.params
            if "axis" in params:
                idx = self.plane_axis_combo.findData(str(params["axis"]).lower())
                if idx >= 0:
                    self.plane_axis_combo.setCurrentIndex(idx)
            if "at" in params:
                self.plane_at_spin.setValue(float(params["at"]))
            if "keep" in params:
                idx = self.plane_keep_combo.findData(str(params["keep"]).lower())
                if idx >= 0:
                    self.plane_keep_combo.setCurrentIndex(idx)
            self.do_plane_cut()
        elif suggestion.action == "remesh":
            if "target_mm" in suggestion.params:
                self.remesh_spin.setValue(float(suggestion.params["target_mm"]))
            self.do_remesh()
        elif suggestion.action == "fill_holes":
            params = suggestion.params
            if "max_mm" in params:
                self.fill_all_max_spin.setValue(float(params["max_mm"]))
            if "trim_mm" in params:
                self.fill_all_trim_spin.setValue(float(params["trim_mm"]))
            if "smooth_edge" in params:
                self.fill_all_smooth_check.setChecked(bool(params["smooth_edge"]))
            if "fair" in params:
                self.fill_all_fair_check.setChecked(bool(params["fair"]))
            self.do_fill_holes_all()
        elif suggestion.action == "close_ends":
            params = suggestion.params
            if "length" in params:
                self.close_all_end_spin.setValue(float(params["length"]))
            if "smooth_edge" in params:
                self.close_all_smooth_check.setChecked(bool(params["smooth_edge"]))
            self.do_close_ends_all()
        elif suggestion.action == "make_wall_all":
            params = suggestion.params
            if "thickness" in params:
                self.wall_all_spin.setValue(float(params["thickness"]))
            if "direction" in params:
                idx = self.wall_all_dir_combo.findData(str(params["direction"]))
                if idx >= 0:
                    self.wall_all_dir_combo.setCurrentIndex(idx)
            self.do_make_wall_all()
        elif suggestion.action in ai.SELECT_ACTIONS:
            summary = self._ai_run_select_action(suggestion)
            self.log(summary)
        elif suggestion.action in ai.SELECTION_ACTIONS:
            params = suggestion.params
            if suggestion.action == "fill_hole":
                if "trim_mm" in params:
                    self.trim_spin.setValue(float(params["trim_mm"]))
                if "smooth_edge" in params:
                    self.smooth_edge_check.setChecked(bool(params["smooth_edge"]))
                if "fair" in params:
                    self.fair_check.setChecked(bool(params["fair"]))
                self.sel_fill()
            elif suggestion.action == "close_end":
                if "length" in params:
                    self.close_end_spin.setValue(float(params["length"]))
                if "smooth_edge" in params:
                    self.smooth_edge_check.setChecked(bool(params["smooth_edge"]))
                self.sel_close_end()
            elif suggestion.action == "make_wall":
                if "thickness" in params:
                    self.wall_spin.setValue(float(params["thickness"]))
                if "direction" in params:
                    idx = self.wall_dir_combo.findData(str(params["direction"]))
                    if idx >= 0:
                        self.wall_dir_combo.setCurrentIndex(idx)
                self.sel_make_wall()
            elif suggestion.action == "smooth_selected":
                if "steps" in params:
                    target = int(float(params["steps"]))
                    best = min(
                        range(self.sel_smooth_combo.count()),
                        key=lambda i: abs(
                            int(self.sel_smooth_combo.itemData(i)) - target
                        ),
                    )
                    self.sel_smooth_combo.setCurrentIndex(best)
                self.sel_smooth()
            elif suggestion.action == "delete_selected":
                self.sel_delete()

    def ai_test_connection(self):
        if self._ai_busy:
            return
        config = self._ai_config()
        self.ai_conn_label.setText("Testing…")
        self.ai_conn_label.setStyleSheet("color: #999; font-size: 11px;")
        worker = Worker(lambda: ai.list_models(config), self)
        worker.done.connect(lambda models: self._finish_ai_test(worker, models, None))
        worker.failed.connect(lambda msg: self._finish_ai_test(worker, None, msg))
        self._ai_workers.append(worker)
        self._update_ai_ui()
        worker.start()

    def _finish_ai_test(self, worker, models, error):
        worker.wait(2000)
        self._release_worker(worker)
        self._ai_workers = [w for w in self._ai_workers if w is not worker]
        if error is not None:
            self.ai_conn_label.setText("Failed: " + error)
            self.ai_conn_label.setStyleSheet("color: #ef5350; font-size: 11px;")
            self.log("AI connection failed: " + error)
        else:
            if not self.ai_model_edit.text().strip() and models:
                self.ai_model_edit.setText(models[0])
                self._save_ai_settings()
            shown = ", ".join(models[:4]) + ("…" if len(models) > 4 else "")
            text = f"Connected: {len(models)} model(s)"
            if shown:
                text += f" — {shown}"
            self.ai_conn_label.setText(text)
            self.ai_conn_label.setStyleSheet("color: #66bb6a; font-size: 11px;")
            self.log("AI server OK: " + text)
        self._update_ai_ui()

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
        self._section_plane = vtkPlane()
        self._section_plane.SetNormal(1.0, 0.0, 0.0)
        self._section_plane.SetOrigin(0.0, 0.0, 0.0)

    def _set_ortho(self, on: bool):
        ren = self.plotter.renderer
        cam = ren.GetActiveCamera()
        if bool(cam.GetParallelProjection()) == bool(on):
            self._update_status_bar()
            return
        if on:
            focal = np.asarray(cam.GetFocalPoint(), dtype=float)
            pos = np.asarray(cam.GetPosition(), dtype=float)
            dist = float(np.linalg.norm(focal - pos))
            half = dist * np.tan(np.radians(float(cam.GetViewAngle())) / 2.0)
            cam.SetParallelProjection(True)
            cam.SetParallelScale(max(half, 1e-6))
        else:
            cam.SetParallelProjection(False)
        ren.ResetCameraClippingRange()
        self.plotter.render()
        self._update_status_bar()

    def reset_view(self):
        if self.mesh is None:
            return
        self.plotter.reset_camera()
        self.plotter.render()
        self._update_status_bar()

    def _set_ghost(self, on: bool):
        self._apply_ghost()
        self.plotter.render()
        self._update_status_bar()

    def _apply_ghost(self):
        actor = self._mesh_actor
        if actor is None:
            return
        ghost = bool(
            getattr(self, "ghost_btn", None) is not None
            and self.ghost_btn.isChecked()
        )
        actor.prop.opacity = 0.45 if ghost else 1.0

    def _section_enabled(self) -> bool:
        btn = getattr(self, "section_btn", None)
        return bool(btn is not None and btn.isChecked())

    def _update_section_range(self):
        spin = getattr(self, "section_pos_spin", None)
        if spin is None or self.mesh is None:
            return
        axis = self.section_axis_combo.currentData()
        idx = "xyz".index(axis)
        lo = float(self.mesh.vertices[:, idx].min())
        hi = float(self.mesh.vertices[:, idx].max())
        span = max(hi - lo, 1e-6)
        spin.blockSignals(True)
        spin.setRange(lo, hi)
        spin.setSingleStep(max(span / 100.0, 1e-4))
        if not (lo <= spin.value() <= hi):
            spin.setValue((lo + hi) / 2.0)
        spin.blockSignals(False)

    def _update_section_plane(self):
        plane = getattr(self, "_section_plane", None)
        if plane is None or not hasattr(self, "section_axis_combo"):
            return
        axis = self.section_axis_combo.currentData()
        idx = "xyz".index(axis)
        normal = np.zeros(3)
        normal[idx] = -1.0 if self._section_flip else 1.0
        origin = np.zeros(3)
        origin[idx] = float(self.section_pos_spin.value())
        plane.SetNormal(float(normal[0]), float(normal[1]), float(normal[2]))
        plane.SetOrigin(float(origin[0]), float(origin[1]), float(origin[2]))

    def _apply_section(self):
        plane = getattr(self, "_section_plane", None)
        plotter = getattr(self, "plotter", None)
        if plane is None or plotter is None or not hasattr(plotter, "actors"):
            return
        on = self._section_enabled()
        for name in ("mesh", "selection", "problem"):
            actor = plotter.actors.get(name)
            if actor is None:
                continue
            mapper = actor.GetMapper()
            if mapper is None:
                continue
            mapper.RemoveAllClippingPlanes()
            if on:
                mapper.AddClippingPlane(plane)
        plotter.render()

    def _on_section_toggled(self, checked: bool):
        if checked and self.mesh is not None:
            self._update_section_range()
            axis = self.section_axis_combo.currentData()
            idx = "xyz".index(axis)
            v = self.mesh.vertices[:, idx]
            self.section_pos_spin.blockSignals(True)
            self.section_pos_spin.setValue(float((v.min() + v.max()) / 2.0))
            self.section_pos_spin.blockSignals(False)
        self._update_section_plane()
        self._apply_section()
        self._update_buttons()
        self._update_status_bar()
        if checked:
            self.log("Section view on — view only, geometry is unchanged")
        else:
            self.log("Section view off — full model shown")

    def _on_section_changed(self, *_):
        if not hasattr(self, "section_axis_combo"):
            return
        self._update_section_range()
        self._update_section_plane()
        self._apply_section()
        self._update_status_bar()

    def _flip_section(self):
        self._section_flip = not self._section_flip
        self._update_section_plane()
        self._apply_section()
        self._update_status_bar()

    def show_full_model(self):
        if self._section_enabled():
            self.section_btn.setChecked(False)
            return
        self._apply_section()
        self._update_status_bar()

    def log(self, text: str):
        self.report.appendPlainText(text)

    def _spin_tick(self):
        self._spin_index = (self._spin_index + 1) % len(SPINNER)
        self.busy_spin.setText(SPINNER[self._spin_index])

    def _update_busy_ui(self):
        active = self._busy or self._analyzing
        if active:
            if self._busy:
                text = self._op_label or self.doc.op_label or "Working"
                if self.doc.op_cancelled:
                    text = "Stopping"
            else:
                text = "Analyzing model"
            self.busy_label.setText(text + "…")
            if not self._spin_timer.isActive():
                self._spin_timer.start()
            self.busy_frame.setVisible(True)
        else:
            self._spin_timer.stop()
            self.busy_frame.setVisible(False)
        cancel_btn = getattr(self, "cancel_task_btn", None)
        if cancel_btn is not None:
            cancel_btn.setVisible(self._busy)
            cancel_btn.setEnabled(self._busy and not self.doc.op_cancelled)
        self._update_status_bar()

    def _cancel_task(self):
        if not self._busy:
            return
        self.doc.request_cancel()
        self.log("Stopping current operation…")
        self._update_busy_ui()

    def _update_buttons(self):
        has_mesh = self.mesh is not None
        idle = has_mesh and self._idle
        preview = self.doc.preview is not None
        editable = idle and not preview
        for btn in (
            self.repair_btn,
            self.model_apply_btn,
            self.save_btn,
            self.reset_btn,
        ):
            btn.setEnabled(editable)
        self.report_btn.setEnabled(has_mesh)
        for btn in self.tool_buttons.values():
            btn.setEnabled(editable)
        for btn in self.ribbon_action_buttons:
            btn.setEnabled(editable)
        for btn in self.ribbon_view_buttons:
            btn.setEnabled(has_mesh)
        for btn in self.ribbon_tool_buttons.values():
            btn.setEnabled(editable)
        for btn in getattr(self, "measure_buttons", {}).values():
            btn.setEnabled(has_mesh and not self._busy)
        if getattr(self, "measure_clear_btn", None) is not None:
            self.measure_clear_btn.setEnabled(has_mesh)
        section_on = self._section_enabled()
        for widget in (
            getattr(self, "section_axis_combo", None),
            getattr(self, "section_pos_spin", None),
            getattr(self, "section_flip_btn", None),
            getattr(self, "section_full_btn", None),
        ):
            if widget is not None:
                widget.setEnabled(has_mesh and section_on)
        self.model_action_combo.setEnabled(editable)
        has_sel = editable and self.selected is not None and bool(self.selected.any())
        for btn in (
            self.sel_apply_btn,
            self.clear_sel_btn,
            self.invert_sel_btn,
            self.ribbon_sel_buttons["clear"],
            self.ribbon_sel_buttons["invert"],
        ):
            btn.setEnabled(has_sel)
        self.undo_btn.setEnabled(idle and self.doc.can_undo)
        self.redo_btn.setEnabled(idle and self.doc.can_redo)
        undo_label = self.doc.undo_stack[-1].label if self.doc.can_undo else ""
        redo_label = self.doc.redo_stack[-1].label if self.doc.can_redo else ""
        self.undo_btn.setToolTip(
            f"Back: {undo_label} (Ctrl+Z)" if undo_label else "Back (Ctrl+Z)"
        )
        self.redo_btn.setToolTip(
            f"Forward: {redo_label} (Ctrl+Y)" if redo_label else "Forward (Ctrl+Y)"
        )
        self.history_label.setText(self.doc.state_label or "Original model")
        self.undo_sel_btn.setEnabled(editable and bool(self._sel_history))
        self.sel_actions_body.setVisible(has_sel)
        self.sel_actions_hint.setVisible(not has_sel)
        self.sel_action_combo.setEnabled(has_sel)
        self.decimate_spin.setEnabled(editable)
        self.smooth_combo.setEnabled(editable)
        self.sel_smooth_combo.setEnabled(editable)
        self.trim_spin.setEnabled(editable)
        self.fill_all_max_spin.setEnabled(editable)
        self.fill_all_trim_spin.setEnabled(editable)
        self.fill_all_fair_check.setEnabled(editable)
        self.fill_all_smooth_check.setEnabled(editable)
        self.close_all_end_spin.setEnabled(editable)
        self.close_all_smooth_check.setEnabled(editable)
        self.wall_all_spin.setEnabled(editable)
        self.wall_all_dir_combo.setEnabled(editable)
        self.close_end_spin.setEnabled(editable)
        self.wall_spin.setEnabled(editable)
        self.wall_dir_combo.setEnabled(editable)
        self.smooth_edge_check.setEnabled(editable)
        self.front_only_check.setEnabled(editable)
        for name in (
            "preview_before_btn",
            "preview_after_btn",
            "deviation_btn",
            "apply_preview_btn",
            "cancel_preview_btn",
        ):
            btn = getattr(self, name, None)
            if btn is not None:
                btn.setEnabled(preview and not self._busy)
        self._update_repair_controls()
        self._update_compare_ui()
        self._update_document_ui()
        self._update_ai_ui()
        self._update_problem_buttons()

    def _update_compare_ui(self):
        bar = getattr(self, "compare_bar", None)
        if bar is None:
            return
        preview = self.doc.preview
        bar.setVisible(preview is not None)
        if preview is None:
            return
        before = preview.base
        after = preview.mesh
        text = (
            f"<b>{escape(preview.label)}</b> — preview · "
            f"before: {len(before.faces):,} tris → after: {len(after.faces):,} tris"
        ).replace(",", " ")
        if self._preview_show_before:
            text += " · showing <b>Before</b>"
        else:
            text += " · showing <b>After</b>"
        if preview.summary:
            text += " · " + escape(preview.summary)
        if (
            self.deviation_btn.isChecked()
            and not self._preview_show_before
        ):
            if self._deviation_scalars is not None:
                mean = float(np.mean(self._deviation_scalars))
                worst = float(np.max(self._deviation_scalars))
                text += (
                    f" · deviation to before: mean {mean:.3f} mm,"
                    f" max {worst:.3f} mm"
                )
            else:
                text += " · Deviation not measured"
        self.preview_label.setText(text)

    def _update_document_ui(self):
        name = self.doc.file_name
        dirty = self.doc.dirty and self.doc.preview is None
        title = "meshfix — mesh repair"
        if name:
            title = f"meshfix — {name}{' •' if dirty else ''}"
        if self.windowTitle() != title:
            self.setWindowTitle(title)
        if name:
            suffix = " <span style='color:#ffb74d'>• modified</span>" if dirty else ""
            self.file_label.setText(f"<b>{escape(name)}</b>{suffix}")
        else:
            self.file_label.setText(
                "No model loaded — drop an STL / OBJ / PLY file here"
            )
        self._update_history_list()
        self._update_status_bar()

    def _update_history_list(self):
        widget = getattr(self, "history_list", None)
        if widget is None:
            return
        items = self.doc.history_items()
        sig = tuple(
            (
                item["version"],
                item["label"],
                bool(item.get("current")),
                bool(item.get("preview")),
                bool(item.get("exported")),
            )
            for item in items
        )
        if sig == self._history_sig:
            return
        self._history_sig = sig
        widget.blockSignals(True)
        widget.clear()
        for item in reversed(items):
            label = item["label"] or "Original model"
            marks = []
            if item.get("current"):
                marks.append("current")
            if item.get("preview"):
                marks.append("preview")
            if item.get("exported"):
                marks.append("exported")
            suffix = f"  · {', '.join(marks)}" if marks else ""
            entry = QListWidgetItem(f"v{item['version']}  {label}{suffix}")
            entry.setData(Qt.ItemDataRole.UserRole, item["version"])
            if item.get("current"):
                font = entry.font()
                font.setBold(True)
                entry.setFont(font)
            if item.get("preview"):
                entry.setForeground(QColor("#ffb74d"))
            elif item.get("exported"):
                entry.setForeground(QColor("#81c784"))
            widget.addItem(entry)
        widget.blockSignals(False)

    def _on_history_item_clicked(self, item):
        if self._busy or self.doc.preview is not None:
            return
        version = item.data(Qt.ItemDataRole.UserRole)
        if version is None or int(version) == self.doc.version:
            return
        target = next(
            (i for i in self.doc.history_items() if i["version"] == int(version)),
            None,
        )
        if target is None:
            return
        label = target["label"] or "Original"
        self.doc.apply_change(target["mesh"].copy(), label)
        self._pending_label = None
        self._refresh_after_change()
        self.log(f"Restored state: {label}")

    def _run_bg(self, fn, on_done, label: str, allow_preview: bool = False):
        token = self.doc.begin_op(label, allow_preview=allow_preview)
        if token is None:
            self._pending_label = None
            return None
        self._op_label = label
        self.log(label + "…")
        worker = Worker(fn, self)
        worker.done.connect(
            lambda result: self._finish_bg(token, worker, result, on_done, None)
        )
        worker.failed.connect(
            lambda msg: self._finish_bg(token, worker, None, None, msg)
        )
        self._worker = worker
        self._update_busy_ui()
        self._update_buttons()
        worker.start()
        return token

    def _release_worker(self, worker) -> None:
        if isinstance(worker, Worker):
            worker._fn = None
            worker.deleteLater()

    def _finish_bg(self, token, worker, result, on_done, error):
        if self._worker is worker:
            self._worker = None
        self._op_label = ""
        status = self.doc.finish_op(token)
        worker.wait(2000)
        self._release_worker(worker)
        if status != "accepted":
            self._pending_label = None
            if status == "cancelled":
                self.log("Cancelled — late result discarded")
            self._update_busy_ui()
            self._update_buttons()
            return
        if error is not None:
            self._pending_label = None
            self.log(f"Error: {error}")
            QMessageBox.warning(self, "meshfix", f"Operation failed:\n{error}")
        elif on_done is not None:
            on_done(result)
        self._update_busy_ui()
        self._update_buttons()

    def _protected_split(self, mesh: core.Mesh):
        stale = problems_mod.stale_snapshots(mesh, self._protected)
        stale_ids = {id(s) for s in stale}
        valid = [s for s in self._protected if id(s) not in stale_ids]
        return valid, stale

    def _refresh_problems(self):
        tree = getattr(self, "problems_tree", None)
        if tree is None:
            return
        mesh = self.mesh
        diag = self._diag
        self._problems = []
        tree.blockSignals(True)
        tree.clear()
        if mesh is None or diag is None:
            if self.doc.diag_analyzing:
                self.problems_summary.setText("Analyzing\u2026")
            else:
                self.problems_summary.setText("No analysis yet")
            tree.blockSignals(False)
            self._update_protection_ui(0)
            self._update_problem_buttons()
            return
        items = problems_mod.build_problems(diag, mesh, self._protected)
        self._problems = items
        text = problems_mod.summary_text(items)
        rec = problems_mod.recommendation(items)
        if rec:
            text += "\n" + rec
        self.problems_summary.setText(text)
        selected = None
        for group in problems_mod.GROUPS:
            rows = [p for p in items if p.group == group]
            if not rows:
                continue
            top = QTreeWidgetItem(
                [f"{problems_mod.GROUP_TITLES[group]} ({len(rows)})"]
            )
            top.setFlags(Qt.ItemFlag.ItemIsEnabled)
            tree.addTopLevelItem(top)
            for p in rows:
                child = QTreeWidgetItem([p.title])
                child.setData(0, Qt.ItemDataRole.UserRole, p.key)
                child.setToolTip(0, p.detail)
                top.addChild(child)
                if p.key == self._problem_sel:
                    selected = child
            top.setExpanded(True)
        tree.blockSignals(False)
        if selected is not None:
            tree.setCurrentItem(selected)
        else:
            self._problem_sel = None
            self._highlight_problem(None)
        _, stale = self._protected_split(mesh)
        self._update_protection_ui(len(stale))
        self._update_repair_expectations()
        self._update_problem_buttons()

    def _update_protection_ui(self, stale_count: int):
        label = getattr(self, "protection_label", None)
        if label is None:
            return
        n = len(self._protected)
        if n == 0:
            label.setText("Protected contours: none")
        elif stale_count:
            label.setText(
                f"Protected contours: {n} \u2014 {stale_count} no longer match the "
                "mesh: re-check before Auto Repair"
            )
        else:
            label.setText(f"Protected contours: {n}")
        self.recheck_protect_btn.setVisible(bool(stale_count))

    def _find_problem(self, key: str | None):
        if key is None:
            return None
        for p in self._problems:
            if p.key == key:
                return p
        return None

    def _current_problem(self):
        tree = getattr(self, "problems_tree", None)
        if tree is None:
            return None
        item = tree.currentItem()
        if item is None:
            return None
        return self._find_problem(item.data(0, Qt.ItemDataRole.UserRole))

    def _on_problem_selected(self, *_):
        p = self._current_problem()
        self._problem_sel = p.key if p is not None else None
        self._highlight_problem(p)
        self._update_problem_buttons()

    def _highlight_problem(self, p):
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        if "problem" in plotter.actors:
            plotter.remove_actor("problem", render=False)
        mesh = self.mesh
        if (
            p is not None
            and p.localizable
            and mesh is not None
            and self.doc.preview is None
        ):
            try:
                if p.loop:
                    pts = np.asarray(mesh.vertices, dtype=float)[list(p.loop)]
                    pts = np.vstack([pts, pts[:1]])
                    poly = pv.lines_from_points(pts, close=False)
                    plotter.add_mesh(
                        poly,
                        color="#ffb300",
                        line_width=5,
                        name="problem",
                        render=False,
                    )
                else:
                    f = mesh.faces[p.faces]
                    faces_pv = np.hstack(
                        [np.full((len(f), 1), 3, dtype=np.int64), f.astype(np.int64)]
                    ).ravel()
                    poly = pv.PolyData(mesh.vertices.astype(np.float32), faces_pv)
                    plotter.add_mesh(
                        poly, color="#ffb300", name="problem", render=False
                    )
            except Exception:
                pass
        plotter.render()

    def _problem_show(self):
        p = self._current_problem()
        mesh = self.mesh
        if p is None or not p.localizable or mesh is None or self._busy:
            return
        verts = np.unique(mesh.faces[p.faces])
        pts = np.asarray(mesh.vertices, dtype=float)[verts]
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        pad = max(0.25 * float(np.linalg.norm(hi - lo)), 1e-3)
        if self._problem_camera is None:
            try:
                self._problem_camera = tuple(self.plotter.camera_position)
            except Exception:
                self._problem_camera = None
        self.plotter.reset_camera(
            bounds=(
                float(lo[0] - pad),
                float(hi[0] + pad),
                float(lo[1] - pad),
                float(hi[1] + pad),
                float(lo[2] - pad),
                float(hi[2] + pad),
            )
        )
        self.plotter.render()
        self._update_problem_buttons()

    def _problem_back(self):
        if self._problem_camera is None:
            return
        try:
            self.plotter.camera_position = self._problem_camera
        except Exception:
            pass
        self._problem_camera = None
        self.plotter.render()
        self._update_problem_buttons()

    def _problem_select(self):
        p = self._current_problem()
        mesh = self.mesh
        if p is None or not p.localizable or mesh is None or self._busy:
            return
        if self.doc.preview is not None:
            return
        mask = np.zeros(len(mesh.faces), dtype=bool)
        mask[p.faces] = True
        self._gesture_mode = "replace"
        self._apply_selection_mask(mask)
        self.log(f"Selected: {p.title}")

    def _problem_toggle_protect(self):
        p = self._current_problem()
        mesh = self.mesh
        if p is None or p.kind != "hole" or not p.loop or mesh is None:
            return
        if self._busy or self.doc.preview is not None:
            return
        snap = core.snapshot_loop(mesh.vertices, p.loop)
        if p.protected:
            answer = QMessageBox.question(
                self,
                "meshfix",
                f"Allow fixing this contour?\n{p.title}\n"
                "Future Auto Repair and Fill Holes may fill it.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
            self._protected = [
                s for s in self._protected if not core.snap_matches(s, snap)
            ]
            self.log(f"Protection removed: {p.title}")
        else:
            if any(core.snap_matches(s, snap) for s in self._protected):
                return
            self._protected.append(snap)
            self.log(f"Protected: {p.title}")
        self._refresh_problems()

    def _problem_fill(self):
        p = self._current_problem()
        mesh = self.mesh
        if (
            p is None
            or p.kind != "hole"
            or not p.loop
            or mesh is None
            or self._busy
            or self.doc.preview is not None
            or p.protected
        ):
            return
        trim = float(self.fill_all_trim_spin.value())
        smooth = self.fill_all_smooth_check.isChecked()
        fair = self.fill_all_fair_check.isChecked()
        self.push_undo("Fill Contour")

        def work():
            return core.fill_holes(
                mesh,
                allowed_loops=[list(p.loop)],
                trim_mm=trim,
                smooth_edge=smooth,
                fair=fair,
            )

        def done(result):
            out, count = result
            if not count:
                self._discard_pending()
                self.log("Contour was not filled: it is no longer open or is protected")
                return
            self._apply_result(out, f"Filled {count} contour(s)")

        self._run_bg(work, done, "Filling contour")

    def _recheck_protection(self):
        mesh = self.mesh
        if mesh is None:
            return
        valid, stale = self._protected_split(mesh)
        self._protected = valid
        if stale:
            self.log(
                f"Protection re-checked: dropped {len(stale)} contour(s) that "
                "no longer match the mesh"
            )
        self._refresh_problems()

    def _update_problem_buttons(self):
        p = self._current_problem()
        idle = (
            not self._busy
            and self.doc.preview is None
            and self.mesh is not None
        )
        local = bool(p is not None and p.localizable and idle)
        for name in ("problem_show_btn", "problem_select_btn"):
            btn = getattr(self, name, None)
            if btn is None:
                continue
            btn.setEnabled(local)
            if local:
                tip = ""
            elif p is None:
                tip = "Select a problem first"
            elif not p.localizable:
                tip = "Aggregate count: no single location to show"
            else:
                tip = "Finish or cancel the current task first"
            btn.setToolTip(tip)
        back = getattr(self, "problem_back_btn", None)
        if back is not None:
            back.setVisible(self._problem_camera is not None)
            back.setEnabled(self._problem_camera is not None)
        protect = getattr(self, "problem_protect_btn", None)
        if protect is not None:
            is_hole = p is not None and p.kind == "hole"
            protect.setEnabled(bool(is_hole and idle))
            protect.setText(
                "Allow fixing" if p is not None and p.protected else "Protect"
            )
        fill = getattr(self, "problem_fill_btn", None)
        if fill is not None:
            fill.setVisible(
                p is not None and p.kind == "hole" and p.group == "decide"
            )
            fill.setEnabled(
                bool(
                    p is not None
                    and p.kind == "hole"
                    and not p.protected
                    and idle
                )
            )
        hint = getattr(self, "problems_hint", None)
        if hint is not None:
            if self.doc.preview is not None:
                hint.setText(
                    "Problems show the current model. Apply or cancel the "
                    "preview to act on them."
                )
            elif p is not None:
                hint.setText(p.detail)
            else:
                hint.setText(
                    "Click a problem to highlight it; Show zooms in, Select "
                    "copies its faces to the working selection."
                )

    def _start_diagnose(self):
        mesh = self.mesh
        if mesh is None:
            self.doc.invalidate_diag()
            self._refresh_problems()
            self.update_status()
            return
        revision = self.doc.revision
        cached = self._diag_cache.get(revision)
        if cached is not None:
            token = self.doc.begin_diag()
            self._diag = cached
            self.doc.finish_diag(token)
            self._refresh_problems()
            self.update_status()
            self._update_busy_ui()
            self._update_buttons()
            return
        token = self.doc.begin_diag()
        self._refresh_problems()
        self.update_status()
        worker = Worker(lambda: core.diagnose(mesh), self)
        worker.done.connect(
            lambda result: self._finish_diagnose(token, worker, result, None, revision)
        )
        worker.failed.connect(
            lambda msg: self._finish_diagnose(token, worker, None, msg, revision)
        )
        self._diag_workers.append((token, worker))
        self._update_busy_ui()
        self._update_buttons()
        worker.start()

    def _finish_diagnose(self, token, worker, result, error=None, revision=None):
        worker.wait(2000)
        self._release_worker(worker)
        self._diag_workers = [
            (t, w) for t, w in self._diag_workers if w is not worker
        ]
        status = self.doc.finish_diag(token)
        if status == "accepted":
            if result is not None:
                self._diag = result
                if revision is not None:
                    self._diag_cache[revision] = result
                    while len(self._diag_cache) > 4:
                        self._diag_cache.pop(next(iter(self._diag_cache)))
                self._update_plane_default()
            elif error is not None:
                self.log(f"Analysis failed: {error}")
            self._refresh_problems()
        self.update_status()
        self._update_busy_ui()
        self._update_buttons()

    def push_undo(self, label: str = ""):
        if self.mesh is None:
            return
        self._pending_label = label

    def _discard_pending(self):
        self._pending_label = None

    def _refresh_after_change(
        self, reset_camera: bool = False, clear_selection: bool = True
    ):
        if self._ai_suggestion is not None:
            self._set_ai_suggestion(None)
        self._reset_measurements()
        self._update_section_range()
        self._update_section_plane()
        self.render_mesh(reset_camera, clear_selection=clear_selection)
        self.update_status()
        self._update_decimate_preview()
        self._update_buttons()
        self._start_diagnose()

    def set_mesh(self, mesh: core.Mesh, reset_camera: bool = False):
        label = self._pending_label or "Edit"
        self._pending_label = None
        self.doc.apply_change(mesh, label)
        self._preview_show_before = False
        self._reset_deviation()
        self._reset_measurements()
        self._refresh_after_change(reset_camera)

    def _stage_result(self, mesh: core.Mesh, summary: str = ""):
        replace = self.doc.preview is not None
        label = self._pending_label or ""
        self._pending_label = None
        preview = self.doc.stage_preview(
            mesh, label=label, summary=summary, replace=replace
        )
        if preview is None:
            return
        self._preview_show_before = False
        self._reset_deviation()
        self._reset_measurements()
        before_btn = getattr(self, "preview_before_btn", None)
        after_btn = getattr(self, "preview_after_btn", None)
        if before_btn is not None and after_btn is not None:
            before_btn.setChecked(False)
            after_btn.setChecked(True)
        self._refresh_after_change()

    def _apply_result(self, mesh: core.Mesh, message: str):
        self.log(message)
        self._stage_result(mesh, message)

    def _accept_preview(self):
        if self._busy or self.doc.preview is None:
            return
        preview = self.doc.apply_preview()
        if preview is None:
            return
        self._preview_show_before = False
        self._reset_deviation()
        self._reset_measurements()
        self.log(f"Applied: {preview.label}")
        self._refresh_after_change()
        self._update_buttons()

    def _cancel_preview(self):
        if self._busy or self.doc.preview is None:
            return
        preview = self.doc.cancel_preview()
        if preview is None:
            return
        self._preview_show_before = False
        self._reset_deviation()
        self._reset_measurements()
        self.log(f"Preview cancelled: {preview.label}")
        self._refresh_after_change(clear_selection=False)
        self._update_buttons()

    def _reset_deviation(self):
        self._deviation_scalars = None
        self._deviation_error = None
        self._deviation_key = None
        btn = getattr(self, "deviation_btn", None)
        if btn is not None and btn.isChecked():
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)

    def _ensure_deviation(self):
        preview = self.doc.preview
        if preview is None:
            self._deviation_scalars = None
            self._deviation_error = None
            self._deviation_key = None
            return
        key = (id(preview), len(preview.mesh.vertices), len(preview.mesh.faces))
        if self._deviation_key == key and (
            self._deviation_scalars is not None or self._deviation_error
        ):
            return
        self._deviation_key = key
        try:
            scalars = core.surface_deviation(preview.mesh, preview.base)
        except Exception as exc:
            self._deviation_scalars = None
            self._deviation_error = f"{type(exc).__name__}: {exc}"
            return
        if len(scalars) != len(preview.mesh.vertices) or not np.all(
            np.isfinite(scalars)
        ):
            self._deviation_scalars = None
            self._deviation_error = "no reliable distances"
            return
        self._deviation_scalars = scalars
        self._deviation_error = None

    def _on_preview_view_changed(self, *_):
        if self.doc.preview is None:
            return
        self._preview_show_before = self.preview_before_btn.isChecked()
        if self.deviation_btn.isChecked() and not self._preview_show_before:
            self._ensure_deviation()
        self.render_mesh(clear_selection=False)
        self._update_compare_ui()

    def render_mesh(
        self,
        reset_camera: bool = False,
        clear_selection: bool = True,
        mesh: core.Mesh | None = None,
    ):
        m = mesh
        if m is None:
            if self._preview_show_before and self.doc.preview is not None:
                m = self.doc.preview.base
            else:
                m = self.mesh
        if m is None:
            return
        faces_pv = np.hstack(
            [np.full((len(m.faces), 1), 3, dtype=np.int64), m.faces.astype(np.int64)]
        ).ravel()
        poly = pv.PolyData(m.vertices.astype(np.float32), faces_pv)
        for name in ("mesh", "selection", "problem"):
            if name in self.plotter.actors:
                self.plotter.remove_actor(name, render=False)
        scalars = None
        deviation_btn = getattr(self, "deviation_btn", None)
        if (
            self.doc.preview is not None
            and not self._preview_show_before
            and deviation_btn is not None
            and deviation_btn.isChecked()
            and self._deviation_scalars is not None
            and len(self._deviation_scalars) == len(m.vertices)
        ):
            scalars = self._deviation_scalars
        if scalars is None:
            try:
                self.plotter.remove_scalar_bar(render=False)
            except Exception:
                pass
            self._mesh_actor = self.plotter.add_mesh(
                poly,
                color=MESH_COLOR,
                smooth_shading=True,
                show_edges=self.edges_check.isChecked(),
                edge_color="#7a8791",
                reset_camera=False,
                name="mesh",
            )
        else:
            hi = max(float(np.percentile(scalars, 99.0)), 0.01)
            self._mesh_actor = self.plotter.add_mesh(
                poly,
                scalars=scalars,
                cmap="turbo",
                clim=[0.0, hi],
                smooth_shading=True,
                show_edges=self.edges_check.isChecked(),
                edge_color="#7a8791",
                reset_camera=False,
                name="mesh",
                scalar_bar_args={
                    "title": "Deviation, mm",
                    "n_labels": 4,
                    "fmt": "%.3g",
                },
            )
        self._apply_ghost()
        self._apply_section()
        if reset_camera:
            self.plotter.reset_camera()
        self._tree = None
        self._centers = None
        self._normals = None
        self._part_index = None
        self._gesture_mode = "replace"
        self._gesture_before = None
        self._rect_start = None
        self._hide_rect()
        if clear_selection:
            self.selected = np.zeros(len(m.faces), dtype=bool)
            self._sel_history.clear()
            self.sel_info.setText("Nothing selected")
            self.sel_info.setStyleSheet("color: #aaaaaa;")
            self.plotter.render()
        else:
            self._update_selection()

    def update_status(self):
        self._update_status_bar()
        retry = getattr(self, "retry_diag_btn", None)
        if retry is not None:
            retry.setVisible(
                self.mesh is not None and self._diag is None and not self._analyzing
            )
        if self.mesh is None:
            self.status_label.setText("")
            return
        d = self._diag
        if d is None:
            if self._analyzing:
                self.status_label.setText(
                    "<div style='color:#555'>Analyzing model…</div>"
                )
            else:
                self.status_label.setText(
                    "<div style='color:#b26a00'>Analysis unavailable — "
                    "use Retry in the Model report.</div>"
                )
            return

        def mark(ok: bool) -> str:
            color = "#2e7d32" if ok else "#c62828"
            return f"<span style='color:{color}'>{'✓' if ok else '✗'}</span>"

        statuses = getattr(d, "check_status", {}) or {}
        errors = getattr(d, "check_errors", {}) or {}

        def check_mark(key: str, ok: bool) -> str:
            status = statuses.get(key)
            if status and status != "ok":
                detail = errors.get(key, "")
                text = f"? {escape(str(status))}"
                if detail:
                    text += f": {escape(str(detail))}"
                return f"<span style='color:#b26a00'>{text}</span>"
            return mark(ok)

        def check_value(key: str, value: str) -> str:
            status = statuses.get(key)
            return "not checked" if status and status != "ok" else value

        holes = str(len(d.holes))
        if d.holes:
            shown = ", ".join(f"{h:.1f}" for h in d.hole_diameters[:4])
            more = "…" if len(d.holes) > 4 else ""
            holes += f" ({shown}{more} mm)"
        if d.print_ready:
            banner = (
                "<div style='background:#e8f5e9;color:#1b5e20;padding:4px 8px;"
                "border-radius:4px;font-weight:700'>WATERTIGHT</div>"
            )
        else:
            banner = (
                "<div style='background:#fff3e0;color:#e65100;padding:4px 8px;"
                "border-radius:4px;font-weight:700'>NEEDS ATTENTION</div>"
            )
        size = d.size
        volume_label = "Volume" if getattr(d, "volume_reliable", True) else "Volume (approx)"
        reasons = list(getattr(d, "print_ready_reasons", []) or [])
        reasons_html = ""
        if reasons and not d.print_ready:
            items = "".join(
                f"<li>{escape(r)}</li>" for r in reasons[:6]
            )
            reasons_html = (
                "<div style='margin-top:4px;color:#8d4b00'>"
                "<b>Not watertight because:</b>"
                f"<ul style='margin:2px 0 0 16px;padding:0'>{items}</ul></div>"
            )
        html = f"""{banner}
<table cellspacing='4'>
<tr><td>{mark(d.watertight)} Watertight</td><td>{'yes' if d.watertight else 'no'}</td></tr>
<tr><td>{mark(d.components == 1)} Shells</td><td>{d.components}</td></tr>
<tr><td>{mark(not d.holes)} Holes</td><td>{holes}</td></tr>
<tr><td>{mark(d.non_manifold_edges == 0)} Non-manifold edges</td><td>{d.non_manifold_edges}</td></tr>
<tr><td>{check_mark('non_manifold_vertices', d.non_manifold_vertices == 0)} Non-manifold vertices</td><td>{check_value('non_manifold_vertices', str(d.non_manifold_vertices))}</td></tr>
<tr><td>{check_mark('self_intersections', d.self_intersections == 0)} Self-intersections</td><td>{check_value('self_intersections', str(d.self_intersections))}</td></tr>
<tr><td>{mark(d.spikes == 0)} Spikes</td><td>{d.spikes}</td></tr>
<tr><td>Rough faces (noise)</td><td>{d.rough_faces:,}</td></tr>
<tr><td>Triangles</td><td>{d.faces:,}</td></tr>
<tr><td>{volume_label}</td><td>{d.volume:,.1f} mm³</td></tr>
<tr><td>Size</td><td>{size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f} mm</td></tr>
</table>{reasons_html}"""
        self.status_label.setText(html.replace(",", " "))
        self._position_report_overlay()
        self._update_status_bar()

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
        if not self._confirm_discard(
            "Open another model",
            "The current model has unsaved changes. Discard them and open another model?",
        ):
            return

        def work():
            return core.load_mesh(path)

        def done(mesh: core.Mesh):
            name = Path(path).name
            self.doc.load(mesh, name, str(path))
            self._diag_cache.clear()
            self._pending_label = None
            self._preview_show_before = False
            self._last_repair_summary = ""
            self._protected = []
            self._problem_camera = None
            self._problem_sel = None
            self._reset_deviation()
            self._reset_measurements()
            self._reset_ai_chat()
            self.decimate_spin.setValue(min(300_000, max(1000, len(mesh.faces))))
            self._refresh_after_change(reset_camera=True)
            self.log(
                f"Loaded: {name} ({len(mesh.faces):,} triangles)".replace(",", " ")
            )

        self._run_bg(work, done, "Loading file")

    def _confirm_discard(self, title: str, question: str) -> bool:
        if not self.doc.dirty and self.doc.preview is None:
            return True
        answer = QMessageBox.question(
            self,
            title,
            question,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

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
        valid_protected, stale_protected = self._protected_split(mesh)
        if stale_protected:
            QMessageBox.information(
                self,
                "meshfix",
                f"Protection needs re-check: {len(stale_protected)} protected "
                "contour(s) no longer match the mesh.\nUse Re-check protection "
                "in Diagnostics before Auto Repair.",
            )
            self._discard_pending()
            return
        params = core.RepairParams(
            min_component_fraction=s["fragment_fraction"] / 100.0,
            max_hole_diameter=limit,
            smooth_iterations=int(s["smooth_steps"]),
            decimate_threshold=int(s["decimate_threshold"]),
            decimate_target=int(s["decimate_target"]),
            weld=s["weld"],
            remove_fragments=s["fragments"],
            repair_non_manifold=s["topology"],
            repair_intersections=s["intersections"],
            fill_holes=s["fill"],
            smooth=s["smooth"],
            simplify=s["simplify"],
            policy=core.RepairPolicy(protected_loops=valid_protected),
        )

        def work():
            return core.repair(mesh, params)

        def done(result):
            fixed, report = result
            self.log("— Auto Repair —")
            for step in report.steps:
                self.log("  • " + step)
            if report.skipped:
                self.log("  • Skipped or rolled back: " + ", ".join(report.skipped))
            kept_largest = False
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
                    kept_largest = True
                    self.log("  • Kept only the largest shell")
            summary = repair_stage_summary(report)
            if report.after is not None and not kept_largest:
                items = problems_mod.build_problems(report.after, fixed)
                counts = problems_mod.summarize(items)
                left = counts["fix"] + counts["decide"]
                if left or counts["keep"]:
                    summary += (
                        f" · Remaining: {left} to fix or review, "
                        f"{counts['keep']} kept"
                    )
            self._last_repair_summary = summary
            self._stage_result(fixed, self._last_repair_summary)

        self._run_bg(work, done, "Repairing model")

    def do_fill_holes_all(self):
        if self.mesh is None or self._busy:
            return
        mesh = self.mesh
        max_mm = float(self.fill_all_max_spin.value())
        max_diameter = max_mm if max_mm > 0 else None
        trim = float(self.fill_all_trim_spin.value())
        smooth = self.fill_all_smooth_check.isChecked()
        fair = self.fill_all_fair_check.isChecked()
        valid_protected, _ = self._protected_split(mesh)
        allowed = None
        if valid_protected:
            v = np.asarray(mesh.vertices, dtype=float)
            f = np.asarray(mesh.faces, dtype=np.int64)
            allowed = []
            for lp in core.real_loops(f, len(v)):
                geom = core.snapshot_loop(v, lp)
                if not any(core.snap_matches(s, geom) for s in valid_protected):
                    allowed.append(list(lp))
            if not allowed:
                self.log("Fill Holes: every open boundary is protected")
                return
        self.push_undo("Fill Holes")
        self._run_bg(
            lambda: core.fill_holes(
                mesh,
                max_diameter=max_diameter,
                trim_mm=trim,
                smooth_edge=smooth,
                fair=fair,
                allowed_loops=allowed,
            ),
            self._apply_fill,
            "Filling holes",
        )

    def do_close_ends_all(self):
        if self.mesh is None or self._busy:
            return
        mesh = self.mesh
        length = float(self.close_all_end_spin.value())
        smooth = self.close_all_smooth_check.isChecked()
        self.push_undo("Close Ends")
        self._run_bg(
            lambda: core.close_end(
                mesh, face_mask=None, length=length, smooth_edge=smooth
            ),
            lambda res: self._apply_close_end(res, length),
            "Closing ends",
        )

    def do_make_wall_all(self):
        if self.mesh is None or self._busy:
            return
        d = self._diag or core.diagnose(self.mesh)
        if d.boundary_edges == 0:
            self.log(
                "Make Wall needs an open surface: the whole model is already closed"
            )
            return
        mesh = self.mesh
        thickness = float(self.wall_all_spin.value())
        direction = self.wall_all_dir_combo.currentData()
        mask = np.ones(len(mesh.faces), dtype=bool)
        self.push_undo("Make Wall")
        self._run_bg(
            lambda: core.make_wall(
                mesh, mask, thickness=thickness, direction=direction
            ),
            lambda res: self._apply_result(
                res,
                f"Wall: {thickness:g} mm {direction} (whole model, "
                f"{len(mask):,} faces)".replace(",", " "),
            ),
            "Making wall",
        )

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
        if self.doc.preview is not None:
            self.log(
                "Accept or cancel the preview before reconstructing the surface"
            )
            return
        answer = QMessageBox.question(
            self,
            "Reconstruct surface (Poisson)",
            "Full surface reconstruction replaces the whole surface with a new "
            "one. Functional openings and fine details may be lost.\n"
            "Continue?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self.push_undo("Poisson")
        mesh = self.mesh

        def work():
            fixed = core.reconstruct_poisson(mesh, depth=8)
            return fixed, core.assess_reconstruction(mesh, fixed)

        def done(result):
            fixed, assessment = result
            tris = f"{len(fixed.faces):,}".replace(",", " ")
            summary = (
                f"Reconstructed: {tris} triangles — "
                f"{core.reconstruction_summary(assessment)}"
            )
            self.log("Poisson check: " + core.reconstruction_summary(assessment))
            self._apply_result(fixed, summary)

        self._run_bg(
            work,
            done,
            "Reconstructing surface (Poisson)",
        )

    def _xyz_page(
        self,
        key: str,
        hint: str,
        labels: tuple[str, str, str],
        lo: float,
        hi: float,
        value: float,
        step: float,
        single: float,
        suffix: str,
        tip: str,
    ) -> tuple[QDoubleSpinBox, QDoubleSpinBox, QDoubleSpinBox]:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        row = QHBoxLayout()
        spins: list[QDoubleSpinBox] = []
        for label in labels:
            row.addWidget(QLabel(label))
            spin = DecimalSpinBox()
            spin.setRange(lo, hi)
            spin.setDecimals(2)
            spin.setSingleStep(single)
            spin.setValue(value)
            spin.setSuffix(suffix)
            spin.setToolTip(tip)
            row.addWidget(spin, 1)
            spins.append(spin)
        layout.addLayout(row)
        layout.addWidget(self._hint_label(hint))
        self._model_pages[key] = page
        return spins[0], spins[1], spins[2]

    def do_move(self):
        if self.mesh is None or self._busy:
            return
        offset = (
            float(self.move_x_spin.value()),
            float(self.move_y_spin.value()),
            float(self.move_z_spin.value()),
        )
        if not any(offset):
            self.log("Move: the offset is zero — nothing to change")
            return
        self.push_undo("Move")
        self._apply_result(
            core.transform_mesh(self.mesh, offset=offset),
            f"Moved by ({offset[0]:g}, {offset[1]:g}, {offset[2]:g}) mm",
        )

    def do_rotate(self):
        if self.mesh is None or self._busy:
            return
        rotation = (
            float(self.rot_x_spin.value()),
            float(self.rot_y_spin.value()),
            float(self.rot_z_spin.value()),
        )
        if not any(rotation):
            self.log("Rotate: the angles are zero — nothing to change")
            return
        self.push_undo("Rotate")
        self._apply_result(
            core.transform_mesh(self.mesh, rotation=rotation),
            f"Rotated about the center: X {rotation[0]:g}°, Y {rotation[1]:g}°, Z {rotation[2]:g}°",
        )

    def do_scale(self):
        if self.mesh is None or self._busy:
            return
        percent = float(self.scale_spin.value())
        if abs(percent - 100.0) < 1e-9:
            self.log("Scale: 100 % keeps the size — nothing to change")
            return
        self.push_undo("Scale")
        self._apply_result(
            core.transform_mesh(self.mesh, scale=percent / 100.0),
            f"Scaled to {percent:g}% about the center",
        )

    def do_place(self):
        if self.mesh is None or self._busy:
            return
        self.push_undo("Place")
        self._apply_result(core.place_on_bed(self.mesh), "Model placed on ground")
        self.plotter.reset_camera()
        self.plotter.render()

    def do_fix_normals(self):
        if self.mesh is None or self._busy:
            return
        self.push_undo("Fix Normals")
        mesh = self.mesh
        self._run_bg(
            lambda: core.fix_normals(mesh),
            lambda res: self._apply_result(res, "Normals fixed (outward)"),
            "Fixing normals",
        )

    def do_plane_cut(self):
        if self.mesh is None or self._busy:
            return
        mesh = self.mesh
        axis = self.plane_axis_combo.currentData()
        at = float(self.plane_at_spin.value())
        keep = self.plane_keep_combo.currentData()
        self.push_undo("Cut by Plane")

        def done(result):
            cut, filled = result
            self._apply_result(
                cut,
                f"Cut by plane {axis}={at:g} mm ({keep}), capped: {filled}",
            )

        self._run_bg(
            lambda: core.cut_plane(mesh, axis=axis, value=at, keep=keep),
            done,
            "Cutting by plane",
        )

    def do_remesh(self):
        if self.mesh is None or self._busy:
            return
        mesh = self.mesh
        target = float(self.remesh_spin.value())
        self.push_undo("Remesh")
        self._run_bg(
            lambda: core.remesh_isotropic(mesh, target_edge=target),
            lambda res: self._apply_result(
                res,
                f"Remeshed: {len(res.faces):,} triangles, edge ≈ {target:g} mm".replace(
                    ",", " "
                ),
            ),
            "Remeshing",
        )

    def do_meshfix(self):
        if self.mesh is None or self._busy:
            return
        mesh = self.mesh
        self.push_undo("MeshFix")
        self._run_bg(
            lambda: core.meshfix_repair(mesh),
            lambda res: self._apply_result(
                res, f"MeshFix repair: {len(res.faces):,} triangles".replace(",", " ")
            ),
            "Running MeshFix",
        )

    def do_remove_spikes(self):
        if self.mesh is None or self._busy:
            return
        mesh = self.mesh
        self.push_undo("Remove Spikes")

        def done(result):
            fixed, moved = result
            if moved == 0:
                self._discard_pending()
                self.log("No spikes found")
                self._update_buttons()
                return
            self._apply_result(fixed, f"Removed spikes: {moved}")

        self._run_bg(
            lambda: core.remove_spikes(mesh),
            done,
            "Removing spikes",
        )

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
                self._discard_pending()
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
            self._discard_pending()
            self.log("No holes found")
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
        fair = self.fair_check.isChecked()
        self.push_undo("Fill Hole")
        self._run_bg(
            lambda: core.fill_holes(
                mesh, face_mask=mask, trim_mm=trim, smooth_edge=smooth, fair=fair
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
            self._discard_pending()
            self.log("No open boundary found")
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

    def sel_simplify(self):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        mask = self.selected.copy()
        mesh = self.mesh
        total = len(mesh.faces)
        sel_count = int(mask.sum())
        target_total = int(self.decimate_spin.value())
        ratio = min(1.0, target_total / total) if total else 1.0
        sel_target = max(1, int(round(sel_count * ratio)))
        if sel_target >= sel_count:
            self.log(
                "Simplification is not needed: the target is not below the model size"
            )
            return
        self.push_undo("Simplify Sel")
        self._run_bg(
            lambda: core.decimate_selected(mesh, mask, sel_target),
            lambda res: self._apply_result(
                res,
                f"Selection simplified: {total:,} → {len(res.faces):,} triangles".replace(
                    ",", " "
                ),
            ),
            "Simplifying selection",
        )

    def sel_remesh(self):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        mask = self.selected.copy()
        mesh = self.mesh
        before = len(mesh.faces)
        target = float(self.remesh_spin.value())
        self.push_undo("Remesh Sel")
        self._run_bg(
            lambda: core.remesh_selected(mesh, mask, target_edge=target),
            lambda res: self._apply_result(
                res,
                f"Selection remeshed: edge ≈ {target:g} mm, {before:,} → {len(res.faces):,} triangles".replace(
                    ",", " "
                ),
            ),
            "Remeshing selection",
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

    def _camera_direction(self) -> np.ndarray:
        cam = self.plotter.renderer.GetActiveCamera()
        if cam.GetParallelProjection():
            d = -np.array(cam.GetDirectionOfProjection(), dtype=float)
        else:
            d = np.array(cam.GetPosition(), dtype=float) - np.array(
                cam.GetFocalPoint(), dtype=float
            )
        length = float(np.linalg.norm(d))
        if length < 1e-12:
            return np.array([0.0, -1.0, 0.0])
        return d / length

    def _smart_select_mask(
        self,
        mesh: core.Mesh,
        key: str,
        params: dict | None = None,
        camera_dir: np.ndarray | None = None,
    ) -> np.ndarray:
        return actions.select_mask(mesh, key, params, camera_dir)

    def _start_smart_select(
        self, key: str, params: dict | None = None, label: str | None = None
    ):
        if self.mesh is None or self._busy:
            return
        mesh = self.mesh
        camera = self._camera_direction()

        def work():
            return self._smart_select_mask(mesh, key, params, camera)

        def done(mask):
            if mask is None:
                return
            if not mask.any():
                self.log("Smart select: nothing matched")
                return
            if self.selected is not None and self.selected.any():
                self._push_sel_history(self.selected)
            self._gesture_mode = "replace"
            self.selected = mask.copy()
            self._update_selection()
            self.log(f"Selected: {int(mask.sum()):,} faces".replace(",", " "))

        self._run_bg(work, done, label or "Selecting region")

    def sel_smart(self):
        if self.mesh is None or self._busy:
            return
        key = self.smart_sel_combo.currentData()
        if not key:
            return
        self._start_smart_select(key, label="Smart select")

    def _grow_shrink(self, grow: bool):
        if self.mesh is None or self.selected is None or not self.selected.any():
            return
        before = self.selected.copy()
        if grow:
            mask = core.grow_face_mask(self.mesh, before, 1)
        else:
            mask = core.shrink_face_mask(self.mesh, before, 1)
        if np.array_equal(mask, before):
            return
        self._push_sel_history(before)
        self.selected = mask
        self._update_selection()

    def sel_grow(self):
        self._grow_shrink(True)

    def sel_shrink(self):
        self._grow_shrink(False)

    def undo(self):
        if self._busy or self.doc.preview is not None:
            return
        label = self.doc.state_label
        step = self.doc.undo()
        if step is None:
            return
        self._refresh_after_change()
        self.log(f"Undo: {label}" if label else "Undo")

    def redo(self):
        if self._busy or self.doc.preview is not None:
            return
        step = self.doc.redo()
        if step is None:
            return
        self._refresh_after_change()
        self.log(f"Redo: {step.label}" if step.label else "Redo")

    def reset(self):
        if self._busy or self.doc.original is None or self.doc.preview is not None:
            return
        self.doc.apply_change(self.doc.original.copy(), "Reset")
        self._pending_label = None
        self._refresh_after_change(True)
        self.log("Reset to original model")

    def do_save(self):
        if self.mesh is None or self._busy or self.doc.preview is not None:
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
                "The model has unresolved issues (see Model report). Save anyway?",
            )
            if answer != QMessageBox.Yes:
                return
        try:
            core.save_stl(self.mesh, path)
        except Exception as exc:
            QMessageBox.warning(self, "meshfix", f"Could not save:\n{exc}")
            return
        self.doc.mark_exported()
        self._update_buttons()
        self.log(f"Saved: {path}")

    def set_tool(self, tool: str):
        if self._busy:
            self._sync_tool_buttons()
            return
        self.tool = tool
        self._measure_pts = []
        self._sync_tool_buttons()
        self.tool_hint.setText(TOOL_HINTS.get(tool, ""))
        self._update_status_bar()
        if tool != "brush":
            self._picking = False
        self._rect_start = None
        self._hide_rect()
        self._orbiting = False
        self._panning = False
        self.plotter.setCursor(
            self._brush_cursor()
            if tool == "brush"
            else (Qt.CursorShape.CrossCursor if tool != "orbit" else Qt.CursorShape.ArrowCursor)
        )

    def _show_help(self):
        box = QMessageBox(self)
        box.setWindowTitle("Keyboard shortcuts")
        box.setText("Keyboard and mouse")
        lines = [
            "Ctrl+O  Open a model",
            "Ctrl+S  Save a copy",
            "Ctrl+Z / Ctrl+Shift+Z  Undo / Redo",
            "Ctrl+Enter  Apply preview",
            "Esc  Cancel preview, gesture or input field, then return to Orbit",
            "Enter in a numeric field  Commit the value",
            "B / R / H / P  Brush / Box / Hole / Part selection",
            "F / Shift+F  Fit view / Fit selection",
            "[ / ]  Brush size",
            "Right click  Context menu",
            "Left drag  Orbit; Shift+right drag  Pan; Wheel  Zoom to cursor",
            "F1  This help",
        ]
        box.setInformativeText(chr(10).join(lines))
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.exec()

    def _escape(self):
        focus = QApplication.focusWidget()
        if isinstance(focus, QDoubleSpinBox) and hasattr(focus, "_focus_value"):
            focus.setValue(focus._focus_value)
            return
        if self.doc.preview is not None and not self._busy:
            self._cancel_preview()
            return
        if self._gesture_before is not None:
            before = self._gesture_before
            self._gesture_before = None
            self._picking = False
            self._rect_start = None
            self._hide_rect()
            self._orbiting = False
            self._panning = False
            self.selected = before.copy()
            self._update_selection()
            return
        self._picking = False
        self._rect_start = None
        self._hide_rect()
        self._orbiting = False
        self._panning = False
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

    def _displayed_mesh(self) -> core.Mesh | None:
        if self._preview_show_before and self.doc.preview is not None:
            return self.doc.preview.base
        if self.doc.preview is not None:
            return self.doc.preview.mesh
        return self.mesh

    def _clear_measure_overlay(self):
        plotter = getattr(self, "plotter", None)
        if plotter is not None and hasattr(plotter, "actors"):
            for name in ("measure_pts", "measure_line"):
                if name in plotter.actors:
                    plotter.remove_actor(name, render=False)
            for actor in getattr(self, "_measure_actors", []):
                try:
                    plotter.remove_actor(actor, render=False)
                except Exception:
                    pass
        self._measure_actors = []
        self._measure_text_actor = None
        if hasattr(self, "measure_label"):
            self.measure_label.setText("")

    def clear_measurements(self):
        self._measure_pts = []
        self._measure_result = ""
        self._clear_measure_overlay()
        plotter = getattr(self, "plotter", None)
        if plotter is not None:
            plotter.render()

    def _reset_measurements(self):
        self._measure_pts = []
        self._measure_result = ""
        self._clear_measure_overlay()

    def _draw_measure(self, points, line_points, text: str):
        self._clear_measure_overlay()
        if not points:
            return
        arr = np.asarray(points, dtype=float)
        self._measure_actors.append(
            self.plotter.add_points(
                arr,
                color="#ffb300",
                point_size=10,
                render_points_as_spheres=True,
                name="measure_pts",
            )
        )
        if line_points is not None and len(line_points) >= 2:
            self._measure_actors.append(
                self.plotter.add_lines(
                    np.asarray(line_points, dtype=float),
                    color="#ffb300",
                    connected=True,
                    name="measure_line",
                )
            )
        if text:
            self._measure_text_actor = self.plotter.add_point_labels(
                arr[-1:],
                [text],
                point_size=0,
                text_color="#ffb300",
                font_size=12,
                always_visible=True,
            )
            self._measure_actors.append(self._measure_text_actor)
        self.plotter.render()

    def _measure_click(self, x: float, y: float):
        mesh = self._displayed_mesh()
        if mesh is None:
            return
        cell, pos = self._pick(x, y)
        if pos is None:
            self.measure_label.setText("No surface under the cursor")
            return
        tool = self.tool
        if tool == "measure_thickness":
            face = mesh.faces[cell]
            tri = mesh.vertices[face]
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            length = float(np.linalg.norm(normal))
            if length <= 0:
                self.measure_label.setText("No exit surface found")
                return
            normal = normal / length
            dist = core.ray_exit_distance(mesh, pos, -normal)
            if dist is None:
                self.measure_label.setText(
                    "No exit surface found — the wall may be open"
                )
                self.log("Thickness: no exit surface along the inward normal")
                return
            text = f"Thickness ≈ {dist:.3f} mm (approximate)"
            self._measure_result = text
            self._draw_measure([pos, pos - normal * dist], [pos, pos - normal * dist], text)
            self.measure_label.setText(text)
            self.log(text)
            return
        self._measure_pts.append(pos)
        need = 2 if tool == "measure_distance" else 3
        pts = list(self._measure_pts)
        self._draw_measure(pts, pts, "")
        if len(pts) < need:
            self.measure_label.setText(f"{len(pts)}/{need} points")
            return
        if tool == "measure_distance":
            d = float(np.linalg.norm(pts[1] - pts[0]))
            text = f"Distance: {d:.3f} mm"
        elif tool == "measure_angle":
            a, b, c = pts
            v1 = a - b
            v2 = c - b
            l1 = float(np.linalg.norm(v1))
            l2 = float(np.linalg.norm(v2))
            if l1 <= 0 or l2 <= 0:
                text = "Angle: points coincide"
            else:
                cosang = float(np.dot(v1, v2) / (l1 * l2))
                ang = float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
                text = f"Angle: {ang:.1f}°"
        else:
            a, b, c = pts
            ab = b - a
            ac = c - a
            n = np.cross(ab, ac)
            area2 = float(np.linalg.norm(n))
            if area2 <= 1e-12:
                text = "Diameter: points are collinear"
            else:
                radius = (
                    float(np.linalg.norm(ab))
                    * float(np.linalg.norm(ac))
                    * float(np.linalg.norm(c - b))
                    / (2.0 * area2)
                )
                text = f"Diameter: {2.0 * radius:.3f} mm"
        self._measure_result = text
        self._draw_measure(pts, pts, text)
        self.measure_label.setText(text)
        self.log(text)
        self._measure_pts = []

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
        et = event.type()
        panel = getattr(self, "ai_panel", None)
        report = getattr(self, "report_panel", None)
        if panel is not None and obj is panel:
            if et in (QEvent.Resize, QEvent.LayoutRequest, QEvent.Show):
                self._position_ai_overlay()
            return False
        if report is not None and obj is report:
            if et in (QEvent.Resize, QEvent.LayoutRequest, QEvent.Show):
                self._position_report_overlay()
            return False
        if isinstance(obj, QDoubleSpinBox):
            if et == QEvent.Type.FocusIn:
                obj._focus_value = obj.value()
            return False
        if obj is getattr(self, "view_area", None) and et == QEvent.Resize:
            self._position_ai_overlay()
            self._position_report_overlay()
            return False
        if obj is self.plotter:
            if et in (QEvent.Resize, QEvent.Move):
                self._position_ai_overlay()
                self._position_report_overlay()
            if et == QEvent.MouseButtonPress:
                if panel is not None:
                    panel.raise_()
                if report is not None and report.isVisible():
                    report.raise_()
            if self._selection_event(event):
                return True
        return super().eventFilter(obj, event)

    def _selection_event(self, event) -> bool:
        et = event.type()
        if (
            et == QEvent.Type.Wheel
            and getattr(self, "mesh", None) is not None
            and not self._busy
        ):
            if self._zoom_to_cursor(event.position(), event.angleDelta().y()):
                return True
        if et in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
            if event.button() == Qt.LeftButton:
                return self._selection_press(
                    *self._vtk_pos(event.position()), event.modifiers()
                )
            if event.button() == Qt.RightButton:
                self._right_press_pos = event.position()
                if self.tool != "orbit":
                    if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                        self._panning = True
                        self._pan_pos = event.position()
                    else:
                        self._orbiting = True
                        self._orbit_pos = event.position()
                    return True
            return False
        if et == QEvent.MouseMove:
            pos = event.position()
            if self._panning:
                dx = pos.x() - self._pan_pos.x()
                dy = pos.y() - self._pan_pos.y()
                self._pan_pos = pos
                self._pan(dx, dy)
                return True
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
            if event.button() == Qt.RightButton:
                panning = self._panning
                self._panning = False
                orbiting = self._orbiting
                self._orbiting = False
                press = getattr(self, "_right_press_pos", None)
                self._right_press_pos = None
                if press is not None and not panning:
                    pos = event.position()
                    still = abs(pos.x() - press.x()) <= 4 and abs(pos.y() - press.y()) <= 4
                    if still and not self._busy and self.mesh is not None:
                        self._show_context_menu(event.globalPosition().toPoint())
                if orbiting or panning:
                    return True
        return False

    def _show_context_menu(self, global_pos):
        self._context_menu().exec(global_pos)

    def _context_menu(self) -> QMenu:
        menu = QMenu(self)
        editable = (
            self.mesh is not None and not self._busy and self.doc.preview is None
        )
        selected = getattr(self, "selected", None)
        count = int(selected.sum()) if selected is not None else 0
        if count:
            header = menu.addAction(
                f"Selection: {count:,} faces".replace(",", " ")
            )
            header.setEnabled(False)
            for label, handler in (
                ("Fill Hole", self.sel_fill),
                ("Close End", self.sel_close_end),
                ("Make Wall", self.sel_make_wall),
                ("Smooth Selected", self.sel_smooth),
                ("Simplify Selected", self.sel_simplify),
                ("Remesh Selected", self.sel_remesh),
                ("Delete Selected Faces", self.sel_delete),
            ):
                act = menu.addAction(label)
                act.setEnabled(editable)
                act.triggered.connect(handler)
            menu.addSeparator()
        header = menu.addAction("Whole model")
        header.setEnabled(False)
        for label, handler in (
            ("Auto Repair", self.do_repair),
            ("Fill Holes", self.do_fill_holes_all),
            ("Close Ends", self.do_close_ends_all),
            ("Make Wall", self.do_make_wall_all),
            ("MeshFix", self.do_meshfix),
            ("Reconstruct Surface (Poisson)", self.do_poisson),
            ("Smooth", self.do_smooth),
            ("Simplify", self.do_decimate),
            ("Remesh", self.do_remesh),
            ("Cut and Cap", self.do_plane_cut),
            ("Remove Loose Parts", self.do_remove_loose_parts),
            ("Remove Spikes", self.do_remove_spikes),
            ("Fix Normals", self.do_fix_normals),
            ("Place on Base", self.do_place),
        ):
            act = menu.addAction(label)
            act.setEnabled(editable)
            act.triggered.connect(handler)
        menu.addSeparator()
        clear_act = menu.addAction("Clear Selection")
        clear_act.setEnabled(count > 0 and not self._busy)
        clear_act.triggered.connect(self.sel_clear)
        invert_act = menu.addAction("Invert Selection")
        invert_act.setEnabled(editable)
        invert_act.triggered.connect(self.sel_invert)
        return menu

    def _selection_press(self, x: int, y: int, modifiers=Qt.NoModifier) -> bool:
        if self.tool in MEASURE_TOOLS:
            if self.mesh is None or self._busy:
                return False
            self._measure_click(x, y)
            return True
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
        if self.tool in MEASURE_TOOLS:
            return True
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

    def _zoom_to_cursor(self, pos, delta: int) -> bool:
        if not delta:
            return False
        ren = self.plotter.renderer
        cam = ren.GetActiveCamera()
        width, height = ren.GetSize()
        if width <= 0 or height <= 0:
            width, height = self.plotter.width(), self.plotter.height()
        if width <= 0 or height <= 0:
            return False
        dpr = self.plotter.devicePixelRatioF()
        focal = np.asarray(cam.GetFocalPoint(), dtype=float)
        cpos = np.asarray(cam.GetPosition(), dtype=float)
        direction = focal - cpos
        dist = float(np.linalg.norm(direction))
        if dist <= 0:
            return False
        direction /= dist
        up = np.asarray(cam.GetViewUp(), dtype=float)
        right = np.cross(direction, up)
        norm = float(np.linalg.norm(right))
        if norm <= 0:
            return False
        right /= norm
        up = np.cross(right, direction)
        factor = 1.0 / (1.12 ** (delta / 120.0))
        if cam.GetParallelProjection():
            world_per_px = 2.0 * cam.GetParallelScale() / height
        else:
            angle = np.radians(cam.GetViewAngle())
            world_per_px = 2.0 * dist * np.tan(angle / 2.0) / height
        dx = pos.x() * dpr - width / 2.0
        dy = height / 2.0 - pos.y() * dpr
        target = focal + right * dx * world_per_px + up * dy * world_per_px
        new_focal = target + (focal - target) * factor
        if cam.GetParallelProjection():
            cam.SetParallelScale(cam.GetParallelScale() * factor)
            cam.SetFocalPoint(*new_focal)
            cam.SetPosition(*(cpos + (new_focal - focal)))
        else:
            cam.SetFocalPoint(*new_focal)
            cam.SetPosition(*(target + (cpos - target) * factor))
        ren.ResetCameraClippingRange()
        self.plotter.render()
        return True

    def _pan(self, dx: float, dy: float):
        ren = self.plotter.renderer
        cam = ren.GetActiveCamera()
        width, height = ren.GetSize()
        if height <= 0:
            height = max(self.plotter.height(), 600)
        focal = np.asarray(cam.GetFocalPoint(), dtype=float)
        pos = np.asarray(cam.GetPosition(), dtype=float)
        direction = focal - pos
        dist = float(np.linalg.norm(direction))
        if dist <= 0:
            return
        direction /= dist
        up = np.asarray(cam.GetViewUp(), dtype=float)
        right = np.cross(direction, up)
        norm = float(np.linalg.norm(right))
        if norm <= 0:
            return
        right /= norm
        up = np.cross(right, direction)
        if cam.GetParallelProjection():
            world_per_px = 2.0 * cam.GetParallelScale() / height
        else:
            angle = np.radians(cam.GetViewAngle())
            world_per_px = 2.0 * dist * np.tan(angle / 2.0) / height
        shift = (-dx * right + dy * up) * world_per_px
        cam.SetFocalPoint(*(focal + shift))
        cam.SetPosition(*(pos + shift))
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
        self._sync_scope(count)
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

    def _stop_workers(self):
        workers = []
        if self._worker is not None:
            workers.append(self._worker)
        workers.extend(w for _, w in list(self._diag_workers))
        workers.extend(list(self._ai_workers))
        for worker in workers:
            if not worker.isRunning():
                continue
            for _ in range(40):
                if not worker.isRunning():
                    break
                QApplication.processEvents()
                worker.wait(50)
            if worker.isRunning():
                worker.terminate()
                worker.wait(1000)

    def closeEvent(self, event):
        if self._worker is not None:
            answer = QMessageBox.question(
                self,
                "meshfix",
                "An operation is still running. Stop it and close?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.doc.request_cancel()
        self._stop_workers()
        if self.doc.preview is not None:
            answer = QMessageBox.question(
                self,
                "meshfix",
                "A preview is not applied. Discard it and close?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.doc.cancel_preview()
        if self.doc.dirty:
            box = QMessageBox(self)
            box.setWindowTitle("meshfix")
            box.setText("Save changes before closing?")
            box.setStandardButtons(
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
            )
            box.setDefaultButton(QMessageBox.Save)
            answer = box.exec()
            if answer == QMessageBox.Cancel:
                event.ignore()
                return
            if answer == QMessageBox.Save:
                self.do_save()
                if self.doc.dirty:
                    event.ignore()
                    return
        self._stop_workers()
        self._save_window_state()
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

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import core

MAX_HISTORY = 10


@dataclass(frozen=True, slots=True)
class HistoryStep:
    mesh: core.Mesh
    label: str
    version: int
    revision: int = 0


@dataclass(frozen=True, slots=True)
class Preview:
    mesh: core.Mesh
    base: core.Mesh
    base_version: int
    base_label: str
    label: str
    version: int
    revision: int = 0
    base_revision: int = 0
    selection: np.ndarray | None = None
    sel_history: list[np.ndarray] = field(default_factory=list)
    summary: str = ""


class DocumentState:
    def __init__(self) -> None:
        self.mesh: core.Mesh | None = None
        self.original: core.Mesh | None = None
        self.file_name = ""
        self.source_path = ""
        self.version = 0
        self.revision = 0
        self._rev_seq = 0
        self.exported_revision: int | None = None
        self.state_label = "Original"
        self.undo_stack: list[HistoryStep] = []
        self.redo_stack: list[HistoryStep] = []
        self.selection: np.ndarray | None = None
        self.sel_history: list[np.ndarray] = []
        self.diag: core.Diagnostics | None = None
        self.preview: Preview | None = None

        self.op_token = 0
        self.op_active = False
        self.op_label = ""
        self.op_cancelled = False

        self.diag_token = 0
        self.diag_analyzing = False

    @property
    def has_mesh(self) -> bool:
        return self.mesh is not None

    @property
    def dirty(self) -> bool:
        return self.mesh is not None and self.revision != self.exported_revision

    @property
    def can_undo(self) -> bool:
        return bool(self.undo_stack) and self.preview is None

    @property
    def can_redo(self) -> bool:
        return bool(self.redo_stack) and self.preview is None

    @property
    def busy(self) -> bool:
        return self.op_active

    @property
    def analyzing(self) -> bool:
        return self.diag_analyzing

    def load(
        self,
        mesh: core.Mesh,
        file_name: str = "",
        source_path: str = "",
    ) -> "DocumentState":
        self.mesh = mesh
        self.original = mesh.copy()
        self.file_name = file_name
        self.source_path = source_path
        self.version = 0
        self._rev_seq += 1
        self.revision = self._rev_seq
        self.exported_revision = self.revision
        self.state_label = "Original"
        self.undo_stack = []
        self.redo_stack = []
        self.selection = None
        self.sel_history = []
        self.preview = None
        self.invalidate_diag()
        self.op_cancelled = False
        return self

    def clear(self) -> None:
        self.mesh = None
        self.original = None
        self.file_name = ""
        self.source_path = ""
        self.version = 0
        self.exported_revision = None
        self.state_label = "Original"
        self.undo_stack = []
        self.redo_stack = []
        self.selection = None
        self.sel_history = []
        self.preview = None
        self.invalidate_diag()

    def _push_undo(self, step: HistoryStep) -> None:
        self.undo_stack.append(step)
        if len(self.undo_stack) > MAX_HISTORY:
            self.undo_stack.pop(0)

    def apply_change(self, mesh: core.Mesh, label: str = "") -> int:
        if self.mesh is None:
            self.load(mesh)
            self.state_label = label or "Original"
            return self.version
        self._push_undo(
            HistoryStep(
                self.mesh.copy(), self.state_label, self.version, self.revision
            )
        )
        self.redo_stack.clear()
        self.mesh = mesh
        self.version += 1
        self._rev_seq += 1
        self.revision = self._rev_seq
        self.state_label = label or "Edit"
        self.selection = None
        self.sel_history = []
        self.diag = None
        self.preview = None
        return self.version

    def undo(self) -> HistoryStep | None:
        if not self.can_undo or self.mesh is None:
            return None
        step = self.undo_stack.pop()
        self.redo_stack.append(
            HistoryStep(
                self.mesh.copy(), self.state_label, self.version, self.revision
            )
        )
        self.mesh = step.mesh
        self.version = step.version
        self.revision = step.revision
        self.state_label = step.label
        self.selection = None
        self.sel_history = []
        self.diag = None
        return step

    def redo(self) -> HistoryStep | None:
        if not self.can_redo or self.mesh is None:
            return None
        step = self.redo_stack.pop()
        self._push_undo(
            HistoryStep(
                self.mesh.copy(), self.state_label, self.version, self.revision
            )
        )
        self.mesh = step.mesh
        self.version = step.version
        self.revision = step.revision
        self.state_label = step.label
        self.selection = None
        self.sel_history = []
        self.diag = None
        return step

    def stage_preview(
        self,
        mesh: core.Mesh,
        label: str = "",
        summary: str = "",
        replace: bool = False,
    ) -> Preview | None:
        if self.mesh is None:
            return None
        if self.preview is not None:
            if not replace:
                return None
            prev = self.preview
            base = prev.base
            base_version = prev.base_version
            base_label = prev.base_label
            base_revision = prev.base_revision
            selection = prev.selection
            sel_history = prev.sel_history
            label = label or prev.label
            summary = summary or prev.summary
        else:
            base = self.mesh
            base_version = self.version
            base_label = self.state_label
            base_revision = self.revision
            selection = None if self.selection is None else self.selection.copy()
            sel_history = [mask.copy() for mask in self.sel_history]
            label = label or "Edit"
        version = base_version + 1
        self._rev_seq += 1
        preview = Preview(
            mesh=mesh,
            base=base,
            base_version=base_version,
            base_label=base_label,
            label=label,
            version=version,
            revision=self._rev_seq,
            base_revision=base_revision,
            selection=selection,
            sel_history=sel_history,
            summary=summary,
        )
        self.preview = preview
        self.mesh = mesh
        self.version = version
        self.revision = preview.revision
        self.selection = None
        self.sel_history = []
        self.diag = None
        return preview

    def apply_preview(self) -> Preview | None:
        preview = self.preview
        if preview is None:
            return None
        self._push_undo(
            HistoryStep(
                preview.base.copy(),
                preview.base_label,
                preview.base_version,
                preview.base_revision,
            )
        )
        self.redo_stack.clear()
        self.preview = None
        self.version = preview.version
        self.revision = preview.revision
        self.state_label = preview.label
        self.selection = None
        self.sel_history = []
        self.diag = None
        return preview

    def cancel_preview(self) -> Preview | None:
        preview = self.preview
        if preview is None:
            return None
        self.preview = None
        self.mesh = preview.base
        self.version = preview.base_version
        self.revision = preview.base_revision
        self.state_label = preview.base_label
        self.selection = preview.selection
        self.sel_history = preview.sel_history
        self.diag = None
        return preview

    def mark_exported(self) -> None:
        self.exported_revision = self.revision

    def history_items(self) -> list[dict]:
        items = []
        for step in self.undo_stack:
            items.append(
                {
                    "version": step.version,
                    "label": step.label,
                    "current": False,
                    "preview": False,
                    "exported": step.revision == self.exported_revision,
                    "mesh": step.mesh,
                }
            )
        if self.preview is not None:
            items.append(
                {
                    "version": self.preview.version,
                    "label": self.preview.label,
                    "current": False,
                    "preview": True,
                    "exported": False,
                    "mesh": self.mesh,
                }
            )
        else:
            items.append(
                {
                    "version": self.version,
                    "label": self.state_label,
                    "current": True,
                    "preview": False,
                    "exported": self.revision == self.exported_revision,
                    "mesh": self.mesh,
                }
            )
        return items

    def mesh_for_version(self, version: int) -> core.Mesh | None:
        for item in self.history_items():
            if item["version"] == version:
                return item["mesh"]
        return None

    def begin_op(self, label: str = "", allow_preview: bool = False) -> int | None:
        if self.op_active:
            return None
        if self.preview is not None and not allow_preview:
            return None
        self.op_token += 1
        self.op_active = True
        self.op_label = label
        self.op_cancelled = False
        return self.op_token

    def request_cancel(self) -> bool:
        if not self.op_active:
            return False
        self.op_cancelled = True
        return True

    def finish_op(self, token: int) -> str | None:
        if token != self.op_token or not self.op_active:
            return None
        self.op_active = False
        cancelled = self.op_cancelled
        self.op_cancelled = False
        self.op_label = ""
        return "cancelled" if cancelled else "accepted"

    def begin_diag(self) -> int:
        self.diag_token += 1
        self.diag_analyzing = True
        self.diag = None
        return self.diag_token

    def finish_diag(self, token: int) -> str | None:
        if token != self.diag_token or not self.diag_analyzing:
            return None
        self.diag_analyzing = False
        return "accepted"

    def invalidate_diag(self) -> None:
        self.diag_token += 1
        self.diag_analyzing = False
        self.diag = None

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import core

GROUPS = ("fix", "decide", "keep")
GROUP_TITLES = {"fix": "Can fix", "decide": "Needs decision", "keep": "Keep"}


@dataclass
class Problem:
    key: str
    group: str
    kind: str
    title: str
    detail: str
    action: str
    loop: tuple[int, ...] = ()
    faces: np.ndarray | None = None
    protected: bool = False
    size: float | None = None
    center: tuple[float, float, float] | None = None

    @property
    def localizable(self) -> bool:
        return self.faces is not None and len(self.faces) > 0


def _loop_faces(mesh: core.Mesh, loop: tuple[int, ...]) -> np.ndarray:
    if not loop:
        return np.zeros(0, dtype=np.int64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    return np.flatnonzero(np.isin(f, np.asarray(loop, dtype=np.int64)).any(axis=1))


def _hole_group(h: core.HoleInfo, protected: bool) -> str:
    if protected or h.decision == "preserve":
        return "keep"
    if h.decision == "fill":
        return "fix"
    return "decide"


def protected_loop_flags(
    mesh: core.Mesh, protected: list[core.LoopSnapshot] | None
) -> list[bool]:
    snaps = list(protected or [])
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    loops = core.real_loops(f, len(v)) if len(f) else []
    flags = [False] * len(loops)
    if not snaps or not loops:
        return flags
    geoms = [core.snapshot_loop(v, lp) for lp in loops]
    for snap in snaps:
        for j, geom in enumerate(geoms):
            if not flags[j] and core.snap_matches(snap, geom):
                flags[j] = True
                break
    return flags


def stale_snapshots(
    mesh: core.Mesh, protected: list[core.LoopSnapshot] | None
) -> list[core.LoopSnapshot]:
    snaps = list(protected or [])
    if not snaps:
        return []
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    loops = core.real_loops(f, len(v)) if len(f) else []
    geoms = [core.snapshot_loop(v, lp) for lp in loops]
    out: list[core.LoopSnapshot] = []
    for snap in snaps:
        if not any(core.snap_matches(snap, g) for g in geoms):
            out.append(snap)
    return out


def build_problems(
    diag: core.Diagnostics,
    mesh: core.Mesh,
    protected: list[core.LoopSnapshot] | None = None,
) -> list[Problem]:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    n = len(v)
    flags = protected_loop_flags(mesh, protected)
    out: list[Problem] = []
    for j, h in enumerate(diag.hole_info):
        lp = tuple(int(x) for x in h.loop)
        prot = j < len(flags) and flags[j]
        group = _hole_group(h, prot)
        faces = _loop_faces(mesh, lp)
        if group == "keep":
            label = "Protected contour" if prot else "Opening"
            detail = (
                "Protected: Auto Repair and Fill Holes will not fill it."
                if prot
                else f"Kept open: {h.reason or 'opening'}."
            )
        elif group == "fix":
            label = "Hole"
            detail = f"Can fill: {h.reason or 'defect'}."
        else:
            label = "Contour"
            detail = (
                f"Needs a decision: {h.reason or 'unclear'}. "
                "Keep it open or fill this contour."
            )
        out.append(
            Problem(
                key=f"hole:{j}",
                group=group,
                kind="hole",
                title=f"{label} #{j + 1} — {h.diameter:.1f} mm",
                detail=detail,
                action={"fix": "fill", "decide": "review", "keep": "keep"}[group],
                loop=lp,
                faces=faces,
                protected=prot,
                size=float(h.diameter),
                center=tuple(float(x) for x in h.center),
            )
        )

    def add(
        key: str,
        kind: str,
        title: str,
        detail: str,
        action: str,
        faces: np.ndarray | None = None,
    ) -> None:
        if faces is not None and len(faces) == 0:
            faces = None
        out.append(
            Problem(
                key=key,
                group="fix",
                kind=kind,
                title=title,
                detail=detail,
                action=action,
                faces=faces,
            )
        )

    if diag.non_manifold_edges:
        add(
            "nm_edges",
            "non_manifold_edges",
            f"Non-manifold edges: {diag.non_manifold_edges}",
            "Repair topology fixes them.",
            "repair_topology",
        )
    if diag.non_manifold_vertices:
        add(
            "nm_vertices",
            "non_manifold_vertices",
            f"Non-manifold vertices: {diag.non_manifold_vertices}",
            "Repair topology fixes them.",
            "repair_topology",
        )
    if diag.inconsistent_edges:
        add(
            "normals",
            "normals",
            f"Inconsistent normals: {diag.inconsistent_edges} edges",
            "Fix normals makes the orientation consistent.",
            "fix_normals",
        )
    if diag.self_intersections:
        faces = None
        if diag.check_status.get("self_intersections") == "ok":
            try:
                mask = core.self_intersection_mask(mesh)
                if len(mask) == len(f):
                    faces = np.flatnonzero(mask)
            except Exception:
                faces = None
        add(
            "self_intersections",
            "self_intersections",
            f"Self-intersecting faces: {diag.self_intersections}",
            "Fix self-intersections resolves them.",
            "fix_intersections",
            faces=faces,
        )
    if diag.spikes:
        faces = None
        try:
            mask = core.spike_face_mask(mesh)
            if len(mask) == len(f):
                faces = np.flatnonzero(mask)
        except Exception:
            faces = None
        add(
            "spikes",
            "spikes",
            f"Spikes: {diag.spikes}",
            "Remove spikes deletes them.",
            "remove_spikes",
            faces=faces,
        )
    if diag.rough_faces:
        faces = None
        try:
            mask = core.rough_face_mask(mesh)
            if len(mask) == len(f):
                faces = np.flatnonzero(mask)
        except Exception:
            faces = None
        add(
            "rough",
            "rough_faces",
            f"Rough faces: {diag.rough_faces}",
            "Smooth the surface to reduce scan noise.",
            "smooth",
            faces=faces,
        )
    if diag.components > 1:
        faces = None
        try:
            comp, sizes = core.components(f, n)
            if len(sizes) > 1:
                faces = np.flatnonzero(comp != 0)
        except Exception:
            faces = None
        add(
            "fragments",
            "fragments",
            f"Loose shells: {diag.components - 1} extra",
            "Remove loose parts keeps the main shell.",
            "remove_fragments",
            faces=faces,
        )
    return out


def summarize(problems: list[Problem]) -> dict[str, int]:
    counts = {g: 0 for g in GROUPS}
    for p in problems:
        counts[p.group] = counts.get(p.group, 0) + 1
    return counts


def summary_text(problems: list[Problem]) -> str:
    counts = summarize(problems)
    parts = [
        f"{GROUP_TITLES[g]}: {counts[g]}" for g in GROUPS if counts[g]
    ]
    return " · ".join(parts) if parts else "No problems found"


def recommendation(problems: list[Problem]) -> str:
    for group in GROUPS:
        for p in problems:
            if p.group == group:
                if group == "fix":
                    return f"Next: {p.title.lower()} — {p.detail}"
                if group == "decide":
                    return f"Review first: {p.title.lower()} — {p.detail}"
                return f"Nothing to fix: {p.title.lower()} is kept open."
    return ""

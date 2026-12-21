from __future__ import annotations

import numpy as np

from . import ai, core


def diag_state(d: core.Diagnostics) -> dict:
    return {
        "watertight": d.watertight,
        "shells": d.components,
        "hole_count": len(d.holes),
        "hole_diameters": list(d.hole_diameters),
        "hole_info": [
            {
                "diameter": float(h.diameter),
                "edges": int(h.edges),
                "circularity": round(float(h.circularity), 3),
                "planarity": round(float(h.planarity), 3),
                "tube": round(float(h.tube), 3),
                "kind": h.kind,
                "reason": h.reason,
                "ambiguous": bool(getattr(h, "ambiguous", False)),
                "decision": str(getattr(h, "decision", "fill")),
                "decision_reason": str(getattr(h, "decision_reason", "")),
                "valid": bool(getattr(h, "valid", True)),
                "center": [round(float(c), 2) for c in h.center],
            }
            for h in d.hole_info
        ],
        "non_manifold_edges": d.non_manifold_edges,
        "boundary_edges": d.boundary_edges,
        "non_manifold_vertices": d.non_manifold_vertices,
        "self_intersections": d.self_intersections,
        "spikes": d.spikes,
        "rough_faces": d.rough_faces,
        "median_edge_mm": round(float(getattr(d, "median_edge", 0.0)), 4),
        "volume": float(d.volume),
        "volume_reliable": bool(getattr(d, "volume_reliable", True)),
        "size": [float(x) for x in d.size],
        "bbox_min": [float(x) for x in d.bbox_min],
        "bbox_max": [float(x) for x in d.bbox_max],
        "print_ready": d.print_ready,
        "print_ready_reasons": list(getattr(d, "print_ready_reasons", [])),
        "check_status": dict(getattr(d, "check_status", {}) or {}),
    }


def default_opts() -> dict:
    return {
        "settings": {
            "weld": True,
            "fragments": True,
            "fragment_fraction": 1.0,
            "topology": True,
            "fill": True,
            "hole_size": 3.0,
            "smooth": True,
            "smooth_steps": 10,
            "simplify": True,
            "decimate_threshold": 300000,
            "decimate_target": 300000,
        },
        "smooth_steps": 10,
        "decimate_target": 300000,
        "diag": None,
        "selection": None,
        "trim_mm": 0.0,
        "smooth_edge": False,
        "close_length": 0.0,
        "wall_thickness": 2.0,
        "wall_dir": "outward",
        "sel_smooth_steps": 10,
        "fair": False,
        "plane_axis": "z",
        "plane_at": 0.0,
        "plane_keep": "below",
        "remesh_target": 1.0,
        "fill_all_max": 0.0,
        "fill_all_trim": 0.0,
        "fill_all_smooth": False,
        "fill_all_fair": False,
        "close_all_length": 0.0,
        "close_all_smooth": False,
        "wall_all_thickness": 2.0,
        "wall_all_dir": "outward",
    }


def select_mask(
    mesh: core.Mesh,
    key: str,
    params: dict | None = None,
    camera_dir: np.ndarray | None = None,
) -> np.ndarray:
    params = params or {}
    f = mesh.faces
    if key in ("defects", "holes", "hole"):
        loops = core.real_loops(f, len(mesh.vertices))
        if not loops:
            return np.zeros(len(f), dtype=bool)
        if key == "hole":
            try:
                idx = int(params.get("index", 1)) - 1
            except (TypeError, ValueError):
                idx = -1
            idxs = [idx] if 0 <= idx < len(loops) else []
        elif key == "defects":
            info = core.classify_holes(mesh.vertices, f, loops)
            idxs = [
                i
                for i, h in enumerate(info)
                if h.kind == "defect" and not h.ambiguous
            ]
        else:
            idxs = list(range(len(loops)))
        mask = np.zeros(len(f), dtype=bool)
        for i in idxs:
            mask |= np.isin(f, loops[i]).any(axis=1)
        return mask
    if key == "boundary":
        return core.boundary_face_mask(mesh)
    if key == "sharp":
        return core.sharp_face_mask(
            mesh, angle_deg=float(params.get("angle", 35.0))
        )
    if key in ("planar", "planar_largest"):
        return core.planar_face_mask(
            mesh,
            angle_deg=float(params.get("angle", 8.0)),
            largest=(
                key == "planar_largest" or bool(params.get("largest", 0))
            ),
        )
    if key in ("front", "facing"):
        cam = (
            camera_dir
            if camera_dir is not None
            else np.array([0.0, -1.0, 0.0])
        )
        if key == "front":
            vec = cam
        else:
            direction = str(params.get("direction", "front")).lower()
            if direction in ("front", "camera", "view"):
                vec = cam
            elif direction in ("back", "rear"):
                vec = -cam
            else:
                table = {
                    "top": (0, 0, 1),
                    "bottom": (0, 0, -1),
                    "up": (0, 0, 1),
                    "down": (0, 0, -1),
                    "right": (1, 0, 0),
                    "left": (-1, 0, 0),
                    "+x": (1, 0, 0),
                    "-x": (-1, 0, 0),
                    "+y": (0, 1, 0),
                    "-y": (0, -1, 0),
                    "+z": (0, 0, 1),
                    "-z": (0, 0, -1),
                }
                vec = np.asarray(table.get(direction, (0, -1, 0)), dtype=float)
        return core.facing_mask(
            mesh, vec, angle_deg=float(params.get("angle", 60.0))
        )
    if key in ("outer", "inner"):
        depth = params.get("depth")
        depth_val = float(depth) if depth is not None else None
        outer, inner, _ = core.outer_inner_face_masks(mesh, depth_mm=depth_val)
        return outer if key == "outer" else inner
    if key == "rough":
        return core.rough_face_mask(
            mesh, angle_deg=float(params.get("angle", 15.0))
        )
    if key == "spikes":
        return core.spike_face_mask(mesh)
    if key == "selfint":
        return core.self_intersection_mask(mesh)
    if key == "nonmanifold":
        return core.non_manifold_face_mask(mesh)
    if key == "shell_largest":
        return core.shell_face_mask(mesh, "largest")
    if key == "shell_others":
        return core.shell_face_mask(mesh, "others")
    if key == "shell_smallest":
        return core.shell_face_mask(mesh, "smallest")
    if key == "shell":
        return core.shell_face_mask(
            mesh,
            str(params.get("which", "largest")),
            index=int(params.get("index", 1)),
        )
    return np.zeros(len(f), dtype=bool)


def _same_mesh(a: core.Mesh, b: core.Mesh) -> bool:
    return (
        a.faces.shape == b.faces.shape
        and np.array_equal(a.faces, b.faces)
        and a.vertices.shape == b.vertices.shape
        and np.array_equal(a.vertices, b.vertices)
    )


def run_action_core(action: ai.AISuggestion, mesh: core.Mesh, opts: dict):
    fixed, d, summary, closed, left = _run_action_core(action, mesh, opts)
    if fixed is None or action.action in ai.SELECT_ACTIONS:
        return fixed, d, summary, closed, left
    if _same_mesh(mesh, fixed):
        base = opts.get("diag")
        if base is not None:
            d = base
        return fixed, d, f"{summary} (no change)", closed, left
    return fixed, d, summary, closed, left


def _repair_summary(action: ai.AISuggestion, report) -> str:
    summary = _holes_summary(action, report)
    si_before = int(getattr(report, "self_intersections_before", 0) or 0)
    si_after = int(getattr(report, "self_intersections_after", 0) or 0)
    if si_before <= 0:
        return summary
    conflicts = list(getattr(report, "intersection_conflicts", []) or [])
    if conflicts:
        note = (
            "self-intersections unresolved: separate bodies intersect "
            f"({len(conflicts)} group(s)) — bodies kept separate"
        )
    elif si_after == 0:
        note = (
            f"self-intersections {si_before} → 0 "
            f"({getattr(report, 'intersection_approach', 'local')})"
        )
    else:
        note = f"self-intersections {si_before} → {si_after} remain"
    return f"{summary} — {note}"


def _holes_summary(action: ai.AISuggestion, report) -> str:
    closed = int(report.holes_closed)
    left = int(report.holes_left)
    skips = dict(getattr(report, "hole_skips", {}) or {})
    protected = int(skips.get("protected_opening", 0))
    failed = int(skips.get("fill_failed", 0))
    if closed:
        summary = f"{action.label}: closed {closed} hole(s), {left} left"
        extras: list[str] = []
        if protected:
            extras.append(f"{protected} protected opening(s) kept")
        if failed:
            extras.append(f"error: {failed} defect hole(s) not filled")
        if extras:
            summary += " (" + ", ".join(extras) + ")"
        return summary
    base = f"{action.label}: closed {closed} hole(s), {left} left"
    if failed:
        return (
            f"{base} — error: could not fill {failed} defect hole(s), "
            f"{protected} protected opening(s) kept"
        )
    if protected:
        return (
            f"{base} — no defect holes to fill; "
            f"{protected} protected opening(s) kept"
        )
    others = {
        key: int(value)
        for key, value in skips.items()
        if key not in ("protected_opening", "fill_failed") and int(value)
    }
    if others:
        desc = ", ".join(
            f"{value} {key.replace('_', ' ')}" for key, value in sorted(others.items())
        )
        return f"{base} — no defect holes filled ({desc})"
    return f"{base} — no defect holes found"


def _run_action_core(action: ai.AISuggestion, mesh: core.Mesh, opts: dict):
    name = action.action
    settings = opts["settings"]
    diag = opts["diag"]
    if name == "auto_repair":
        limit = action.params.get("hole_size")
        params = core.RepairParams(
            min_component_fraction=settings["fragment_fraction"] / 100.0,
            max_hole_diameter=(
                float(limit)
                if limit is not None
                else float(settings["hole_size"])
            ),
            smooth_iterations=int(settings["smooth_steps"]),
            decimate_threshold=int(settings["decimate_threshold"]),
            decimate_target=int(settings["decimate_target"]),
            weld=settings["weld"],
            remove_fragments=settings["fragments"],
            repair_non_manifold=settings["topology"],
            repair_intersections=bool(settings.get("intersections", True)),
            fill_holes=settings["fill"],
            smooth=settings["smooth"],
            simplify=settings["simplify"],
        )
        try:
            fixed, report = core.repair(mesh, params)
        except ValueError as exc:
            return None, diag, f"{action.label}: error — {exc}", None, None
        if diag is not None and _same_mesh(mesh, fixed):
            d = diag
        else:
            d = core.diagnose(fixed)
        return (
            fixed,
            d,
            _repair_summary(action, report),
            report.holes_closed,
            report.holes_left,
        )
    if name == "poisson":
        fixed = core.reconstruct_poisson(mesh, depth=8)
        d = core.diagnose(fixed)
        assessment = core.assess_reconstruction(mesh, fixed)
        tris = f"{len(fixed.faces):,}".replace(",", " ")
        summary = (
            f"{action.label}: {tris} triangles — "
            f"{core.reconstruction_summary(assessment)}"
        )
        return fixed, d, summary, None, None
    if name == "smooth":
        steps = int(opts["smooth_steps"])
        fixed = core.taubin_smooth(mesh, iterations=steps)
        d = core.diagnose(fixed)
        return fixed, d, f"{action.label}: shape kept, {steps} steps", None, None
    if name == "simplify":
        before = len(mesh.faces)
        target = int(opts["decimate_target"])
        if before <= target:
            return (
                None,
                diag,
                f"{action.label}: skipped, already {before:,} triangles".replace(
                    ",", " "
                ),
                None,
                None,
            )
        fixed = core.decimate(mesh, target)
        d = core.diagnose(fixed)
        summary = f"{action.label}: {before:,} → {len(fixed.faces):,} triangles".replace(
            ",", " "
        )
        return fixed, d, summary, None, None
    if name == "place":
        fixed = core.place_on_bed(mesh)
        d = core.diagnose(fixed)
        return fixed, d, f"{action.label}: done", None, None
    if name == "loose_parts":
        fixed, shells, faces = core.remove_loose_parts(mesh)
        if shells == 0:
            return None, diag, f"{action.label}: skipped, none found", None, None
        d = core.diagnose(fixed)
        summary = f"{action.label}: removed {shells} shell(s) ({faces:,} triangles)".replace(
            ",", " "
        )
        return fixed, d, summary, None, None
    if name == "fix_normals":
        fixed = core.fix_normals(mesh)
        d = core.diagnose(fixed)
        return fixed, d, f"{action.label}: normals fixed", None, None
    if name == "meshfix":
        fixed = core.meshfix_repair(
            mesh,
            join_components=bool(action.params.get("join", 0)),
            remove_smallest=bool(action.params.get("drop_small", 0)),
        )
        d = core.diagnose(fixed)
        summary = f"{action.label}: {len(fixed.faces):,} triangles".replace(",", " ")
        return fixed, d, summary, None, None
    if name == "remove_spikes":
        fixed, moved = core.remove_spikes(mesh)
        if moved == 0:
            return None, diag, f"{action.label}: skipped, no spikes found", None, None
        d = core.diagnose(fixed)
        return fixed, d, f"{action.label}: removed {moved} spike(s)", None, None
    if name == "plane_cut":
        axis = str(action.params.get("axis", opts.get("plane_axis", "z"))).lower()
        raw_at = action.params.get("at", opts.get("plane_at"))
        at_val = float(raw_at) if raw_at is not None else None
        keep = str(
            action.params.get("keep", opts.get("plane_keep", "below"))
        ).lower()
        fixed, filled = core.cut_plane(
            mesh, axis=axis, value=at_val, keep=keep
        )
        d = core.diagnose(fixed)
        where = f"{axis}={at_val:g} mm" if at_val is not None else axis
        summary = f"{action.label}: {where}, {keep}, capped {filled}"
        return fixed, d, summary, None, None
    if name == "remesh":
        target = action.params.get("target_mm", opts.get("remesh_target"))
        fixed = core.remesh_isotropic(
            mesh, target_edge=(float(target) if target is not None else None)
        )
        d = core.diagnose(fixed)
        summary = f"{action.label}: {len(fixed.faces):,} triangles".replace(",", " ")
        return fixed, d, summary, None, None
    if name == "fill_holes":
        try:
            raw_max = action.params.get("max_mm", opts.get("fill_all_max", 0.0))
            max_mm = float(raw_max or 0.0)
            max_diameter = max_mm if max_mm > 0 else None
            trim = float(
                action.params.get("trim_mm", opts.get("fill_all_trim", 0.0))
            )
            smooth = bool(
                action.params.get("smooth_edge", opts.get("fill_all_smooth", False))
            )
            fair = bool(
                action.params.get("fair", opts.get("fill_all_fair", False))
            )
        except (TypeError, ValueError) as exc:
            return None, diag, f"{action.label}: error — {exc}", None, None
        fixed, count = core.fill_holes(
            mesh,
            max_diameter=max_diameter,
            trim_mm=trim,
            smooth_edge=smooth,
            fair=fair,
        )
        if count == 0:
            return None, diag, f"{action.label}: no holes found", None, None
        d = core.diagnose(fixed)
        suffix = " (fair patch)" if fair else ""
        return (
            fixed,
            d,
            f"{action.label}: filled {count} hole(s){suffix}",
            None,
            None,
        )
    if name == "close_ends":
        length = float(
            action.params.get("length", opts.get("close_all_length", 0.0))
        )
        smooth = bool(
            action.params.get("smooth_edge", opts.get("close_all_smooth", False))
        )
        fixed, count = core.close_end(
            mesh, face_mask=None, length=length, smooth_edge=smooth
        )
        if count == 0:
            return (
                None,
                diag,
                f"{action.label}: no open boundary found",
                None,
                None,
            )
        d = core.diagnose(fixed)
        return (
            fixed,
            d,
            f"{action.label}: closed {count} end(s) (extended {length:g} mm)",
            None,
            None,
        )
    if name == "make_wall_all":
        thickness = float(
            action.params.get("thickness", opts.get("wall_all_thickness", 2.0))
        )
        direction = str(
            action.params.get("direction", opts.get("wall_all_dir", "outward"))
        )
        mask = np.ones(len(mesh.faces), dtype=bool)
        fixed = core.make_wall(
            mesh, mask, thickness=thickness, direction=direction
        )
        d = core.diagnose(fixed)
        summary = (
            f"{action.label}: {thickness:g} mm {direction} "
            f"(whole model, {len(mask):,} faces)"
        ).replace(",", " ")
        return fixed, d, summary, None, None
    if name in ai.SELECTION_ACTIONS:
        mask = opts.get("selection")
        if mask is None or not bool(np.any(mask)):
            return (
                None,
                diag,
                f"{action.label}: skipped, no faces are selected",
                None,
                None,
            )
        if len(mask) != len(mesh.faces):
            return (
                None,
                diag,
                f"{action.label}: skipped, selection is out of date",
                None,
                None,
            )
        if name == "fill_hole":
            trim = float(action.params.get("trim_mm", opts.get("trim_mm", 0.0)))
            smooth = bool(
                action.params.get("smooth_edge", opts.get("smooth_edge", False))
            )
            fair = bool(action.params.get("fair", opts.get("fair", False)))
            fixed, count = core.fill_holes(
                mesh,
                face_mask=mask,
                trim_mm=trim,
                smooth_edge=smooth,
                fair=fair,
            )
            if count == 0:
                return (
                    None,
                    diag,
                    f"{action.label}: no open boundary in the selection",
                    None,
                    None,
                )
            d = core.diagnose(fixed)
            suffix = " (fair patch)" if fair else ""
            return (
                fixed,
                d,
                f"{action.label}: filled {count} hole(s){suffix}",
                None,
                None,
            )
        if name == "close_end":
            length = float(
                action.params.get("length", opts.get("close_length", 0.0))
            )
            smooth = bool(
                action.params.get("smooth_edge", opts.get("smooth_edge", False))
            )
            fixed, count = core.close_end(
                mesh, face_mask=mask, length=length, smooth_edge=smooth
            )
            if count == 0:
                return (
                    None,
                    diag,
                    f"{action.label}: no open boundary in the selection",
                    None,
                    None,
                )
            d = core.diagnose(fixed)
            return (
                fixed,
                d,
                f"{action.label}: closed {count} end(s) (extended {length:g} mm)",
                None,
                None,
            )
        if name == "make_wall":
            thickness = float(
                action.params.get("thickness", opts.get("wall_thickness", 2.0))
            )
            direction = str(
                action.params.get("direction", opts.get("wall_dir", "outward"))
            )
            fixed = core.make_wall(
                mesh, mask, thickness=thickness, direction=direction
            )
            d = core.diagnose(fixed)
            return (
                fixed,
                d,
                f"{action.label}: {thickness:g} mm {direction} "
                f"({int(mask.sum())} faces)",
                None,
                None,
            )
        if name == "smooth_selected":
            steps = int(
                action.params.get("steps", opts.get("sel_smooth_steps", 10))
            )
            fixed = core.smooth_selected(mesh, mask, iterations=steps)
            d = core.diagnose(fixed)
            return (
                fixed,
                d,
                f"{action.label}: {steps} steps ({int(mask.sum())} faces)",
                None,
                None,
            )
        if name == "delete_selected":
            count = int(mask.sum())
            fixed = core.delete_faces(mesh, mask)
            d = core.diagnose(fixed)
            summary = f"{action.label}: deleted {count:,} faces".replace(",", " ")
            return fixed, d, summary, None, None
    return None, diag, f"{action.label}: unknown action", None, None


_SELECT_KEYS = {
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


def apply_select_action(
    action: ai.AISuggestion,
    mesh: core.Mesh,
    selected: np.ndarray | None,
    camera_dir: np.ndarray | None = None,
) -> tuple[np.ndarray | None, str]:
    name = action.action
    n = len(mesh.faces)
    if name == "select_clear":
        if selected is None or not bool(np.any(selected)):
            return None, f"{action.label}: selection already clear"
        return np.zeros(n, dtype=bool), f"{action.label}: selection cleared"
    if name in ("grow_selection", "shrink_selection"):
        if selected is None or not bool(np.any(selected)):
            return None, f"{action.label}: skipped, no faces are selected"
        rings = max(1, int(action.params.get("rings", 1)))
        if name == "grow_selection":
            mask = core.grow_face_mask(mesh, selected, rings)
        else:
            mask = core.shrink_face_mask(mesh, selected, rings)
        if np.array_equal(mask, selected):
            return None, f"{action.label}: selection did not change"
        return mask, f"{action.label}: {int(mask.sum())} faces selected"
    key = _SELECT_KEYS.get(name)
    if key is None:
        return None, f"{action.label}: unknown selection action"
    try:
        mask = select_mask(mesh, key, dict(action.params), camera_dir)
    except Exception as exc:
        return None, f"{action.label}: failed — {exc}"
    if not mask.any():
        return None, f"{action.label}: skipped, nothing matched"
    return mask, f"{action.label}: selected {int(mask.sum())} faces"

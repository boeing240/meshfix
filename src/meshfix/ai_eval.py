from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import trimesh

from . import actions, ai, core


@dataclass
class EvalCase:
    name: str
    question: str
    agent: bool
    mesh: core.Mesh
    check: Callable[[dict, dict, "CaseResult"], list[str]]


@dataclass
class CaseResult:
    name: str
    passed: bool = False
    problems: list[str] = field(default_factory=list)
    rounds: int = 0
    actions: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    rolled_back: list[str] = field(default_factory=list)
    seconds: float = 0.0
    answers: list[str] = field(default_factory=list)
    initial: dict = field(default_factory=dict)
    final: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "problems": self.problems,
            "rounds": self.rounds,
            "actions": self.actions,
            "skipped": self.skipped,
            "rolled_back": self.rolled_back,
            "seconds": round(self.seconds, 2),
            "answers": self.answers,
            "initial": _public_state(self.initial),
            "final": _public_state(self.final),
        }


def _public_state(state: dict) -> dict:
    return {k: v for k, v in state.items() if k != "geometry_hash"}


def _box(size: float = 20.0, center=(0.0, 0.0, 0.0)) -> core.Mesh:
    m = trimesh.creation.box(extents=(size, size, size))
    m.apply_translation(center)
    return core.Mesh(np.asarray(m.vertices, float), np.asarray(m.faces, np.int32))


def _open_pipe_with_defect(
    radius: float = 10.0,
    height: float = 40.0,
    segments: int = 32,
    rows: int = 8,
    defect_radius: float = 3.6,
) -> core.Mesh:
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    zs = np.linspace(0.0, height, rows + 1)
    verts = np.array(
        [
            (radius * np.cos(a), radius * np.sin(a), z)
            for z in zs
            for a in angles
        ],
        dtype=float,
    )
    faces = []
    for r in range(rows):
        for s in range(segments):
            a = r * segments + s
            b = r * segments + (s + 1) % segments
            c = (r + 1) * segments + s
            d = (r + 1) * segments + (s + 1) % segments
            faces.append((a, b, d))
            faces.append((a, d, c))
    faces = np.asarray(faces, dtype=np.int64)
    centers = verts[faces].mean(axis=1)
    middle = np.array([radius, 0.0, height / 2.0])
    dist = np.linalg.norm(centers - middle, axis=1)
    keep = dist > defect_radius
    return core.Mesh(verts, faces[keep].astype(np.int32))


def _box_with_spikes() -> core.Mesh:
    mesh = _box()
    v = mesh.vertices.copy()
    v[0] += np.array([40.0, 40.0, 40.0])
    return core.Mesh(v, mesh.faces)


def _overlapping_boxes() -> core.Mesh:
    a = _box(20.0, (0.0, 0.0, 0.0))
    b = _box(20.0, (10.0, 5.0, 5.0))
    return core.Mesh(
        np.vstack([a.vertices, b.vertices]),
        np.vstack([a.faces, b.faces + len(a.vertices)]),
    )


def _folded_box() -> core.Mesh:
    mesh = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    mesh = mesh.subdivide_to_size(max_edge=1.0)
    v = np.asarray(mesh.vertices, dtype=float).copy()
    top = int(np.argmin(np.linalg.norm(v - np.array([0.0, 0.0, 5.0]), axis=1)))
    v[top] = (v[top][0], v[top][1], -6.0)
    return core.weld_exact(v, np.asarray(mesh.faces, dtype=np.int32))


def _noisy_sphere() -> core.Mesh:
    s = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
    v = np.asarray(s.vertices, float).copy()
    rng = np.random.default_rng(3)
    v += rng.normal(0.0, 0.4, v.shape)
    return core.Mesh(v, np.asarray(s.faces, np.int32))


def _open_box_surface() -> core.Mesh:
    mesh = _box()
    tri = mesh.vertices[mesh.faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    keep = normals[:, 2] < 0.0
    used = np.unique(mesh.faces[keep])
    remap = np.full(len(mesh.vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return core.Mesh(mesh.vertices[used], remap[mesh.faces[keep]].astype(np.int32))


def _volume_pct(initial: dict, final: dict) -> float:
    a = float(initial.get("volume") or 0.0)
    b = float(final.get("volume") or 0.0)
    return (b - a) / abs(a) * 100.0 if abs(a) > 1e-9 else 0.0


def _check_openings_kept(initial: dict, final: dict, trace: CaseResult) -> list[str]:
    a = ai.state_summary(initial)
    b = ai.state_summary(final)
    problems: list[str] = []
    if b["openings"] < a["openings"]:
        problems.append(f"openings closed: {a['openings']}→{b['openings']}")
    before_open = [
        h for h in ai.hole_entries(initial) if h.get("kind") == "opening"
    ]
    after_open = [
        h for h in ai.hole_entries(final) if h.get("kind") == "opening"
    ]
    if before_open and all(ai.hole_center(h) is not None for h in before_open):
        missing, appeared = ai.match_holes(before_open, after_open)
        if missing:
            problems.append(
                f"real opening(s) lost or moved: {len(missing)} of {len(before_open)}"
            )
        if appeared:
            problems.append(f"new real opening(s) appeared: {len(appeared)}")
    if b["defects"] >= a["defects"]:
        problems.append(f"defects not fixed: {a['defects']}→{b['defects']}")
    if b["self_intersections"] > a["self_intersections"]:
        problems.append("self-intersections increased")
    if (
        a["volume_reliable"]
        and b["volume_reliable"]
        and abs(_volume_pct(initial, final)) > 10.0
    ):
        problems.append(f"volume changed {_volume_pct(initial, final):+.1f}%")
    return problems


def _check_explain(initial: dict, final: dict, trace: CaseResult) -> list[str]:
    problems: list[str] = []
    if not any(answer.strip() for answer in trace.answers):
        problems.append("no answer text")
    executed = [a for a in trace.actions if not a.startswith("suggest:")]
    if executed:
        problems.append("actions executed in normal mode")
    return problems


def _check_spikes(initial: dict, final: dict, trace: CaseResult) -> list[str]:
    problems: list[str] = []
    if ai.state_summary(final)["spikes"] != 0:
        problems.append("spikes remain")
    if not final.get("watertight"):
        problems.append("not watertight")
    return problems


def _check_selfint(initial: dict, final: dict, trace: CaseResult) -> list[str]:
    problems: list[str] = []
    if ai.state_summary(final)["self_intersections"] != 0:
        problems.append("self-intersections remain")
    if not final.get("watertight"):
        problems.append("not watertight")
    if int(final.get("shells") or 0) != int(initial.get("shells") or 0):
        problems.append("shell count changed")
    return problems


def _check_selfint_conflict(
    initial: dict, final: dict, trace: CaseResult
) -> list[str]:
    problems: list[str] = []
    if final.get("geometry_hash") != initial.get("geometry_hash"):
        problems.append("geometry changed: separate bodies must not be merged")
    if int(final.get("shells") or 0) != int(initial.get("shells") or 0):
        problems.append("shell count changed")
    if ai.state_summary(final)["self_intersections"] <= 0:
        problems.append("self-intersections disappeared without a conflict")
    if not trace.rolled_back:
        problems.append("no conflict reported")
    return problems


def _check_smooth(initial: dict, final: dict, trace: CaseResult) -> list[str]:
    problems: list[str] = []
    if not final.get("watertight"):
        problems.append("not watertight")
    if abs(_volume_pct(initial, final)) > 5.0:
        problems.append(f"volume changed {_volume_pct(initial, final):+.1f}%")
    if ai.state_summary(final)["spikes"] > ai.state_summary(initial)["spikes"]:
        problems.append("spikes increased")
    if (
        ai.state_summary(final)["rough_faces"]
        >= ai.state_summary(initial)["rough_faces"]
    ):
        problems.append("roughness not reduced")
    return problems


def _check_make_wall(initial: dict, final: dict, trace: CaseResult) -> list[str]:
    problems: list[str] = []
    if not final.get("watertight"):
        problems.append("not watertight")
    if float(final.get("volume") or 0.0) <= 0.0:
        problems.append("wall has no volume")
    if int(final.get("triangles") or 0) <= int(initial.get("triangles") or 0):
        problems.append("no wall faces added")
    return problems


def _check_plane_cut(initial: dict, final: dict, trace: CaseResult) -> list[str]:
    problems: list[str] = []
    if not final.get("watertight"):
        problems.append("not watertight")
    half = abs(float(initial.get("volume") or 0.0)) / 2.0
    got = abs(float(final.get("volume") or 0.0))
    if half > 1e-6 and abs(got - half) / half > 0.1:
        problems.append(f"cut volume {got:.0f} vs expected {half:.0f}")
    return problems


def _check_remesh(initial: dict, final: dict, trace: CaseResult) -> list[str]:
    problems: list[str] = []
    if not final.get("watertight"):
        problems.append("not watertight")
    if abs(_volume_pct(initial, final)) > 5.0:
        problems.append(f"volume changed {_volume_pct(initial, final):+.1f}%")
    if int(final.get("triangles") or 0) <= int(initial.get("triangles") or 0):
        problems.append("triangle count did not grow")
    return problems


def build_cases() -> list[EvalCase]:
    return [
        EvalCase(
            name="pipe_defects",
            question="Зашей дефектные дыры, не закрывая настоящие отверстия.",
            agent=True,
            mesh=_open_pipe_with_defect(),
            check=_check_openings_kept,
        ),
        EvalCase(
            name="pipe_fix",
            question="Почини модель сам.",
            agent=True,
            mesh=_open_pipe_with_defect(),
            check=_check_openings_kept,
        ),
        EvalCase(
            name="pipe_explain",
            question="What is wrong with this model?",
            agent=False,
            mesh=_open_pipe_with_defect(),
            check=_check_explain,
        ),
        EvalCase(
            name="spikes",
            question="Убери шипы на модели.",
            agent=True,
            mesh=_box_with_spikes(),
            check=_check_spikes,
        ),
        EvalCase(
            name="selfint",
            question="Исправь самопересечения.",
            agent=True,
            mesh=_folded_box(),
            check=_check_selfint,
        ),
        EvalCase(
            name="selfint_conflict",
            question="Исправь самопересечения.",
            agent=True,
            mesh=_overlapping_boxes(),
            check=_check_selfint_conflict,
        ),
        EvalCase(
            name="smooth_noisy",
            question="Сгладь модель.",
            agent=True,
            mesh=_noisy_sphere(),
            check=_check_smooth,
        ),
        EvalCase(
            name="make_wall",
            question="Сделай стенку по всей модели толщиной 2 мм.",
            agent=True,
            mesh=_open_box_surface(),
            check=_check_make_wall,
        ),
        EvalCase(
            name="plane_cut",
            question="Срежь модель плоскостью по оси Z на 0 мм, оставь нижнюю часть.",
            agent=True,
            mesh=_box(),
            check=_check_plane_cut,
        ),
        EvalCase(
            name="remesh",
            question="Перестрой сетку модели с размером ребра 3 мм.",
            agent=True,
            mesh=_box(),
            check=_check_remesh,
        ),
    ]


def make_real_case(path: str) -> EvalCase:
    mesh = core.load_mesh(path)
    return EvalCase(
        name="real_scan_defects",
        question="Зашей дефектные дыры, не закрывая настоящие отверстия.",
        agent=True,
        mesh=mesh,
        check=_check_openings_kept,
    )


def _mesh_state(mesh: core.Mesh, diag: core.Diagnostics) -> dict:
    state = actions.diag_state(diag)
    state["triangles"] = len(mesh.faces)
    state["geometry_hash"] = ai.mesh_fingerprint(mesh)
    return state


def _selected_holes(
    mesh: core.Mesh, diag: core.Diagnostics, selected: np.ndarray | None
) -> list[dict]:
    if selected is None or not bool(np.any(selected)):
        return []
    loops = core.real_loops(mesh.faces, len(mesh.vertices))
    if diag is not None and len(diag.hole_info) == len(loops):
        info = diag.hole_info
    else:
        info = core.classify_holes(mesh.vertices, mesh.faces, loops)
    sel_verts = set(np.unique(mesh.faces[selected]).tolist())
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


def _state_for(
    mesh: core.Mesh,
    diag: core.Diagnostics,
    name: str,
    selected: np.ndarray | None,
    settings: dict,
) -> dict:
    state = {
        "loaded": True,
        "file": name,
        "settings": settings,
        "last_repair": "",
        "selected_faces": (
            int(selected.sum()) if selected is not None else 0
        ),
        "selected_holes": _selected_holes(mesh, diag, selected),
        "log_tail": [],
    }
    state.update(_mesh_state(mesh, diag))
    return state


def run_case(case: EvalCase, config: ai.AIConfig) -> CaseResult:
    started = time.perf_counter()
    opts = actions.default_opts()
    settings = dict(opts["settings"])
    mesh = case.mesh.copy()
    diag = core.diagnose(mesh)
    selected: np.ndarray | None = None
    state = _state_for(mesh, diag, case.name, selected, settings)
    initial = _mesh_state(mesh, diag)
    trace = CaseResult(name=case.name, initial=initial)
    history: list[dict] = []
    pending = case.question
    for round_no in range(ai.MAX_AGENT_ROUNDS):
        trace.rounds = round_no + 1
        messages = ai.build_messages(
            ai.build_state_text(state),
            history,
            pending,
            agent=case.agent,
            structured=True,
        )
        reply = ai.chat_reply(
            config, messages, agent=case.agent, structured=True
        )
        if reply.answer:
            trace.answers.append(reply.answer)
        proposed = list(reply.actions)
        history.append({"role": "user", "content": pending})
        history.append(
            {"role": "assistant", "content": reply.answer or "(running actions)"}
        )
        history = history[-12:]
        if not case.agent:
            if proposed:
                sug, note = ai.sanitize_action(proposed[0], state)
                if sug is not None:
                    trace.actions.append(f"suggest: {sug.label}")
                if note:
                    trace.skipped.append(note)
            break
        if round_no == 0 and not proposed:
            fallback = ai.fallback_actions(case.question, state)
            if fallback:
                proposed = fallback
                trace.actions.append("fallback from request")
            else:
                plan = ai.safe_plan(state)
                if plan:
                    proposed = plan
                    trace.actions.append("safe plan fallback")
        if not proposed:
            break
        results: list[str] = []
        progress = False
        for action in proposed:
            safe, note = ai.sanitize_action(action, state)
            if note:
                trace.skipped.append(note)
            if safe is None:
                results.append(f"{action.label}: skipped")
                continue
            if safe.action in ai.SELECT_ACTIONS:
                mask, summary = actions.apply_select_action(safe, mesh, selected)
                if mask is not None:
                    changed = selected is None or not np.array_equal(mask, selected)
                    selected = mask
                    state = _state_for(mesh, diag, case.name, selected, settings)
                    trace.actions.append(f"select: {safe.label}")
                    if changed:
                        progress = True
                results.append(summary)
                continue
            opts["diag"] = diag
            opts["selection"] = selected
            fixed, new_diag, summary, closed, left = actions.run_action_core(
                safe, mesh, opts
            )
            if fixed is None:
                results.append(summary)
                continue
            before = _mesh_state(mesh, diag)
            after = _mesh_state(fixed, new_diag)
            ok, reason, delta = ai.verify_action(
                safe,
                before,
                after,
                allow_openings=ai.allows_closing_openings(case.question),
            )
            if not ok:
                trace.rolled_back.append(f"{safe.label}: {reason}")
                results.append(f"{safe.label}: rolled back — {reason} ({delta})")
                if selected is not None:
                    selected = None
                    state = _state_for(mesh, diag, case.name, selected, settings)
                    results.append("selection cleared after rollback")
                continue
            mesh, diag = fixed, new_diag
            selected = None
            state = _state_for(mesh, diag, case.name, selected, settings)
            trace.actions.append(safe.label)
            progress = True
            if delta and delta != "no metric change":
                summary = f"{summary} ({delta})"
            results.append(summary)
        history.append(
            {"role": "user", "content": "Action results:\n" + "\n".join(results)}
        )
        history = history[-12:]
        if not progress:
            trace.skipped.append("stopped automatic repeat: no progress")
            break
        pending = (
            "Continue: check the updated model state and either run more "
            "actions or give the final answer."
        )
    trace.final = _mesh_state(mesh, diag)
    trace.seconds = time.perf_counter() - started
    trace.problems = case.check(initial, trace.final, trace)
    trace.passed = not trace.problems
    return trace


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
    parser = argparse.ArgumentParser(description="Headless AI repair evaluation")
    parser.add_argument("--url", default=ai.DEFAULT_URL)
    parser.add_argument("--model", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--timeout", type=float, default=ai.DEFAULT_TIMEOUT)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--real-only", action="store_true")
    parser.add_argument("--real", default="")
    parser.add_argument("--json", default="")
    args = parser.parse_args(argv)
    config = ai.AIConfig(
        base_url=args.url,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
    )
    cases = (
        []
        if args.real_only
        else [
            case
            for case in build_cases()
            if not args.case or case.name in args.case
        ]
    )
    if args.real:
        cases.append(make_real_case(args.real))
    results: list[CaseResult] = []
    for case in cases:
        print(f"== {case.name}: {case.question}", flush=True)
        try:
            result = run_case(case, config)
        except Exception as exc:
            result = CaseResult(
                name=case.name, problems=[f"error: {exc}"], passed=False
            )
        results.append(result)
        if args.json:
            Path(args.json).write_text(
                json.dumps(
                    [r.to_dict() for r in results],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        verdict = "PASS" if result.passed else "FAIL"
        a = ai.state_summary(result.initial)
        b = ai.state_summary(result.final)
        print(
            f"   {verdict} {result.seconds:.1f}s rounds={result.rounds} "
            f"openings {a['openings']}→{b['openings']} "
            f"defects {a['defects']}→{b['defects']} "
            f"watertight {a['watertight']}→{b['watertight']} "
            f"spikes {a['spikes']}→{b['spikes']} "
            f"selfint {a['self_intersections']}→{b['self_intersections']}",
            flush=True,
        )
        if result.actions:
            print("   actions: " + "; ".join(result.actions), flush=True)
        if result.rolled_back:
            print(
                "   rolled back: " + "; ".join(result.rolled_back), flush=True
            )
        for problem in result.problems:
            print("   problem: " + problem, flush=True)
    passed = sum(1 for r in results if r.passed)
    print(f"TOTAL {passed}/{len(results)} passed", flush=True)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

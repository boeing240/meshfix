import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("MF11_SRC", str(ROOT / "src")))
sys.path.insert(0, str(SRC))
sys.path.insert(1, str(ROOT / "tests"))

from meshfix import core  # noqa: E402
import fixtures  # noqa: E402

BASE_COMMIT = "eda6761"
SCENARIOS = [
    ("overlapping_boxes", "два независимых пересекающихся тела (T18)"),
    ("folded_box", "локальная складка на замкнутом кубе (T18)"),
    ("hollow_fold", "складка на внешней оболочке полого куба 20/10"),
    ("nested_cubes", "вложенные кубы 20/10 мм (T02)"),
    ("folded_fan_open", "складка на открытой поверхности с рваным краем"),
    ("open_tube_poisson", "явная реконструкция Poisson открытой трубы"),
]


def _folded_box(extent: float = 10.0, max_edge: float = 1.0, drop: float = -6.0):
    box = fixtures.subdivided_box(extent, max_edge)
    v = box.vertices.copy()
    top = int(
        np.argmin(
            np.linalg.norm(
                v - np.array([0.0, 0.0, extent * 0.5]), axis=1
            )
        )
    )
    v[top] = (v[top][0], v[top][1], drop)
    return core.Mesh(v, box.faces.copy())


def _nested_cubes() -> core.Mesh:
    outer = fixtures.box(20.0)
    inner = fixtures.box(10.0)
    return core.Mesh(
        np.vstack([outer.vertices, inner.vertices]),
        np.vstack([outer.faces, inner.faces[:, ::-1] + len(outer.vertices)]),
    )


def _hollow_fold() -> core.Mesh:
    outer = fixtures.subdivided_box(20.0, 1.0)
    inner = fixtures.box(10.0)
    v = np.vstack([outer.vertices, inner.vertices]).copy()
    f = np.vstack([outer.faces, inner.faces[:, ::-1] + len(outer.vertices)])
    top = int(
        np.argmin(
            np.linalg.norm(
                outer.vertices - np.array([0.0, 0.0, 10.0]), axis=1
            )
        )
    )
    v[top] = (v[top][0], v[top][1], -12.0)
    return core.Mesh(v, f)


def build_case(name: str) -> core.Mesh:
    if name == "overlapping_boxes":
        return fixtures.overlapping_boxes()
    if name == "folded_box":
        return _folded_box()
    if name == "hollow_fold":
        return _hollow_fold()
    if name == "nested_cubes":
        return _nested_cubes()
    if name == "folded_fan_open":
        return fixtures.folded_fan_with_twisted_rim(40)
    if name == "open_tube_poisson":
        return fixtures.open_tube(radius=10.0, height=40.0)
    raise KeyError(name)


def _diag(mesh: core.Mesh) -> dict:
    d = core.diagnose(mesh)
    return {
        "faces": int(d.faces),
        "watertight": bool(d.watertight),
        "components": int(d.components),
        "self_intersections": int(d.self_intersections),
        "non_manifold_edges": int(d.non_manifold_edges),
        "non_manifold_vertices": int(d.non_manifold_vertices),
        "boundary_edges": int(d.boundary_edges),
        "volume": round(float(d.volume), 6),
        "volume_reliable": bool(d.volume_reliable),
        "print_ready": bool(d.print_ready),
        "print_ready_reasons": list(d.print_ready_reasons),
    }


def _unchanged(mesh: core.Mesh, out: core.Mesh) -> bool:
    return bool(
        np.array_equal(np.asarray(mesh.vertices), np.asarray(out.vertices))
        and np.array_equal(np.asarray(mesh.faces), np.asarray(out.faces))
    )


def _si_repair(mesh: core.Mesh) -> dict:
    fn = getattr(core, "repair_self_intersections", None)
    if fn is None:
        return {"available": False}
    try:
        out, rep = fn(mesh.copy())
    except Exception as exc:
        return {"available": True, "error": repr(exc)}
    return {
        "available": True,
        "approach": rep.approach,
        "before": int(rep.before),
        "after": int(rep.after),
        "resolved": bool(rep.resolved),
        "reason": rep.reason,
        "groups": len(rep.groups),
        "conflicts": rep.conflicts,
        "rejected": rep.rejected,
        "unchanged": _unchanged(mesh, out),
        "after_diag": _diag(out),
    }


def _groups(mesh: core.Mesh) -> dict:
    fn = getattr(core, "self_intersection_groups", None)
    if fn is None:
        return {"available": False}
    try:
        groups = fn(mesh)
    except Exception as exc:
        return {"available": True, "error": repr(exc)}
    return {
        "available": True,
        "count": len(groups),
        "items": [
            {
                "faces": len(g.faces),
                "region_faces": len(g.region),
                "components": list(g.components),
                "diameter": round(float(g.diameter), 4),
            }
            for g in groups
        ],
    }


def _repair(mesh: core.Mesh) -> dict:
    try:
        fixed, report = core.repair(mesh.copy())
    except Exception as exc:
        return {"error": repr(exc)}
    return {
        "status": report.status,
        "goal_met": bool(report.goal_met),
        "reason": report.reason,
        "si_before": int(getattr(report, "self_intersections_before", 0)),
        "si_after": int(getattr(report, "self_intersections_after", 0)),
        "approach": str(getattr(report, "intersection_approach", "none")),
        "resolved": bool(getattr(report, "intersection_resolved", False)),
        "conflicts": len(getattr(report, "intersection_conflicts", []) or []),
        "steps": list(report.steps),
        "unchanged": _unchanged(mesh, fixed),
        "after": _diag(fixed),
    }


def _meshfix(mesh: core.Mesh) -> dict:
    try:
        out = core.meshfix_repair(mesh.copy())
    except Exception as exc:
        return {"error": repr(exc)}
    return {"after": _diag(out), "unchanged": _unchanged(mesh, out)}


def _poisson(mesh: core.Mesh) -> dict:
    t0 = time.perf_counter()
    try:
        rebuilt = core.reconstruct_poisson(mesh, depth=8)
    except Exception as exc:
        return {"error": repr(exc)}
    seconds = time.perf_counter() - t0
    result = {
        "seconds": round(seconds, 3),
        "after": _diag(rebuilt),
        "assessment": None,
        "summary": "",
    }
    assess = getattr(core, "assess_reconstruction", None)
    if assess is not None:
        a = assess(mesh, rebuilt)
        result["assessment"] = {
            "size_before": [round(float(x), 4) for x in a.size_before],
            "size_after": [round(float(x), 4) for x in a.size_after],
            "size_change": [round(float(x), 5) for x in a.size_change],
            "area_change": round(float(a.area_change), 5),
            "surface_p95": round(float(a.surface_p95), 5),
            "surface_max": round(float(a.surface_max), 5),
            "channels_before": int(a.channels_before),
            "channels_blocked": int(a.channels_blocked),
            "channels": a.channels,
            "acceptable": bool(a.acceptable),
            "reasons": list(a.reasons),
        }
        result["summary"] = core.reconstruction_summary(a)
    return result


def run_case(name: str) -> dict:
    mesh = build_case(name)
    result = {
        "name": name,
        "before": _diag(mesh),
        "groups": _groups(mesh),
        "si_repair": _si_repair(mesh),
        "repair": _repair(mesh),
        "meshfix": _meshfix(mesh),
    }
    if name == "open_tube_poisson":
        result["poisson"] = _poisson(mesh)
    return result


def _meta(seed: int) -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except Exception:
        commit, dirty = None, None
    packages = {}
    for pkg in ("numpy", "trimesh", "scipy", "pymeshlab", "pymeshfix"):
        try:
            packages[pkg] = getattr(__import__(pkg), "__version__", "")
        except Exception:
            packages[pkg] = None
    return {
        "commit": commit,
        "dirty": dirty,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "seed": seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _run_worker(name: str, src_dir: Path, timeout: int) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
        out_path = Path(handle.name)
    out_path.unlink(missing_ok=True)
    env = os.environ.copy()
    env["MF11_SRC"] = str(src_dir)
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        "--worker",
        name,
        "--worker-out",
        str(out_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if out_path.exists():
            return json.loads(out_path.read_text(encoding="utf-8"))
        return {
            "name": name,
            "error": f"worker failed rc={proc.returncode}",
            "stderr": proc.stderr[-1500:],
        }
    except subprocess.TimeoutExpired:
        return {"name": name, "error": f"timeout after {timeout}s"}
    finally:
        out_path.unlink(missing_ok=True)


def _line(res: dict) -> str:
    if res.get("error"):
        return f"error={res['error']}"
    before = res["before"]
    rep = res.get("repair", {})
    si = res.get("si_repair", {})
    after = rep.get("after", {})
    parts = [
        f"si {before['self_intersections']}→{after.get('self_intersections')}",
        f"comp {before['components']}→{after.get('components')}",
        f"vol {before['volume']}→{after.get('volume')}",
        f"water={after.get('watertight')}",
        f"ready={after.get('print_ready')}",
        f"repair={rep.get('status')}/{rep.get('approach')}/{rep.get('reason')}",
        f"conflicts={rep.get('conflicts')}",
        f"unchanged={rep.get('unchanged')}",
    ]
    if si.get("available"):
        parts.append(
            f"local={si.get('approach')}:{si.get('before')}→{si.get('after')}"
            f" rejected={len(si.get('rejected') or [])}"
        )
    mf = res.get("meshfix", {})
    if "after" in mf:
        parts.append(
            f"meshfix comp={mf['after']['components']} "
            f"vol={mf['after']['volume']}"
        )
    if res.get("poisson"):
        p = res["poisson"]
        parts.append(f"poisson={p.get('summary') or p.get('after', {}).get('faces')}")
    return " ".join(parts)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MF-11 intersections benchmark")
    parser.add_argument("--worker", default="")
    parser.add_argument("--worker-out", default="")
    parser.add_argument("--baseline", default=BASE_COMMIT)
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    if args.worker:
        result = run_case(args.worker)
        Path(args.worker_out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return 0
    names = [name for name, _ in SCENARIOS]
    if args.scenario:
        wanted = set(args.scenario)
        names = [name for name in names if name in wanted]
        missing = wanted - set(names)
        if missing:
            parser.error(f"unknown scenario: {', '.join(sorted(missing))}")
    rows = []
    for name in names:
        print(f"== {name}: current", flush=True)
        current = _run_worker(name, ROOT / "src", args.timeout)
        rows.append({"name": name, "current": current})
    tmp = tempfile.TemporaryDirectory(prefix="mf11-base-")
    worktree = Path(tmp.name) / "wt"
    try:
        subprocess.run(
            [
                "git",
                "worktree",
                "add",
                "--detach",
                "--quiet",
                str(worktree),
                args.baseline,
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        baseline_src = worktree / "src"
        for row in rows:
            name = row["name"]
            print(f"== {name}: baseline {args.baseline}", flush=True)
            row["baseline"] = _run_worker(name, baseline_src, args.timeout)
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        tmp.cleanup()
    for row in rows:
        print(f"{row['name']:18} current : {_line(row['current'])}")
        print(f"{'':18} baseline: {_line(row['baseline'])}")
    payload = {
        "suite": "mf11",
        "meta": _meta(args.seed),
        "baseline_commit": args.baseline,
        "scenarios": rows,
    }
    if args.output:
        path = Path(args.output)
        if not path.is_absolute():
            path = ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"written {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

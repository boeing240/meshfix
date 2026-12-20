import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("MF10_SRC", str(ROOT / "src")))
sys.path.insert(0, str(SRC))
sys.path.insert(1, str(ROOT / "tests"))

from meshfix import core  # noqa: E402
import fixtures  # noqa: E402

BASE_COMMIT = "367fb46"
SCENARIOS = [
    ("plane", "плоская плита с круглым вырезом"),
    ("variable_seam", "плоская плита с разным шагом сетки вдоль шва"),
    ("sphere", "сфера R20 с вырезом"),
    ("cylinder", "цилиндр R20 с вырезом"),
    ("edge", "куб с вырезом через ребро 90°"),
    ("two_walls_gap", "две стенки с зазором 0.5 мм"),
    ("gap_too_small", "две стенки с зазором 0.01 мм — отсев"),
    ("blocked_plane", "плита с препятствием в отверстии — отсев"),
    ("recess", "углубление с рваным контуром"),
    ("thick_wall", "толстая стенка с рваным отверстием"),
]


def _face_key(vertices, face):
    return tuple(sorted(tuple(np.round(vertices[i], 7)) for i in face))


def _patch_indices(src, out):
    keys = {_face_key(src.vertices, face) for face in src.faces}
    return np.asarray(
        [i for i, face in enumerate(out.faces) if _face_key(out.vertices, face) not in keys],
        dtype=np.int64,
    )


def _diag(mesh):
    d = core.diagnose(mesh)
    return {
        "vertices": int(d.vertices),
        "faces": int(d.faces),
        "watertight": bool(d.watertight),
        "components": int(d.components),
        "volume": round(float(d.volume), 6),
        "self_intersections": int(d.self_intersections),
        "non_manifold_edges": int(d.non_manifold_edges),
    }


def _face_normals(mesh):
    tri = mesh.vertices[mesh.faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    return cross / np.where(length[:, None] > 0, length[:, None], 1.0)


def _angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def _local_h(clean, center, radius=3.0):
    tri = clean.vertices[clean.faces]
    centers = tri.mean(axis=1)
    mask = np.linalg.norm(centers - np.asarray(center), axis=1) < radius
    selected = tri[mask]
    if len(selected) == 0:
        selected = tri
    edges = np.concatenate(
        [
            np.linalg.norm(selected[:, 0] - selected[:, 1], axis=1),
            np.linalg.norm(selected[:, 1] - selected[:, 2], axis=1),
            np.linalg.norm(selected[:, 2] - selected[:, 0], axis=1),
        ]
    )
    edges = edges[edges > 0]
    return float(np.median(edges))


def _closest(mesh, points):
    tm = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, float),
        faces=np.asarray(mesh.faces, int),
        process=False,
    )
    return trimesh.proximity.closest_point(tm, points)[1]


def _distance_metrics(clean, damaged, out, patch, count=20000, seed=42):
    loops = core.boundary_loops(damaged.faces, len(damaged.vertices))
    rim = damaged.vertices[np.asarray(loops[0])]
    center = rim.mean(axis=0)
    h = _local_h(clean, center)
    if len(out.faces) == 0:
        return {"h": h, "p95": None, "max": None, "error": "empty output"}
    tm_clean = trimesh.Trimesh(
        vertices=np.asarray(clean.vertices, float),
        faces=np.asarray(clean.faces, int),
        process=False,
    )
    tm_out = trimesh.Trimesh(
        vertices=np.asarray(out.vertices, float),
        faces=np.asarray(out.faces, int),
        process=False,
    )
    clean_pts = tm_clean.sample(count, seed=seed)
    out_pts = tm_out.sample(count, seed=seed)
    d_clean_out = _closest(out, clean_pts)
    d_out_clean = _closest(clean, out_pts)
    if len(patch) > 0:
        tm_patch = trimesh.Trimesh(
            vertices=np.asarray(out.vertices, float),
            faces=np.asarray(out.faces[patch], int),
            process=False,
        )
        patch_pts = np.vstack([tm_patch.sample(count, seed=seed), rim])
        d_patch_clean = _closest(clean, patch_pts)
    else:
        d_patch_clean = np.asarray([np.nan])
    p95 = max(
        float(np.percentile(d_clean_out, 95)),
        float(np.percentile(d_out_clean, 95)),
        float(np.percentile(d_patch_clean, 95)),
    )
    maximum = max(
        float(d_clean_out.max()),
        float(d_out_clean.max()),
        float(d_patch_clean.max()),
    )
    return {
        "h": round(h, 6),
        "p95": round(p95, 6),
        "max": round(maximum, 6),
        "p95_over_h": round(p95 / h, 6) if h else None,
        "max_over_h": round(maximum / h, 6) if h else None,
    }


def _seam_metrics(clean, damaged, filled):
    loops = core.boundary_loops(damaged.faces, len(damaged.vertices))
    keys = [tuple(np.round(p, 7)) for p in damaged.vertices]
    clean_edges = {}
    fill_edges = {}
    for mesh, table in ((clean, clean_edges), (filled, fill_edges)):
        vk = [tuple(np.round(p, 7)) for p in mesh.vertices]
        for fi, face in enumerate(mesh.faces):
            for k in range(3):
                a = vk[face[k]]
                b = vk[face[(k + 1) % 3]]
                table.setdefault(tuple(sorted((a, b))), []).append(fi)
    clean_normals = _face_normals(clean)
    fill_normals = _face_normals(filled)
    ref = []
    got = []
    for loop in loops:
        for k in range(len(loop)):
            a, b = loop[k], loop[(k + 1) % len(loop)]
            key = tuple(sorted((keys[a], keys[b])))
            fc = clean_edges.get(key, [])
            ff = fill_edges.get(key, [])
            if len(fc) < 2 or len(ff) < 2:
                continue
            ref.append(
                max(
                    _angle_deg(clean_normals[fc[i]], clean_normals[fc[j]])
                    for i in range(len(fc))
                    for j in range(i + 1, len(fc))
                )
            )
            got.append(
                max(
                    _angle_deg(fill_normals[ff[i]], fill_normals[ff[j]])
                    for i in range(len(ff))
                    for j in range(i + 1, len(ff))
                )
            )
    if not ref:
        return {"count": 0}
    excess = np.abs(np.asarray(got) - np.asarray(ref))
    return {
        "count": len(ref),
        "p95_excess": round(float(np.percentile(excess, 95)), 4),
        "max_excess": round(float(excess.max()), 4),
    }


def _edge_metrics(out, patch):
    normals = _face_normals(out)[patch]
    px = normals[:, 0] > 0.9
    py = normals[:, 1] > 0.9
    result = {
        "patch_faces": int(len(patch)),
        "x_faces": int(px.sum()),
        "y_faces": int(py.sum()),
        "other_faces": int((~(px | py)).sum()),
        "mean_angle": None,
        "crease_edges": 0,
        "crease_max_dev": None,
        "crease_on_edge": None,
    }
    if px.any() and py.any():
        result["mean_angle"] = round(
            _angle_deg(normals[px].mean(axis=0), normals[py].mean(axis=0)), 4
        )
    edges = {}
    for local, fi in enumerate(patch):
        face = out.faces[fi]
        for k in range(3):
            a, b = int(face[k]), int(face[(k + 1) % 3])
            edges.setdefault(tuple(sorted((a, b))), []).append(local)
    crease = []
    for (a, b), owners in edges.items():
        if len(owners) != 2:
            continue
        angle = _angle_deg(normals[owners[0]], normals[owners[1]])
        if angle > 45.0:
            crease.append((angle, a, b))
    result["crease_edges"] = len(crease)
    if crease:
        result["crease_max_dev"] = round(
            max(abs(angle - 90.0) for angle, _, _ in crease), 4
        )
        result["crease_on_edge"] = bool(
            all(
                abs(float(out.vertices[vi, 0]) - 10.0) <= 1e-6
                and abs(float(out.vertices[vi, 1]) - 10.0) <= 1e-6
                for _, a, b in crease
                for vi in (a, b)
            )
        )
    return result


def _two_wall_metrics(damaged, out, patch):
    result = {
        "patch_faces": int(len(patch)),
        "patch_z_min": None,
        "patch_z_max": None,
        "gap": None,
        "top_unchanged": None,
        "bridging_faces": None,
    }
    if len(patch):
        verts = out.vertices[np.unique(out.faces[patch])]
        result["patch_z_min"] = round(float(verts[:, 2].min()), 6)
        result["patch_z_max"] = round(float(verts[:, 2].max()), 6)
        result["gap"] = round(0.5 - float(verts[:, 2].max()), 6)
    top_src = {
        _face_key(damaged.vertices, face)
        for face in damaged.faces
        if np.all(damaged.vertices[face, 2] >= 0.5 - 1e-9)
    }
    top_out = {
        _face_key(out.vertices, face)
        for face in out.faces
        if np.all(out.vertices[face, 2] >= 0.5 - 1e-9)
    }
    result["top_unchanged"] = top_src == top_out
    tri_z = out.vertices[out.faces][:, :, 2]
    result["bridging_faces"] = int(
        np.sum(
            (tri_z.min(axis=1) <= 1e-9)
            & (tri_z.max(axis=1) >= 0.5 - 1e-9)
        )
    )
    return result


def _patch_z_span(out, patch):
    if not len(patch):
        return {"z_min": None, "z_max": None}
    verts = out.vertices[np.unique(out.faces[patch])]
    return {
        "z_min": round(float(verts[:, 2].min()), 6),
        "z_max": round(float(verts[:, 2].max()), 6),
    }


def _auto_recess(cup):
    try:
        params = core.RepairParams(
            max_hole_diameter=100.0,
            smooth=False,
            simplify=False,
            weld=False,
            remove_fragments=False,
            repair_non_manifold=False,
        )
        fixed, report = core.repair(cup, params)
        return {
            "status": report.status,
            "holes_closed": int(report.holes_closed),
            "hole_skips": dict(report.hole_skips),
            "faces_unchanged": bool(np.array_equal(fixed.faces, cup.faces)),
            "vertices_unchanged": bool(np.array_equal(fixed.vertices, cup.vertices)),
        }
    except Exception as exc:
        return {"error": repr(exc)}


def build_case(name):
    if name == "plane":
        damaged, clean = fixtures.plane_cut_fixture()
        return {"damaged": damaged, "clean": clean, "kind": "planar"}
    if name == "variable_seam":
        damaged, clean = fixtures.variable_seam_fixture()
        return {"damaged": damaged, "clean": clean, "kind": "planar_variable"}
    if name == "sphere":
        damaged, clean = fixtures.sphere_cut_fixture()
        return {"damaged": damaged, "clean": clean, "kind": "curved"}
    if name == "cylinder":
        damaged, clean = fixtures.cylinder_cut_fixture()
        return {"damaged": damaged, "clean": clean, "kind": "curved"}
    if name == "edge":
        damaged, clean = fixtures.edge_cut_fixture()
        return {"damaged": damaged, "clean": clean, "kind": "edge"}
    if name == "two_walls_gap":
        damaged, clean = fixtures.two_wall_gap_fixture(0.5)
        return {"damaged": damaged, "clean": clean, "kind": "two_walls"}
    if name == "gap_too_small":
        damaged, clean = fixtures.two_wall_gap_fixture(0.01)
        return {"damaged": damaged, "clean": clean, "kind": "reject"}
    if name == "blocked_plane":
        damaged, _ = fixtures.plane_cut_fixture()
        block = trimesh.creation.box(extents=(0.4, 0.4, 2.0))
        blocked = core.Mesh(
            np.vstack([damaged.vertices, np.asarray(block.vertices, float)]),
            np.vstack(
                [
                    damaged.faces,
                    np.asarray(block.faces, np.int64) + len(damaged.vertices),
                ]
            ),
        )
        return {"damaged": blocked, "kind": "reject"}
    if name == "recess":
        damaged, solid_volume = fixtures.cup_with_ragged_recess()
        return {
            "damaged": damaged,
            "kind": "recess",
            "expected_volume": solid_volume,
        }
    if name == "thick_wall":
        damaged, base_volume = fixtures.thick_ring_with_ragged_hole()
        return {
            "damaged": damaged,
            "kind": "thick_wall",
            "expected_volume": base_volume,
        }
    raise KeyError(name)


def run_case(name):
    case = build_case(name)
    damaged = case["damaged"]
    clean = case.get("clean")
    kind = case["kind"]
    t0 = time.perf_counter()
    error = None
    try:
        out, closed = core.fill_holes(damaged)
    except Exception as exc:
        out, closed, error = damaged, 0, repr(exc)
    seconds = time.perf_counter() - t0
    result = {
        "name": name,
        "kind": kind,
        "seconds": round(seconds, 3),
        "closed": int(closed),
        "error": error,
        "before": _diag(damaged),
    }
    if error is not None:
        return result
    result["after"] = _diag(out)
    patch = _patch_indices(damaged, out)
    result["patch_faces"] = int(len(patch))
    if clean is not None:
        clean_volume = float(core.diagnose(clean).volume)
        result["reference_volume"] = round(clean_volume, 6)
        if abs(clean_volume) > 0:
            result["volume_error"] = round(
                abs(float(core.diagnose(out).volume) - clean_volume)
                / abs(clean_volume),
                6,
            )
    elif "expected_volume" in case:
        expected = float(case["expected_volume"])
        result["reference_volume"] = round(expected, 6)
        result["volume_error"] = round(
            abs(float(core.diagnose(out).volume) - expected) / abs(expected), 6
        )
    if kind in ("planar", "planar_variable", "curved"):
        result["distance"] = _distance_metrics(clean, damaged, out, patch)
        result["seam"] = _seam_metrics(clean, damaged, out)
        if kind == "planar_variable":
            loops = core.boundary_loops(damaged.faces, len(damaged.vertices))
            rim = damaged.vertices[np.asarray(loops[0])]
            lengths = np.linalg.norm(rim - np.roll(rim, -1, axis=0), axis=1)
            result["seam_step_ratio"] = round(float(lengths.max() / lengths.min()), 4)
    elif kind == "edge":
        result["edge"] = _edge_metrics(out, patch)
    elif kind == "two_walls":
        result["two_walls"] = _two_wall_metrics(damaged, out, patch)
    elif kind == "reject":
        result["faces_unchanged"] = bool(
            np.array_equal(out.faces, damaged.faces)
        )
        result["vertices_unchanged"] = bool(
            np.array_equal(out.vertices, damaged.vertices)
        )
    elif kind == "recess":
        result["recess"] = _auto_recess(damaged)
        result["patch_z"] = _patch_z_span(out, patch)
    elif kind == "thick_wall":
        result["patch_z"] = _patch_z_span(out, patch)
    return result


def _meta(seed):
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
    for name in ("numpy", "trimesh", "scipy", "pymeshlab"):
        try:
            packages[name] = getattr(__import__(name), "__version__", "")
        except Exception:
            packages[name] = None
    return {
        "commit": commit,
        "dirty": dirty,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "seed": seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _run_worker(name, src_dir, timeout):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
        out_path = Path(handle.name)
    out_path.unlink(missing_ok=True)
    env = os.environ.copy()
    env["MF10_SRC"] = str(src_dir)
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


def _summary(result):
    if result.get("error"):
        return f"error={result['error']}"
    parts = [
        f"closed={result.get('closed')}",
        f"water={result.get('after', {}).get('watertight')}",
        f"si={result.get('after', {}).get('self_intersections')}",
        f"vol_err={result.get('volume_error')}",
    ]
    if "distance" in result:
        d = result["distance"]
        parts.append(f"p95/h={d.get('p95_over_h')} max/h={d.get('max_over_h')}")
        s = result.get("seam", {})
        parts.append(f"seam_p95={s.get('p95_excess')}")
    if "edge" in result:
        e = result["edge"]
        parts.append(
            f"angle={e.get('mean_angle')} crease_dev={e.get('crease_max_dev')}"
        )
    if "two_walls" in result:
        t = result["two_walls"]
        parts.append(
            f"gap={t.get('gap')} top={t.get('top_unchanged')} bridge={t.get('bridging_faces')}"
        )
    if "faces_unchanged" in result:
        parts.append(f"unchanged={result['faces_unchanged'] and result['vertices_unchanged']}")
    if "recess" in result:
        parts.append(f"auto={result['recess'].get('status')}/{result['recess'].get('hole_skips')}")
    return " ".join(parts)


def _print_table(rows):
    for row in rows:
        print(f"{row['name']:18} current : {_summary(row['current'])}")
        print(f"{'':18} baseline: {_summary(row['baseline'])}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="MF-10 patch geometry benchmark")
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
    tmp = tempfile.TemporaryDirectory(prefix="mf10-base-")
    worktree = Path(tmp.name) / "wt"
    try:
        subprocess.run(
            ["git", "worktree", "add", "--detach", "--quiet", str(worktree), args.baseline],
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
    _print_table(rows)
    payload = {
        "suite": "mf10",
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

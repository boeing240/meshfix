import argparse
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT / "tests"))

from meshfix import core, steps  # noqa: E402

SIZES = {"100k": (400, 126), "300k": (600, 251), "1m": (1000, 501)}
MODES = ("diagnose", "repair", "repair_simplify", "parts")
RUNS = 5


def _uv_sphere(n_lon: int, n_lat: int, radius: float) -> core.Mesh:
    theta = np.linspace(0.0, np.pi, n_lat + 1)[1:-1]
    phi = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    st = np.sin(theta)
    ct = np.cos(theta)
    x = radius * st[:, None] * np.cos(phi)[None, :]
    y = radius * st[:, None] * np.sin(phi)[None, :]
    z = radius * ct[:, None] * np.ones_like(phi)[None, :]
    rings = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    verts = np.vstack([[0.0, 0.0, radius], rings, [0.0, 0.0, -radius]])
    j = np.arange(n_lon)
    jn = (j + 1) % n_lon
    faces = [np.stack([np.zeros(n_lon, dtype=np.int64), 1 + j, 1 + jn], axis=1)]
    nr = n_lat - 1
    for i in range(nr - 1):
        a = 1 + i * n_lon
        b = a + n_lon
        faces.append(np.stack([a + j, b + j, b + jn], axis=1))
        faces.append(np.stack([a + j, b + jn, a + jn], axis=1))
    a = 1 + (nr - 1) * n_lon
    south = len(verts) - 1
    faces.append(
        np.stack([a + jn, a + j, np.full(n_lon, south, dtype=np.int64)], axis=1)
    )
    f = np.vstack(faces).astype(np.int32)
    tri = verts[f]
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    if vol < 0:
        f = f[:, ::-1].copy()
    return core.Mesh(verts, f)


def _sphere_scan(
    n_lon: int, n_lat: int, radius: float = 20.0, seed: int = 42
) -> core.Mesh:
    mesh = _uv_sphere(n_lon, n_lat, radius)
    v = mesh.vertices
    f = mesh.faces
    tri = v[f]
    cent = tri.mean(axis=1)
    keep = np.ones(len(f), dtype=bool)
    rng = np.random.default_rng(seed)
    r = np.linalg.norm(cent, axis=1)
    unit = cent / r[:, None]
    ref = np.array([0.0, 0.0, 1.0])
    for direction, diameter in (
        ((0.0, 1.0, 0.0), 2.0),
        ((1.0, 0.0, 0.3), 1.5),
    ):
        d = np.asarray(direction, dtype=np.float64)
        d /= np.linalg.norm(d)
        ang = (diameter / 2.0) / radius
        e1 = np.cross(d, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        az = np.arctan2(unit @ e2, unit @ e1)
        ang_lim = ang * (
            1.0 + 0.15 * np.sin(5.0 * az) + 0.10 * np.sin(11.0 * az + 1.3)
        )
        dist_ang = np.arccos(np.clip(unit @ d, -1.0, 1.0))
        keep &= dist_ang > ang_lim
    mesh = core.Mesh(v, f[keep])
    v = mesh.vertices.copy()
    rv = np.linalg.norm(v, axis=1)
    noise = 1.0 + 0.004 * rng.standard_normal(len(v))
    v *= noise[:, None]
    cand = np.nonzero(np.abs(rv - radius) < 1e-6)[0]
    for idx in cand[:2]:
        v[idx] *= 1.15
    cube = np.array(
        [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)],
        dtype=np.float64,
    ) + np.array([80.0, 0.0, 0.0])
    cf = np.array(
        [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]],
        dtype=np.int32,
    )
    v = np.vstack([v, cube])
    faces = np.vstack([mesh.faces, cf + len(v) - 8]).astype(np.int32)
    return core.Mesh(v, faces)


def _peak_bytes() -> int | None:
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(Counters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            ok = psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            )
            if not ok:
                return None
            return int(counters.PeakWorkingSetSize)
        except Exception:
            return None
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        return None


def _timed(fn) -> tuple[object, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def _summary(times: list[float]) -> dict:
    return {
        "runs": len(times),
        "median_s": round(float(statistics.median(times)), 3),
        "worst_s": round(float(max(times)), 3),
        "best_s": round(float(min(times)), 3),
        "all_s": [round(float(t), 3) for t in times],
    }


def _diag_brief(d) -> dict:
    return {
        "faces": int(d.faces),
        "watertight": bool(d.watertight),
        "components": int(d.components),
        "holes": len(d.holes),
        "self_intersections": int(d.self_intersections),
        "non_manifold_edges": int(d.non_manifold_edges),
        "non_manifold_vertices": int(d.non_manifold_vertices),
        "boundary_edges": int(d.boundary_edges),
        "spikes": int(d.spikes),
        "rough_faces": int(d.rough_faces),
        "print_ready": bool(d.print_ready),
    }


def _repair_brief(out: core.Mesh, rep: core.RepairReport) -> dict:
    return {
        "status": rep.status,
        "goal_met": bool(rep.goal_met),
        "faces": int(len(out.faces)),
        "vertices": int(len(out.vertices)),
        "holes_closed": int(rep.holes_closed),
        "steps": list(rep.steps),
        "skipped": list(rep.skipped),
        "operations": [
            {
                "name": rec.get("name"),
                "status": rec.get("status"),
                "ms": rec.get("duration_ms"),
                "reason": rec.get("reason"),
            }
            for rec in rep.operations
        ],
    }


def _clear_caches(mesh: core.Mesh | None = None) -> None:
    for cache in (
        core._EDGE_CACHE,
        core._ADJ_CACHE,
        core._NORMAL_CACHE,
        core._VFI_CACHE,
    ):
        cache.data.clear()
    steps._INDEX_CACHE.clear()
    steps._POINTS_CACHE.clear()
    if mesh is not None:
        mesh._cache.clear()


def _parts(mesh: core.Mesh) -> list[dict]:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    n = len(v)
    rows: list[tuple[str, object]] = []

    def add(name: str, fn) -> None:
        _clear_caches(mesh)
        try:
            _out, dt = _timed(fn)
            rows.append((name, dt))
        except Exception as exc:
            rows.append((name, f"error: {type(exc).__name__}: {exc}"))

    add("diagnose", lambda: core.diagnose(mesh.copy()))
    add("self_intersection_mask", lambda: core.self_intersection_mask(mesh))
    add("non_manifold_vertex_mask", lambda: core.non_manifold_vertex_mask(mesh))
    add("unique_edges", lambda: core._unique_edges(f, n))
    add("boundary_loops", lambda: core.boundary_loops(f, n))
    add("real_loops", lambda: core.real_loops(f, n))
    add("classify_holes", lambda: core.classify_holes(v, f))
    add("components", lambda: core.components(f, n))
    add("spike_vertex_mask", lambda: core.spike_vertex_mask(mesh))
    add("rough_face_mask", lambda: core.rough_face_mask(mesh))
    add("planar_face_mask", lambda: core.planar_face_mask(mesh))
    add("denoise_mesh", lambda: core.denoise_mesh(mesh, iterations=10))
    add("remove_spikes", lambda: core.remove_spikes(mesh))
    add("fill_holes", lambda: core.fill_holes(mesh, max_diameter=3.0))
    add("point_to_surface", lambda: steps.point_to_surface(
        v[: min(20000, len(v))], v, f
    ))
    add("deviation_points", lambda: steps.deviation_points(v, f))
    add("decimate_half", lambda: core.decimate(mesh, max(1, len(f) // 2)))
    out = []
    for name, value in rows:
        if isinstance(value, float):
            out.append({"name": name, "s": round(value, 3)})
        else:
            out.append({"name": name, "error": value})
    return out


def _run_worker(size: str, mode: str, runs: int, seed: int, out_path: Path) -> None:
    n_lon, n_lat = SIZES[size]
    mesh, gen = _timed(lambda: _sphere_scan(n_lon, n_lat, seed=seed))
    result: dict = {
        "size": size,
        "mode": mode,
        "faces": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "generate_s": round(gen, 3),
    }
    if mode == "parts":
        result["parts"] = _parts(mesh)
        result["peak_bytes"] = _peak_bytes()
        out_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return

    def once() -> dict:
        if mode == "diagnose":
            return _diag_brief(core.diagnose(mesh.copy()))
        params = core.RepairParams(simplify=(mode == "repair_simplify"))
        out, rep = core.repair(mesh.copy(), params)
        return _repair_brief(out, rep)

    result["warmup"] = once()
    times = []
    last: dict = {}
    for _ in range(runs):
        last, dt = _timed(once)
        times.append(dt)
    result["summary"] = _summary(times)
    result["last"] = last
    result["peak_bytes"] = _peak_bytes()
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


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
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": packages,
        "seed": seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _run_worker_process(
    size: str, mode: str, runs: int, seed: int, timeout: int
) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
        out_path = Path(handle.name)
    out_path.unlink(missing_ok=True)
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        "--worker",
        size,
        "--mode",
        mode,
        "--runs",
        str(runs),
        "--seed",
        str(seed),
        "--worker-out",
        str(out_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if out_path.exists():
            return json.loads(out_path.read_text(encoding="utf-8"))
        return {
            "size": size,
            "mode": mode,
            "error": f"worker failed rc={proc.returncode}",
            "stderr": proc.stderr[-1500:],
        }
    except subprocess.TimeoutExpired:
        return {"size": size, "mode": mode, "error": f"timeout after {timeout}s"}
    finally:
        out_path.unlink(missing_ok=True)


def _line(res: dict) -> str:
    if res.get("error"):
        return f"error={res['error']}"
    peak = res.get("peak_bytes")
    mem = f"{peak / (1 << 20):.0f} MB" if peak else "n/a"
    if res["mode"] == "parts":
        return " ".join(
            f"{row['name']}={row.get('s', row.get('error'))}"
            for row in res["parts"]
        )
    summary = res["summary"]
    return (
        f"faces={res['faces']} median={summary['median_s']}s "
        f"worst={summary['worst_s']}s peak={mem}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MF-12 performance benchmark")
    parser.add_argument("--worker", default="")
    parser.add_argument("--mode", default="diagnose")
    parser.add_argument("--worker-out", default="")
    parser.add_argument("--size", action="append", default=[])
    parser.add_argument("--modes", default="")
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    if args.worker:
        _run_worker(
            args.worker,
            args.mode,
            args.runs,
            args.seed,
            Path(args.worker_out),
        )
        return 0
    sizes = args.size or list(SIZES)
    modes = args.modes.split(",") if args.modes else list(MODES)
    for name in sizes:
        if name not in SIZES:
            parser.error(f"unknown size: {name}")
    for mode in modes:
        if mode not in MODES:
            parser.error(f"unknown mode: {mode}")
    rows = []
    for size in sizes:
        for mode in modes:
            print(f"== {size} {mode}", flush=True)
            res = _run_worker_process(size, mode, args.runs, args.seed, args.timeout)
            rows.append(res)
            print(f"   {_line(res)}", flush=True)
    payload = {
        "suite": "mf12",
        "meta": _meta(args.seed),
        "runs": args.runs,
        "rows": rows,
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

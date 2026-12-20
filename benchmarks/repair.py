import argparse
import dataclasses
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from meshfix import core  # noqa: E402
import fixtures  # noqa: E402


@dataclass
class Scenario:
    name: str
    mesh: core.Mesh
    params: core.RepairParams | None
    note: str = ""
    reference: core.Mesh | None = None
    removed_faces: int = 0
    extra: Callable[[core.Mesh], dict] | None = None
    extra_fields: dict = field(default_factory=dict)


def radial_rms(radius: float) -> Callable[[core.Mesh], dict]:
    def measure(mesh: core.Mesh) -> dict:
        r = np.linalg.norm(mesh.vertices, axis=1)
        return {"radial_rms": float(np.sqrt(np.mean((r - radius) ** 2)))}

    return measure


def build_scenarios(seed: int) -> list[Scenario]:
    pipe_clean, pipe_defect, removed = fixtures.pipe_wall_defect(seed=seed)
    _, noisy = fixtures.noisy_sphere(seed=seed)
    return [
        Scenario(
            name="b1_tube_default",
            mesh=fixtures.open_tube(1.0, 4.0),
            params=core.RepairParams(),
            note="B1: open tube 2 mm ends must be preserved by default repair",
        ),
        Scenario(
            name="b2_tube_limit_21",
            mesh=fixtures.open_tube(10.0, 40.0),
            params=core.RepairParams(max_hole_diameter=21.0),
            note="B2: 20 mm openings must be preserved even under a 21 mm limit",
        ),
        Scenario(
            name="b3_overlap_diagnose",
            mesh=fixtures.overlapping_boxes(),
            params=None,
            note="B3: overlapping boxes have self-intersections and are not print ready",
        ),
        Scenario(
            name="pipe_wall_defect_repair",
            mesh=pipe_defect,
            params=core.RepairParams(max_hole_diameter=8.0),
            note="pipe with side wall defect: fill the defect, keep both ends",
            reference=pipe_clean,
            removed_faces=int(len(removed)),
        ),
        Scenario(
            name="defective_sphere_repair",
            mesh=fixtures.defective_sphere(),
            params=core.RepairParams(),
            note="sphere with cap hole, debris and duplicate faces",
        ),
        Scenario(
            name="noisy_sphere_smooth",
            mesh=noisy,
            params=core.RepairParams(
                fill_holes=False,
                simplify=False,
                remove_fragments=False,
                repair_non_manifold=False,
                smooth=True,
                smooth_iterations=10,
            ),
            note="sphere radius 20 with radial noise sigma 0.15",
            reference=fixtures.noisy_sphere(seed=seed)[0],
            extra=radial_rms(20.0),
            extra_fields={"noise_sigma": 0.15},
        ),
    ]


def _diagnostics(d: core.Diagnostics) -> dict:
    return {
        "vertices": d.vertices,
        "faces": d.faces,
        "holes": len(d.holes),
        "boundary_edges": d.boundary_edges,
        "watertight": d.watertight,
        "components": d.components,
        "volume": d.volume,
        "self_intersections": d.self_intersections,
        "non_manifold_edges": d.non_manifold_edges,
        "non_manifold_vertices": d.non_manifold_vertices,
        "inconsistent_edges": d.inconsistent_edges,
        "spikes": d.spikes,
        "rough_faces": d.rough_faces,
        "median_edge": d.median_edge,
        "print_ready": d.print_ready,
        "hole_kinds": [h.kind for h in d.hole_info],
    }


def _peak_memory_mb() -> float | None:
    try:
        if sys.platform != "win32":
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return usage / 1024.0
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        )
        return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        return None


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
    for name in ("numpy", "trimesh", "pymeshlab"):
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


def run_scenario(scenario: Scenario) -> dict:
    before = core.diagnose(scenario.mesh)
    t0 = time.perf_counter()
    if scenario.params is None:
        core.diagnose(scenario.mesh)
        fixed = scenario.mesh
        report = None
    else:
        fixed, report = core.repair(scenario.mesh, scenario.params)
    seconds = time.perf_counter() - t0
    after = core.diagnose(fixed)
    out = {
        "name": scenario.name,
        "note": scenario.note,
        "params": (
            dataclasses.asdict(scenario.params) if scenario.params is not None else None
        ),
        "removed_faces": scenario.removed_faces,
        "before": _diagnostics(before),
        "after": _diagnostics(after),
        "report": (
            {
                "holes_closed": report.holes_closed,
                "holes_left": report.holes_left,
                "hole_skips": dict(report.hole_skips),
                "steps": list(report.steps),
                "skipped": list(report.skipped),
                "removed_components": report.removed_components,
            }
            if report is not None
            else None
        ),
        "seconds": round(seconds, 3),
        "peak_memory_mb": _peak_memory_mb(),
    }
    if scenario.extra is not None:
        out["extra_before"] = scenario.extra(scenario.mesh)
        out["extra_after"] = scenario.extra(fixed)
    out.update(scenario.extra_fields)
    return out


def _print_table(results: list[dict]) -> None:
    print(
        f"{'scenario':28} {'sec':>7} {'faces':>8} {'holes':>11} "
        f"{'si':>9} {'nm_e':>9} {'print':>6}"
    )
    for r in results:
        b, a = r["before"], r["after"]
        print(
            f"{r['name']:28} {r['seconds']:7.2f} "
            f"{b['faces']:>8} {b['holes']:>5}→{a['holes']:<5} "
            f"{b['self_intersections']:>4}→{a['self_intersections']:<4} "
            f"{b['non_manifold_edges']:>4}→{a['non_manifold_edges']:<4} "
            f"{str(b['print_ready']):>5}→{str(a['print_ready']):<5}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Meshfix repair benchmarks")
    parser.add_argument("--suite", default="synthetic")
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    scenarios = build_scenarios(args.seed)
    if args.scenario:
        wanted = set(args.scenario)
        scenarios = [s for s in scenarios if s.name in wanted]
        missing = wanted - {s.name for s in scenarios}
        if missing:
            parser.error(f"unknown scenario: {', '.join(sorted(missing))}")
    results = []
    for scenario in scenarios:
        print(f"== {scenario.name}: {scenario.note}", flush=True)
        results.append(run_scenario(scenario))
    _print_table(results)
    payload = {
        "suite": args.suite,
        "meta": _meta(args.seed),
        "scenarios": results,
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

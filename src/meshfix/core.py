from __future__ import annotations

import struct
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymeshfix
import pymeshlab as ml
import trimesh
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, Delaunay, cKDTree

from .steps import (
    LoopSnapshot,
    RepairPolicy,
    StepExecutor,
    array_signature,
    geometrically_equal,
    match_snapshots,
    measure_rebuild_deviation,
    point_to_surface,
    section_distance,
    snap_matches,
    snapshot_loop,
    validate_mask,
    validate_mesh,
    validate_policy,
)


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    source: str | None = None
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def copy(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.faces.copy(), self.source)


def _mesh_key(mesh: Mesh) -> tuple:
    return (array_signature(mesh.vertices), array_signature(mesh.faces))


def _cache_get(mesh: Mesh, name: str, key: tuple) -> np.ndarray | None:
    cache = getattr(mesh, "_cache", None)
    if not cache:
        return None
    hit = cache.get(name)
    if hit is not None and hit[0] == key:
        return hit[1]
    return None


def _cache_put(mesh: Mesh, name: str, key: tuple, value: np.ndarray) -> np.ndarray:
    cache = getattr(mesh, "_cache", None)
    if cache is None:
        return value
    if len(cache) >= 32:
        cache.clear()
    cache[name] = (key, value)
    return value


class _Memo:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.data: OrderedDict[tuple, object] = OrderedDict()

    def get(self, key: tuple) -> object | None:
        hit = self.data.get(key)
        if hit is None:
            return None
        self.data.move_to_end(key)
        return hit

    def put(self, key: tuple, value: object) -> object:
        self.data[key] = value
        self.data.move_to_end(key)
        while len(self.data) > self.limit:
            self.data.popitem(last=False)
        return value


_EDGE_CACHE = _Memo(2)
_ADJ_CACHE = _Memo(2)
_NORMAL_CACHE = _Memo(2)
_VFI_CACHE = _Memo(2)


@dataclass
class Diagnostics:
    vertices: int
    faces: int
    boundary_edges: int
    non_manifold_edges: int
    inconsistent_edges: int
    watertight: bool
    components: int
    component_sizes: list[int]
    holes: list[int]
    volume: float
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    hole_diameters: list[float] = field(default_factory=list)
    hole_info: list["HoleInfo"] = field(default_factory=list)
    non_manifold_vertices: int = 0
    self_intersections: int = 0
    spikes: int = 0
    rough_faces: int = 0
    median_edge: float = 0.0
    check_status: dict[str, str] = field(default_factory=dict)
    check_errors: dict[str, str] = field(default_factory=dict)
    volume_reliable: bool = True
    print_ready_reasons: list[str] = field(default_factory=list)

    @property
    def size(self) -> np.ndarray:
        return self.bbox_max - self.bbox_min

    @property
    def print_ready(self) -> bool:
        return (
            self.watertight
            and self.components >= 1
            and self.volume > 0
            and not self.print_ready_reasons
        )


@dataclass
class RepairParams:
    weld_percent: float = 1e-5
    min_component_fraction: float = 0.01
    max_hole_diameter: float = 3.0
    smooth_iterations: int = 10
    decimate_threshold: int = 300_000
    decimate_target: int = 300_000
    keep_components: str = "all"
    weld: bool = True
    remove_fragments: bool = True
    repair_non_manifold: bool = True
    fill_holes: bool = True
    smooth: bool = True
    simplify: bool = True
    policy: RepairPolicy | None = None
    repair_intersections: bool = True


@dataclass
class RepairReport:
    steps: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    before: Diagnostics | None = None
    after: Diagnostics | None = None
    removed_components: int = 0
    large_components: list[int] = field(default_factory=list)
    component_decisions: list[dict] = field(default_factory=list)
    holes_closed: int = 0
    holes_left: int = 0
    hole_skips: dict[str, int] = field(default_factory=dict)
    status: str = "unchanged"
    goal_met: bool = False
    remaining_target_defects: int = 0
    protected_loops_preserved: int = 0
    operations: list[dict] = field(default_factory=list)
    reason: str = ""
    self_intersections_before: int = 0
    self_intersections_after: int = 0
    intersection_approach: str = "none"
    intersection_resolved: bool = False
    intersection_groups: list[dict] = field(default_factory=list)
    intersection_conflicts: list[dict] = field(default_factory=list)
    intersection_rejected: list[str] = field(default_factory=list)


@dataclass
class IntersectionGroup:
    faces: list[int] = field(default_factory=list)
    region: list[int] = field(default_factory=list)
    components: list[int] = field(default_factory=list)
    center: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    diameter: float = 0.0
    bbox_min: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    bbox_max: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])


@dataclass
class SelfIntersectionReport:
    before: int = 0
    after: int = 0
    approach: str = "none"
    resolved: bool = False
    reason: str = ""
    groups: list[dict] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    local: dict = field(default_factory=dict)
    meshfix: dict = field(default_factory=dict)


@dataclass
class ReconstructionAssessment:
    size_before: list[float] = field(default_factory=list)
    size_after: list[float] = field(default_factory=list)
    size_change: list[float] = field(default_factory=list)
    area_before: float = 0.0
    area_after: float = 0.0
    area_change: float = 0.0
    surface_p95: float = 0.0
    surface_max: float = 0.0
    channels_before: int = 0
    channels_blocked: int = 0
    channels: list[dict] = field(default_factory=list)
    acceptable: bool = True
    reasons: list[str] = field(default_factory=list)


def _directed_edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = faces.reshape(-1).astype(np.int64)
    v = np.roll(faces, -1, axis=1).reshape(-1).astype(np.int64)
    return u, v


def _sorted_unique(keys: np.ndarray) -> np.ndarray:
    if len(keys) == 0:
        return keys
    s = np.sort(keys)
    return s[np.r_[True, s[1:] != s[:-1]]]


def _group_keys(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(keys) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    order = np.argsort(keys)
    sk = keys[order]
    first = np.empty(len(sk), dtype=bool)
    first[0] = True
    np.not_equal(sk[1:], sk[:-1], out=first[1:])
    starts = np.flatnonzero(first)
    counts = np.diff(np.r_[starts, len(sk)])
    inverse = np.empty(len(keys), dtype=np.int64)
    inverse[order] = np.cumsum(first) - 1
    return sk[starts], counts, inverse


def _unique_edges(faces: np.ndarray, n_vertices: int):
    u, v = _directed_edges(faces)
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    und = lo * n_vertices + hi
    _, und_counts, und_inv = _group_keys(und)
    dir_key = u * n_vertices + v
    _, dir_counts, dir_inv = _group_keys(dir_key)
    return u, v, und_inv, und_counts, dir_inv, dir_counts


def weld_exact(vertices: np.ndarray, faces: np.ndarray, source: str | None = None) -> Mesh:
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Mesh has no triangles")
    void = vertices.view(np.dtype((np.void, vertices.dtype.itemsize * 3))).ravel()
    _, first, inverse = np.unique(void, return_index=True, return_inverse=True)
    new_vertices = vertices[first]
    new_faces = inverse[faces]
    ok = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    return Mesh(new_vertices, new_faces[ok].astype(np.int32), source)


def weld_distance(vertices: np.ndarray, weld_percent: float) -> float:
    w = _check_limit(weld_percent, "weld_percent")
    v = np.asarray(vertices, dtype=np.float64)
    if len(v) == 0:
        return 0.0
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    return diag * w * 1e-4


def clean_duplicates(mesh: Mesh) -> Mesh:
    v = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        raise ValueError("Mesh has no triangles")
    void = v.view(np.dtype((np.void, v.dtype.itemsize * 3))).ravel()
    _, first, inverse = np.unique(void, return_index=True, return_inverse=True)
    order = np.argsort(first)
    u_to_new = np.empty(len(order), dtype=np.int64)
    u_to_new[order] = np.arange(len(order))
    v1 = v[first[order]]
    f1 = u_to_new[inverse[f]]
    tri = v1[f1]
    area = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    ok = (
        (f1[:, 0] != f1[:, 1])
        & (f1[:, 1] != f1[:, 2])
        & (f1[:, 0] != f1[:, 2])
        & (area > 0.0)
    )
    f1 = f1[ok]
    if len(f1) == 0:
        raise ValueError("Mesh has no triangles")
    keys = np.sort(f1, axis=1)
    _, first_face = np.unique(keys, axis=0, return_index=True)
    keep = np.zeros(len(f1), dtype=bool)
    keep[first_face] = True
    f1 = f1[keep]
    used = np.unique(f1)
    remap = np.full(len(v1), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return Mesh(v1[used].copy(), remap[f1].astype(np.int32), mesh.source)


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(out, faces[:, k], fn)
    length = np.linalg.norm(out, axis=1)
    length[length == 0.0] = 1.0
    return out / length[:, None]


def weld_seams(mesh: Mesh, distance: float) -> Mesh:
    if distance <= 0.0:
        return mesh.copy()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    loops = boundary_loops(f, len(v))
    if len(loops) < 2:
        return mesh.copy()
    owner = np.full(len(v), -1, dtype=np.int64)
    shared = np.zeros(len(v), dtype=bool)
    for i, lp in enumerate(loops):
        for vid in lp:
            if owner[vid] == -1:
                owner[vid] = i
            elif owner[vid] != i:
                shared[vid] = True
    normals = _vertex_normals(v, f)
    usable = []
    for lp in loops:
        idx = np.asarray([x for x in lp if not shared[x]], dtype=np.int64)
        usable.append(idx)
    candidates: list[tuple[float, int, int]] = []
    for i in range(len(usable)):
        a = usable[i]
        if len(a) < 3:
            continue
        pa = v[a]
        na = normals[a]
        edges_a = np.linalg.norm(pa - np.roll(pa, -1, axis=0), axis=1)
        la = float(np.median(edges_a)) if len(edges_a) else 0.0
        if la <= 0.0:
            continue
        for j in range(i + 1, len(usable)):
            b = usable[j]
            if len(b) < 3:
                continue
            pb = v[b]
            nb = normals[b]
            edges_b = np.linalg.norm(pb - np.roll(pb, -1, axis=0), axis=1)
            lb = float(np.median(edges_b)) if len(edges_b) else 0.0
            if lb <= 0.0:
                continue
            d_ab, j_ab = cKDTree(pb).query(pa, k=1)
            _, i_ba = cKDTree(pa).query(pb, k=1)
            pairs: list[tuple[float, int, int]] = []
            for ia in range(len(a)):
                ib = int(j_ab[ia])
                if int(i_ba[ib]) != ia:
                    continue
                if float(d_ab[ia]) > distance:
                    continue
                if float(na[ia] @ nb[ib]) < 0.5:
                    continue
                pairs.append((float(d_ab[ia]), int(a[ia]), int(b[ib])))
            if len(pairs) < 3:
                continue
            if len(pairs) < 0.5 * len(a) or len(pairs) < 0.5 * len(b):
                continue
            gaps = np.array([p[0] for p in pairs], dtype=np.float64)
            if float(np.median(gaps)) > 0.1 * min(la, lb):
                continue
            candidates.extend(pairs)
    if not candidates:
        return mesh.copy()
    candidates.sort(key=lambda item: item[0])
    remap = np.arange(len(v), dtype=np.int64)
    used = np.zeros(len(v), dtype=bool)
    for _, va, vb in candidates:
        if used[va] or used[vb]:
            continue
        remap[vb] = va
        used[va] = True
        used[vb] = True
    f2 = remap[f]
    ok = (
        (f2[:, 0] != f2[:, 1])
        & (f2[:, 1] != f2[:, 2])
        & (f2[:, 0] != f2[:, 2])
    )
    out_v, out_f = _compact(v, f2[ok])
    return Mesh(out_v, out_f.astype(np.int32), mesh.source)


def load_mesh(path: str | Path) -> Mesh:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"File is empty: {path.name}")
    try:
        loaded = trimesh.load(str(path), force="mesh", process=False)
    except Exception as exc:
        raise ValueError(f"Could not read {path.name}: {exc}") from exc
    vertices = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    return weld_exact(vertices, faces, source=str(path))


def save_stl(mesh: Mesh, path: str | Path) -> None:
    path = Path(path)
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int64)
    tri = v[f]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.where(lengths == 0, 1.0, lengths))
    rec = np.zeros(
        len(f),
        dtype=[
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ],
    )
    rec["normal"] = normals
    rec["v0"] = tri[:, 0]
    rec["v1"] = tri[:, 1]
    rec["v2"] = tri[:, 2]
    with open(path, "wb") as fh:
        fh.write(b"meshfix binary STL".ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(f)))
        fh.write(rec.tobytes())


def boundary_loops(faces: np.ndarray, n_vertices: int) -> list[list[int]]:
    u, v, und_inv, und_counts, _, _ = _unique_edges(faces, n_vertices)
    mask = und_counts[und_inv] == 1
    adjacency: dict[int, list[int]] = defaultdict(list)
    for a, b in zip(u[mask].tolist(), v[mask].tolist()):
        adjacency[a].append(b)
        adjacency[b].append(a)
    used: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    for start in sorted(adjacency):
        for nxt in adjacency[start]:
            key = (start, nxt) if start < nxt else (nxt, start)
            if key in used:
                continue
            used.add(key)
            loop = [start]
            prev, cur = start, nxt
            while cur != start:
                loop.append(cur)
                candidates = [
                    x
                    for x in adjacency[cur]
                    if ((cur, x) if cur < x else (x, cur)) not in used
                ]
                if not candidates:
                    break
                prev, cur = cur, candidates[0]
                used.add((prev, cur) if prev < cur else (cur, prev))
            if cur == start:
                loops.append(loop)
    loops.sort(key=len, reverse=True)
    return loops


def loop_diameter(vertices: np.ndarray, loop: list[int] | np.ndarray) -> float:
    """Diameter of a circle with the same area as the loop projected on its plane."""
    pts = vertices[np.asarray(loop, dtype=np.int64)]
    if len(pts) < 3:
        return 0.0
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    p2 = np.column_stack([(pts - c) @ vt[0], (pts - c) @ vt[1]])
    area = 0.5 * abs(
        float(
            np.sum(
                p2[:, 0] * np.roll(p2[:, 1], -1)
                - np.roll(p2[:, 0], -1) * p2[:, 1]
            )
        )
    )
    return float(2.0 * np.sqrt(area / np.pi))


@dataclass
class HoleInfo:
    diameter: float
    edges: int
    circularity: float
    planarity: float
    tube: float
    kind: str
    reason: str
    ambiguous: bool = False
    decision: str = "fill"
    decision_reason: str = ""
    valid: bool = True
    measured: bool = True
    convexity: float = 1.0
    ellipse: float = 0.0
    wall_continuation: float = 0.0
    edge_ratio: float = 0.0
    loop: tuple[int, ...] = ()
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)


def _boundary_degrees(faces: np.ndarray, n_vertices: int) -> dict[int, int]:
    keys, _ = _edge_neighbors(faces, n_vertices)
    if not len(keys):
        return {}
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    counts = np.diff(np.r_[starts, len(keys)])
    open_keys = keys[starts[counts == 1]]
    if not len(open_keys):
        return {}
    ends = np.concatenate([open_keys // n_vertices, open_keys % n_vertices])
    deg = np.bincount(ends, minlength=n_vertices)
    ids = np.flatnonzero(deg)
    return {int(i): int(deg[i]) for i in ids}


def _vertex_face_index(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    key = array_signature(faces)
    hit = _VFI_CACHE.get(key)
    if hit is not None:
        flat, owners = hit
        return flat.copy(), owners.copy()
    flat = faces.reshape(-1).astype(np.int64)
    owners = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    order = np.argsort(flat)
    flat, owners = flat[order], owners[order]
    _VFI_CACHE.put(key, (flat, owners))
    return flat.copy(), owners.copy()


def _faces_touching(
    sorted_verts: np.ndarray, sorted_faces: np.ndarray, verts: np.ndarray
) -> np.ndarray:
    if len(verts) == 0:
        return np.zeros(0, dtype=np.int64)
    lo = np.searchsorted(sorted_verts, verts, side="left")
    hi = np.searchsorted(sorted_verts, verts, side="right")
    parts = [sorted_faces[a:b] for a, b in zip(lo.tolist(), hi.tolist()) if b > a]
    if not parts:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.concatenate(parts))


def _ring_wall_continuation(
    v: np.ndarray,
    pts: np.ndarray,
    ring1: np.ndarray,
    ring2: np.ndarray,
    local_edge: float,
) -> float:
    if len(ring1) == 0 or local_edge <= 0:
        return 0.0
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    e1, e2, axis = vt[0], vt[1], vt[2]
    rim2 = np.column_stack([(pts - center) @ e1, (pts - center) @ e2])
    if len(rim2) > 512:
        step = int(np.ceil(len(rim2) / 512))
        rim2 = rim2[::step]
    ring = np.concatenate([ring1, ring2]) if len(ring2) else ring1
    if len(ring) > 512:
        ring = ring[:: int(np.ceil(len(ring) / 512))]
    q = v[ring] - center
    q2 = np.column_stack([q @ e1, q @ e2])
    a = rim2
    ab = np.roll(rim2, -1, axis=0) - a
    denom = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)
    dist = np.empty(len(q2), dtype=np.float64)
    for start in range(0, len(q2), 128):
        block = q2[start : start + 128]
        diff = block[:, None, :] - a[None, :, :]
        t = np.clip(np.einsum("kij,ij->ki", diff, ab) / denom[None, :], 0.0, 1.0)
        closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d = np.linalg.norm(block[:, None, :] - closest, axis=2)
        dist[start : start + len(block)] = d.min(axis=1)
    inplane = float(np.median(dist)) / local_edge
    axial = float(np.median(np.abs(q @ axis))) / local_edge
    return float(np.clip(1.0 - inplane / 0.25, 0.0, 1.0) * np.clip(axial / 0.5, 0.0, 1.0))


def _rim_shape(p2: np.ndarray) -> tuple[float, float, float]:
    if len(p2) < 3:
        return 0.0, 1.0, 1.0
    area = 0.5 * abs(
        float(
            np.sum(
                p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1]
            )
        )
    )
    r = np.linalg.norm(p2, axis=1)
    mean_r = float(r.mean())
    if mean_r <= 0:
        return area, 1.0, 0.0
    u = p2[:, 0] - p2[:, 0].mean()
    v = p2[:, 1] - p2[:, 1].mean()
    a = float(np.sqrt(2.0 * np.mean(u * u)))
    b = float(np.sqrt(2.0 * np.mean(v * v)))
    if a <= 1e-12 or b <= 1e-12:
        ellipse = 1.0
    else:
        rho = np.sqrt((u / a) ** 2 + (v / b) ** 2)
        ellipse = float(np.std(rho) / max(float(np.mean(rho)), 1e-12))
    convexity = 1.0
    if area > 0 and len(p2) >= 3:
        try:
            from scipy.spatial import ConvexHull

            hull = ConvexHull(p2)
            hull_area = float(hull.volume)
            if hull_area > 0:
                convexity = float(min(1.0, area / hull_area))
        except Exception:
            convexity = 0.0
    return area, convexity, ellipse


def _classify_one(
    v: np.ndarray,
    f: np.ndarray,
    n: int,
    loop: list[int],
    index: int,
    edge_faces: dict[int, int],
    normals: np.ndarray,
    deg: dict[int, int],
    sorted_verts: np.ndarray,
    sorted_faces: np.ndarray,
    max_diameter: float | None,
    protected: set[int],
) -> HoleInfo:
    loop_t = tuple(int(x) for x in loop)
    m = len(loop_t)
    if m < 3:
        return HoleInfo(
            0.0, m, 0.0, 1.0, 1.0, "defect", "too few edges", True,
            "review", "invalid_boundary", False, False, 0.0, 1.0, 0.0, 0.0, loop_t,
        )
    pts = v[np.asarray(loop_t, dtype=np.int64)]
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    normal = vt[2]
    p2 = np.column_stack([(pts - center) @ vt[0], (pts - center) @ vt[1]])
    area, convexity, ellipse = _rim_shape(p2)
    e2 = np.roll(p2, -1, axis=0) - p2
    perimeter = float(np.sum(np.linalg.norm(e2, axis=1)))
    circularity = (
        float(4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0
    )
    diameter = float(2.0 * np.sqrt(max(area, 0.0) / np.pi))
    planarity = float(np.abs((pts - center) @ normal).max() / max(diameter, 1e-9))
    dots = []
    adj_faces: list[int] = []
    for i in range(m):
        a = loop_t[i]
        b = loop_t[(i + 1) % m]
        face = edge_faces.get(min(a, b) * n + max(a, b))
        if face is not None:
            dots.append(abs(float(normals[face] @ normal)))
            adj_faces.append(face)
    tube = float(np.mean(dots)) if dots else 1.0
    loop_set = np.asarray(sorted(set(loop_t)), dtype=np.int64)
    shared = len(set(loop_t)) != m or any(deg.get(x, 0) != 2 for x in loop_t)
    self_int = _polygon_self_intersects(p2) if not shared else False
    local_edge = 0.0
    wall = 0.0
    edge_ratio = 0.0
    if adj_faces:
        tri = f[np.unique(np.asarray(adj_faces, dtype=np.int64))]
        tp = v[tri]
        lens = np.concatenate(
            [
                np.linalg.norm(tp[:, 0] - tp[:, 1], axis=1),
                np.linalg.norm(tp[:, 1] - tp[:, 2], axis=1),
                np.linalg.norm(tp[:, 2] - tp[:, 0], axis=1),
            ]
        )
        lens = lens[lens > 0]
        if len(lens):
            local_edge = float(np.median(lens))
            ring1 = np.setdiff1d(np.unique(tri), loop_set)
            faces2 = _faces_touching(sorted_verts, sorted_faces, ring1)
            ring2 = (
                np.setdiff1d(np.unique(f[faces2]), np.concatenate([loop_set, ring1]))
                if len(faces2)
                else np.zeros(0, dtype=np.int64)
            )
            wall = _ring_wall_continuation(v, pts, ring1, ring2, local_edge)
        loop_edges = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
        if local_edge > 0 and len(loop_edges):
            edge_ratio = float(np.median(loop_edges)) / local_edge
    measured = area > 1e-12 and diameter > 1e-9
    valid = measured and not shared and not self_int
    info = HoleInfo(
        diameter=diameter,
        edges=m,
        circularity=circularity,
        planarity=planarity,
        tube=tube,
        kind="defect",
        reason="",
        ambiguous=True,
        decision="review",
        decision_reason="invalid_boundary",
        valid=valid,
        measured=measured,
        convexity=convexity,
        ellipse=ellipse,
        wall_continuation=wall,
        edge_ratio=edge_ratio,
        loop=loop_t,
        center=tuple(float(x) for x in center),
        axis=tuple(float(x) for x in normal),
    )
    if not measured:
        info.reason = "zero-area rim: no reliable measurement"
        return info
    if not valid:
        info.reason = (
            "shared boundary vertices" if shared else "self-intersecting rim"
        )
        return info
    planar = planarity <= 0.08
    smooth = convexity >= 0.90 and ellipse <= 0.20 and circularity >= 0.55
    clean_rim = planar and smooth
    opening_confident = clean_rim and wall >= 0.5 and tube <= 0.35
    defect_confident = tube >= 0.60
    if index in protected:
        info.kind = "opening" if opening_confident else info.kind
        info.ambiguous = False
        info.decision = "preserve"
        info.decision_reason = "protected"
        info.reason = "explicitly protected boundary"
        return info
    if opening_confident:
        info.kind = "opening"
        info.reason = "smooth rim with the wall continuing along the rim axis"
        info.ambiguous = False
        info.decision = "preserve"
        info.decision_reason = "opening"
        return info
    if defect_confident:
        info.kind = "defect"
        info.ambiguous = False
        if clean_rim:
            info.reason = "planar hole in the wall, not a pipe end"
        elif not planar:
            info.reason = "non-planar ragged rim in the wall"
        else:
            info.reason = "irregular rim in the wall"
        if max_diameter is not None and diameter > max_diameter:
            info.decision = "review"
            info.decision_reason = "size_limit"
        else:
            info.decision = "fill"
            info.decision_reason = "defect"
        return info
    info.kind = "defect"
    info.ambiguous = True
    info.reason = "rim and wall do not clearly say opening or defect"
    info.decision = "review"
    info.decision_reason = "ambiguous"
    return info


def classify_holes(
    vertices: np.ndarray,
    faces: np.ndarray,
    loops: list[list[int]] | None = None,
    max_diameter: float | None = None,
    protected: set[int] | list[int] | None = None,
) -> list[HoleInfo]:
    """Tell real openings (pipe/duct ends) from ragged scan defects."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n = len(v)
    if len(f) == 0 or n == 0:
        return []
    if loops is None:
        loops = boundary_loops(f, n)
    if not loops:
        return []
    u, vv = _directed_edges(f)
    keys = np.minimum(u, vv) * n + np.maximum(u, vv)
    uniq, counts = np.unique(keys, return_counts=True)
    bkeys = uniq[counts == 1]
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lens = np.linalg.norm(cross, axis=1, keepdims=True)
    normals = np.divide(cross, np.where(lens > 0, lens, 1.0))
    edge_faces: dict[int, int] = {}
    if len(bkeys):
        face_edges = np.empty((len(f), 3), dtype=np.int64)
        for j, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
            x = f[:, a]
            y = f[:, b]
            face_edges[:, j] = np.minimum(x, y) * n + np.maximum(x, y)
        flat = face_edges.ravel()
        pos = np.clip(np.searchsorted(bkeys, flat), 0, len(bkeys) - 1)
        hit = bkeys[pos] == flat
        if hit.any():
            owners = np.repeat(np.arange(len(f)), 3)[hit]
            edge_faces = dict(zip(flat[hit].tolist(), owners.tolist()))
    deg = _boundary_degrees(f, n)
    sorted_verts, sorted_faces = _vertex_face_index(f)
    prot = set(int(x) for x in (protected or ()))
    return [
        _classify_one(
            v, f, n, loop, i, edge_faces, normals, deg,
            sorted_verts, sorted_faces, max_diameter, prot,
        )
        for i, loop in enumerate(loops)
    ]


def components(faces: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    u, v = _directed_edges(faces)
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    graph = coo_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(n_vertices, n_vertices),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    face_labels = labels[faces[:, 0]]
    uniq, sizes, inverse = _group_keys(face_labels)
    order = np.argsort(sizes)[::-1]
    remap = np.empty(len(uniq), dtype=np.int64)
    remap[order] = np.arange(len(uniq))
    return remap[inverse], sizes[order].astype(np.int64)


def _vertex_neighbor_stats(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    n = len(vertices)
    keys, _ = _edge_neighbors(faces, n)
    if not len(keys):
        return None
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    uniq = keys[starts]
    a = uniq // n
    b = uniq % n
    counts = (np.bincount(a, minlength=n) + np.bincount(b, minlength=n)).astype(
        np.float64
    )
    sums = np.empty((n, 3), dtype=np.float64)
    for axis in range(3):
        sums[:, axis] = np.bincount(
            a, weights=vertices[b, axis], minlength=n
        ) + np.bincount(b, weights=vertices[a, axis], minlength=n)
    lengths = np.linalg.norm(vertices[a] - vertices[b], axis=1)
    lsum = np.bincount(a, weights=lengths, minlength=n) + np.bincount(
        b, weights=lengths, minlength=n
    )
    return counts, sums, lsum


def spike_vertex_mask(mesh: Mesh, factor: float = 1.5) -> np.ndarray:
    """Vertices far from the average of their edge neighbours (needles, flyers)."""
    key = (_mesh_key(mesh), float(factor))
    hit = _cache_get(mesh, "spike_mask", key)
    if hit is not None:
        return hit.copy()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    stats = _vertex_neighbor_stats(v, f)
    if stats is None:
        return np.zeros(len(v), dtype=bool)
    counts, sums, lsum = stats
    valid = counts > 0
    mean = np.zeros_like(v)
    mean[valid] = sums[valid] / counts[valid, None]
    lmean = np.zeros(len(v))
    lmean[valid] = lsum[valid] / counts[valid]
    dev = np.linalg.norm(v - mean, axis=1)
    keys, _ = _edge_neighbors(f, len(v))
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    uniq = keys[starts]
    a = uniq // max(len(v), 1)
    b = uniq % max(len(v), 1)
    global_med = float(np.median(np.linalg.norm(v[a] - v[b], axis=1))) if len(a) else 0.0
    scale = np.maximum(0.6 * lmean, global_med)
    score = np.divide(dev, scale, out=np.zeros_like(dev), where=scale > 1e-12)
    mask = valid & (scale > 1e-12) & (score > max(1.0, float(factor)))
    return _cache_put(mesh, "spike_mask", key, mask).copy()


def spike_face_mask(mesh: Mesh, factor: float = 1.5) -> np.ndarray:
    f = np.asarray(mesh.faces, dtype=np.int64)
    spikes = spike_vertex_mask(mesh, factor)
    if not spikes.any():
        return np.zeros(len(f), dtype=bool)
    return np.isin(f, np.flatnonzero(spikes)).any(axis=1)


def rough_face_mask(mesh: Mesh, angle_deg: float = 15.0) -> np.ndarray:
    """Noisy faces: high local normal variation, excluding clean sharp creases."""
    key = (_mesh_key(mesh), float(angle_deg))
    hit = _cache_get(mesh, "rough_mask", key)
    if hit is not None:
        return hit.copy()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return np.zeros(0, dtype=bool)
    unit, _ = _face_normals(v, f)
    fa, fb = _face_adjacency(f, len(v))
    if not len(fa):
        return np.zeros(len(f), dtype=bool)
    dots = np.clip(np.einsum("ij,ij->i", unit[fa], unit[fb]), -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))
    variation = _face_variation(len(f), fa, fb, angles)
    mask = variation > float(angle_deg)
    flat = planar_face_mask(mesh)
    out = mask & ~flat
    return _cache_put(mesh, "rough_mask", key, out).copy()


class HealthCheckError(RuntimeError):
    pass


@dataclass
class HealthResult:
    self_intersections: int = 0
    non_manifold_vertices: int = 0
    status: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def _measure_ms(mesh: Mesh) -> ml.MeshSet:
    key = _mesh_key(mesh)
    hit = _cache_get(mesh, "measure_ms", key)
    if hit is not None:
        return hit
    return _cache_put(mesh, "measure_ms", key, _to_ms(mesh))


def _measure_non_manifold_vertices(mesh: Mesh) -> int:
    ms = _measure_ms(mesh)
    ms.compute_selection_by_non_manifold_per_vertex()
    return int(
        np.asarray(ms.current_mesh().vertex_selection_array(), dtype=bool).sum()
    )


def _measure_self_intersections(mesh: Mesh) -> int:
    return int(_si_mask(mesh).sum())


def _si_mask(mesh: Mesh) -> np.ndarray:
    key = _mesh_key(mesh)
    hit = _cache_get(mesh, "si_mask", key)
    if hit is not None:
        return hit
    ms = _measure_ms(mesh)
    ms.compute_selection_by_self_intersections_per_face()
    mask = np.asarray(ms.current_mesh().face_selection_array(), dtype=bool)
    mask = _refine_self_intersection_mask(mesh, mask)
    return _cache_put(mesh, "si_mask", key, mask)


def _coplanar_overlap(a: np.ndarray, b: np.ndarray, normal: np.ndarray, eps: float) -> bool:
    drop = int(np.argmax(np.abs(normal)))
    keep = [i for i in range(3) if i != drop]
    p = a[:, keep]
    q = b[:, keep]
    eps2 = eps * max(float(np.linalg.norm(p.max(axis=0) - p.min(axis=0))), eps)

    def cross2(o: np.ndarray, u: np.ndarray, w: np.ndarray) -> float:
        return float((u[0] - o[0]) * (w[1] - o[1]) - (u[1] - o[1]) * (w[0] - o[0]))

    for i in range(3):
        p1, p2 = p[i], p[(i + 1) % 3]
        for j in range(3):
            q1, q2 = q[j], q[(j + 1) % 3]
            o1 = cross2(p1, p2, q1)
            o2 = cross2(p1, p2, q2)
            o3 = cross2(q1, q2, p1)
            o4 = cross2(q1, q2, p2)
            if o1 * o2 < 0 and o3 * o4 < 0 and abs(o1) > eps2 and abs(o2) > eps2:
                return True
    for tri, other in ((p, q), (q, p)):
        area = cross2(other[0], other[1], other[2])
        if abs(area) <= eps2:
            continue
        sign = 1.0 if area > 0 else -1.0
        for point in tri:
            c1 = cross2(other[0], other[1], point) * sign
            c2 = cross2(other[1], other[2], point) * sign
            c3 = cross2(other[2], other[0], point) * sign
            if c1 > eps2 and c2 > eps2 and c3 > eps2:
                return True
    return False


def _plane_section(points: np.ndarray, dist: np.ndarray, eps: float) -> list[np.ndarray]:
    hits: list[np.ndarray] = []
    for i in range(3):
        j = (i + 1) % 3
        di, dj = float(dist[i]), float(dist[j])
        if abs(di) <= eps:
            hits.append(points[i])
        if (di > eps and dj < -eps) or (di < -eps and dj > eps):
            t = di / (di - dj)
            hits.append(points[i] + (points[j] - points[i]) * t)
    return hits


def _tri_tri_intersect(
    a: np.ndarray, b: np.ndarray, eps: float, shared: int = 0
) -> bool:
    n1 = np.cross(a[1] - a[0], a[2] - a[0])
    n2 = np.cross(b[1] - b[0], b[2] - b[0])
    len1 = float(np.linalg.norm(n1))
    len2 = float(np.linalg.norm(n2))
    if len1 <= eps * eps or len2 <= eps * eps:
        return False
    n1 = n1 / len1
    n2 = n2 / len2
    sb = (b - a[0]) @ n1
    sa = (a - b[0]) @ n2
    if (sb > eps).all() or (sb < -eps).all():
        return False
    if (sa > eps).all() or (sa < -eps).all():
        return False
    if (np.abs(sb) <= eps).all() and (np.abs(sa) <= eps).all():
        return _coplanar_overlap(a, b, n1, eps)
    if shared >= 2:
        return False
    direction = np.cross(n1, n2)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        return _coplanar_overlap(a, b, n1, eps)
    direction = direction / norm
    ca = _plane_section(a, sa, eps)
    cb = _plane_section(b, sb, eps)
    if len(ca) < 2 or len(cb) < 2:
        return False
    pa = [float(p @ direction) for p in ca]
    pb = [float(p @ direction) for p in cb]
    lo = max(min(pa), min(pb))
    hi = min(max(pa), max(pb))
    return hi - lo > eps


def _refine_self_intersection_mask(mesh: Mesh, mask: np.ndarray) -> np.ndarray:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    raw = np.asarray(mask, dtype=bool)
    out = np.zeros(len(faces), dtype=bool)
    selected = np.flatnonzero(raw)
    if len(selected) < 2:
        return out
    v = np.asarray(mesh.vertices, dtype=np.float64)
    tri = v[faces[selected]]
    lo = tri.min(axis=1)
    hi = tri.max(axis=1)
    scale = float(np.max(np.abs(v))) if len(v) else 1.0
    eps = 1e-9 * max(scale, 1.0)
    k = len(selected)
    hit = np.zeros(k, dtype=bool)
    block = 256
    cols = np.arange(k)[None, :]
    for start in range(0, k, block):
        stop = min(start + block, k)
        overlap = np.all(
            (lo[start:stop, None, :] <= hi[None, :, :] + eps)
            & (hi[start:stop, None, :] >= lo[None, :, :] - eps),
            axis=2,
        )
        rows = np.arange(start, stop)[:, None]
        ii, jj = np.nonzero(overlap & (cols > rows))
        for i, j in zip(ii, jj):
            i = start + int(i)
            j = int(j)
            if hit[i] and hit[j]:
                continue
            shared = int(np.intersect1d(faces[selected[i]], faces[selected[j]]).size)
            if shared >= 3:
                hit[i] = True
                hit[j] = True
                continue
            if _tri_tri_intersect(tri[i], tri[j], eps, shared):
                hit[i] = True
                hit[j] = True
    out[selected[hit]] = True
    return out


def _pymeshlab_health(mesh: Mesh) -> HealthResult:
    result = HealthResult()
    checks = (
        ("non_manifold_vertices", "non_manifold_vertices", _measure_non_manifold_vertices),
        ("self_intersections", "self_intersections", _measure_self_intersections),
    )
    for name, attr, measure in checks:
        try:
            setattr(result, attr, int(measure(mesh)))
            result.status[name] = "ok"
        except (
            ImportError,
            ModuleNotFoundError,
            AttributeError,
            NotImplementedError,
        ) as exc:
            result.status[name] = "unavailable"
            result.errors[name] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            result.status[name] = "failed"
            result.errors[name] = f"{type(exc).__name__}: {exc}"
    return result


def self_intersection_mask(mesh: Mesh) -> np.ndarray:
    try:
        mask = _si_mask(mesh)
    except Exception as exc:
        raise HealthCheckError(f"self-intersection check failed: {exc}") from exc
    return mask.copy()


def non_manifold_vertex_mask(mesh: Mesh) -> np.ndarray:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    try:
        ms = _to_ms(mesh)
        ms.compute_selection_by_non_manifold_per_vertex()
        return np.asarray(ms.current_mesh().vertex_selection_array(), dtype=bool)
    except Exception as exc:
        raise HealthCheckError(f"non-manifold vertex check failed: {exc}") from exc


def non_manifold_face_mask(mesh: Mesh) -> np.ndarray:
    """Faces on non-manifold edges or touching non-manifold vertices."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    n = len(v)
    mask = np.zeros(len(f), dtype=bool)
    keys, fids = _edge_neighbors(f, n)
    if len(keys):
        starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        counts = np.diff(np.r_[starts, len(keys)])
        for s, c in zip(starts[counts > 2], counts[counts > 2]):
            mask[fids[s : s + c]] = True
    nmv = non_manifold_vertex_mask(mesh)
    if nmv.any():
        mask |= np.isin(f, np.flatnonzero(nmv)).any(axis=1)
    return mask


def boundary_face_mask(mesh: Mesh) -> np.ndarray:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    mask = np.zeros(len(f), dtype=bool)
    keys, fids = _edge_neighbors(f, len(v))
    if not len(keys):
        return mask
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    counts = np.diff(np.r_[starts, len(keys)])
    for s, c in zip(starts[counts == 1], counts[counts == 1]):
        mask[fids[s : s + c]] = True
    return mask


def sharp_face_mask(mesh: Mesh, angle_deg: float = 35.0) -> np.ndarray:
    """Faces touching a sharp crease (dihedral angle above angle_deg)."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    mask = np.zeros(len(f), dtype=bool)
    if len(f) == 0:
        return mask
    unit, _ = _face_normals(v, f)
    fa, fb = _face_adjacency(f, len(v))
    if not len(fa):
        return mask
    dots = np.clip(np.einsum("ij,ij->i", unit[fa], unit[fb]), -1.0, 1.0)
    sharp = np.degrees(np.arccos(dots)) > float(angle_deg)
    mask[fa[sharp]] = True
    mask[fb[sharp]] = True
    return mask


def planar_face_mask(
    mesh: Mesh,
    angle_deg: float = 8.0,
    largest: bool = False,
    min_area_fraction: float = 0.003,
) -> np.ndarray:
    """Connected nearly-flat patches: normal spread <= angle and low deviation."""
    key = (
        _mesh_key(mesh),
        float(angle_deg),
        bool(largest),
        float(min_area_fraction),
    )
    hit = _cache_get(mesh, "planar_mask", key)
    if hit is not None:
        return hit.copy()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    m = len(f)
    result = np.zeros(m, dtype=bool)
    if m == 0:
        return result
    unit, area = _face_normals(v, f)
    fa, fb = _face_adjacency(f, len(v))
    if not len(fa):
        return result
    dots = np.einsum("ij,ij->i", unit[fa], unit[fb])
    keep = dots >= np.cos(np.radians(max(0.5, float(angle_deg))))
    if not keep.any():
        return result
    graph = coo_matrix(
        (np.ones(int(keep.sum()), dtype=np.int8), (fa[keep], fb[keep])),
        shape=(m, m),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    total_area = float(area.sum())
    min_area = max(float(min_area_fraction) * total_area, 1e-12)
    patch_area = np.bincount(labels, weights=area)
    patch_count = np.bincount(labels)
    candidates = np.flatnonzero((patch_count >= 2) & (patch_area >= min_area))
    patches: list[tuple[float, np.ndarray]] = []
    if len(candidates):
        order = np.argsort(labels, kind="stable")
        sorted_labels = labels[order]
        starts = np.flatnonzero(np.r_[True, sorted_labels[1:] != sorted_labels[:-1]])
        label_pos = np.full(len(patch_count), -1, dtype=np.int64)
        label_pos[sorted_labels[starts]] = starts
        for lab in candidates.tolist():
            c = int(patch_count[lab])
            ids = order[label_pos[lab] : label_pos[lab] + c]
            patch_area_i = float(patch_area[lab])
            if c * 3 > len(v):
                pts = v[np.flatnonzero(np.bincount(f[ids].ravel(), minlength=len(v)))]
            else:
                pts = v[np.unique(f[ids])]
            if len(pts) < 3:
                continue
            ctr = pts.mean(axis=0)
            centered = pts - ctr
            cov = centered.T @ centered
            _, vecs = np.linalg.eigh(cov)
            nrm = vecs[:, 0]
            dev = np.abs(centered @ nrm)
            patch_diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
            if float(dev.max()) <= 0.004 * max(patch_diag, 1e-9):
                result[ids] = True
                patches.append((patch_area_i, ids))
    if largest and patches:
        best = max(patches, key=lambda item: item[0])[1]
        out = np.zeros(m, dtype=bool)
        out[best] = True
        return _cache_put(mesh, "planar_mask", key, out).copy()
    return _cache_put(mesh, "planar_mask", key, result).copy()


def facing_mask(mesh: Mesh, direction, angle_deg: float = 45.0) -> np.ndarray:
    """Faces whose normal points along `direction` within angle_deg."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    d = np.asarray(direction, dtype=np.float64)
    length = float(np.linalg.norm(d))
    if length < 1e-12 or len(f) == 0:
        return np.zeros(len(f), dtype=bool)
    d = d / length
    unit, _ = _face_normals(v, f)
    return (unit @ d) >= np.cos(np.radians(max(1.0, float(angle_deg))))


def _hull_equations(vertices: np.ndarray) -> np.ndarray | None:
    n = len(vertices)
    if n < 4:
        return None
    try:
        if n <= 6000:
            sample = vertices
        else:
            dirs = []
            for axis in range(3):
                for sign in (-1.0, 1.0):
                    d = np.zeros(3)
                    d[axis] = sign
                    dirs.append(d)
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        d = np.array([sx, sy, sz], dtype=np.float64)
                        dirs.append(d / np.linalg.norm(d))
            k = np.arange(128, dtype=np.float64) + 0.5
            phi = np.arccos(1.0 - 2.0 * k / 128.0)
            theta = np.pi * (1.0 + 5.0**0.5) * k
            fib = np.column_stack(
                [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
            )
            dirs.extend(list(fib))
            idx = [int(np.argmax(vertices @ d)) for d in dirs]
            idx.extend(np.linspace(0, n - 1, min(n, 1500), dtype=np.int64).tolist())
            sample = vertices[np.unique(np.asarray(idx, dtype=np.int64))]
        hull = ConvexHull(sample)
        return np.asarray(hull.equations, dtype=np.float64)
    except Exception:
        return None


def outer_inner_face_masks(
    mesh: Mesh, depth_mm: float | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Split faces into the outer surface and recessed/inner faces.

    Depth is the distance of the face centroid inside the convex hull of the
    model. Faces deeper than the threshold are treated as inner/recessed.
    """
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    m = len(f)
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool), 0.0
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    tol = float(depth_mm) if depth_mm and depth_mm > 0 else max(0.2, 0.01 * diag)
    eq = _hull_equations(v)
    depth = np.zeros(m, dtype=np.float64)
    if eq is not None and len(eq):
        centers = v[f].mean(axis=1)
        nrm = eq[:, :3]
        off = eq[:, 3]
        chunk = 1500
        for s in range(0, m, chunk):
            c = centers[s : s + chunk]
            slack = -(nrm @ c.T + off[:, None])
            depth[s : s + chunk] = np.maximum(slack.min(axis=0), 0.0)
    inner = depth > tol
    return ~inner, inner, tol


def shell_face_mask(mesh: Mesh, which: str = "largest", index: int = 1) -> np.ndarray:
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return np.zeros(0, dtype=bool)
    comp, sizes = components(f, len(mesh.vertices))
    mode = str(which).lower()
    if mode == "largest":
        return comp == 0
    if mode == "smallest":
        return comp == int(len(sizes)) - 1
    if mode in ("others", "other", "rest"):
        return comp != 0
    idx = int(index) - 1
    if 0 <= idx < len(sizes):
        return comp == idx
    return np.zeros(len(f), dtype=bool)


def grow_face_mask(mesh: Mesh, mask: np.ndarray, rings: int = 1) -> np.ndarray:
    f = np.asarray(mesh.faces, dtype=np.int64)
    m = np.asarray(mask, dtype=bool).copy()
    if not m.any():
        return m
    fa, fb = _face_adjacency(f, len(mesh.vertices))
    for _ in range(max(1, int(rings))):
        add = np.zeros_like(m)
        sel_a = m[fa] & ~m[fb]
        sel_b = m[fb] & ~m[fa]
        add[fb[sel_a]] = True
        add[fa[sel_b]] = True
        if not add.any():
            break
        m |= add
    return m


def shrink_face_mask(mesh: Mesh, mask: np.ndarray, rings: int = 1) -> np.ndarray:
    m = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(1, int(rings))):
        grown = grow_face_mask(mesh, ~m, 1)
        new = m & ~grown
        if int(new.sum()) == int(m.sum()):
            break
        m = new
    return m


def _real_loops(loops: list[list[int]], faces: np.ndarray, n_vertices: int) -> list[list[int]]:
    kept = [lp for lp in loops if len(lp) >= 3]
    tri_loops = [lp for lp in kept if len(lp) == 3]
    if not tri_loops or len(faces) == 0:
        return kept
    s = np.sort(faces, axis=1).astype(np.int64)
    keys = np.sort((s[:, 0] * n_vertices + s[:, 1]) * n_vertices + s[:, 2])
    bad: set[int] = set()
    for lp in tri_loops:
        a, b, c = sorted(int(x) for x in lp)
        if a == b or b == c:
            bad.add(id(lp))
            continue
        k = (a * n_vertices + b) * n_vertices + c
        pos = int(np.searchsorted(keys, k))
        if pos < len(keys) and keys[pos] == k:
            bad.add(id(lp))
    return [lp for lp in kept if id(lp) not in bad]


def real_loops(faces: np.ndarray, n_vertices: int) -> list[list[int]]:
    return _real_loops(boundary_loops(faces, n_vertices), faces, n_vertices)


def _signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    if len(faces) == 0:
        return 0.0
    return float(
        np.einsum(
            "ij,ij->i",
            vertices[faces[:, 0]],
            np.cross(vertices[faces[:, 1]], vertices[faces[:, 2]]),
        ).sum()
        / 6.0
    )


def _degenerate_face_count(vertices: np.ndarray, faces: np.ndarray) -> int:
    if len(faces) == 0:
        return 0
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    repeated = (
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 0] == faces[:, 2])
    )
    finite = np.isfinite(vertices)
    scale = float(np.max(np.abs(vertices[finite]))) if finite.any() else 0.0
    tol = max(scale, 1.0) ** 2 * 1e-14
    return int((repeated | (area2 <= tol)).sum())


def _duplicate_face_count(faces: np.ndarray) -> int:
    if len(faces) == 0:
        return 0
    keys = np.sort(faces, axis=1).astype(np.int64)
    n = int(keys.max()) + 1
    if n <= (1 << 20):
        flat = (keys[:, 0] * n + keys[:, 1]) * n + keys[:, 2]
        flat.sort()
        return int(np.count_nonzero(flat[1:] == flat[:-1]))
    view = np.ascontiguousarray(keys).view(np.dtype((np.void, keys.dtype.itemsize * 3))).ravel()
    return int(len(keys) - len(np.unique(view)))


def _component_closed(faces: np.ndarray, n_vertices: int) -> bool:
    if len(faces) == 0:
        return False
    a = faces.reshape(-1)
    b = faces[:, [1, 2, 0]].reshape(-1)
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    _, und = _group_keys(lo * n_vertices + hi)[:2]
    if not np.all(und == 2):
        return False
    _, directed = _group_keys(a * n_vertices + b)[:2]
    return bool(np.all(directed == 1))


def _point_in_shell(
    point: np.ndarray, vertices: np.ndarray, faces: np.ndarray
) -> bool | None:
    try:
        shell = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        if not shell.is_watertight:
            return None
        inside = shell.contains(np.asarray(point, dtype=np.float64).reshape(1, 3))
        return bool(inside[0])
    except Exception:
        return None


def _shell_layout(
    vertices: np.ndarray,
    faces: np.ndarray,
    comp: np.ndarray,
    count: int,
) -> tuple[list[int], list[bool], bool]:
    depths = [0] * count
    face_sets = [faces[comp == cid] for cid in range(count)]
    closed = [_component_closed(fc, len(vertices)) for fc in face_sets]
    known = True
    for i in range(count):
        if not closed[i]:
            known = False
            continue
        probe = vertices[face_sets[i][0, 0]]
        for j in range(count):
            if i == j or not closed[j]:
                continue
            inside = _point_in_shell(probe, vertices, face_sets[j])
            if inside is None:
                known = False
            elif inside:
                depths[i] += 1
    return depths, closed, known


def diagnose(mesh: Mesh, progress=None) -> Diagnostics:
    def emit(fraction: float, stage: str) -> None:
        if progress is not None:
            progress(fraction, stage)

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    n = len(v)
    if len(f) == 0 or n == 0:
        return Diagnostics(
            0,
            0,
            0,
            0,
            0,
            False,
            0,
            [],
            [],
            0.0,
            np.zeros(3),
            np.zeros(3),
            check_status={"self_intersections": "ok", "non_manifold_vertices": "ok"},
            volume_reliable=False,
            print_ready_reasons=["empty mesh"],
        )
    reasons: list[str] = []
    if not np.isfinite(v).all():
        reasons.append("non-finite coordinates")
    emit(0.05, "Topology")
    u, vv, und_inv, und_counts, dir_inv, dir_counts = _unique_edges(f, n)
    boundary_edges = int((und_counts == 1).sum())
    non_manifold_edges = int((und_counts > 2).sum())
    inconsistent_edges = int((dir_counts > 1).sum())
    comp, sizes = components(f, n)
    count = int(len(sizes))
    emit(0.35, "Holes")
    loops = real_loops(f, n)
    diameters = [loop_diameter(v, loop) for loop in loops]
    hole_info = classify_holes(v, f, loops)
    volume = _signed_volume(v, f)
    emit(0.5, "Mesh health")
    health = _pymeshlab_health(mesh)
    self_int = health.self_intersections
    nm_vertices = health.non_manifold_vertices
    emit(0.7, "Surface checks")
    spikes = int(spike_vertex_mask(mesh).sum())
    rough = int(rough_face_mask(mesh).sum())
    und_keys = np.minimum(u, vv) * n + np.maximum(u, vv)
    uniq_keys = _sorted_unique(und_keys)
    edge_len = np.linalg.norm(v[uniq_keys // n] - v[uniq_keys % n], axis=1)
    median_edge = float(np.median(edge_len)) if len(edge_len) else 0.0
    degenerate = _degenerate_face_count(v, f)
    duplicates = _duplicate_face_count(f)
    emit(0.9, "Shells")
    depths, closed, nesting_known = _shell_layout(v, f, comp, count)
    inward_shells = 0
    outward_cavities = 0
    for cid in range(count):
        if not closed[cid]:
            continue
        shell_volume = _signed_volume(v, f[comp == cid])
        if depths[cid] % 2 == 0:
            if shell_volume <= 0.0:
                inward_shells += 1
        elif shell_volume >= 0.0:
            outward_cavities += 1
    all_closed = count > 0 and all(closed)
    volume_reliable = bool(
        all_closed
        and nesting_known
        and inward_shells == 0
        and outward_cavities == 0
        and health.status.get("self_intersections") == "ok"
        and self_int == 0
    )
    if degenerate:
        reasons.append(f"degenerate faces: {degenerate}")
    if duplicates:
        reasons.append(f"duplicate faces: {duplicates}")
    if boundary_edges:
        reasons.append(f"open boundary edges: {boundary_edges}")
    if non_manifold_edges:
        reasons.append(f"non-manifold edges: {non_manifold_edges}")
    if inconsistent_edges:
        reasons.append(f"inconsistent edge orientation: {inconsistent_edges}")
    if nm_vertices:
        reasons.append(f"non-manifold vertices: {nm_vertices}")
    if self_int:
        reasons.append(f"self-intersections: {self_int}")
    for name, status in health.status.items():
        if status != "ok":
            detail = health.errors.get(name, "")
            reasons.append(f"{name} check {status}: {detail}".strip())
    if all_closed:
        if not nesting_known:
            reasons.append("shell nesting is undetermined")
        if inward_shells:
            reasons.append(f"shells oriented inward: {inward_shells}")
        if outward_cavities:
            reasons.append(f"cavities oriented outward: {outward_cavities}")
    if volume <= 0.0:
        if all_closed and nesting_known and not inward_shells and not outward_cavities:
            reasons.append(f"material volume is not positive: {volume:.6g}")
        else:
            reasons.append(f"volume is not positive: {volume:.6g}")
    emit(1.0, "Done")
    return Diagnostics(
        vertices=n,
        faces=len(f),
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        inconsistent_edges=inconsistent_edges,
        watertight=(boundary_edges == 0 and non_manifold_edges == 0 and inconsistent_edges == 0),
        components=count,
        component_sizes=[int(s) for s in sizes],
        holes=[len(loop) for loop in loops],
        volume=volume,
        bbox_min=v.min(axis=0),
        bbox_max=v.max(axis=0),
        hole_diameters=diameters,
        hole_info=hole_info,
        non_manifold_vertices=nm_vertices,
        self_intersections=self_int,
        spikes=spikes,
        rough_faces=rough,
        median_edge=median_edge,
        check_status=dict(health.status),
        check_errors=dict(health.errors),
        volume_reliable=volume_reliable,
        print_ready_reasons=reasons,
    )


def _compact(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used].copy(), remap[faces].astype(np.int32)


def remove_loose_parts(mesh: Mesh) -> tuple[Mesh, int, int]:
    """Keep only the largest connected shell, dropping every detached part.

    Returns (mesh, removed_shells, removed_faces).
    """
    comp, sizes = components(mesh.faces, len(mesh.vertices))
    if len(sizes) <= 1:
        return mesh.copy(), 0, 0
    keep = comp == 0
    removed_faces = int((~keep).sum())
    v, f = _compact(mesh.vertices, mesh.faces[keep])
    return Mesh(v, f, mesh.source), int(len(sizes) - 1), removed_faces


def keep_largest_component(mesh: Mesh) -> Mesh:
    return remove_loose_parts(mesh)[0]


def front_facing(
    mesh: Mesh,
    face_mask: np.ndarray | None = None,
    eye: np.ndarray | None = None,
    view_dir: np.ndarray | None = None,
) -> np.ndarray:
    """Mask of faces whose normals point toward the viewer.

    Pass `eye` (camera position) for a perspective view or `view_dir`
    (direction the camera looks) for a parallel projection. When `face_mask`
    is given, only faces already in it can be selected.
    """
    faces = np.asarray(mesh.faces, dtype=np.int64)
    mask = (
        np.ones(len(faces), dtype=bool)
        if face_mask is None
        else np.asarray(face_mask, dtype=bool).copy()
    )
    if not mask.any():
        return mask
    if eye is None and view_dir is None:
        raise ValueError("Either eye or view_dir is required")
    unit, _ = _face_normals(mesh.vertices, faces)
    if eye is not None:
        centers = mesh.vertices[faces].mean(axis=1)
        vec = np.asarray(eye, dtype=np.float64) - centers
        dots = np.einsum("ij,ij->i", unit, vec)
    else:
        dots = unit @ (-np.asarray(view_dir, dtype=np.float64))
    mask &= dots > 0.0
    return mask


def _face_adjacency(
    faces: np.ndarray, n_vertices: int
) -> tuple[np.ndarray, np.ndarray]:
    cache_key = (array_signature(faces), int(n_vertices))
    hit = _ADJ_CACHE.get(cache_key)
    if hit is not None:
        a, b = hit
        return a.copy(), b.copy()
    keys, fids = _edge_neighbors(faces, n_vertices)
    if not len(keys):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    counts = np.diff(np.r_[starts, len(keys)])
    two = starts[counts == 2]
    a_parts = [fids[two]]
    b_parts = [fids[two + 1]]
    for s, c in zip(starts[counts > 2], counts[counts > 2]):
        ids = fids[s : s + c]
        a_parts.append(np.full(c - 1, ids[0], dtype=np.int64))
        b_parts.append(ids[1:])
    a = np.concatenate(a_parts)
    b = np.concatenate(b_parts)
    _ADJ_CACHE.put(cache_key, (a, b))
    return a.copy(), b.copy()


class PartIndex:
    """Smooth-region segmentation for click-to-select-part.

    Faces grow across shared edges while the dihedral angle stays below
    `angle_deg` (sharp creases stop growth). When the crease region covers
    almost the whole mesh (a smooth shell with no creases), it is limited to
    faces whose normal is within `spread_deg` of the seed face normal so a
    click still selects a local piece.
    """

    def __init__(
        self,
        mesh: Mesh,
        angle_deg: float = 35.0,
        spread_deg: float = 70.0,
        fallback_fraction: float = 0.9,
    ):
        self.mesh = mesh
        self.faces = np.asarray(mesh.faces, dtype=np.int64)
        self.count = len(self.faces)
        self.unit, _ = _face_normals(
            np.asarray(mesh.vertices, dtype=np.float64), self.faces
        )
        a, b = _face_adjacency(self.faces, len(mesh.vertices))
        if len(a):
            dots = np.abs(np.einsum("ij,ij->i", self.unit[a], self.unit[b]))
            keep = dots >= np.cos(np.radians(angle_deg))
            a = a[keep]
            b = b[keep]
        self._a = a
        self._b = b
        self._cos_spread = float(np.cos(np.radians(spread_deg)))
        self._fallback_fraction = float(fallback_fraction)
        self._labels: np.ndarray | None = None

    def _labels_for(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        n = self.count
        if not len(a):
            return np.arange(n, dtype=np.int64)
        rows = np.concatenate([a, b])
        cols = np.concatenate([b, a])
        graph = coo_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, cols)),
            shape=(n, n),
        )
        _, labels = connected_components(graph, directed=False)
        return labels

    def region(self, seed_face: int) -> np.ndarray:
        n = self.count
        if n == 0 or not (0 <= seed_face < n):
            return np.zeros(n, dtype=bool)
        if self._labels is None:
            self._labels = self._labels_for(self._a, self._b)
        labels = self._labels
        mask = labels == labels[seed_face]
        if (
            self._fallback_fraction < 1.0
            and n > 1
            and int(mask.sum()) > self._fallback_fraction * n
        ):
            seed_n = self.unit[seed_face]
            allowed = np.abs(self.unit @ seed_n) >= self._cos_spread
            allowed[seed_face] = True
            keep = allowed[self._a] & allowed[self._b]
            sub_labels = self._labels_for(self._a[keep], self._b[keep])
            mask = (sub_labels == sub_labels[seed_face]) & allowed
        return mask


def select_part(
    mesh: Mesh,
    seed_face: int,
    angle_deg: float = 35.0,
    spread_deg: float = 70.0,
) -> np.ndarray:
    """Faces of the smooth part around `seed_face` (see `PartIndex`)."""
    return PartIndex(mesh, angle_deg=angle_deg, spread_deg=spread_deg).region(
        seed_face
    )


def orient_outward(mesh: Mesh) -> Mesh:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64).copy()
    comp, sizes = components(f, len(v))
    count = int(len(sizes))
    depths, closed, known = _shell_layout(v, f, comp, count)
    for cid in range(count):
        mask = comp == cid
        faces_c = f[mask]
        volume = _signed_volume(v, faces_c)
        if closed[cid] and known:
            want_positive = depths[cid] % 2 == 0
            flip = volume > 0.0 if not want_positive else volume < 0.0
        else:
            flip = volume < 0.0
        if flip:
            f[mask] = faces_c[:, ::-1]
    return Mesh(v.copy(), f.astype(np.int32), mesh.source)


def _to_ms(mesh: Mesh) -> ml.MeshSet:
    ms = ml.MeshSet()
    ms.add_mesh(
        ml.Mesh(
            vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
            face_matrix=np.asarray(mesh.faces, dtype=np.int32),
        )
    )
    return ms


def _from_ms(ms: ml.MeshSet, source: str | None) -> Mesh:
    current = ms.current_mesh()
    return Mesh(
        np.asarray(current.vertex_matrix(), dtype=np.float64).copy(),
        np.asarray(current.face_matrix(), dtype=np.int32).copy(),
        source,
    )


_LoopSnapshot = LoopSnapshot
_loop_snapshot = snapshot_loop
_snap_matches = snap_matches


def _match_loops(
    vertices: np.ndarray, loops: list[list[int]], snaps: list[LoopSnapshot]
) -> list[int | None]:
    if not snaps:
        return []
    geoms = [snapshot_loop(vertices, lp) for lp in loops]
    return match_snapshots(geoms, snaps)


def _protected_kept(mesh: Mesh, snaps: list[LoopSnapshot]) -> bool:
    if not snaps:
        return True
    v = np.asarray(mesh.vertices, dtype=np.float64)
    loops = boundary_loops(np.asarray(mesh.faces, dtype=np.int64), len(v))
    return all(m is not None for m in _match_loops(v, loops, snaps))


def _fill_decision(
    mesh: Mesh, max_diameter: float | None, snaps: list[LoopSnapshot]
) -> tuple[list[list[int]], list[LoopSnapshot]]:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    loops = boundary_loops(f, len(v))
    info = classify_holes(v, f, loops, max_diameter=max_diameter)
    matched = _match_loops(v, loops, snaps)
    protected = {j for j in matched if j is not None}
    allowed: list[list[int]] = []
    fresh: list[_LoopSnapshot] = []
    for j, (lp, h) in enumerate(zip(loops, info)):
        if j in protected:
            continue
        if h.decision == "fill":
            allowed.append([int(x) for x in lp])
        elif h.decision == "preserve":
            fresh.append(_loop_snapshot(v, lp))
    return allowed, fresh


def _skip_reason(h: HoleInfo) -> str:
    if h.decision == "fill":
        return "fill_failed"
    if h.decision_reason in ("opening", "protected"):
        return "protected_opening"
    if h.decision_reason in ("size_limit", "ambiguous", "invalid_boundary"):
        return h.decision_reason
    return h.decision_reason or "unfilled"


def _check_limit(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a number, got {value!r}")
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if out < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return out


def _same_geometry(a: Mesh, b: Mesh) -> bool:
    return geometrically_equal(a, b)


def _component_decisions(
    mesh: Mesh,
    min_fraction: float,
    protected: list[int] | None = None,
) -> list[dict]:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    comp, sizes = components(f, len(v))
    tri = v[f]
    areas = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    main_faces = f[comp == 0]
    main_area = float(areas[comp == 0].sum())
    area_limit = main_area * min_fraction
    threshold = max(1, int(sizes[0] * min_fraction))
    protected_set = {int(c) for c in (protected or [])}
    rows: list[dict] = []
    for c in range(len(sizes)):
        fi = np.flatnonzero(comp == c)
        pts = v[np.unique(f[fi])]
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        bbox = hi - lo
        diag = float(np.linalg.norm(bbox))
        area = float(areas[fi].sum())
        _, _, _, und_counts, _, _ = _unique_edges(f[fi], len(v))
        closed = bool(not np.any(und_counts == 1))
        if c == 0:
            distance = 0.0
        else:
            distance = float(
                point_to_surface(pts, v, main_faces, k=8).min()
            )
        if c == 0:
            decision, reason = "keep", "main"
        elif c in protected_set:
            decision, reason = "keep", "protected"
        elif closed:
            decision, reason = "keep", "closed"
        elif sizes[c] >= threshold or area >= area_limit:
            decision, reason = "keep", "large"
        elif distance > max(diag, 1e-9):
            decision, reason = "remove", "debris"
        else:
            decision, reason = "keep", "ambiguous"
        rows.append(
            {
                "index": int(c),
                "faces": int(sizes[c]),
                "area": area,
                "bbox": [float(x) for x in bbox],
                "bbox_diagonal": diag,
                "closed": closed,
                "distance": distance,
                "decision": decision,
                "reason": reason,
            }
        )
    return rows


def repair(
    mesh: Mesh, params: RepairParams | None = None, progress=None
) -> tuple[Mesh, RepairReport]:
    def emit(fraction: float, stage: str) -> None:
        if progress is not None:
            progress(fraction, stage)

    params = params or RepairParams()
    limit = _check_limit(params.max_hole_diameter, "max_hole_diameter")
    weld_percent = _check_limit(params.weld_percent, "weld_percent")
    min_fraction = _check_limit(
        params.min_component_fraction, "min_component_fraction"
    )
    if min_fraction > 1.0:
        raise ValueError("min_component_fraction must be in [0, 1]")
    if params.keep_components not in ("all", "largest"):
        raise ValueError("keep_components must be 'all' or 'largest'")
    validate_mesh(mesh.vertices, mesh.faces)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        report = RepairReport(before=diagnose(mesh), reason="empty_mesh")
        return mesh.copy(), report
    fill_enabled = bool(params.fill_holes) and limit > 0
    policy = validate_policy(
        params.policy or RepairPolicy(), len(mesh.vertices)
    )
    emit(0.03, "Diagnosing")
    report = RepairReport(before=diagnose(mesh))
    report.self_intersections_before = int(report.before.self_intersections)
    steps = report.steps
    skipped = report.skipped
    snaps: list[LoopSnapshot] = list(policy.protected_loops)
    targets: list[LoopSnapshot] = []

    boundary_cache: dict[tuple, list[tuple[LoopSnapshot, str]]] = {}
    component_cache: dict[tuple, int] = {}

    def boundaries(m: Mesh) -> list[tuple[LoopSnapshot, str]]:
        key = _mesh_key(m)
        hit = boundary_cache.get(key)
        if hit is not None:
            return hit
        v = np.asarray(m.vertices, dtype=np.float64)
        f = np.asarray(m.faces, dtype=np.int64)
        loops = real_loops(f, len(v))
        info = classify_holes(v, f, loops, max_diameter=limit)
        out = [(snapshot_loop(v, lp), h.decision) for lp, h in zip(loops, info)]
        if len(boundary_cache) >= 8:
            boundary_cache.clear()
        boundary_cache[key] = out
        return out

    def intersection_mask(m: Mesh) -> np.ndarray:
        return self_intersection_mask(m)

    def component_count(m: Mesh) -> int:
        key = array_signature(m.faces)
        hit = component_cache.get(key)
        if hit is not None:
            return hit
        _, sizes = components(np.asarray(m.faces, dtype=np.int64), len(m.vertices))
        if len(component_cache) >= 8:
            component_cache.clear()
        component_cache[key] = int(len(sizes))
        return component_cache[key]

    executor = StepExecutor(
        mesh,
        policy=policy,
        hooks={
            "boundaries": boundaries,
            "intersection_mask": intersection_mask,
            "components": component_count,
        },
    )
    executor.set_protected(snaps)

    def run_step(
        name: str,
        fn,
        *,
        local: bool = False,
        allow_closed_loops: bool = False,
        allow_component_loss: bool = False,
        allow_new_loops: bool = False,
        params_used: dict | None = None,
        reason: str = "",
    ) -> bool:
        ok = executor.run(
            name,
            fn,
            params=params_used,
            reason=reason,
            local=local,
            allow_closed_loops=allow_closed_loops,
            allow_component_loss=allow_component_loss,
            allow_new_loops=allow_new_loops,
        )
        last = executor.records[-1] if executor.records else {}
        if last.get("status") == "rolled_back":
            skipped.append(f"{name}: rolled back, {last['reason']}")
        return ok and last.get("status") == "applied"

    def remember(fresh: list[LoopSnapshot]) -> None:
        for snap in fresh:
            if not any(_snap_matches(snap, known) for known in snaps):
                snaps.append(snap)
        executor.set_protected(snaps)

    def fill_pass(attempts: int) -> None:
        for _ in range(attempts):
            allowed, fresh = _fill_decision(executor.current, limit, snaps)
            remember(fresh)
            if not allowed:
                return
            v_before = np.asarray(executor.current.vertices, dtype=np.float64)
            for lp in allowed:
                snap = _loop_snapshot(v_before, lp)
                if not any(_snap_matches(snap, known) for known in targets):
                    targets.append(snap)
            filled_box = {"filled": 0}

            def _fill(m: Mesh, allowed=allowed, box=filled_box) -> Mesh:
                cand, count = fill_holes(m, allowed_loops=allowed)
                box["filled"] = int(count)
                return cand

            if not run_step(
                "Fill holes",
                _fill,
                allow_closed_loops=True,
                params_used={"allowed_loops": len(allowed), "limit": limit},
                reason="fill_defects",
            ):
                return
            if filled_box["filled"] == 0:
                return

    emit(0.15, "Clean up")
    if params.weld:
        weld_limit = weld_distance(mesh.vertices, weld_percent)

        def _clean(m: Mesh) -> Mesh:
            out = clean_duplicates(m)
            if weld_limit > 0.0:
                out = clean_duplicates(weld_seams(out, weld_limit))
            return Mesh(out.vertices, out.faces, mesh.source)

        before_faces = len(mesh.faces)
        if run_step(
            "Clean up",
            _clean,
            params_used={
                "weld_percent": weld_percent,
                "weld_distance": weld_limit,
            },
        ):
            if len(executor.current.faces) < before_faces:
                steps.append(
                    f"Removed extra faces: {before_faces - len(executor.current.faces)}"
                )
    else:
        executor.skip("Clean up", "disabled")
        skipped.append("Clean up")

    if params.remove_fragments:
        comp, sizes = components(
            executor.current.faces, len(executor.current.vertices)
        )
        decisions = _component_decisions(
            executor.current, min_fraction, policy.protected_components
        )
        if len(sizes) > 1:
            keep = np.array(
                [d["decision"] == "keep" for d in decisions], dtype=bool
            )
            report.large_components = [
                int(d["faces"])
                for d in decisions
                if d["decision"] == "keep"
                and d["reason"] in ("main", "protected", "large")
            ]
            removed = int((~keep).sum())
            if removed > 0:
                mask = keep[comp]

                def _remove(m: Mesh, mask=mask) -> Mesh:
                    faces_kept = m.faces[mask]
                    v, f = _compact(m.vertices, faces_kept)
                    return Mesh(v, f, mesh.source)

                if run_step(
                    "Remove small fragments",
                    _remove,
                    allow_component_loss=True,
                    params_used={"removed": removed},
                ):
                    report.removed_components = removed
                    report.component_decisions = decisions
                    steps.append(f"Removed small fragments: {removed}")
            else:
                report.component_decisions = decisions
            if len(report.large_components) > 1:
                steps.append(f"Large shells: {len(report.large_components)}")
        else:
            report.component_decisions = decisions
    else:
        executor.skip("Remove small fragments", "disabled")
        skipped.append("Remove small fragments")

    if params.keep_components == "largest":
        _, sizes_now = components(
            executor.current.faces, len(executor.current.vertices)
        )
        if len(sizes_now) > 1:
            shells_box = {"shells": 0}

            def _keep_largest(m: Mesh, box=shells_box) -> Mesh:
                out, shells, _ = remove_loose_parts(m)
                box["shells"] = int(shells)
                return out

            if run_step(
                "Keep largest component",
                _keep_largest,
                allow_component_loss=True,
                params_used={"removed_shells": int(len(sizes_now) - 1)},
                reason="keep_largest",
            ):
                report.removed_components += shells_box["shells"]
                report.large_components = [int(sizes_now[0])]
                steps.append(
                    f"Kept largest component: removed {shells_box['shells']} shells"
                )

    emit(0.3, "Repairing topology")
    if params.repair_non_manifold:
        run_step("Orient outward", orient_outward)
    else:
        executor.skip("Repair topology", "disabled")
        skipped.append("Repair topology")

    if fill_enabled:
        fill_pass(2)
    else:
        executor.skip("Fill holes", "disabled")
        skipped.append("Fill holes")
        report.holes_closed = 0

    if params.repair_non_manifold:
        def _repair_topo(m: Mesh) -> Mesh:
            ms = _to_ms(m)
            ms.meshing_repair_non_manifold_edges()
            ms.meshing_repair_non_manifold_vertices()
            return orient_outward(_from_ms(ms, mesh.source))

        if run_step(
            "Repair topology",
            _repair_topo,
            allow_closed_loops=True,
            allow_new_loops=True,
        ):
            if fill_enabled:
                fill_pass(1)

    if fill_enabled and targets:
        final_loops = boundary_loops(
            executor.current.faces, len(executor.current.vertices)
        )
        geoms = [
            _loop_snapshot(executor.current.vertices, lp) for lp in final_loops
        ]
        closed = sum(
            1 for t in targets if not any(_snap_matches(t, g) for g in geoms)
        )
        report.holes_closed = closed
        if closed:
            steps.append(f"Filled holes: {closed} (up to {limit:g} mm)")

    emit(0.45, "Repairing self-intersections")
    if params.repair_intersections and report.self_intersections_before > 0:
        si_box: dict = {}

        def _repair_intersections(m: Mesh) -> Mesh:
            out, si_report = repair_self_intersections(m)
            si_box["report"] = si_report
            return out

        applied = run_step(
            "Repair self-intersections",
            _repair_intersections,
            params_used={"before": report.self_intersections_before},
            reason="repair_intersections",
        )
        si_report = si_box.get("report")
        if si_report is not None:
            report.intersection_groups = list(si_report.groups)
            report.intersection_conflicts = list(si_report.conflicts)
            report.intersection_rejected = list(si_report.rejected)
            report.intersection_approach = si_report.approach if applied else "none"
            report.intersection_resolved = bool(si_report.resolved and applied)
            last = executor.records[-1] if executor.records else {}
            if applied:
                steps.append(
                    f"Self-intersections: {si_report.before} → {si_report.after} "
                    f"({si_report.approach})"
                )
            elif si_report.before == 0:
                steps.append(
                    "Self-intersections: already resolved by earlier steps"
                )
            elif si_report.conflicts:
                steps.append(
                    "Self-intersections: unresolved conflict — "
                    f"{len(si_report.conflicts)} group(s) where separate bodies "
                    "intersect; bodies kept unchanged"
                )
            else:
                why = last.get("reason") or si_report.reason or "unresolved"
                if why == "no change":
                    why = si_report.reason or why
                steps.append(
                    f"Self-intersections: not repaired ({why}) — kept unchanged"
                )
    elif not params.repair_intersections:
        executor.skip("Repair self-intersections", "disabled")
        skipped.append("Repair self-intersections")

    emit(0.62, "Smoothing")
    if params.smooth and params.smooth_iterations > 0:
        smooth_box = {"iterations": 0, "spikes": 0}
        allowed = policy.allowed_vertex_mask

        def _smooth(m: Mesh) -> Mesh:
            mask = (
                allowed
                if allowed is not None and len(allowed) == len(m.vertices)
                else None
            )
            out, spikes = remove_spikes(
                m,
                face_mask=None if mask is None else np.all(mask[m.faces], axis=1),
                factor=1.5,
            )
            out, used = denoise_mesh(
                out,
                iterations=int(params.smooth_iterations),
                allowed_vertex_mask=mask,
            )
            face_sel = (
                None if mask is None else np.all(mask[out.faces], axis=1)
            )
            out, more = remove_spikes(out, face_mask=face_sel, factor=1.5)
            smooth_box["iterations"] = int(used)
            smooth_box["spikes"] = int(spikes + more)
            return out

        run_step(
            "Smooth",
            _smooth,
            params_used={"iterations": int(params.smooth_iterations)},
        )
        last = executor.records[-1] if executor.records else {}
        if last.get("status") == "applied":
            if smooth_box["spikes"]:
                steps.append(f"Removed spikes: {smooth_box['spikes']}")
            if smooth_box["iterations"]:
                steps.append(
                    f"Shape-preserving smoothing: {params.smooth_iterations} steps"
                )
        elif last.get("status") == "skipped":
            steps.append(
                f"Shape-preserving smoothing: {params.smooth_iterations} steps"
            )
    elif not params.smooth:
        executor.skip("Smooth", "disabled")
        skipped.append("Smooth")

    emit(0.78, "Simplifying")
    if params.simplify and len(executor.current.faces) > params.decimate_threshold:
        before_faces = len(executor.current.faces)
        target = int(params.decimate_target)
        simplify_info: dict = {}

        def _simplify(m: Mesh) -> Mesh:
            return decimate(
                m,
                target,
                tolerance=policy.tolerance,
                max_attempts=6,
                reference=mesh,
                sections=policy.sections,
                info=simplify_info,
            )

        if run_step(
            "Simplify",
            _simplify,
            params_used={
                "target_faces": target,
                "requested_faces": target,
                "tolerance": policy.tolerance,
                "max_attempts": 6,
            },
        ):
            rec = executor.records[-1]
            actual = len(executor.current.faces)
            reason = simplify_info.get("stop_reason", "target reached")
            rec["params"].update(
                {
                    "actual_faces": actual,
                    "attempts": simplify_info.get("attempts", 1),
                    "stop_reason": reason,
                }
            )
            rec["reason"] = reason
            if actual > target:
                steps.append(
                    f"Simplified: {before_faces} → {actual} triangles "
                    f"(requested {target}; {reason})"
                )
            else:
                steps.append(
                    f"Simplified: {before_faces} → {actual} triangles"
                )
        elif executor.records:
            rec = executor.records[-1]
            if rec.get("name") == "Simplify":
                rec["params"].update(
                    {
                        "actual_faces": len(executor.current.faces),
                        "attempts": simplify_info.get("attempts", 0),
                        "stop_reason": simplify_info.get("stop_reason", rec["reason"]),
                    }
                )
                if rec.get("status") == "skipped" and simplify_info.get("stop_reason"):
                    rec["reason"] = simplify_info["stop_reason"]
                    if simplify_info["stop_reason"] != "no change":
                        skipped.append(f"Simplify: {simplify_info['stop_reason']}")
    elif not params.simplify:
        executor.skip("Simplify", "disabled")
        skipped.append("Simplify")

    def _final_check(m: Mesh) -> str | None:
        if len(m.vertices) == 0 or len(m.faces) == 0:
            return "empty mesh"
        if not np.isfinite(np.asarray(m.vertices, dtype=np.float64)).all():
            return "non-finite coordinates"
        if snaps and not _protected_kept(m, snaps):
            return "protected boundary changed"
        return None

    emit(0.88, "Checking result")
    work = executor.finish(_final_check)
    final_rejected = bool(executor.final_reason)
    if final_rejected:
        skipped.append(f"Final check: rolled back, {executor.final_reason}")
        report.removed_components = 0
        report.large_components = []
        report.component_decisions = []
        report.holes_closed = 0
        steps.clear()

    loops_left = _real_loops(
        boundary_loops(work.faces, len(work.vertices)),
        work.faces,
        len(work.vertices),
    )
    report.holes_left = len(loops_left)
    info_left = (
        classify_holes(work.vertices, work.faces, loops_left, max_diameter=limit)
        if loops_left
        else []
    )
    if fill_enabled and loops_left:
        skips: dict[str, int] = {}
        for h in info_left:
            key = _skip_reason(h)
            skips[key] = skips.get(key, 0) + 1
        report.hole_skips = skips
        sizes = sorted((h.diameter for h in info_left), reverse=True)
        shown = ", ".join(f"{s:.1f}" for s in sizes[:5])
        parts = ", ".join(f"{k}: {n}" for k, n in skips.items())
        steps.append(
            f"Open boundaries remaining: {report.holes_left} ({shown} mm; {parts}) — "
            "select a boundary and fill it, or run Reconstruct"
        )
    report.remaining_target_defects = sum(
        1 for h in info_left if h.decision == "fill"
    )
    report.protected_loops_preserved = sum(
        1 for m in _match_loops(work.vertices, loops_left, snaps) if m is not None
    )
    emit(0.95, "Diagnosing result")
    report.after = diagnose(work)
    report.self_intersections_after = int(report.after.self_intersections)
    protected_ok = report.protected_loops_preserved == len(snaps)
    goal_met = (
        report.remaining_target_defects == 0
        and protected_ok
        and report.self_intersections_after == 0
    )
    if policy.goal == "watertight":
        goal_met = goal_met and bool(report.after.watertight)
    report.goal_met = bool(goal_met and not final_rejected)
    failed_steps = [r for r in executor.records if r["status"] == "failed"]
    same_geom = _same_geometry(mesh, work)
    if final_rejected:
        report.status = "failed"
        report.reason = executor.final_reason
    elif not same_geom:
        report.status = (
            "success" if (report.goal_met and not failed_steps) else "partial"
        )
    elif failed_steps:
        report.status = "failed"
    else:
        report.status = "unchanged"
        if report.intersection_conflicts:
            report.reason = "unresolved_conflict"
        elif report.self_intersections_after > 0:
            report.reason = "unresolved_self_intersections"
    report.operations = list(executor.records)
    if report.status == "failed" and not report.reason and failed_steps:
        report.reason = failed_steps[0]["reason"]
    emit(1.0, "Done")
    return work, report

def decimate(
    mesh: Mesh,
    target_faces: int,
    tolerance: float | None = None,
    max_attempts: int = 6,
    *,
    reference: Mesh | None = None,
    sections: list[tuple[np.ndarray, float]] | None = None,
    info: dict | None = None,
) -> Mesh:
    target = int(target_faces)
    if target < 0:
        raise ValueError("target_faces must be non-negative")
    attempts_limit = int(max_attempts)
    if attempts_limit < 1:
        raise ValueError("max_attempts must be at least 1")
    tol = None if tolerance is None else float(tolerance)
    if tol is not None and (not np.isfinite(tol) or tol < 0.0):
        raise ValueError("tolerance must be a finite non-negative number")
    result_info = {} if info is None else info
    before = len(mesh.faces)

    def finish(result: Mesh, reason: str, attempts: int, worst: float | None) -> Mesh:
        result_info.update(
            {
                "requested_faces": target,
                "actual_faces": len(result.faces),
                "attempts": attempts,
                "stop_reason": reason,
                "tolerance": tol,
                "max_attempts": attempts_limit,
                "deviation_max": None if worst is None else float(worst),
            }
        )
        return result

    if before <= target:
        return finish(mesh.copy(), "already at or below target", 0, None)

    def candidate(n: int) -> Mesh:
        ms = _to_ms(mesh)
        ms.set_selection_none()
        ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=int(n),
            preserveboundary=True,
            preservetopology=True,
            qualitythr=0.1,
            optimalplacement=False,
            autoclean=True,
        )
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        ms.meshing_remove_unreferenced_vertices()
        return _from_ms(ms, mesh.source)

    ref = mesh if reference is None else reference
    ref_same = (
        len(ref.vertices) == len(mesh.vertices)
        and len(ref.faces) == len(mesh.faces)
        and np.array_equal(ref.vertices, mesh.vertices)
        and np.array_equal(ref.faces, mesh.faces)
    )
    diag = float(
        np.linalg.norm(
            np.asarray(ref.vertices, dtype=np.float64).max(axis=0)
            - np.asarray(ref.vertices, dtype=np.float64).min(axis=0)
        )
    )
    eps = 1e-8 * max(diag, 1.0)

    def acceptable(cand: Mesh) -> tuple[bool, float | None]:
        if tol is None:
            return True, None
        dev = measure_rebuild_deviation(mesh, cand)
        worst = max(dev["source_to_candidate_max"], dev["candidate_to_source_max"])
        if not ref_same:
            dev_ref = measure_rebuild_deviation(ref, cand)
            worst = max(
                worst,
                dev_ref["source_to_candidate_max"],
                dev_ref["candidate_to_source_max"],
            )
        if sections:
            for item in section_distance(mesh, cand, sections, contour=True):
                value = float(item["distance"])
                worst = max(worst, value if np.isfinite(value) else float("inf"))
            if not ref_same:
                for item in section_distance(ref, cand, sections, contour=True):
                    value = float(item["distance"])
                    worst = max(
                        worst, value if np.isfinite(value) else float("inf")
                    )
        return worst <= tol + eps, worst

    attempts = 0
    worst_seen: float | None = None

    def try_target(n: int) -> tuple[Mesh, bool, float | None]:
        nonlocal attempts, worst_seen
        attempts += 1
        cand = candidate(n)
        ok, worst = acceptable(cand)
        if worst is not None:
            worst_seen = worst if worst_seen is None else max(worst_seen, worst)
        return cand, ok, worst

    first, ok, first_worst = try_target(target)
    if ok:
        actual = len(first.faces)
        if actual <= target:
            return finish(first, "target reached", attempts, first_worst)
        if actual < before:
            return finish(
                first,
                "target not reachable; kept smallest available",
                attempts,
                first_worst,
            )
        return finish(
            mesh.copy(),
            "target not reachable; kept original",
            attempts,
            first_worst,
        )

    low = target
    high = before
    best: Mesh | None = None
    best_faces = before
    best_worst: float | None = None
    while attempts < attempts_limit:
        mid = (low + high) // 2
        if mid <= low or mid >= high:
            break
        cand, ok, worst = try_target(mid)
        if ok:
            actual = len(cand.faces)
            if best is None or actual < best_faces:
                best = cand
                best_faces = actual
                best_worst = worst
            high = min(mid, actual)
        else:
            low = mid
    if best is None:
        return finish(
            mesh.copy(),
            "tolerance exceeded; kept original",
            attempts,
            worst_seen,
        )
    return finish(
        best,
        "target not reached within tolerance; kept denser mesh",
        attempts,
        best_worst,
    )


def reconstruct_poisson(mesh: Mesh, depth: int = 8) -> Mesh:
    ms = _to_ms(mesh)
    ms.compute_normal_per_vertex()
    ms.generate_surface_reconstruction_screened_poisson(
        depth=int(depth),
        fulldepth=5,
        cgdepth=0,
        scale=1.1,
        samplespernode=1.5,
        pointweight=4,
        iters=8,
        confidence=0.0,
        preclean=True,
        threads=6,
    )
    result = _from_ms(ms, mesh.source)
    comp, sizes = components(result.faces, len(result.vertices))
    if len(sizes) > 1:
        keep = sizes >= max(1, int(sizes[0] * 0.01))
        v, f = _compact(result.vertices, result.faces[keep[comp]])
        result = Mesh(v, f, mesh.source)
    ms = _to_ms(result)
    ms.meshing_close_holes(maxholesize=10000, newfaceselected=False, selfintersection=True)
    ms.set_selection_none()
    ms.meshing_remove_unreferenced_vertices()
    return orient_outward(_from_ms(ms, mesh.source))


def _mesh_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    if len(faces) == 0:
        return 0.0
    tri = vertices[faces]
    return float(
        np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        ).sum()
        * 0.5
    )


def _channel_samples(
    center: np.ndarray, axis: np.ndarray, diameter: float
) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    normal = np.asarray(axis, dtype=np.float64)
    length = float(np.linalg.norm(normal))
    if length <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    normal = normal / length
    helper = (
        np.array([1.0, 0.0, 0.0])
        if abs(normal[0]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    w = np.cross(normal, u)
    radius = max(float(diameter), 0.0) * 0.5
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    samples = [c]
    for frac in (0.2, 0.4):
        for ang in angles:
            samples.append(
                c + radius * frac * (np.cos(ang) * u + np.sin(ang) * w)
            )
    return np.asarray(samples, dtype=np.float64)


def surface_deviation(mesh: Mesh, reference: Mesh) -> np.ndarray:
    """Distance from each vertex of mesh to the surface of reference, in model units."""
    rv = np.asarray(reference.vertices, dtype=np.float64)
    rf = np.asarray(reference.faces, dtype=np.int64)
    if len(rv) == 0 or len(rf) == 0:
        raise ValueError("Reference mesh has no triangles")
    pts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(pts) == 0:
        raise ValueError("Mesh has no vertices")
    tm = trimesh.Trimesh(vertices=rv, faces=rf, process=False)
    _, dist, _ = trimesh.proximity.closest_point(tm, pts)
    return np.asarray(dist, dtype=np.float64)


def ray_exit_distance(mesh: Mesh, origin, direction) -> float | None:
    """Distance from origin to the first surface hit ahead along direction."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return None
    d = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n <= 0:
        return None
    d = d / n
    o = np.asarray(origin, dtype=np.float64)
    tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
    locations, _, _ = tm.ray.intersects_location([o], [d], multiple_hits=True)
    if len(locations) == 0:
        return None
    t = (np.asarray(locations, dtype=np.float64) - o) @ d
    t = t[t > 1e-5]
    if len(t) == 0:
        return None
    return float(t.min())


def assess_reconstruction(
    mesh: Mesh, reconstructed: Mesh
) -> ReconstructionAssessment:
    """Measure size, surface deviation and channel patency of an explicit rebuild."""
    out = ReconstructionAssessment()
    v0 = np.asarray(mesh.vertices, dtype=np.float64)
    f0 = np.asarray(mesh.faces, dtype=np.int64)
    v1 = np.asarray(reconstructed.vertices, dtype=np.float64)
    f1 = np.asarray(reconstructed.faces, dtype=np.int64)
    if len(v0) == 0 or len(f0) == 0 or len(v1) == 0 or len(f1) == 0:
        out.acceptable = False
        out.reasons.append("empty mesh")
        return out
    lo0, hi0 = v0.min(axis=0), v0.max(axis=0)
    lo1, hi1 = v1.min(axis=0), v1.max(axis=0)
    size0 = hi0 - lo0
    size1 = hi1 - lo1
    out.size_before = [float(x) for x in size0]
    out.size_after = [float(x) for x in size1]
    out.size_change = [
        float((size1[i] - size0[i]) / size0[i]) if size0[i] > 1e-12 else 0.0
        for i in range(3)
    ]
    out.area_before = _mesh_area(v0, f0)
    out.area_after = _mesh_area(v1, f1)
    if out.area_before > 0:
        out.area_change = (out.area_after - out.area_before) / out.area_before
    tm = trimesh.Trimesh(vertices=v1, faces=f1, process=False)
    pts = v0
    if len(pts) > 4000:
        idx = np.linspace(0, len(pts) - 1, 4000).astype(np.int64)
        pts = pts[idx]
    try:
        _, dist, _ = trimesh.proximity.closest_point(tm, pts)
        dist = np.asarray(dist, dtype=np.float64)
        out.surface_p95 = float(np.percentile(dist, 95.0))
        out.surface_max = float(dist.max())
    except Exception as exc:
        out.reasons.append(
            f"surface distance unavailable: {type(exc).__name__}: {exc}"
        )
    loops = real_loops(f0, len(v0))
    if loops:
        infos = classify_holes(v0, f0, loops)
        for lp, h in zip(loops, infos):
            entry = {
                "kind": h.kind,
                "decision": h.decision,
                "diameter": round(float(h.diameter), 4),
                "center": [round(float(x), 4) for x in h.center],
                "blocked": None,
                "blocked_fraction": 0.0,
            }
            if h.kind == "opening" or h.decision == "preserve":
                samples = _channel_samples(
                    np.asarray(h.center), np.asarray(h.axis), h.diameter
                )
                if len(samples):
                    try:
                        _, dist, _ = trimesh.proximity.closest_point(tm, samples)
                        tol = max(0.1 * float(h.diameter), 1e-9)
                        frac = float((np.asarray(dist) <= tol).mean())
                        entry["blocked_fraction"] = round(frac, 3)
                        entry["blocked"] = bool(frac >= 0.5)
                    except Exception:
                        entry["blocked"] = None
            out.channels.append(entry)
    openings = [c for c in out.channels if c["kind"] == "opening"]
    out.channels_before = len(openings)
    out.channels_blocked = sum(1 for c in openings if c["blocked"])
    worst_size = max((abs(x) for x in out.size_change), default=0.0)
    if worst_size > 0.05:
        out.reasons.append(f"bounding box changed by {worst_size * 100.0:.1f}%")
    if abs(out.area_change) > 0.25:
        out.reasons.append(
            f"surface area changed by {out.area_change * 100.0:.1f}%"
        )
    diag0 = float(np.linalg.norm(size0))
    if diag0 > 0 and out.surface_max > 0.05 * diag0:
        out.reasons.append(
            f"surface deviation {out.surface_max:.2f} mm is over 5% of "
            f"the {diag0:.2f} mm size"
        )
    if out.channels_blocked:
        out.reasons.append(
            f"blocked {out.channels_blocked} of {out.channels_before} channel(s)"
        )
    out.acceptable = not out.reasons
    return out


def reconstruction_summary(assessment: ReconstructionAssessment) -> str:
    size_pct = max((abs(x) for x in assessment.size_change), default=0.0) * 100.0
    parts = [
        f"size ±{size_pct:.1f}%",
        f"area {assessment.area_change * 100.0:+.1f}%",
        f"surface p95 {assessment.surface_p95:.2f} mm "
        f"(max {assessment.surface_max:.2f})",
    ]
    if assessment.channels_before:
        parts.append(
            f"channels blocked {assessment.channels_blocked}/"
            f"{assessment.channels_before}"
        )
    if assessment.reasons:
        parts.append("; ".join(assessment.reasons))
    return ", ".join(parts)


def _cotangent_laplacian(vertices: np.ndarray, faces: np.ndarray):
    """Row-normalised cotangent weights; negative cotangents are clamped to 0."""
    n_vertices = len(vertices)
    tri = vertices[faces]
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    for k in range(3):
        i = (k + 1) % 3
        j = (k + 2) % 3
        u = tri[:, i] - tri[:, k]
        w = tri[:, j] - tri[:, k]
        cross = np.linalg.norm(np.cross(u, w), axis=1)
        cot = np.maximum(
            np.einsum("ij,ij->i", u, w) / np.maximum(cross, 1e-12), 0.0
        )
        rows += [faces[:, i], faces[:, j]]
        cols += [faces[:, j], faces[:, i]]
        vals += [0.5 * cot, 0.5 * cot]
    weights = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_vertices, n_vertices),
    ).tocsr()
    total = np.asarray(weights.sum(axis=1)).ravel()
    isolated = total <= 0
    inv = np.where(isolated, 1.0, 1.0 / np.maximum(total, 1e-12))
    lap = diags(inv) @ weights
    if isolated.any():
        lap = lap + diags(isolated.astype(np.float64))
    return lap


def _face_variation(
    n_faces: int, fa: np.ndarray, fb: np.ndarray, angle: np.ndarray
) -> np.ndarray:
    """Median dihedral angle of each face with its edge neighbours."""
    rows = np.concatenate([fa, fb])
    vals = np.concatenate([angle, angle])
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    vals = vals[order]
    counts = np.bincount(rows, minlength=n_faces)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    maxdeg = int(counts.max()) if len(counts) else 0
    if maxdeg == 0:
        return np.zeros(n_faces, dtype=np.float64)
    if maxdeg <= 16:
        slot = np.arange(len(rows)) - np.repeat(starts, counts)
        table = np.full((n_faces, maxdeg), np.inf, dtype=np.float64)
        table[rows, slot] = vals
        table.sort(axis=1)
        lo = np.maximum((counts - 1) // 2, 0)
        hi = np.maximum(counts // 2, 0)
        index = np.arange(n_faces)
        median = 0.5 * (table[index, lo] + table[index, hi])
        return np.where(counts > 0, median, 0.0)
    result = np.zeros(n_faces, dtype=np.float64)
    for fid in np.flatnonzero(counts):
        s = int(starts[fid])
        result[fid] = float(np.median(vals[s : s + int(counts[fid])]))
    return result


def _feature_vertex_mask(
    vertices: np.ndarray,
    faces: np.ndarray,
    crease_deg: float = 35.0,
    max_variation_deg: float = 15.0,
    ring: int = 1,
) -> np.ndarray:
    """Vertices on sharp creases, boundaries and seams, grown by `ring` face rings."""
    n_vertices = len(vertices)
    mask = np.zeros(n_vertices, dtype=bool)
    keys, fids = _edge_neighbors(faces, n_vertices)
    if not len(keys):
        return mask
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    counts = np.diff(np.r_[starts, len(keys)])
    edges = [keys[starts[counts != 2]]]
    two = starts[counts == 2]
    if len(two):
        unit, _ = _face_normals(vertices, faces)
        fa = fids[two]
        fb = fids[two + 1]
        dots = np.clip(np.abs(np.einsum("ij,ij->i", unit[fa], unit[fb])), -1.0, 1.0)
        angle = np.degrees(np.arccos(dots))
        sharp = angle > crease_deg
        if sharp.any():
            # A real crease separates two locally flat sides; noise makes the
            # faces around an edge rough, so drop candidates without flat sides.
            variation = _face_variation(len(faces), fa, fb, angle)
            filtered = (
                sharp
                & (variation[fa] <= max_variation_deg)
                & (variation[fb] <= max_variation_deg)
            )
            if filtered.any():
                sharp = filtered
        edges.append(keys[two][sharp])
    edges = np.concatenate(edges)
    mask[edges // n_vertices] = True
    mask[edges % n_vertices] = True
    for _ in range(int(ring)):
        grown = mask[faces].any(axis=1)
        mask[faces[grown].ravel()] = True
    return mask


def taubin_smooth(
    mesh: Mesh,
    iterations: int = 10,
    lamb: float = 0.5,
    mu: float = -0.53,
    vertex_mask: np.ndarray | None = None,
    crease_deg: float | None = 35.0,
    max_variation_deg: float = 15.0,
    ring: int = 1,
) -> Mesh:
    """Taubin smoothing with cotangent weights that keeps sharp edges in place.

    Vertices on creases (dihedral above `crease_deg` between two locally flat
    sides), open boundaries and non-manifold seams are pinned, together with
    `ring` face rings around them, so shape, size and sharp edges survive.
    """
    v = np.array(mesh.vertices, dtype=np.float64, copy=True)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0 or int(iterations) <= 0:
        return Mesh(v, mesh.faces.copy(), mesh.source)
    movable = (
        np.ones(len(v), dtype=bool)
        if vertex_mask is None
        else np.asarray(vertex_mask, dtype=bool).copy()
    )
    if crease_deg is not None:
        movable &= ~_feature_vertex_mask(
            v, f, float(crease_deg), max_variation_deg, ring
        )
    idx = np.flatnonzero(movable)
    if not len(idx):
        return Mesh(v, mesh.faces.copy(), mesh.source)
    lap = _cotangent_laplacian(v, f)
    for _ in range(int(iterations)):
        avg = lap @ v
        v[idx] += lamb * (avg[idx] - v[idx])
        avg = lap @ v
        v[idx] += mu * (avg[idx] - v[idx])
    return Mesh(v, mesh.faces.copy(), mesh.source)


def denoise_mesh(
    mesh: Mesh,
    iterations: int = 10,
    allowed_vertex_mask: np.ndarray | None = None,
    group: int = 2,
) -> tuple[Mesh, int]:
    """Remove systematic surface noise locally while pinning sharp shape.

    Spikes are handled separately by spike_vertex_mask/remove_spikes. Noise is
    detected on free faces by local normal variation, including a statistical
    tail for low-amplitude noise, then grown through face adjacency only so it
    cannot jump across a narrow gap. Sharp creases, open boundaries, planar
    landing patches and vertices outside allowed_vertex_mask stay fixed.
    """
    v, f = validate_mesh(mesh.vertices, mesh.faces)
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    limit = int(iterations)
    allowed = validate_mask(allowed_vertex_mask, len(v), "allowed_vertex_mask")
    if len(v) == 0 or len(f) == 0 or limit <= 0:
        return mesh.copy(), 0
    protected = _feature_vertex_mask(v, f)
    flat = planar_face_mask(mesh)
    if flat.any():
        protected[np.unique(f[flat])] = True
    if allowed is not None:
        protected |= ~allowed
    rough = rough_face_mask(mesh)
    if not rough.any():
        return mesh.copy(), 0
    unit, _ = _face_normals(v, f)
    fa, fb = _face_adjacency(f, len(v))
    if not len(fa):
        return mesh.copy(), 0
    dots = np.clip(np.einsum("ij,ij->i", unit[fa], unit[fb]), -1.0, 1.0)
    variation = _face_variation(
        len(f), fa, fb, np.degrees(np.arccos(dots))
    )
    free = ~protected[f].any(axis=1)
    if not free.any():
        return mesh.copy(), 0
    median = float(np.median(variation[free]))
    widespread = median > 5.0 and float(rough.mean()) >= 0.05
    if widespread:
        selected = free.copy()
    else:
        noisy = rough.copy()
        if median > 1e-9:
            noisy |= variation > 2.0 * median
        selected = noisy & free
    add = np.zeros(len(f), dtype=bool)
    touch = selected[fa] | selected[fb]
    add[fa[touch]] = True
    add[fb[touch]] = True
    selected |= add & free
    movable = np.zeros(len(v), dtype=bool)
    movable[np.unique(f[selected])] = True
    movable &= ~protected
    if not movable.any():
        return mesh.copy(), 0

    def error(m: Mesh) -> float:
        unit_now, _ = _face_normals(m.vertices, m.faces)
        dots_now = np.clip(
            np.einsum("ij,ij->i", unit_now[fa], unit_now[fb]), -1.0, 1.0
        )
        angles_now = np.degrees(np.arccos(dots_now))
        variation_now = _face_variation(len(f), fa, fb, angles_now)
        return float(variation_now[selected].mean())

    current = mesh
    best = mesh
    best_error = error(current)
    initial_rough = int(rough.sum())
    used = 0
    step_size = max(1, int(group))
    while used < limit:
        step = min(step_size, limit - used)
        candidate = taubin_smooth(
            current,
            iterations=step,
            vertex_mask=movable,
            crease_deg=None,
        )
        candidate_error = error(candidate)
        candidate_rough = int(rough_face_mask(candidate).sum())
        if widespread:
            gain = candidate_error < best_error * 0.999
        else:
            gain = candidate_error < best_error * 0.95
        # Accept a modest gain only when the rough region is mostly cleared;
        # otherwise demand a large gain so a repeated repair does not drift.
        strong = (
            candidate_rough <= initial_rough * 0.75
            or candidate_error < best_error * 0.75
        )
        if gain and strong:
            best = candidate
            best_error = candidate_error
            current = candidate
            used += step
        else:
            break
    return best, used


def delete_faces(mesh: Mesh, face_mask: np.ndarray) -> Mesh:
    keep = ~np.asarray(face_mask, dtype=bool)
    faces = mesh.faces[keep]
    if len(faces) == 0:
        raise ValueError("Cannot delete all faces")
    v, f = _compact(mesh.vertices, faces)
    return Mesh(v, f, mesh.source)


def smooth_selected(
    mesh: Mesh,
    face_mask: np.ndarray,
    iterations: int = 10,
    crease_deg: float | None = 35.0,
) -> Mesh:
    mask = np.asarray(face_mask, dtype=bool)
    if not mask.any():
        return mesh.copy()
    vertex_mask = np.zeros(len(mesh.vertices), dtype=bool)
    vertex_mask[np.unique(mesh.faces[mask])] = True
    return taubin_smooth(
        mesh,
        iterations=iterations,
        vertex_mask=vertex_mask,
        crease_deg=crease_deg,
    )


def place_on_bed(mesh: Mesh) -> Mesh:
    v = mesh.vertices.copy()
    v -= v.min(axis=0)
    center = (v.max(axis=0) + v.min(axis=0)) / 2.0
    v[:, 0] -= center[0]
    v[:, 1] -= center[1]
    return Mesh(v, mesh.faces.copy(), mesh.source)


def transform_mesh(
    mesh: Mesh,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
) -> Mesh:
    off = np.asarray(offset, dtype=np.float64)
    ang = np.asarray(rotation, dtype=np.float64)
    if off.shape != (3,) or ang.shape != (3,):
        raise ValueError("Offset and rotation need three values")
    if not (np.all(np.isfinite(off)) and np.all(np.isfinite(ang))):
        raise ValueError("Offset and rotation must be finite")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Scale must be positive")
    v = mesh.vertices.astype(np.float64, copy=True)
    if v.size:
        pivot = (v.max(axis=0) + v.min(axis=0)) / 2.0
        p = v - pivot
        for axis, deg in enumerate(ang):
            if deg == 0.0:
                continue
            rad = deg * np.pi / 180.0
            c, s = np.cos(rad), np.sin(rad)
            j = (axis + 1) % 3
            k = (axis + 2) % 3
            a = p[:, j].copy()
            b = p[:, k].copy()
            p[:, j] = a * c - b * s
            p[:, k] = a * s + b * c
        v = p * scale + pivot + off
    return Mesh(v, mesh.faces.copy(), mesh.source)


def _ear_clip(points2d: np.ndarray, forbidden: set[int] | None = None) -> list[tuple[int, int, int]]:
    n = len(points2d)
    if n < 3:
        return []
    pts = np.asarray(points2d, dtype=np.float64)
    area = 0.5 * np.sum(
        pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]
    )
    rem = np.arange(n, dtype=np.int64)
    if area < 0:
        rem = rem[::-1].copy()
    triangles: list[tuple[int, int, int]] = []
    guard = 0
    while len(rem) > 3 and guard < n * n:
        guard += 1
        m = len(rem)
        p = pts[rem]
        prev = np.roll(p, 1, axis=0)
        nxt = np.roll(p, -1, axis=0)
        cross = (p[:, 0] - prev[:, 0]) * (nxt[:, 1] - prev[:, 1]) - (
            p[:, 1] - prev[:, 1]
        ) * (nxt[:, 0] - prev[:, 0])
        found = -1
        for k in np.flatnonzero(cross > 1e-14):
            if forbidden is not None:
                a, b = int(rem[k - 1]), int(rem[(k + 1) % m])
                if min(a, b) * n + max(a, b) in forbidden:
                    continue
            a, b, c = prev[k], p[k], nxt[k]
            d1 = (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])
            d2 = (c[0] - b[0]) * (p[:, 1] - b[1]) - (c[1] - b[1]) * (p[:, 0] - b[0])
            d3 = (a[0] - c[0]) * (p[:, 1] - c[1]) - (a[1] - c[1]) * (p[:, 0] - c[0])
            inside = (d1 > 0) & (d2 > 0) & (d3 > 0)
            inside[k] = False
            inside[k - 1] = False
            inside[(k + 1) % m] = False
            if not inside.any():
                found = int(k)
                break
        if found < 0:
            break
        triangles.append((int(rem[found - 1]), int(rem[found]), int(rem[(found + 1) % m])))
        rem = np.delete(rem, found)
    if len(rem) == 3:
        triangles.append((int(rem[0]), int(rem[1]), int(rem[2])))
    elif len(rem) > 3:
        for k in range(1, len(rem) - 1):
            triangles.append((int(rem[0]), int(rem[k]), int(rem[k + 1])))
    return triangles


def _min_area_triangulation(pts: np.ndarray, forbidden: set[int]) -> list[tuple[int, int, int]]:
    """Triangulate a non-planar loop in 3D by minimum total area.

    Used when the loop cannot be flattened without the projection crossing
    itself. Dynamic programming over the loop's polygon intervals; returns
    index triples into ``pts`` (loop order) or an empty list if the loop is
    too large or no valid split exists.
    """
    n = len(pts)
    if n < 3 or n > 400:
        return []
    p = np.asarray(pts, dtype=np.float64)
    forb = np.zeros((n, n), dtype=bool)
    for key in forbidden:
        a, b = divmod(int(key), n)
        if b > a + 1 and not (a == 0 and b == n - 1):
            forb[a, b] = True
            forb[b, a] = True
    dp = np.full((n, n), np.inf)
    split = np.full((n, n), -1, dtype=np.int32)
    idx = np.arange(n - 1)
    dp[idx, idx + 1] = 0.0
    for length in range(2, n):
        for i in range(0, n - length):
            j = i + length
            if forb[i, j]:
                continue
            ks = np.arange(i + 1, j)
            areas = 0.5 * np.linalg.norm(
                np.cross(p[ks] - p[i], p[j] - p[i]), axis=1
            )
            costs = dp[i, ks] + dp[ks, j] + areas
            costs[forb[i, ks] | forb[ks, j]] = np.inf
            k = int(np.argmin(costs))
            if np.isfinite(costs[k]):
                dp[i, j] = costs[k]
                split[i, j] = ks[k]
    if not np.isfinite(dp[0, n - 1]):
        return []
    tris: list[tuple[int, int, int]] = []
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        k = int(split[i, j])
        if k < 0:
            continue
        tris.append((i, k, j))
        stack.append((i, k))
        stack.append((k, j))
    return tris


def _boundary_directed_edges(faces: np.ndarray, n_vertices: int) -> set[tuple[int, int]]:
    u, v, und_inv, und_counts, _, _ = _unique_edges(faces, n_vertices)
    boundary_mask = und_counts[und_inv] == 1
    return set(zip(u[boundary_mask].tolist(), v[boundary_mask].tolist()))


def _face_normals(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cache_key = (array_signature(vertices), array_signature(faces))
    hit = _NORMAL_CACHE.get(cache_key)
    if hit is not None:
        unit, area = hit
        return unit.copy(), area.copy()
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    unit = np.divide(cross, np.where(length[:, None] > 0, length[:, None], 1.0))
    area = 0.5 * length
    _NORMAL_CACHE.put(cache_key, (unit, area))
    return unit, area


def _edge_faces(faces: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    e0 = faces[:, [0, 1, 2]].ravel()
    e1 = faces[:, [1, 2, 0]].ravel()
    keys = e0.astype(np.int64) * n_vertices + e1
    order = np.argsort(keys)
    fids = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    return keys[order], fids[order]


def _edge_neighbors(faces: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    cache_key = (array_signature(faces), int(n_vertices))
    hit = _EDGE_CACHE.get(cache_key)
    if hit is not None:
        keys, fids = hit
        return keys.copy(), fids.copy()
    e0 = faces[:, [0, 1, 2]].ravel()
    e1 = faces[:, [1, 2, 0]].ravel()
    keys = np.minimum(e0, e1).astype(np.int64) * n_vertices + np.maximum(e0, e1)
    order = np.argsort(keys)
    fids = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    keys, fids = keys[order], fids[order]
    _EDGE_CACHE.put(cache_key, (keys, fids))
    return keys.copy(), fids.copy()


class _FillIndex:
    """Edge and normal lookups built once and shared across all holes of a pass."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.n_vertices = len(vertices)
        self.unit, self.area = _face_normals(vertices, faces)
        tri = vertices[faces]
        self.face_lo = tri.min(axis=1)
        self.face_hi = tri.max(axis=1)
        self.keys, self.fids = _edge_faces(faces, self.n_vertices)
        self.und_keys, self.und_fids = _edge_neighbors(faces, self.n_vertices)
        self.directed = _boundary_directed_edges(faces, self.n_vertices)

    def remove_loop_edges(self, loop: list[int]) -> None:
        n = len(loop)
        for i in range(n):
            a, b = loop[i], loop[(i + 1) % n]
            self.directed.discard((a, b))
            self.directed.discard((b, a))


def _loop_adjacent_faces(
    faces: np.ndarray,
    n_vertices: int,
    loop: np.ndarray,
    edge_index: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    keys, fids = edge_index if edge_index is not None else _edge_faces(faces, n_vertices)
    la = np.asarray(loop, dtype=np.int64)
    lb = np.roll(la, -1)
    k1 = la * n_vertices + lb
    k2 = lb * n_vertices + la
    p1 = np.minimum(np.searchsorted(keys, k1), len(keys) - 1)
    p2 = np.minimum(np.searchsorted(keys, k2), len(keys) - 1)
    f1 = np.where(keys[p1] == k1, fids[p1], -1)
    f2 = np.where(keys[p2] == k2, fids[p2], -1)
    adj = np.where(f1 >= 0, f1, f2)
    return np.unique(adj[adj >= 0])


def _loop_face_normals(
    faces: np.ndarray,
    loop: np.ndarray,
    adj: np.ndarray,
    unit: np.ndarray,
    area: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    vnorm = np.zeros((len(loop), 3))
    varea = np.zeros(len(loop))
    index = {int(v): i for i, v in enumerate(loop)}
    for fi in adj:
        w = unit[fi] * area[fi]
        for a in faces[fi]:
            i = index.get(int(a))
            if i is not None:
                vnorm[i] += w
                varea[i] += area[fi]
    return vnorm, varea


def _loop_plane(
    pts: np.ndarray, vnorm: np.ndarray, varea: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    tol = max(1e-9, 0.02 * diag)
    total = float(varea.sum())
    s = vnorm.sum(axis=0)
    sn = float(np.linalg.norm(s))
    if total > 0 and sn >= 0.25 * total:
        nrm = s / sn
        aligned = (vnorm @ nrm) > 0.5 * np.linalg.norm(vnorm, axis=1)
        aligned &= varea > 0
        rim = pts[aligned] if int(aligned.sum()) >= 3 else pts
        c = rim.mean(axis=0)
        nrm = vnorm[aligned].sum(axis=0) if aligned.any() else nrm
        nrm = nrm / np.linalg.norm(nrm)
        c = c + np.median((rim - c) @ nrm) * nrm
        return c, nrm, tol
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[2], tol


def _loop_edge_faces(
    faces: np.ndarray,
    n_vertices: int,
    loop: np.ndarray,
    edge_index: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    keys, fids = edge_index if edge_index is not None else _edge_faces(faces, n_vertices)
    la = np.asarray(loop, dtype=np.int64)
    lb = np.roll(la, -1)
    k1 = la * n_vertices + lb
    k2 = lb * n_vertices + la
    p1 = np.minimum(np.searchsorted(keys, k1), len(keys) - 1)
    p2 = np.minimum(np.searchsorted(keys, k2), len(keys) - 1)
    f1 = np.where(keys[p1] == k1, fids[p1], -1)
    f2 = np.where(keys[p2] == k2, fids[p2], -1)
    return np.where(f1 >= 0, f1, f2)


def _angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    la = np.linalg.norm(a, axis=-1)
    lb = np.linalg.norm(b, axis=-1)
    den = np.maximum(la * lb, 1e-18)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1) / den, -1.0, 1.0)))


def _normal_clusters(en: np.ndarray, valid: np.ndarray, threshold: float = 20.0) -> np.ndarray:
    centers: list[np.ndarray] = []
    labels = np.full(len(en), -1, dtype=np.int64)
    for i in range(len(en)):
        if not valid[i]:
            continue
        nrm = en[i]
        best = -1
        best_ang = 180.0
        for j, c in enumerate(centers):
            ang = float(np.degrees(np.arccos(np.clip(float(nrm @ c), -1.0, 1.0))))
            if ang < best_ang:
                best_ang = ang
                best = j
        if best >= 0 and best_ang <= threshold:
            labels[i] = best
            s = centers[best] + nrm
            ns = float(np.linalg.norm(s))
            centers[best] = s / ns if ns > 1e-12 else centers[best]
        else:
            labels[i] = len(centers)
            centers.append(nrm.copy())
    return labels


def _loop_surface_info(
    vertices: np.ndarray,
    faces: np.ndarray,
    loop_arr: np.ndarray,
    adj: np.ndarray,
    unit: np.ndarray,
    area: np.ndarray,
    edge_index: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    pts = vertices[loop_arr]
    n = len(loop_arr)
    ef = _loop_edge_faces(faces, len(vertices), loop_arr, edge_index)
    valid = ef >= 0
    en = np.zeros((n, 3), dtype=np.float64)
    ea = np.zeros(n, dtype=np.float64)
    if valid.any():
        en[valid] = unit[ef[valid]]
        ea[valid] = area[ef[valid]]
    total = float(ea.sum())
    mean = np.zeros(3, dtype=np.float64)
    if total > 0:
        mean = (en * ea[:, None]).sum(axis=0)
        mn = float(np.linalg.norm(mean))
        mean = mean / mn if mn > 1e-12 else np.zeros(3)
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    nrm = vt[2]
    if float(mean @ nrm) < 0:
        nrm = -nrm
    if float(np.linalg.norm(mean)) < 0.5:
        mean = nrm
    e1 = vt[0] - float(vt[0] @ nrm) * nrm
    el = float(np.linalg.norm(e1))
    if el < 1e-9:
        e1 = vt[1] - float(vt[1] @ nrm) * nrm
        el = float(np.linalg.norm(e1))
    e1 = e1 / max(el, 1e-12)
    e2 = np.cross(nrm, e1)
    spread = float(np.max(_angle_between(en[valid], mean))) if valid.any() else 0.0
    consec = 0.0
    if valid.any():
        nxt = np.roll(np.arange(n), -1)
        both = valid & valid[nxt]
        if both.any():
            consec = float(np.max(_angle_between(en[both], en[nxt[both]])))
    tri = vertices[faces[adj]]
    edges = np.concatenate(
        [
            np.linalg.norm(tri[:, 0] - tri[:, 1], axis=1),
            np.linalg.norm(tri[:, 1] - tri[:, 2], axis=1),
            np.linalg.norm(tri[:, 2] - tri[:, 0], axis=1),
        ]
    )
    edges = edges[edges > 0]
    h = float(np.median(edges)) if len(edges) else 0.0
    ring1 = np.setdiff1d(np.unique(faces[adj]), loop_arr)
    ring1_pts = vertices[ring1] if len(ring1) else np.zeros((0, 3), dtype=np.float64)
    plane_res = float(np.max(np.abs((pts - c) @ nrm))) if n else 0.0
    sc = max(
        float(np.max(np.linalg.norm((pts - c) - ((pts - c) @ nrm)[:, None] * nrm, axis=1))),
        h,
        1e-9,
    )
    rp = np.vstack([pts, ring1_pts]) if len(ring1_pts) else pts
    x = (rp - c) @ e1
    y = (rp - c) @ e2
    z = (rp - c) @ nrm
    u = x / sc
    v = y / sc
    rows = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
    rhs = z / sc
    wpos = np.ones(len(rp), dtype=np.float64)
    wpos[:n] = 1.5
    rows_w = rows * wpos[:, None]
    rhs_w = rhs * wpos
    vnorm, varea = _loop_face_normals(faces, loop_arr, adj, unit, area)
    vlen = np.linalg.norm(vnorm, axis=1)
    okn = (vlen > 1e-12) & (varea > 0)
    if okn.any():
        nn = vnorm[okn] / vlen[okn, None]
        nu = nn @ e1
        nv = nn @ e2
        nw = nn @ nrm
        okn2 = np.abs(nw) > 0.2
        if okn2.any():
            uu = u[:n][okn][okn2]
            vv = v[:n][okn][okn2]
            an = np.zeros((2 * int(okn2.sum()), 6), dtype=np.float64)
            bn = np.zeros(2 * int(okn2.sum()), dtype=np.float64)
            an[0::2, 1] = 1.0
            an[0::2, 3] = 2.0 * uu
            an[0::2, 4] = vv
            an[1::2, 2] = 1.0
            an[1::2, 4] = uu
            an[1::2, 5] = 2.0 * vv
            bn[0::2] = -nu[okn][okn2] / nw[okn][okn2]
            bn[1::2] = -nv[okn][okn2] / nw[okn][okn2]
            rows_w = np.vstack([rows_w, an * 0.5])
            rhs_w = np.concatenate([rhs_w, bn * 0.5])
    coef, *_ = np.linalg.lstsq(rows_w, rhs_w, rcond=None)
    fu = coef[0] + coef[1] * u + coef[2] * v + coef[3] * u * u + coef[4] * u * v + coef[5] * v * v
    sag = float(np.max(np.abs((fu - coef[0]) * sc))) if len(fu) else 0.0
    labels = _normal_clusters(en, valid, 20.0)
    clusters = []
    if valid.all() and len(labels):
        for ci in range(int(labels.max()) + 1):
            mask = labels == ci
            if not mask.any():
                continue
            cvec = en[mask].mean(axis=0)
            cn = float(np.linalg.norm(cvec))
            cvec = cvec / cn if cn > 1e-12 else cvec
            spr = float(np.max(_angle_between(en[mask], cvec)))
            size = int(mask.sum())
            runs = int(np.sum(mask & ~np.roll(mask, 1)))
            clusters.append(
                {"id": ci, "normal": cvec, "spread": spr, "size": size, "runs": runs, "mask": mask}
            )
    trans = int(np.sum(labels != np.roll(labels, 1))) if len(labels) else 0
    return {
        "pts": pts,
        "c": c,
        "n": nrm,
        "e1": e1,
        "e2": e2,
        "sc": sc,
        "coef": coef,
        "mean_normal": mean,
        "spread": spread,
        "consec": consec,
        "h": h,
        "ring1": ring1,
        "plane_res": plane_res,
        "sag": sag,
        "edge_faces": ef,
        "edge_valid": valid,
        "clusters": clusters,
        "transitions": trans,
    }


def _quadric_point(info: dict, xy: np.ndarray) -> np.ndarray:
    xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
    sc = info["sc"]
    u = xy[:, 0] / sc
    v = xy[:, 1] / sc
    coef = info["coef"]
    z = sc * (
        coef[0] + coef[1] * u + coef[2] * v + coef[3] * u * u + coef[4] * u * v + coef[5] * v * v
    )
    return (
        info["c"][None, :]
        + xy[:, 0:1] * info["e1"][None, :]
        + xy[:, 1:2] * info["e2"][None, :]
        + z[:, None] * info["n"][None, :]
    )


def _quadric_normal(info: dict, xy: np.ndarray) -> np.ndarray:
    xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
    sc = info["sc"]
    u = xy[:, 0] / sc
    v = xy[:, 1] / sc
    coef = info["coef"]
    dzdu = coef[1] + 2.0 * coef[3] * u + coef[4] * v
    dzdv = coef[2] + coef[4] * u + 2.0 * coef[5] * v
    loc = np.column_stack([-dzdu, -dzdv, np.ones(len(xy))])
    loc /= np.linalg.norm(loc, axis=1, keepdims=True)
    return (
        loc[:, 0:1] * info["e1"][None, :]
        + loc[:, 1:2] * info["e2"][None, :]
        + loc[:, 2:3] * info["n"][None, :]
    )


def _polygon_inside(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    x = points[:, 0]
    y = points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    m = len(poly)
    for i in range(m):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % m]
        cond = ((y1 > y) != (y2 > y)) & (
            x < (x2 - x1) * (y - y1) / np.where(np.abs(y2 - y1) > 1e-30, y2 - y1, 1e-30) + x1
        )
        inside ^= cond
    return inside


def _polygon_distance(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.zeros(0, dtype=np.float64)
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ap = points[:, None, :] - a[None, :, :]
    den = np.maximum(np.sum(ab * ab, axis=1), 1e-30)
    t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / den[None, :], 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    return np.min(np.linalg.norm(points[:, None, :] - proj, axis=2), axis=1)


def _tri_min_angle(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    if len(tris) == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.full(len(tris), 180.0, dtype=np.float64)
    for k in range(3):
        a = points[tris[:, k]]
        b = points[tris[:, (k + 1) % 3]]
        c = points[tris[:, (k + 2) % 3]]
        ang = _angle_between(b - a, c - a)
        out = np.minimum(out, ang)
    return out


def _ear_clip_best(points2d: np.ndarray, forbidden: set[int] | None = None) -> list[tuple[int, int, int]]:
    n = len(points2d)
    if n < 3:
        return []
    pts = np.asarray(points2d, dtype=np.float64)
    area = 0.5 * np.sum(
        pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]
    )
    rem = np.arange(n, dtype=np.int64)
    if area < 0:
        rem = rem[::-1].copy()
    triangles: list[tuple[int, int, int]] = []
    guard = 0
    while len(rem) > 3 and guard < n * n:
        guard += 1
        m = len(rem)
        p = pts[rem]
        prev = np.roll(p, 1, axis=0)
        nxt = np.roll(p, -1, axis=0)
        cross = (p[:, 0] - prev[:, 0]) * (nxt[:, 1] - prev[:, 1]) - (
            p[:, 1] - prev[:, 1]
        ) * (nxt[:, 0] - prev[:, 0])
        best = -1
        best_score = -1.0
        for k in np.flatnonzero(cross > 1e-14):
            if forbidden is not None:
                a, b = int(rem[k - 1]), int(rem[(k + 1) % m])
                if min(a, b) * n + max(a, b) in forbidden:
                    continue
            a, b, c = prev[k], p[k], nxt[k]
            d1 = (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])
            d2 = (c[0] - b[0]) * (p[:, 1] - b[1]) - (c[1] - b[1]) * (p[:, 0] - b[0])
            d3 = (a[0] - c[0]) * (p[:, 1] - c[1]) - (a[1] - c[1]) * (p[:, 0] - c[0])
            inside = (d1 > 0) & (d2 > 0) & (d3 > 0)
            inside[k] = False
            inside[k - 1] = False
            inside[(k + 1) % m] = False
            if inside.any():
                continue
            tri_pts = np.array([a, b, c], dtype=np.float64)
            min_ang = float(np.min(_tri_min_angle(tri_pts, np.array([[0, 1, 2]]))))
            if min_ang > best_score:
                best_score = min_ang
                best = int(k)
        if best < 0:
            break
        triangles.append((int(rem[best - 1]), int(rem[best]), int(rem[(best + 1) % m])))
        rem = np.delete(rem, best)
    if len(rem) == 3:
        triangles.append((int(rem[0]), int(rem[1]), int(rem[2])))
    elif len(rem) > 3:
        for k in range(1, len(rem) - 1):
            triangles.append((int(rem[0]), int(rem[k]), int(rem[k + 1])))
    return triangles


def _delaunay_patch(
    p2: np.ndarray,
    spacing: float,
    forbidden: set[int] | None = None,
    max_points: int = 500,
) -> tuple[list[tuple[int, int, int]], np.ndarray] | None:
    n = len(p2)
    if n < 3:
        return None
    if n == 3:
        area = (p2[1, 0] - p2[0, 0]) * (p2[2, 1] - p2[0, 1]) - (
            p2[1, 1] - p2[0, 1]
        ) * (p2[2, 0] - p2[0, 0])
        tri = (0, 1, 2) if area >= 0 else (0, 2, 1)
        return [tri], np.zeros((0, 2), dtype=np.float64)
    s = max(float(spacing), 1e-9)
    minxy = p2.min(axis=0)
    maxxy = p2.max(axis=0)
    interior = np.zeros((0, 2), dtype=np.float64)
    for _ in range(12):
        if s <= 0:
            break
        rows = max(1, int(np.ceil((maxxy[1] - minxy[1]) / (s * np.sqrt(3.0) * 0.5))) + 1)
        cols = max(1, int(np.ceil((maxxy[0] - minxy[0]) / s)) + 1)
        ys = minxy[1] + np.arange(rows) * (s * np.sqrt(3.0) * 0.5)
        xs = minxy[0] + np.arange(cols) * s
        gx, gy = np.meshgrid(xs, ys)
        gx = gx + (np.arange(rows)[:, None] % 2) * (0.5 * s)
        cand = np.column_stack([gx.ravel(), gy.ravel()])
        inside = _polygon_inside(cand, p2)
        cand = cand[inside]
        if len(cand):
            dist = _polygon_distance(cand, p2)
            cand = cand[dist >= 0.42 * s]
        if len(cand) <= max_points:
            interior = cand
            break
        s *= 1.35
    allp = np.vstack([p2, interior]) if len(interior) else p2

    def is_boundary_pair(x: int, y: int) -> bool:
        d = abs(x - y) % n
        return d == 1 or d == n - 1

    forb: set[int] = set()
    if forbidden:
        for k in forbidden:
            lo, hi = divmod(int(k), n)
            if not is_boundary_pair(lo, hi):
                forb.add(int(k))
    tris: list[tuple[int, int, int]] = []
    edge_set: set[tuple[int, int]] = set()
    try:
        simp = Delaunay(allp).simplices.astype(np.int64)
    except Exception:
        simp = None
    bad = False
    if simp is not None:
        for tri in simp:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            pa, pb, pc = allp[a], allp[b], allp[c]
            cent = (pa + pb + pc) / 3.0
            if not _polygon_inside(cent[None, :], p2)[0]:
                continue
            ok = True
            for x, y in ((a, b), (b, c), (c, a)):
                mid = 0.5 * (allp[x] + allp[y])
                probe = mid + 0.05 * (cent - mid)
                if not _polygon_inside(probe[None, :], p2)[0]:
                    ok = False
                    break
            if not ok:
                continue
            area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if abs(area) <= 1e-14:
                bad = True
                break
            if area < 0:
                b, c = c, b
            for x, y in ((a, b), (b, c), (c, a)):
                if x < n and y < n and min(x, y) * n + max(x, y) in forb:
                    bad = True
                    break
            if bad:
                break
            tris.append((a, b, c))
            for x, y in ((a, b), (b, c), (c, a)):
                edge_set.add((min(x, y), max(x, y)))
        if not bad:
            for i in range(n):
                j = (i + 1) % n
                if (min(i, j), max(i, j)) not in edge_set:
                    bad = True
                    break
        if not bad:
            poly_area = 0.5 * abs(
                float(np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1]))
            )
            tri_area = 0.0
            for a, b, c in tris:
                pa, pb, pc = allp[a], allp[b], allp[c]
                tri_area += 0.5 * abs(
                    (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
                )
            if abs(tri_area - poly_area) > 1e-6 * max(poly_area, 1.0):
                bad = True
        else:
            bad = True
    if not bad and tris:
        return tris, interior

    base = _ear_clip_best(p2, forb)
    if len(base) != n - 2:
        return None
    work = [list(t) for t in base]
    eps = 1e-12 * max(float(np.ptp(p2[:, 0])), float(np.ptp(p2[:, 1])), 1.0) ** 2
    placed_ids: list[int] = []
    for idx in range(n, len(allp)):
        q = allp[idx]
        placed = False
        for k, (a, b, c) in enumerate(work):
            pa, pb, pc = allp[a], allp[b], allp[c]
            c1 = (pb[0] - pa[0]) * (q[1] - pa[1]) - (pb[1] - pa[1]) * (q[0] - pa[0])
            c2 = (pc[0] - pb[0]) * (q[1] - pb[1]) - (pc[1] - pb[1]) * (q[0] - pb[0])
            c3 = (pa[0] - pc[0]) * (q[1] - pc[1]) - (pa[1] - pc[1]) * (q[0] - pc[0])
            if c1 > eps and c2 > eps and c3 > eps:
                work[k] = [a, b, idx]
                work.append([b, c, idx])
                work.append([c, a, idx])
                placed = True
                placed_ids.append(idx)
                break
        if not placed:
            continue
    if len(placed_ids) < len(interior):
        keep = [n + i for i in range(len(interior)) if (n + i) in set(placed_ids)]
        remap = {old: new for new, old in enumerate(list(range(n)) + keep)}
        work = [[remap[x] for x in t] for t in work]
        interior = interior[[old - n for old in keep]]
        allp = np.vstack([p2, interior]) if len(interior) else p2
    for _ in range(max(4, 4 * len(work))):
        edges: dict[tuple[int, int], list[int]] = {}
        for ti, (a, b, c) in enumerate(work):
            for x, y in ((a, b), (b, c), (c, a)):
                edges.setdefault((min(x, y), max(x, y)), []).append(ti)
        flipped = False
        for (u, v), owners in edges.items():
            if len(owners) != 2:
                continue
            t1, t2 = owners
            a1, b1, c1 = work[t1]
            a2, b2, c2 = work[t2]

            def _orient(tri: list[int]) -> tuple[int, int, int]:
                x, y, z = tri
                if {x, y} == {u, v}:
                    return x, y, z
                if {y, z} == {u, v}:
                    return y, z, x
                return z, x, y

            a, b, c = _orient([a1, b1, c1])
            a2, b2, d = _orient([a2, b2, c2])
            if (a2, b2) != (b, a):
                continue
            pa, pb, pc, pd = allp[a], allp[b], allp[c], allp[d]
            o1 = (pd[0] - pa[0]) * (pc[1] - pa[1]) - (pd[1] - pa[1]) * (pc[0] - pa[0])
            o2 = (pb[0] - pd[0]) * (pc[1] - pd[1]) - (pb[1] - pd[1]) * (pc[0] - pd[0])
            if o1 <= eps or o2 <= eps:
                continue
            adx, ady = pa[0] - pd[0], pa[1] - pd[1]
            bdx, bdy = pb[0] - pd[0], pb[1] - pd[1]
            cdx, cdy = pc[0] - pd[0], pc[1] - pd[1]
            det = (
                (adx * adx + ady * ady) * (bdx * cdy - bdy * cdx)
                - (bdx * bdx + bdy * bdy) * (adx * cdy - ady * cdx)
                + (cdx * cdx + cdy * cdy) * (adx * bdy - ady * bdx)
            )
            if det <= eps:
                continue
            if c < n and d < n and min(c, d) * n + max(c, d) in forb:
                continue
            work[t1] = [a, d, c]
            work[t2] = [d, b, c]
            flipped = True
            break
        if not flipped:
            break
    out_tris: list[tuple[int, int, int]] = []
    for a, b, c in work:
        pa, pb, pc = allp[a], allp[b], allp[c]
        area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if abs(area) <= 1e-14:
            continue
        if area < 0:
            b, c = c, b
        out_tris.append((int(a), int(b), int(c)))
    if len(out_tris) != n - 2 + 2 * len(interior):
        return None
    return out_tris, interior


def _segment_triangle_cross(
    p0: np.ndarray,
    p1: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    eps: float = 1e-9,
) -> np.ndarray:
    n = np.cross(b - a, c - a)
    denom = np.sum((p1 - p0) * n, axis=1)
    scale = np.maximum(np.linalg.norm(p1 - p0, axis=1) * np.linalg.norm(n, axis=1), 1e-30)
    ok = np.abs(denom) > eps * scale
    t = np.zeros(len(p0), dtype=np.float64)
    t[ok] = np.sum((a[ok] - p0[ok]) * n[ok], axis=1) / denom[ok]
    ok &= (t > eps) & (t < 1.0 - eps)
    if not ok.any():
        return ok
    x = p0 + t[:, None] * (p1 - p0)
    v0 = b - a
    v1 = c - a
    v2 = x - a
    d00 = np.sum(v0 * v0, axis=1)
    d01 = np.sum(v0 * v1, axis=1)
    d11 = np.sum(v1 * v1, axis=1)
    d20 = np.sum(v2 * v0, axis=1)
    d21 = np.sum(v2 * v1, axis=1)
    den = d00 * d11 - d01 * d01
    good = np.abs(den) > 1e-30
    v = np.zeros(len(p0), dtype=np.float64)
    w = np.zeros(len(p0), dtype=np.float64)
    v[good] = (d11[good] * d20[good] - d01[good] * d21[good]) / den[good]
    w[good] = (d00[good] * d21[good] - d01[good] * d20[good]) / den[good]
    ok &= good & (v > eps) & (w > eps) & (v + w < 1.0 - eps)
    return ok


def _triangles_proper_cross(
    va: np.ndarray,
    fa: np.ndarray,
    vb: np.ndarray,
    fb: np.ndarray,
    chunk: int = 20000,
) -> bool:
    if len(fa) == 0 or len(fb) == 0:
        return False
    ta = va[fa]
    tb = vb[fb]
    ca = ta.mean(axis=1)
    cb = tb.mean(axis=1)
    amin = ta.min(axis=1)
    amax = ta.max(axis=1)
    bmin = tb.min(axis=1)
    bmax = tb.max(axis=1)
    eps = 1e-9
    for start in range(0, len(fa), chunk):
        ia = np.arange(start, min(start + chunk, len(fa)))
        lo = np.maximum(amin[ia, None, :], bmin[None, :, :])
        hi = np.minimum(amax[ia, None, :], bmax[None, :, :])
        overlap = np.all(hi >= lo - eps, axis=2)
        ii, jj = np.nonzero(overlap)
        if len(ii) == 0:
            continue
        ii = ia[ii]
        # skip pairs that share two or more vertices (adjacent triangles)
        sa = fa[ii]
        sb = fb[jj]
        shared = (sa[:, :, None] == sb[:, None, :]).sum(axis=(1, 2))
        keep = shared < 2
        ii = ii[keep]
        jj = jj[keep]
        if len(ii) == 0:
            continue
        for k in range(3):
            p0 = ta[ii, k]
            p1 = ta[ii, (k + 1) % 3]
            for m in range(3):
                a = tb[jj, m]
                b = tb[jj, (m + 1) % 3]
                c = tb[jj, (m + 2) % 3]
                hit = _segment_triangle_cross(p0, p1, a, b, c)
                if hit.any():
                    return True
                p0b = tb[jj, m]
                p1b = tb[jj, (m + 1) % 3]
                a2 = ta[ii, k]
                b2 = ta[ii, (k + 1) % 3]
                c2 = ta[ii, (k + 2) % 3]
                hit = _segment_triangle_cross(p0b, p1b, a2, b2, c2)
                if hit.any():
                    return True
    return False


def _patch_candidate(
    vertices: np.ndarray,
    faces: np.ndarray,
    loop: list[int],
    tris_local: list[tuple[int, int, int]],
    new_points: np.ndarray,
    directed_boundary: set[tuple[int, int]],
    expected: np.ndarray | None = None,
    side_ids: np.ndarray | None = None,
) -> dict | None:
    n = len(loop)
    base = len(vertices)
    new_points = np.asarray(new_points, dtype=np.float64)
    v2 = np.vstack([vertices, new_points]) if len(new_points) else vertices
    if not tris_local:
        return None
    faces_local = np.asarray(tris_local, dtype=np.int64)
    loop_arr = np.asarray(loop, dtype=np.int64)
    mapped = base + faces_local - n
    mask = faces_local < n
    mapped[mask] = loop_arr[faces_local[mask]]
    same = 0
    opposite = 0
    for tri in mapped.tolist():
        a, b, c = tri
        for edge in ((a, b), (b, c), (c, a)):
            if edge in directed_boundary:
                same += 1
            elif (edge[1], edge[0]) in directed_boundary:
                opposite += 1
    if same > opposite:
        mapped[:, [1, 2]] = mapped[:, [2, 1]]
        if side_ids is not None:
            side_ids = np.asarray(side_ids, dtype=np.int64)
    if len(mapped) == 0:
        return None
    return {
        "vertices": v2,
        "new_faces": mapped,
        "new_count": len(new_points),
        "base": base,
        "expected": expected,
        "side_ids": side_ids,
    }


def _candidate_metrics(
    cand: dict,
    faces: np.ndarray,
    loop: list[int],
    wall_normals: np.ndarray,
    wall_valid: np.ndarray,
    info: dict | None,
    surface_kind: str,
    h: float,
) -> dict | None:
    v2 = cand["vertices"]
    nf = cand["new_faces"]
    tri = v2[nf]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    eps_area = 1e-10 * max(h * h, 1e-12)
    if len(area) == 0 or np.any(area <= eps_area):
        return None
    unit = cross / (2.0 * area[:, None])
    if cand["expected"] is not None:
        exp = np.asarray(cand["expected"], dtype=np.float64)
        if len(exp) != len(nf):
            return None
        if np.any(np.sum(unit * exp, axis=1) <= 0.0):
            return None
    nloop = len(loop)
    seam_err = []
    loop_arr = np.asarray(loop, dtype=np.int64)
    for i in range(nloop):
        a = int(loop_arr[i])
        b = int(loop_arr[(i + 1) % nloop])
        if not wall_valid[i]:
            continue
        hit = -1
        for fi in range(len(nf)):
            f = nf[fi]
            if (f == a).any() and (f == b).any():
                hit = fi
                break
        if hit >= 0:
            seam_err.append(float(_angle_between(unit[hit][None, :], wall_normals[i][None, :])[0]))
    seam_p95 = float(np.percentile(seam_err, 95)) if seam_err else 0.0
    mins = np.full(len(nf), 180.0, dtype=np.float64)
    for k in range(3):
        p0 = tri[:, k]
        p1 = tri[:, (k + 1) % 3]
        p2 = tri[:, (k + 2) % 3]
        mins = np.minimum(mins, _angle_between(p1 - p0, p2 - p0))
    dev = 0.0
    if info is not None and surface_kind in ("curved", "planar"):
        cent = tri.mean(axis=1)
        if surface_kind == "curved":
            c = info["c"]
            e1 = info["e1"]
            e2 = info["e2"]
            n = info["n"]
            x = (cent - c) @ e1
            y = (cent - c) @ e2
            z = (cent - c) @ n
            sc = info["sc"]
            u = x / sc
            vv = y / sc
            co = info["coef"]
            fz = sc * (
                co[0] + co[1] * u + co[2] * vv + co[3] * u * u + co[4] * u * vv + co[5] * vv * vv
            )
            dev = float(np.percentile(np.abs(z - fz), 95))
        else:
            c = info["c"]
            n = info["n"]
            dev = float(np.percentile(np.abs((cent - c) @ n), 95))
    score = float(np.mean(mins)) / 60.0 - seam_p95 / 30.0 - dev / max(h, 1e-9)
    return {
        "score": score,
        "seam_p95": seam_p95,
        "dev_p95": dev,
        "shape_mean": float(np.mean(mins)),
        "shape_min": float(np.min(mins)),
        "area_min": float(np.min(area)),
    }


def _faces_near_patch(
    v2: np.ndarray,
    new_faces: np.ndarray,
    base_vertices: np.ndarray,
    faces: np.ndarray,
    h: float,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    if not len(base_vertices) or not len(faces):
        return faces
    new_pts = v2[np.unique(new_faces)]
    if not len(new_pts):
        return faces
    tree = cKDTree(base_vertices)
    c = new_pts.mean(axis=0)
    r = max(float(np.max(np.linalg.norm(new_pts - c, axis=1))) + 2.0 * h, h)
    hit = tree.query_ball_point(c, r)
    mask = np.zeros(len(faces), dtype=bool)
    if hit:
        hit_arr = np.asarray(hit, dtype=np.int64)
        mask |= np.isin(faces, hit_arr).any(axis=1)
    lo, hi = bounds if bounds is not None else (None, None)
    if lo is None:
        tri = base_vertices[faces]
        lo = tri.min(axis=1)
        hi = tri.max(axis=1)
    pad = 2.0 * h
    pmin = new_pts.min(axis=0) - pad
    pmax = new_pts.max(axis=0) + pad
    mask |= np.all(hi >= pmin, axis=1) & np.all(lo <= pmax, axis=1)
    return faces[mask]


def _patch_intersects_mesh(
    v2: np.ndarray,
    new_faces: np.ndarray,
    base_vertices: np.ndarray,
    faces: np.ndarray,
    loop: list[int],
    h: float,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> bool:
    near_faces = _faces_near_patch(
        v2, new_faces, base_vertices, faces, h, bounds
    )
    if len(near_faces) == 0:
        return False
    return _triangles_proper_cross(v2, new_faces, base_vertices, near_faces)


def _point_triangle_distance(points: np.ndarray, tri: np.ndarray) -> np.ndarray:
    # points: (M, 3), tri: (N, 3, 3) -> nearest distance per point (M,)
    p = points[:, None, :]
    a = tri[None, :, 0, :]
    b = tri[None, :, 1, :]
    c = tri[None, :, 2, :]
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.sum(ab * ap, axis=2)
    d2 = np.sum(ac * ap, axis=2)
    bp = p - b
    d3 = np.sum(ab * bp, axis=2)
    d4 = np.sum(ac * bp, axis=2)
    cp = p - c
    d5 = np.sum(ab * cp, axis=2)
    d6 = np.sum(ac * cp, axis=2)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) > 1e-30, denom, 1e-30)
    v = vb / denom
    w = vc / denom
    u = 1.0 - v - w
    q = a + v[:, :, None] * ab + w[:, :, None] * ac
    out = (u < 0) | (v < 0) | (w < 0)
    if out.any():
        def seg_dist(p0, p1):
            seg = p1 - p0
            t = np.clip(
                np.sum((p - p0) * seg, axis=2)
                / np.maximum(np.sum(seg * seg, axis=2), 1e-30),
                0.0,
                1.0,
            )
            proj = p0 + t[:, :, None] * seg
            return np.linalg.norm(p - proj, axis=2)
        d_ab = seg_dist(a, b)
        d_bc = seg_dist(b, c)
        d_ca = seg_dist(c, a)
        best = np.minimum(np.minimum(d_ab, d_bc), d_ca)
        d_tri = np.linalg.norm(p - q, axis=2)
        d_tri = np.where(out, best, d_tri)
        return np.min(d_tri, axis=1)
    return np.min(np.linalg.norm(p - q, axis=2), axis=1)


def _patch_thickness_ok(
    v2: np.ndarray,
    new_faces: np.ndarray,
    base: int,
    base_vertices: np.ndarray,
    faces: np.ndarray,
    h: float,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> bool:
    if not len(base_vertices) or not len(faces) or h <= 0:
        return True
    near = _faces_near_patch(
        v2, new_faces, base_vertices, faces, h, bounds
    )
    if len(near) == 0:
        return True
    tri = base_vertices[near]
    new_ids = np.unique(new_faces)
    new_ids = new_ids[new_ids >= base]
    samples = []
    if len(new_ids):
        samples.append(v2[new_ids])
    samples.append(v2[new_faces].mean(axis=1))
    pts = np.vstack(samples)
    if len(pts) > 600:
        pts = pts[np.linspace(0, len(pts) - 1, 600, dtype=np.int64)]
    for start in range(0, len(pts), 128):
        chunk = pts[start : start + 128]
        d = _point_triangle_distance(chunk, tri)
        if np.any(d < 0.05 * h):
            return False
    return True


def _crease_patch(
    vertices: np.ndarray,
    faces: np.ndarray,
    loop: list[int],
    info: dict,
    forbidden: set[int],
    directed_boundary: set[tuple[int, int]],
) -> dict | None:
    clusters = info["clusters"]
    if len(clusters) != 2:
        return None
    n = len(loop)
    h = float(info["h"])
    if h <= 0 or n < 4:
        return None
    labels = np.full(n, -1, dtype=np.int64)
    for ci, cl in enumerate(clusters):
        labels[cl["mask"]] = ci
    if np.any(labels < 0):
        return None
    starts = [i for i in range(n) if labels[i] != labels[i - 1]]
    if len(starts) != 2:
        return None
    pts = info["pts"]
    loop_arr = np.asarray(loop, dtype=np.int64)
    sides = []
    for ci in range(2):
        mask = labels == ci
        idxs = np.flatnonzero(mask)
        if len(idxs) < 2:
            return None
        start = int(idxs[0])
        end = int(idxs[-1])
        arc_edges = []
        k = start
        guard = 0
        while guard <= n:
            guard += 1
            arc_edges.append(k)
            if k == end:
                break
            k = (k + 1) % n
            if labels[k] != ci:
                return None
        if guard > n:
            return None
        arc_vertices = [int(loop_arr[e % n]) for e in arc_edges]
        arc_vertices.append(int(loop_arr[(end + 1) % n]))
        if arc_vertices[0] == arc_vertices[-1]:
            arc_vertices.pop()
        poly = arc_vertices
        if len(poly) < 3:
            return None
        side_pts = vertices[np.asarray(poly, dtype=np.int64)]
        c = side_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(side_pts - c, full_matrices=False)
        nrm = vt[2]
        if float(nrm @ clusters[ci]["normal"]) < 0:
            nrm = -nrm
        res = float(np.max(np.abs((side_pts - c) @ nrm)))
        if res > max(0.05 * h, 1e-7):
            return None
        e1 = vt[0] - float(vt[0] @ nrm) * nrm
        el = float(np.linalg.norm(e1))
        if el < 1e-9:
            return None
        e1 = e1 / el
        e2 = np.cross(nrm, e1)
        p2 = np.column_stack([(side_pts - c) @ e1, (side_pts - c) @ e2])
        loop_pos = {int(v): i for i, v in enumerate(loop)}
        poly_pos = [loop_pos[v] for v in poly]
        fside: set[int] = set()
        m = len(poly)
        if forbidden:
            loc = {p: i for i, p in enumerate(poly_pos)}
            for key in forbidden:
                a, b = divmod(int(key), n)
                if a in loc and b in loc:
                    ia, ib = loc[a], loc[b]
                    fside.add(min(ia, ib) * m + max(ia, ib))
        spacing = 0.85 * h
        dres = _delaunay_patch(p2, spacing, fside)
        if dres is not None:
            tris_local, interior = dres
            kind = "delaunay"
        else:
            tris_local = _ear_clip_best(p2, fside)
            interior = np.zeros((0, 2), dtype=np.float64)
            kind = "ear"
        if not tris_local:
            return None
        area2 = 0.5 * np.sum(
            p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1]
        )
        if area2 < 0:
            tris_local = [(a, c, b) for a, b, c in tris_local]
        sides.append(
            {
                "poly": poly,
                "c": c,
                "n": nrm,
                "e1": e1,
                "e2": e2,
                "tris": tris_local,
                "interior": interior,
                "kind": kind,
            }
        )
    for i in range(n):
        if labels[i] != labels[i - 1]:
            p = pts[i]
            for s in sides:
                if abs(float((p - s["c"]) @ s["n"])) > max(0.05 * h, 1e-7):
                    return None
    new_points = []
    all_faces: list[list[int]] = []
    expected = []
    base = len(vertices)
    offset = 0
    for s in sides:
        poly = s["poly"]
        m = len(poly)
        n_int = len(s["interior"])
        if n_int:
            ip = (
                s["c"][None, :]
                + s["interior"][:, 0:1] * s["e1"][None, :]
                + s["interior"][:, 1:2] * s["e2"][None, :]
            )
            new_points.append(ip)
        for a, b, c in s["tris"]:
            ids = []
            for loc in (a, b, c):
                if loc < m:
                    ids.append(poly[loc])
                else:
                    ids.append(base + offset + int(loc) - m)
            all_faces.append(ids)
            expected.append(s["n"])
        offset += n_int
    if not all_faces:
        return None
    v2 = np.vstack([vertices, np.vstack(new_points)]) if new_points else vertices
    nf = np.asarray(all_faces, dtype=np.int64)
    same = 0
    opposite = 0
    for a, b, c in nf.tolist():
        for edge in ((a, b), (b, c), (c, a)):
            if edge in directed_boundary:
                same += 1
            elif (edge[1], edge[0]) in directed_boundary:
                opposite += 1
    if same > opposite:
        nf[:, [1, 2]] = nf[:, [2, 1]]
    return {
        "vertices": v2,
        "new_faces": nf,
        "new_count": sum(len(x) for x in new_points),
        "base": base,
        "expected": np.asarray(expected, dtype=np.float64),
        "side_ids": None,
    }


def _polygon_self_intersects(p2: np.ndarray) -> bool:
    n = len(p2)
    if n < 4:
        return False
    a = p2
    b = np.roll(p2, -1, axis=0)
    for start in range(0, n - 2, 128):
        idx = np.arange(start, min(start + 128, n - 2))
        gi, gj = np.meshgrid(idx, np.arange(n), indexing="ij")
        keep = (gj >= gi + 2) & ~((gi == 0) & (gj == n - 1))
        gi = gi[keep]
        gj = gj[keep]
        if len(gi) == 0:
            continue
        ab = b[gi] - a[gi]
        ac = a[gj] - a[gi]
        ad = b[gj] - a[gi]
        cd = b[gj] - a[gj]
        ca = a[gi] - a[gj]
        cb = b[gi] - a[gj]
        o1 = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        o2 = ab[:, 0] * ad[:, 1] - ab[:, 1] * ad[:, 0]
        o3 = cd[:, 0] * ca[:, 1] - cd[:, 1] * ca[:, 0]
        o4 = cd[:, 0] * cb[:, 1] - cd[:, 1] * cb[:, 0]
        if np.any((o1 * o2 < -1e-18) & (o3 * o4 < -1e-18)):
            return True
    return False


def _forbidden_diagonals(
    faces: np.ndarray,
    n_vertices: int,
    loop: np.ndarray,
    edge_keys: np.ndarray | None = None,
) -> set[int]:
    pos = np.full(n_vertices, -1, dtype=np.int64)
    pos[loop] = np.arange(len(loop))
    n = len(loop)
    if edge_keys is not None:
        la = np.asarray(loop, dtype=np.int64)
        lo = np.searchsorted(edge_keys, la * n_vertices, side="left")
        hi = np.searchsorted(edge_keys, (la + 1) * n_vertices, side="left")
        found = []
        for a, l, h in zip(la.tolist(), lo.tolist(), hi.tolist()):
            nb = edge_keys[l:h] - a * n_vertices
            j = pos[nb]
            ok = j >= 0
            if ok.any():
                ia = int(pos[a])
                jj = j[ok]
                found.append(np.minimum(ia, jj) * n + np.maximum(ia, jj))
        if not found:
            return set()
        return set(np.unique(np.concatenate(found)).tolist())
    e0 = faces[:, [0, 1, 2]].ravel()
    e1 = faces[:, [1, 2, 0]].ravel()
    ia = pos[e0]
    ib = pos[e1]
    mask = (ia >= 0) & (ib >= 0)
    ia = ia[mask]
    ib = ib[mask]
    lo = np.minimum(ia, ib)
    hi = np.maximum(ia, ib)
    keys = _sorted_unique(lo * n + hi)
    return set(keys.tolist())


def _face_exists(index: _FillIndex, faces: np.ndarray, a: int, b: int, c: int) -> bool:
    n = index.n_vertices
    keys = index.keys
    for x, y in ((a, b), (b, a)):
        k = x * n + y
        pos = int(np.searchsorted(keys, k))
        if pos < len(keys) and keys[pos] == k:
            f = int(index.fids[pos])
            if c in faces[f]:
                return True
    return False


def _fill_loop(
    vertices: np.ndarray,
    faces: np.ndarray,
    loop: list[int],
    directed_boundary: set[tuple[int, int]] | None = None,
    index: _FillIndex | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    loop_arr = np.asarray(loop, dtype=np.int64)
    pts = vertices[loop_arr].copy()
    edge_index = (index.keys, index.fids) if index is not None else None
    adj = _loop_adjacent_faces(faces, len(vertices), loop_arr, edge_index)
    if index is not None:
        unit, area = index.unit, index.area
    else:
        unit, area = _face_normals(vertices, faces)
    vnorm, varea = _loop_face_normals(faces, loop_arr, adj, unit, area)
    info = _loop_surface_info(
        vertices, faces, loop_arr, adj, unit, area, edge_index
    )
    h = float(info["h"])
    directed = (
        directed_boundary
        if directed_boundary is not None
        else _boundary_directed_edges(faces, len(vertices))
    )
    forbidden = _forbidden_diagonals(
        faces, len(vertices), loop_arr, index.keys if index else None
    )
    clusters = info["clusters"]
    clear_multi = (
        h > 0
        and bool(info["edge_valid"].all())
        and len(clusters) == 2
        and all(
            cl["spread"] <= 6.0 and cl["size"] >= 2 and cl["runs"] == 1
            for cl in clusters
        )
        and info["transitions"] == len(clusters)
        and all(
            float(_angle_between(clusters[i]["normal"][None, :], clusters[j]["normal"][None, :])[0]) > 30.0
            for i in range(len(clusters))
            for j in range(i + 1, len(clusters))
        )
    )

    def commit_candidate(cand: dict) -> tuple[np.ndarray, np.ndarray, int]:
        v_out = cand["vertices"]
        nf = cand["new_faces"]
        faces_out = np.vstack([faces, nf])
        if index is not None and cand["new_count"] == 0:
            new_unit, new_area = _face_normals(v_out, nf)
            index.unit = np.vstack([index.unit, new_unit])
            index.area = np.concatenate([index.area, new_area])
            tri = v_out[nf]
            index.face_lo = np.vstack([index.face_lo, tri.min(axis=1)])
            index.face_hi = np.vstack([index.face_hi, tri.max(axis=1)])
            index.remove_loop_edges(loop)
        return v_out, faces_out, len(nf)

    def validate_candidate(
        cand: dict | None,
        surface_kind: str,
        expected: np.ndarray | None = None,
    ) -> dict | None:
        if cand is None:
            return None
        nf = cand["new_faces"]
        v2 = cand["vertices"]
        if expected is not None:
            cand["expected"] = expected
        wall_valid = info["edge_valid"]
        ef = info["edge_faces"]
        wall_normals = np.zeros((len(loop), 3), dtype=np.float64)
        if wall_valid.any():
            wall_normals[wall_valid] = unit[ef[wall_valid]]
        metrics = _candidate_metrics(
            cand, faces, loop, wall_normals, wall_valid, info, surface_kind, h
        )
        if metrics is None:
            return None
        base = len(vertices)
        if index is not None:
            for f in nf:
                if int(f[0]) < base and int(f[1]) < base and int(f[2]) < base:
                    if _face_exists(index, faces, int(f[0]), int(f[1]), int(f[2])):
                        return None
        if _triangles_proper_cross(v2, nf, v2, nf):
            return None
        bounds = (
            (index.face_lo, index.face_hi) if index is not None else None
        )
        if _patch_intersects_mesh(v2, nf, vertices, faces, loop, h, bounds):
            return None
        if not _patch_thickness_ok(v2, nf, base, vertices, faces, h, bounds):
            return None
        cand["metrics"] = metrics
        return cand

    if clear_multi:
        if len(clusters) != 2:
            return vertices, faces, 0
        cand = _crease_patch(vertices, faces, loop, info, forbidden, directed)
        if cand is None:
            return vertices, faces, 0
        cand = validate_candidate(cand, "crease", cand.get("expected"))
        if cand is None:
            return vertices, faces, 0
        return commit_candidate(cand)

    plane_ok = (
        h > 0
        and info["spread"] <= 12.0
        and info["consec"] <= 15.0
        and info["plane_res"] <= 0.03 * h
        and info["sag"] <= 0.05 * h
    )
    curved_ok = (
        h > 0
        and info["spread"] <= 15.0
        and info["consec"] <= 15.0
        and info["sag"] > 0.03 * h
        and not plane_ok
    )
    if plane_ok or curved_ok:
        surface_kind = "curved" if curved_ok else "planar"
        c = info["c"]
        e1 = info["e1"]
        e2 = info["e2"]
        nrm_info = info["n"]
        p2 = np.column_stack([(pts - c) @ e1, (pts - c) @ e2])
        spacing = 0.85 * h
        candidates = []

        def expected_normals(tris_local: list[tuple[int, int, int]], all_p2: np.ndarray) -> np.ndarray:
            tri_arr = np.asarray(tris_local, dtype=np.int64)
            cent = all_p2[tri_arr].mean(axis=1)
            if surface_kind == "curved":
                return _quadric_normal(info, cent)
            return np.tile(nrm_info, (len(tri_arr), 1))

        dres = _delaunay_patch(p2, spacing, forbidden)
        if dres is not None:
            tris_d, interior = dres
            if len(interior):
                if surface_kind == "curved":
                    new_pts = _quadric_point(info, interior)
                else:
                    new_pts = (
                        c[None, :]
                        + interior[:, 0:1] * e1[None, :]
                        + interior[:, 1:2] * e2[None, :]
                    )
            else:
                new_pts = np.zeros((0, 3), dtype=np.float64)
            allp = np.vstack([p2, interior]) if len(interior) else p2
            exp = expected_normals(tris_d, allp)
            cand = _patch_candidate(
                vertices, faces, loop, tris_d, new_pts, directed, expected=exp
            )
            if cand is not None:
                candidates.append(cand)
        tris_e = _ear_clip_best(p2, forbidden)
        if tris_e:
            exp = expected_normals(tris_e, p2)
            cand = _patch_candidate(
                vertices, faces, loop, tris_e, np.zeros((0, 3), dtype=np.float64), directed, expected=exp
            )
            if cand is not None:
                candidates.append(cand)
        best = None
        for cand in candidates:
            cand = validate_candidate(cand, surface_kind, cand.get("expected"))
            if cand is not None and (best is None or cand["metrics"]["score"] > best["metrics"]["score"]):
                best = cand
        if best is not None:
            return commit_candidate(best)
        return vertices, faces, 0

    c, nrm, tol = _loop_plane(pts, vnorm, varea)
    d = (pts - c) @ nrm
    out = np.abs(d) > tol
    vlen = np.linalg.norm(vnorm, axis=1)
    side = np.abs(vnorm @ nrm) < 0.5 * np.maximum(vlen, 1e-12)
    out &= side
    if int(out.sum()) == 0 or int((~out).sum()) < 3:
        out[:] = False
    lifted = pts.copy()
    lifted[out] = pts[out] - np.outer(d[out], nrm)
    center = lifted.mean(axis=0)
    _, _, vt = np.linalg.svd(lifted - center, full_matrices=False)
    bu, bv = vt[0], vt[1]
    p2 = np.column_stack([(lifted - center) @ bu, (lifted - center) @ bv])
    use_3d = False
    if _polygon_self_intersects(p2):
        for step in range(1, 201):
            if not out.any():
                break
            avg = 0.5 * (np.roll(p2, 1, axis=0) + np.roll(p2, -1, axis=0))
            p2[out] = p2[out] + 0.5 * (avg[out] - p2[out])
            if step % 5 == 0 and not _polygon_self_intersects(p2):
                break
        if _polygon_self_intersects(p2):
            tris = _min_area_triangulation(pts, forbidden)
            if not tris:
                return vertices, faces, 0
            use_3d = True
        else:
            if out.any():
                lifted[out] = center + np.outer(p2[out, 0], bu) + np.outer(p2[out, 1], bv)
            tris = _ear_clip(p2, forbidden)
    else:
        tris = _ear_clip(p2, forbidden)
    if not tris:
        return vertices, faces, 0
    if out.any() and not use_3d:
        vertices = vertices.copy()
        vertices[loop_arr[out]] = lifted[out]

    if directed_boundary is None:
        directed_boundary = _boundary_directed_edges(faces, len(vertices))

    same = 0
    opposite = 0
    for i0, i1, i2 in tris:
        a, b, c = loop[i0], loop[i1], loop[i2]
        for edge in ((a, b), (b, c), (c, a)):
            if edge in directed_boundary:
                same += 1
            elif (edge[1], edge[0]) in directed_boundary:
                opposite += 1
    flip = same > opposite
    new_faces = []
    for i0, i1, i2 in tris:
        a, b, c = loop[i0], loop[i1], loop[i2]
        if flip:
            b, c = c, b
        if index is not None and _face_exists(index, faces, a, b, c):
            continue
        new_faces.append([a, b, c])
    if not new_faces:
        return vertices, faces, 0
    faces_out = np.vstack([faces, np.asarray(new_faces, dtype=np.int64)])
    if index is not None:
        nf = faces_out[len(faces) :]
        new_unit, new_area = _face_normals(vertices, nf)
        index.unit = np.vstack([index.unit, new_unit])
        index.area = np.concatenate([index.area, new_area])
        tri = vertices[nf]
        index.face_lo = np.vstack([index.face_lo, tri.min(axis=1)])
        index.face_hi = np.vstack([index.face_hi, tri.max(axis=1)])
        index.remove_loop_edges(loop)
        if out.any() and not use_3d:
            index.unit, index.area = _face_normals(vertices, faces_out)
            tri_all = vertices[faces_out]
            index.face_lo = tri_all.min(axis=1)
            index.face_hi = tri_all.max(axis=1)
    return vertices, faces_out, len(new_faces)


def _tunnel_fill(
    vertices: np.ndarray,
    faces: np.ndarray,
    loop: list[int],
    index: _FillIndex | None = None,
    allowed_sets: set[frozenset[int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    loop_arr = np.asarray(loop, dtype=np.int64)
    if index is not None:
        unit, area = index.unit, index.area
    else:
        unit, area = _face_normals(vertices, faces)
    edge_index = (index.keys, index.fids) if index is not None else None
    adj = _loop_adjacent_faces(faces, len(vertices), loop_arr, edge_index)
    if len(adj) == 0:
        return None
    pts = vertices[loop_arr]
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    nrm = vt[2]
    if float(np.mean(np.abs(unit[adj] @ nrm))) >= 0.25:
        return None
    if index is not None:
        keys, fids = index.und_keys, index.und_fids
    else:
        keys, fids = _edge_neighbors(faces, len(vertices))
    wall: set[int] = set()
    stack = [int(a) for a in adj]
    visited: set[int] = set()
    limit = max(2000, int(0.2 * len(faces)))
    while stack:
        fi = stack.pop()
        if fi in visited:
            continue
        visited.add(fi)
        if abs(float(unit[fi] @ nrm)) >= 0.5:
            continue
        wall.add(fi)
        if len(wall) > limit:
            return None
        tri = faces[fi]
        for k in range(3):
            a = int(tri[k])
            b = int(tri[(k + 1) % 3])
            lo, hi = (a, b) if a < b else (b, a)
            key = lo * len(vertices) + hi
            left = int(np.searchsorted(keys, key, side="left"))
            right = int(np.searchsorted(keys, key, side="right"))
            for nb in fids[left:right]:
                nb = int(nb)
                if nb != fi and nb not in visited and abs(float(unit[nb] @ nrm)) < 0.5:
                    stack.append(nb)
    if not wall:
        return None
    wall_vertices = set(np.unique(faces[list(wall)]).tolist())
    keep = np.ones(len(faces), dtype=bool)
    keep[list(wall)] = False
    f_keep = faces[keep]
    if len(f_keep) == 0:
        return None
    if set(np.unique(f_keep).tolist()) <= wall_vertices:
        return None
    loops = boundary_loops(f_keep, len(vertices))
    if not loops:
        return None
    targets = [lp for lp in loops if any(int(x) in wall_vertices for x in lp)]
    if not targets:
        return None
    if allowed_sets is not None:
        for lp in targets:
            if frozenset(int(x) for x in lp) not in allowed_sets:
                return None
    v = vertices.copy()
    f = f_keep.astype(np.int64)
    directed = _boundary_directed_edges(f, len(v))
    total = 0
    for lp in targets:
        v, f, added = _fill_loop(v, f, lp, directed)
        if added == 0:
            return None
        total += added
        directed = _boundary_directed_edges(f, len(v))
    if any(
        any(int(x) in wall_vertices for x in lp)
        for lp in boundary_loops(f, len(v))
    ):
        return None
    return v, f, total


def _simple_loops(loops: list[list[int]]) -> list[list[int]]:
    """Split boundary loops that revisit a vertex (pinch points) into simple cycles."""
    out: list[list[int]] = []
    for loop in loops:
        stack: list[int] = []
        pos: dict[int, int] = {}
        for v in loop:
            i = pos.get(v)
            if i is None:
                pos[v] = len(stack)
                stack.append(v)
                continue
            cyc = stack[i:]
            if len(cyc) >= 3:
                out.append(cyc)
            for u in cyc[1:]:
                del pos[u]
            del stack[i + 1 :]
        if len(stack) >= 3:
            out.append(stack)
    return out


def _selected_loops(
    faces: np.ndarray,
    n_vertices: int,
    selected_vertices: set[int] | None,
) -> list[list[int]]:
    loops = _simple_loops(boundary_loops(faces, n_vertices))
    if selected_vertices is None:
        return loops
    return [lp for lp in loops if any(v in selected_vertices for v in lp)]


def _eligible_loops(
    vertices: np.ndarray,
    loops: list[list[int]],
    max_edges: int | None,
    max_diameter: float | None,
) -> list[list[int]]:
    out: list[list[int]] = []
    for lp in loops:
        if len(lp) < 3:
            continue
        if max_edges is not None and len(lp) > max_edges:
            continue
        if max_diameter is not None and loop_diameter(vertices, lp) > max_diameter:
            continue
        out.append(lp)
    return out


def _loop_still_open(
    faces: np.ndarray, n_vertices: int, loop: list[int], edges: set[tuple[int, int]] | None = None
) -> bool:
    if edges is None:
        edges = _boundary_directed_edges(faces, n_vertices)
    n = len(loop)
    for i in range(n):
        a, b = loop[i], loop[(i + 1) % n]
        if (a, b) not in edges and (b, a) not in edges:
            return False
    return True


def _smooth_loop_points(pts: np.ndarray, iterations: int = 10) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).copy()
    for _ in range(int(iterations)):
        avg = 0.5 * (np.roll(pts, 1, axis=0) + np.roll(pts, -1, axis=0))
        pts += 0.5 * (avg - pts)
        avg = 0.5 * (np.roll(pts, 1, axis=0) + np.roll(pts, -1, axis=0))
        pts -= 0.53 * (avg - pts)
    return pts


def smooth_boundary(
    mesh: Mesh,
    face_mask: np.ndarray | None = None,
    iterations: int = 10,
) -> Mesh:
    selected_vertices = None
    if face_mask is not None:
        selected = np.asarray(face_mask, dtype=bool)
        selected_vertices = set(np.unique(mesh.faces[selected]).tolist())
    vertices = mesh.vertices.copy()
    loops = _selected_loops(mesh.faces, len(vertices), selected_vertices)
    for loop in loops:
        if len(loop) < 3:
            continue
        idx = np.asarray(loop, dtype=np.int64)
        vertices[idx] = _smooth_loop_points(vertices[idx], iterations)
    return Mesh(vertices, mesh.faces.copy(), mesh.source)


def _trim_rim(
    vertices: np.ndarray,
    faces: np.ndarray,
    loops: list[list[int]],
    trim_mm: float,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    pts = []
    for lp in loops:
        idx = np.asarray(lp, dtype=np.int64)
        pts.append(vertices[idx])
        pts.append(0.5 * (vertices[idx] + vertices[np.roll(idx, -1)]))
    tree = cKDTree(np.vstack(pts))
    dist, _ = tree.query(vertices, k=1)
    near = dist <= float(trim_mm)
    face_mask = near[faces].any(axis=1)
    if not face_mask.any() or face_mask.all():
        return vertices, faces, loops
    kept = faces[~face_mask]
    if len(kept) == 0:
        return vertices, faces, loops
    removed = faces[face_mask]
    shared = set(np.intersect1d(np.unique(kept), np.unique(removed)).tolist())
    new_loops = [
        lp
        for lp in boundary_loops(kept, len(vertices))
        if any(int(x) in shared for x in lp)
    ]
    return vertices, kept, new_loops


def close_end(
    mesh: Mesh,
    face_mask: np.ndarray | None = None,
    length: float = 0.0,
    smooth_edge: bool = False,
) -> tuple[Mesh, int]:
    selected_vertices = None
    if face_mask is not None:
        selected = np.asarray(face_mask, dtype=bool)
        selected_vertices = set(np.unique(mesh.faces[selected]).tolist())
    vertices = mesh.vertices.copy()
    faces = mesh.faces.astype(np.int64).copy()
    loops = _selected_loops(faces, len(vertices), selected_vertices)
    closed = 0
    for loop in loops:
        if len(loop) < 3 or not _loop_still_open(faces, len(vertices), loop):
            continue
        idx = np.asarray(loop, dtype=np.int64)
        if smooth_edge:
            vertices[idx] = _smooth_loop_points(vertices[idx], 10)
        directed = _boundary_directed_edges(faces, len(vertices))
        pts = vertices[idx]
        area_vec = np.cross(pts, np.roll(pts, -1, axis=0)).sum(axis=0)
        norm = float(np.linalg.norm(area_vec))
        if norm < 1e-12:
            continue
        nrm = area_vec / norm
        c = pts.mean(axis=0)
        mesh_c = vertices.mean(axis=0)
        diag = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
        along = float(np.dot(nrm, c - mesh_c))
        if abs(along) > 1e-9 * max(diag, 1.0):
            outward = nrm if along > 0 else -nrm
        else:
            same = sum(
                1
                for i in range(len(loop))
                if (loop[i], loop[(i + 1) % len(loop)]) in directed
            )
            outward = -nrm if same >= len(loop) / 2 else nrm
        if length > 0:
            base = len(vertices)
            new_idx = np.arange(base, base + len(idx), dtype=np.int64)
            vertices = np.vstack([vertices, pts + outward * float(length)])
            side: list[tuple[int, int, int]] = []
            for i in range(len(loop)):
                j = (i + 1) % len(loop)
                a, b = loop[i], loop[j]
                a2, b2 = int(new_idx[i]), int(new_idx[j])
                if (a, b) in directed:
                    side.append((b, a, a2))
                    side.append((b, a2, b2))
                else:
                    side.append((a, b, b2))
                    side.append((a, b2, a2))
            faces = np.vstack([faces, np.asarray(side, dtype=np.int64)])
            directed = _boundary_directed_edges(faces, len(vertices))
            vertices, faces, added = _fill_loop(
                vertices, faces, [int(x) for x in new_idx], directed
            )
        else:
            vertices, faces, added = _fill_loop(vertices, faces, loop, directed)
        if added:
            closed += 1
    if closed == 0:
        return mesh.copy(), 0
    v, f = _compact(vertices, faces)
    return Mesh(v, f, mesh.source), closed


def _fair_patch(
    vertices: np.ndarray,
    faces: np.ndarray,
    patch_mask: np.ndarray,
    iterations: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth a filled patch: fan each patch triangle around its centroid, then
    relax the centroid vertices against the rim and their patch neighbours."""
    ids = np.flatnonzero(patch_mask)
    if len(ids) == 0:
        return vertices, faces
    tri = vertices[faces[ids]]
    cents = tri.mean(axis=1)
    n = len(vertices)
    k = len(ids)
    new_ids = np.arange(n, n + k, dtype=np.int64)
    vertices = np.vstack([vertices, cents])
    a, b, c = faces[ids, 0], faces[ids, 1], faces[ids, 2]
    kept = faces[~patch_mask]
    fan = np.vstack(
        [
            np.column_stack([a, b, new_ids]),
            np.column_stack([b, c, new_ids]),
            np.column_stack([c, a, new_ids]),
        ]
    )
    faces = np.vstack([kept, fan]).astype(np.int64)
    # Centroid adjacency across patch edges shared by two patch triangles.
    e0 = np.concatenate([a, b, c])
    e1 = np.concatenate([b, c, a])
    local = np.tile(np.arange(k, dtype=np.int64), 3)
    lo = np.minimum(e0, e1)
    hi = np.maximum(e0, e1)
    key = lo * max(n, 1) + hi
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    local_s = local[order]
    starts = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
    counts = np.diff(np.r_[starts, len(key_s)])
    two = starts[counts == 2]
    ca = local_s[two]
    cb = local_s[two + 1]
    corner_sum = tri.sum(axis=1)
    adj_sum = np.zeros((k, 3), dtype=np.float64)
    adj_cnt = np.zeros(k, dtype=np.float64)
    np.add.at(adj_sum, ca, cents[cb])
    np.add.at(adj_sum, cb, cents[ca])
    np.add.at(adj_cnt, ca, 1.0)
    np.add.at(adj_cnt, cb, 1.0)
    for _ in range(max(1, int(iterations))):
        avg = (corner_sum + adj_sum) / (3.0 + adj_cnt)[:, None]
        cents = cents + 0.5 * (avg - cents)
        adj_sum[:] = 0.0
        np.add.at(adj_sum, ca, cents[cb])
        np.add.at(adj_sum, cb, cents[ca])
    vertices[new_ids] = cents
    return vertices, faces


def fill_holes(
    mesh: Mesh,
    max_edges: int | None = None,
    face_mask: np.ndarray | None = None,
    max_diameter: float | None = None,
    trim_mm: float = 0.0,
    smooth_edge: bool = False,
    fair: bool = False,
    allowed_loops: list[list[int]] | None = None,
) -> tuple[Mesh, int]:
    if max_diameter is not None:
        max_diameter = _check_limit(max_diameter, "max_diameter")
    selected_vertices = None
    if face_mask is not None:
        selected = np.asarray(face_mask, dtype=bool)
        selected_vertices = set(np.unique(mesh.faces[selected]).tolist())
    vertices = mesh.vertices.copy()
    faces = mesh.faces.astype(np.int64).copy()
    if allowed_loops is not None:
        loops = _simple_loops([list(lp) for lp in allowed_loops])
        if selected_vertices is not None:
            loops = [lp for lp in loops if any(v in selected_vertices for v in lp)]
        loops = _eligible_loops(vertices, loops, max_edges, max_diameter)
        loops = [
            lp for lp in loops if _loop_still_open(faces, len(vertices), lp)
        ]
        if not loops:
            return mesh.copy(), 0
    else:
        loops = _selected_loops(faces, len(vertices), selected_vertices)
        loops = _eligible_loops(vertices, loops, max_edges, max_diameter)
    if trim_mm > 0 and loops:
        vertices, faces, loops = _trim_rim(vertices, faces, loops, trim_mm)
        loops = _simple_loops(loops)
        loops = _eligible_loops(vertices, loops, max_edges, max_diameter)
    if smooth_edge and loops:
        for loop in loops:
            idx = np.asarray(loop, dtype=np.int64)
            vertices[idx] = _smooth_loop_points(vertices[idx], 10)
    if not loops:
        return mesh.copy(), 0
    filled = 0
    base_faces = len(faces)
    index = _FillIndex(vertices, faces)
    remaining = list(loops)
    allowed_sets = {frozenset(int(x) for x in lp) for lp in loops}
    while remaining:
        loop = remaining.pop(0)
        if len(loop) < 3:
            continue
        if not _loop_still_open(faces, len(vertices), loop, index.directed):
            continue
        tunnel = _tunnel_fill(vertices, faces, loop, index, allowed_sets)
        if tunnel is not None:
            vertices, faces, added = tunnel
            filled += 1
            index = _FillIndex(vertices, faces)
            remaining = [
                lp
                for lp in remaining
                if _loop_still_open(faces, len(vertices), lp, index.directed)
            ]
            continue
        before_n = len(vertices)
        vertices, faces, added = _fill_loop(vertices, faces, loop, index.directed, index)
        if len(vertices) != before_n:
            index = _FillIndex(vertices, faces)
        if added:
            filled += 1
    if filled == 0:
        return mesh.copy(), 0
    if fair and len(faces) > base_faces:
        patch_mask = np.zeros(len(faces), dtype=bool)
        patch_mask[base_faces:] = True
        vertices, faces = _fair_patch(vertices, faces, patch_mask)
    v, f = _compact(vertices, faces)
    return Mesh(v, f, mesh.source), filled


def make_wall(
    mesh: Mesh,
    face_mask: np.ndarray,
    thickness: float,
    direction: str = "outward",
) -> Mesh:
    """Turn selected faces into a closed wall of the given thickness.

    direction: "outward" (wall grows along the face normals), "inward"
    (against them) or "both" (symmetric around the selected faces).
    """
    if direction not in ("outward", "inward", "both"):
        raise ValueError(f"Unknown wall direction: {direction}")
    thickness = float(thickness)
    if thickness <= 0:
        raise ValueError("Wall thickness must be positive")
    selected = np.asarray(face_mask, dtype=bool)
    if not selected.any():
        raise ValueError("No faces selected")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    sel = faces[selected]
    unit, area = _face_normals(v, sel)
    weighted = unit * area[:, None]
    vnorm = np.zeros_like(v)
    for k in range(3):
        np.add.at(vnorm, sel[:, k], weighted)
    used = np.unique(sel)
    lengths = np.linalg.norm(vnorm, axis=1)
    for vi in used[lengths[used] < 1e-12]:
        mask_f = (sel == vi).any(axis=1)
        nn = weighted[mask_f].sum(axis=0)
        ln = float(np.linalg.norm(nn))
        vnorm[vi] = nn / ln if ln > 1e-12 else np.array([0.0, 0.0, 1.0])
    lengths = np.linalg.norm(vnorm, axis=1)
    vnorm = np.divide(vnorm, np.where(lengths[:, None] > 0, lengths[:, None], 1.0))

    e0 = sel[:, [0, 1, 2]].ravel()
    e1 = sel[:, [1, 2, 0]].ravel()
    und = np.minimum(e0, e1) * len(v) + np.maximum(e0, e1)
    _, counts, inv = _group_keys(und)
    boundary = counts[inv] == 1
    b_edges = list(zip(e0[boundary].tolist(), e1[boundary].tolist()))
    mesh_bnd = _boundary_directed_edges(faces, len(v))
    all_open = bool(b_edges) and all(
        (a, b) in mesh_bnd or (b, a) in mesh_bnd for a, b in b_edges
    )

    def layer(offset: float) -> tuple[np.ndarray, dict[int, int]]:
        base = len(v) + sum(len(x) for x in extra)
        new_v = v[used] + vnorm[used] * offset
        mapping = {int(vi): base + k for k, vi in enumerate(used.tolist())}
        extra.append(new_v)
        return new_v, mapping

    def mapped(face_arr: np.ndarray, mapping: dict[int, int], flip: bool) -> np.ndarray:
        out = np.empty_like(face_arr)
        for k in range(len(face_arr)):
            a, b, c = (mapping[int(x)] for x in face_arr[k])
            out[k] = (a, c, b) if flip else (a, b, c)
        return out

    extra: list[np.ndarray] = []
    added: list[np.ndarray] = []
    if direction == "both":
        _, m_top = layer(thickness * 0.5)
        _, m_bot = layer(-thickness * 0.5)
        added.append(mapped(sel, m_top, flip=False))
        added.append(mapped(sel, m_bot, flip=True))
        sides = []
        for a, b in b_edges:
            a1, b1 = m_top[a], m_top[b]
            a0, b0 = m_bot[a], m_bot[b]
            sides.append((b1, a1, a0))
            sides.append((b1, a0, b0))
        added.append(np.asarray(sides, dtype=np.int64).reshape(-1, 3))
        kept = faces[~selected] if all_open else faces.copy()
    elif direction == "outward":
        _, m = layer(thickness)
        added.append(mapped(sel, m, flip=False))
        sides = []
        for a, b in b_edges:
            a2, b2 = m[a], m[b]
            sides.append((a, b, b2))
            sides.append((a, b2, a2))
        added.append(np.asarray(sides, dtype=np.int64).reshape(-1, 3))
        kept = np.vstack([faces[~selected], sel[:, ::-1]]) if all_open else faces[~selected]
    else:
        _, m = layer(-thickness)
        added.append(mapped(sel, m, flip=all_open))
        sides = []
        for a, b in b_edges:
            a2, b2 = m[a], m[b]
            if all_open:
                sides.append((b, a, a2))
                sides.append((b, a2, b2))
            else:
                sides.append((a, b, b2))
                sides.append((a, b2, a2))
        added.append(np.asarray(sides, dtype=np.int64).reshape(-1, 3))
        kept = faces.copy() if all_open else faces[~selected]
    all_faces = np.vstack([kept] + added)
    all_verts = np.vstack([v] + extra) if extra else v
    v_out, f_out = _compact(all_verts, all_faces)
    return Mesh(v_out, f_out, mesh.source)


def remove_spikes(
    mesh: Mesh, face_mask: np.ndarray | None = None, factor: float = 1.5
) -> tuple[Mesh, int]:
    """Pull needle vertices back to the average of their edge neighbours."""
    v = np.asarray(mesh.vertices, dtype=np.float64).copy()
    f = np.asarray(mesh.faces, dtype=np.int64)
    spikes = spike_vertex_mask(mesh, factor)
    if face_mask is not None:
        sel = np.asarray(face_mask, dtype=bool)
        allowed = np.zeros(len(v), dtype=bool)
        if sel.any():
            allowed[np.unique(f[sel])] = True
        spikes &= allowed
    ids = np.flatnonzero(spikes)
    if not len(ids):
        return mesh.copy(), 0
    stats = _vertex_neighbor_stats(v, f)
    if stats is None:
        return mesh.copy(), 0
    counts, sums, _ = stats
    valid = ids[counts[ids] > 0]
    if not len(valid):
        return mesh.copy(), 0
    v[valid] = sums[valid] / counts[valid, None]
    return Mesh(v, f.astype(np.int32).copy(), mesh.source), int(len(valid))


def fix_normals(mesh: Mesh) -> Mesh:
    """Re-orient faces coherently and make each shell face outward."""
    try:
        ms = _to_ms(mesh)
        ms.meshing_re_orient_faces_coherently()
        fixed = _from_ms(ms, mesh.source)
    except Exception:
        fixed = mesh.copy()
    return orient_outward(fixed)


def meshfix_repair(
    mesh: Mesh, join_components: bool = False, remove_smallest: bool = False
) -> Mesh:
    """Repair self-intersections and topology with pymeshfix (MeshFix)."""
    v = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    f = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    if len(v) == 0 or len(f) == 0:
        raise ValueError("Mesh has no triangles")
    mf = pymeshfix.MeshFix(v, f)
    mf.repair(joincomp=bool(join_components), remove_smallest_components=bool(remove_smallest))
    pts = np.asarray(mf.points, dtype=np.float64)
    faces = np.asarray(mf.faces, dtype=np.int64)
    if len(pts) == 0 or len(faces) == 0:
        raise ValueError("MeshFix returned an empty mesh")
    faces = faces[(faces >= 0).all(axis=1)]
    if len(faces) == 0:
        raise ValueError("MeshFix returned no valid faces")
    return Mesh(pts, faces.astype(np.int32), mesh.source)


def _group_dict(group: IntersectionGroup) -> dict:
    return {
        "faces": int(len(group.faces)),
        "region_faces": int(len(group.region)),
        "components": [int(c) for c in group.components],
        "center": [round(float(x), 4) for x in group.center],
        "diameter": round(float(group.diameter), 4),
        "bbox_min": [round(float(x), 4) for x in group.bbox_min],
        "bbox_max": [round(float(x), 4) for x in group.bbox_max],
    }


def self_intersection_groups(
    mesh: Mesh, rings: int = 1, mask: np.ndarray | None = None
) -> list[IntersectionGroup]:
    """Cluster self-intersecting faces into local groups with their neighbourhood."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    n = len(v)
    if len(f) == 0 or n == 0:
        return []
    sel_mask = (
        np.asarray(self_intersection_mask(mesh), dtype=bool)
        if mask is None
        else np.asarray(mask, dtype=bool)
    )
    if not sel_mask.any():
        return []
    comp, _ = components(f, n)
    sel = np.flatnonzero(sel_mask)
    parent = list(range(len(sel)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pos = {int(fi): k for k, fi in enumerate(sel)}
    fa, fb = _face_adjacency(f, n)
    for a, b in zip(fa.tolist(), fb.tolist()):
        ia, ib = pos.get(a), pos.get(b)
        if ia is not None and ib is not None:
            union(ia, ib)
    tri = v[f[sel]]
    lo = tri.min(axis=1)
    hi = tri.max(axis=1)
    scale = max(float(np.max(np.abs(v))), 1.0)
    eps = scale * 1e-9
    order = np.argsort(lo[:, 0], kind="stable")
    lo_s = lo[order]
    hi_s = hi[order]
    right = np.searchsorted(lo_s[:, 0], hi_s[:, 0] + eps, side="right")
    for a in range(len(order)):
        end = int(right[a])
        if end <= a + 1:
            continue
        cand = np.arange(a + 1, end)
        hit = (
            (lo_s[cand, 1] <= hi_s[a, 1] + eps)
            & (hi_s[cand, 1] + eps >= lo_s[a, 1])
            & (lo_s[cand, 2] <= hi_s[a, 2] + eps)
            & (hi_s[cand, 2] + eps >= lo_s[a, 2])
        )
        for b in cand[hit]:
            union(int(order[a]), int(order[b]))
    clusters: dict[int, list[int]] = defaultdict(list)
    for k in range(len(sel)):
        clusters[find(k)].append(int(sel[k]))
    groups: list[IntersectionGroup] = []
    for faces in clusters.values():
        seed = np.zeros(len(f), dtype=bool)
        seed[faces] = True
        region_mask = grow_face_mask(mesh, seed, int(rings)) if rings > 0 else seed
        region = np.flatnonzero(region_mask)
        pts = v[np.unique(f[region_mask])]
        lo_g = pts.min(axis=0)
        hi_g = pts.max(axis=0)
        groups.append(
            IntersectionGroup(
                faces=sorted(faces),
                region=[int(x) for x in region.tolist()],
                components=sorted({int(x) for x in comp[faces].tolist()}),
                center=[float(x) for x in (lo_g + hi_g) * 0.5],
                diameter=float(np.linalg.norm(hi_g - lo_g)),
                bbox_min=[float(x) for x in lo_g],
                bbox_max=[float(x) for x in hi_g],
            )
        )
    groups.sort(key=lambda g: (-len(g.faces), g.center))
    return groups


def _intersection_state(mesh: Mesh, si: int | None = None) -> dict:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    n = len(v)
    state = {
        "faces": int(len(f)),
        "vertices": int(n),
        "si": 0,
        "components": 0,
        "loops": 0,
        "nm_edges": 0,
        "nm_vertices": 0,
        "inconsistent": 0,
        "degenerate": 0,
        "duplicates": 0,
        "all_closed": False,
        "cavities": 0,
        "material": 0.0,
        "area": 0.0,
    }
    if len(f) == 0 or n == 0:
        return state
    state["si"] = (
        int(np.asarray(self_intersection_mask(mesh), dtype=bool).sum())
        if si is None
        else int(si)
    )
    try:
        state["nm_vertices"] = int(_measure_non_manifold_vertices(mesh))
    except Exception:
        state["nm_vertices"] = 0
    _, _, _, und_counts, _, dir_counts = _unique_edges(f, n)
    state["nm_edges"] = int((und_counts > 2).sum())
    state["inconsistent"] = int((dir_counts > 1).sum())
    state["degenerate"] = _degenerate_face_count(v, f)
    state["duplicates"] = _duplicate_face_count(f)
    comp, sizes = components(f, n)
    count = int(len(sizes))
    state["components"] = count
    state["loops"] = len(real_loops(f, n))
    tri = v[f]
    state["area"] = float(
        np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        ).sum()
        * 0.5
    )
    depths, closed, known = _shell_layout(v, f, comp, count)
    state["all_closed"] = bool(count > 0 and all(closed) and known)
    if state["all_closed"]:
        material = 0.0
        cavities = 0
        for cid in range(count):
            vol = _signed_volume(v, f[comp == cid])
            if depths[cid] % 2 == 0:
                material += abs(vol)
            else:
                material -= abs(vol)
                cavities += 1
        state["material"] = material
        state["cavities"] = cavities
    return state


def _intersection_candidate_reason(before: dict, after: dict) -> str | None:
    if after["faces"] == 0:
        return "empty result"
    if after["si"] >= before["si"]:
        return f"self-intersections not reduced ({before['si']}→{after['si']})"
    if after["components"] != before["components"]:
        if after["components"] < before["components"]:
            return (
                "components merged or lost "
                f"({before['components']}→{after['components']})"
            )
        return (
            "components split "
            f"({before['components']}→{after['components']})"
        )
    if after["nm_edges"] > before["nm_edges"]:
        return (
            "non-manifold edges increased "
            f"({before['nm_edges']}→{after['nm_edges']})"
        )
    if after["nm_vertices"] > before["nm_vertices"]:
        return (
            "non-manifold vertices increased "
            f"({before['nm_vertices']}→{after['nm_vertices']})"
        )
    if after["inconsistent"] > before["inconsistent"]:
        return "inconsistent edges increased"
    if after["degenerate"] > before["degenerate"]:
        return "degenerate faces increased"
    if after["duplicates"] > before["duplicates"]:
        return "duplicate faces increased"
    if after["loops"] != before["loops"]:
        return f"boundaries changed ({before['loops']}→{after['loops']} loops)"
    if before["all_closed"]:
        if not after["all_closed"]:
            return "closed shells lost"
        if after["cavities"] != before["cavities"]:
            return f"cavities changed ({before['cavities']}→{after['cavities']})"
        if before["material"] > 0:
            rel = abs(after["material"] - before["material"]) / before["material"]
            if rel > 0.05:
                return f"material volume changed by {rel * 100.0:.1f}%"
    elif before["area"] > 0:
        rel = abs(after["area"] - before["area"]) / before["area"]
        if rel > 0.25:
            return f"surface area changed by {rel * 100.0:.1f}%"
    return None


def _local_intersection_candidate(
    mesh: Mesh, mask: np.ndarray, rings: int
) -> tuple[Mesh | None, str]:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    region = grow_face_mask(mesh, mask, rings) if rings > 0 else mask.copy()
    keep = ~region
    if int(keep.sum()) < 4:
        return None, "region covers the whole mesh"
    faces = f[keep]
    used = np.unique(faces)
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    v2 = v[used]
    f2 = remap[faces].astype(np.int32)
    orig_sets = {
        frozenset(int(remap[x]) for x in lp)
        for lp in real_loops(f, len(v))
        if all(remap[x] >= 0 for x in lp)
    }
    loops = real_loops(f2, len(v2))
    new_loops = [
        lp for lp in loops if frozenset(int(x) for x in lp) not in orig_sets
    ]
    if not new_loops:
        return None, "no new boundary to close"
    out, filled = fill_holes(Mesh(v2, f2, mesh.source), allowed_loops=new_loops)
    if filled == 0:
        return None, "fill failed"
    return out, ""


def repair_self_intersections(
    mesh: Mesh,
    *,
    rings: tuple[int, ...] = (0, 1),
    try_meshfix: bool = True,
) -> tuple[Mesh, SelfIntersectionReport]:
    """Fix self-intersections locally; keep separate bodies and cavities intact."""
    validate_mesh(mesh.vertices, mesh.faces)
    report = SelfIntersectionReport()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0 or len(v) == 0:
        report.reason = "empty_mesh"
        return mesh.copy(), report
    mask = np.asarray(self_intersection_mask(mesh), dtype=bool)
    report.before = int(mask.sum())
    report.after = report.before
    if report.before == 0:
        report.resolved = True
        report.reason = "no_self_intersections"
        return mesh.copy(), report
    groups = self_intersection_groups(mesh, mask=mask)
    report.groups = [_group_dict(g) for g in groups]
    comp, sizes = components(f, len(v))
    min_size = max(4, int(round(0.01 * len(f))))
    substantial = {
        int(cid) for cid, size in enumerate(sizes) if int(size) >= min_size
    }
    conflicts: list[dict] = []
    for g in groups:
        bodies = [int(c) for c in g.components if int(c) in substantial]
        if len(bodies) >= 2:
            conflicts.append(
                {
                    "type": "separate_bodies",
                    "components": bodies,
                    "faces": int(len(g.faces)),
                    "center": [round(float(x), 4) for x in g.center],
                    "diameter": round(float(g.diameter), 4),
                }
            )
    if conflicts:
        report.conflicts = conflicts
        report.reason = "unresolved_conflict"
        return mesh.copy(), report
    before = _intersection_state(mesh, si=report.before)
    chosen: Mesh | None = None
    chosen_approach = "none"
    chosen_si = report.before
    local_report: dict = {"ok": False, "after": report.before, "reason": ""}
    for r in rings:
        try:
            cand, why = _local_intersection_candidate(mesh, mask, int(r))
        except Exception as exc:
            cand, why = None, f"error: {type(exc).__name__}: {exc}"
        if cand is None:
            local_report["reason"] = why
            report.rejected.append(f"local rings={r}: {why}")
            continue
        after = _intersection_state(cand)
        reason = _intersection_candidate_reason(before, after)
        if reason is not None:
            local_report["reason"] = reason
            local_report["after"] = after["si"]
            report.rejected.append(f"local rings={r}: {reason}")
            continue
        local_report = {
            "ok": True,
            "after": int(after["si"]),
            "reason": "",
            "rings": int(r),
            "faces": int(len(cand.faces)),
        }
        chosen, chosen_approach, chosen_si = cand, "local", int(after["si"])
        break
    report.local = local_report
    if try_meshfix:
        mf_report: dict = {"ok": False, "after": report.before, "reason": ""}
        try:
            cand = meshfix_repair(
                mesh.copy(), join_components=False, remove_smallest=False
            )
            after = _intersection_state(cand)
            reason = _intersection_candidate_reason(before, after)
            if reason is None:
                mf_report = {
                    "ok": True,
                    "after": int(after["si"]),
                    "reason": "",
                    "faces": int(len(cand.faces)),
                }
                if chosen is None:
                    chosen, chosen_approach, chosen_si = (
                        cand,
                        "meshfix",
                        int(after["si"]),
                    )
            else:
                mf_report["reason"] = reason
                mf_report["after"] = int(after["si"])
                report.rejected.append(f"meshfix: {reason}")
        except Exception as exc:
            mf_report["reason"] = f"error: {type(exc).__name__}: {exc}"
            report.rejected.append(f"meshfix: {mf_report['reason']}")
        report.meshfix = mf_report
    if chosen is None:
        report.reason = "unresolved_self_intersections"
        return mesh.copy(), report
    report.approach = chosen_approach
    report.after = int(chosen_si)
    report.resolved = report.after == 0
    report.reason = "resolved" if report.resolved else "partial"
    return chosen, report


def cut_plane(
    mesh: Mesh, axis: str = "z", value: float | None = None, keep: str = "below"
) -> tuple[Mesh, int]:
    """Cut the mesh by an axis-aligned plane and cap the cut with faces."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        raise ValueError("Mesh has no triangles")
    ax = {"x": 0, "y": 1, "z": 2}.get(str(axis).lower())
    if ax is None:
        raise ValueError("axis must be x, y or z")
    if value is None:
        value = 0.5 * (float(v[:, ax].min()) + float(v[:, ax].max()))
    value = float(value)
    keep_mode = str(keep).lower()
    if keep_mode in ("above", "top", "upper", "positive", "+"):
        sign = 1.0
    elif keep_mode in ("below", "bottom", "lower", "negative", "-"):
        sign = -1.0
    else:
        raise ValueError("keep must be below or above")
    span = max(1.0, float(np.ptp(v[:, ax])))
    tol = 1e-9 * span
    d = (v[:, ax] - value) * sign
    d = np.where(np.abs(d) <= tol, 0.0, d)
    if not ((d > 0).any() and (d < 0).any()):
        raise ValueError("The plane does not cross the mesh")
    extra: list[np.ndarray] = []
    extra_ids: dict[tuple[int, int], int] = {}
    out_faces: list[tuple[int, int, int]] = []

    def cut_vertex(i: int, j: int) -> int:
        key = (i, j) if i < j else (j, i)
        vid = extra_ids.get(key)
        if vid is not None:
            return vid
        t = float(d[i] / (d[i] - d[j]))
        extra.append(v[i] + t * (v[j] - v[i]))
        vid = len(v) + len(extra) - 1
        extra_ids[key] = vid
        return vid

    for tri in f:
        ds = d[tri]
        if (ds >= 0).all():
            out_faces.append((int(tri[0]), int(tri[1]), int(tri[2])))
            continue
        if (ds < 0).all():
            continue
        poly: list[int] = []
        for k in range(3):
            i = int(tri[k])
            j = int(tri[(k + 1) % 3])
            di = float(ds[k])
            dj = float(ds[(k + 1) % 3])
            if di >= 0:
                poly.append(i)
            if (di > 0 and dj < 0) or (di < 0 and dj > 0):
                poly.append(cut_vertex(i, j))
        clean: list[int] = []
        for vid in poly:
            if not clean or clean[-1] != vid:
                clean.append(vid)
        if len(clean) > 1 and clean[0] == clean[-1]:
            clean.pop()
        if len(clean) < 3:
            continue
        for k in range(1, len(clean) - 1):
            a, b, c = clean[0], clean[k], clean[k + 1]
            if a != b and b != c and a != c:
                out_faces.append((a, b, c))
    if not out_faces:
        raise ValueError("The plane removed the whole mesh")
    nv = np.vstack([v, np.asarray(extra, dtype=np.float64)]) if extra else v.copy()
    nf = np.asarray(out_faces, dtype=np.int64)
    cut_mesh = Mesh(nv, nf.astype(np.int32), mesh.source)
    plane_vertex = np.zeros(len(nv), dtype=bool)
    plane_vertex[: len(v)] = np.abs(d) <= tol
    plane_vertex[len(v) :] = True
    loops = boundary_loops(nf, len(nv))
    cut_loops = [lp for lp in loops if all(plane_vertex[vid] for vid in lp)]
    filled = 0
    if cut_loops:
        index = _FillIndex(nv, nf)
        mask = np.zeros(len(nf), dtype=bool)
        for lp in cut_loops:
            adj = _loop_adjacent_faces(
                nf, len(nv), np.asarray(lp, dtype=np.int64), (index.keys, index.fids)
            )
            mask[adj] = True
        if mask.any():
            cut_mesh, filled = fill_holes(cut_mesh, face_mask=mask)
    v_out, f_out = _compact(cut_mesh.vertices, cut_mesh.faces)
    return Mesh(v_out, f_out, mesh.source), filled


def remesh_isotropic(
    mesh: Mesh, target_edge: float | None = None, iterations: int = 3
) -> Mesh:
    """Rebuild the surface with near-uniform triangle edge length (mm)."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        raise ValueError("Mesh has no triangles")
    if target_edge is None or float(target_edge) <= 0:
        diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
        target_edge = max(0.05, 0.01 * diag)
    ms = _to_ms(mesh)
    ms.meshing_isotropic_explicit_remeshing(
        targetlen=ml.PureValue(float(target_edge)), iterations=int(iterations)
    )
    out = _from_ms(ms, mesh.source)
    if len(out.faces) == 0:
        raise ValueError("Remesh returned an empty mesh")
    return out


def _selected_ms(mesh: Mesh, face_mask: np.ndarray) -> ml.MeshSet:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    mask = np.asarray(face_mask, dtype=bool)
    if mask.shape != (len(f),):
        raise ValueError("face_mask must match the number of faces")
    ms = ml.MeshSet()
    ms.add_mesh(
        ml.Mesh(
            vertex_matrix=v,
            face_matrix=f.astype(np.int32),
            f_scalar_array=mask.astype(np.float64).reshape(-1, 1),
            f_color_matrix=np.ones((len(f), 4), dtype=np.float64),
        )
    )
    ms.compute_selection_by_scalar_per_face(minq=0.5, maxq=1.5)
    return ms


def decimate_selected(
    mesh: Mesh, face_mask: np.ndarray, target_faces: int
) -> Mesh:
    mask = np.asarray(face_mask, dtype=bool)
    if mask.shape != (len(mesh.faces),):
        raise ValueError("face_mask must match the number of faces")
    target = int(target_faces)
    if target < 0:
        raise ValueError("target_faces must be non-negative")
    selected = int(mask.sum())
    if selected == 0 or target >= selected:
        return mesh.copy()
    ms = _selected_ms(mesh, mask)
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=max(1, target),
        preserveboundary=True,
        preservetopology=True,
        qualitythr=0.1,
        optimalplacement=False,
        autoclean=True,
        selected=True,
    )
    out = _from_ms(ms, mesh.source)
    if len(out.faces) == 0:
        raise ValueError("Local simplification returned an empty mesh")
    return out


def remesh_selected(
    mesh: Mesh, face_mask: np.ndarray, target_edge: float | None = None, iterations: int = 3
) -> Mesh:
    mask = np.asarray(face_mask, dtype=bool)
    if mask.shape != (len(mesh.faces),):
        raise ValueError("face_mask must match the number of faces")
    if not mask.any():
        return mesh.copy()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if target_edge is None or float(target_edge) <= 0:
        diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
        target_edge = max(0.05, 0.01 * diag)
    ms = _selected_ms(mesh, mask)
    ms.meshing_isotropic_explicit_remeshing(
        targetlen=ml.PureValue(float(target_edge)),
        iterations=int(iterations),
        selectedonly=True,
    )
    out = _from_ms(ms, mesh.source)
    if len(out.faces) == 0:
        raise ValueError("Local remesh returned an empty mesh")
    return out

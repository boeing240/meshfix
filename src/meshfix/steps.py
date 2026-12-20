from __future__ import annotations

import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree
from trimesh import triangles as _triangles

_INDEX_CACHE: OrderedDict[tuple, _SurfaceIndex] = OrderedDict()
_POINTS_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_CACHE_LIMIT = 3
_REFINE_CAP = 2048
_OUTLIER_CAP = 1024


def array_signature(array: object) -> tuple:
    a = np.ascontiguousarray(np.asarray(array))
    return (a.shape, str(a.dtype), zlib.crc32(memoryview(a)))


@dataclass
class LoopSnapshot:
    center: np.ndarray
    normal: np.ndarray
    diameter: float
    edges: int
    perimeter: float
    tol: float
    points: np.ndarray | None = None


@dataclass
class RepairPolicy:
    goal: str = "repair"
    tolerance: float | None = None
    allowed_vertex_mask: np.ndarray | None = None
    transition_band: float = 0.0
    protected_loops: list[LoopSnapshot] = field(default_factory=list)
    protected_components: list[int] = field(default_factory=list)
    sections: list[tuple[np.ndarray, float]] = field(default_factory=list)
    control: str = "auto"


def snapshot_loop(vertices: np.ndarray, loop: list[int] | np.ndarray) -> LoopSnapshot:
    idx = np.asarray(loop, dtype=np.int64)
    pts = np.asarray(vertices, dtype=np.float64)[idx]
    if len(pts) == 0:
        return LoopSnapshot(
            np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.0, 0, 0.0, 1e-6, pts.copy()
        )
    center = pts.mean(axis=0)
    if len(pts) >= 3:
        _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
        normal = np.asarray(vt[2], dtype=np.float64)
        p2 = np.column_stack([(pts - center) @ vt[0], (pts - center) @ vt[1]])
        area = 0.5 * abs(
            float(
                np.sum(
                    p2[:, 0] * np.roll(p2[:, 1], -1)
                    - np.roll(p2[:, 0], -1) * p2[:, 1]
                )
            )
        )
        diameter = float(2.0 * np.sqrt(area / np.pi))
    else:
        normal = np.array([0.0, 0.0, 1.0])
        diameter = 0.0
    edges = np.roll(pts, -1, axis=0) - pts
    perimeter = float(np.sum(np.linalg.norm(edges, axis=1)))
    tol = max(1e-6, 0.03 * max(diameter, 1e-9))
    return LoopSnapshot(
        center, normal, diameter, len(idx), perimeter, tol, pts.copy()
    )


def snap_matches(a: LoopSnapshot, b: LoopSnapshot) -> bool:
    tol = max(a.tol, b.tol)
    if float(np.linalg.norm(a.center - b.center)) > tol:
        return False
    if abs(a.diameter - b.diameter) > tol:
        return False
    if abs(a.perimeter - b.perimeter) > tol:
        return False
    return abs(float(a.normal @ b.normal)) >= float(np.cos(np.radians(10.0)))


def match_snapshots(
    geoms: list[LoopSnapshot], snaps: list[LoopSnapshot]
) -> list[int | None]:
    if not snaps:
        return []
    used: set[int] = set()
    out: list[int | None] = []
    for snap in snaps:
        found = None
        for j, geom in enumerate(geoms):
            if j not in used and snap_matches(snap, geom):
                found = j
                break
        if found is not None:
            used.add(found)
        out.append(found)
    return out


def validate_mesh(vertices: object, faces: object) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vertices)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"vertices must have shape (n, 3), got {v.shape}")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"faces must have shape (m, 3), got {f.shape}")
    if len(f) and not np.issubdtype(f.dtype, np.integer):
        raise ValueError("faces must be an integer array")
    if v.size and not np.isfinite(v).all():
        raise ValueError("vertices contain non-finite coordinates")
    if len(f) and (int(f.min()) < 0 or int(f.max()) >= len(v)):
        raise ValueError("face indices out of range")
    return v, f


def validate_mask(mask: object, length: int, name: str = "mask") -> np.ndarray | None:
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.ndim != 1 or arr.shape[0] != length:
        raise ValueError(f"{name} must have length {length}, got {arr.shape}")
    if arr.dtype == bool:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values")
        if not np.isin(arr, (0.0, 1.0)).all():
            raise ValueError(f"{name} must be boolean")
        return arr.astype(bool)
    if np.issubdtype(arr.dtype, np.integer):
        if not np.isin(arr, (0, 1)).all():
            raise ValueError(f"{name} must be boolean")
        return arr.astype(bool)
    raise ValueError(f"{name} must be boolean")


def _non_negative(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a number")
    out = float(value)
    if not np.isfinite(out) or out < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return out


def validate_policy(policy: RepairPolicy, n_vertices: int) -> RepairPolicy:
    if policy.goal not in ("repair", "watertight"):
        raise ValueError(f"unknown repair goal: {policy.goal!r}")
    if policy.control not in ("auto", "strict"):
        raise ValueError(f"unknown control mode: {policy.control!r}")
    tolerance = _non_negative(policy.tolerance, "tolerance")
    band = _non_negative(policy.transition_band, "transition_band")
    mask = validate_mask(
        policy.allowed_vertex_mask, n_vertices, "allowed_vertex_mask"
    )
    sections: list[tuple[np.ndarray, float]] = []
    for item in policy.sections or []:
        normal, offset = item
        n = np.asarray(normal, dtype=np.float64)
        if n.shape != (3,) or not np.isfinite(n).all() or not np.linalg.norm(n):
            raise ValueError("section normal must be a finite non-zero vector")
        off = float(offset)
        if not np.isfinite(off):
            raise ValueError("section offset must be finite")
        sections.append((n, off))
    return RepairPolicy(
        goal=policy.goal,
        tolerance=tolerance,
        allowed_vertex_mask=mask,
        transition_band=band or 0.0,
        protected_loops=list(policy.protected_loops),
        protected_components=list(policy.protected_components),
        sections=sections,
        control=policy.control,
    )


def same_topology(a: Any, b: Any) -> bool:
    af = np.asarray(a.faces)
    bf = np.asarray(b.faces)
    av = np.asarray(a.vertices)
    bv = np.asarray(b.vertices)
    return (
        af.shape == bf.shape
        and av.shape == bv.shape
        and np.array_equal(af, bf)
    )


def _mesh_arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
    )


def _eps(vertices: np.ndarray) -> float:
    if len(vertices) == 0:
        return 1e-8
    d = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    return 1e-8 * max(d, 1.0)


class _SurfaceIndex:
    __slots__ = (
        "signature",
        "tri",
        "centroids",
        "radii",
        "tree",
        "diag",
        "r_cut",
        "r_max",
        "outlier_ids",
        "outlier_tree",
    )

    def __init__(
        self, vertices: np.ndarray, faces: np.ndarray, signature: tuple
    ) -> None:
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        tri = v[f]
        centroids = tri.mean(axis=1)
        radii = np.linalg.norm(tri - centroids[:, None, :], axis=2).max(axis=1)
        self.signature = signature
        self.tri = tri
        self.centroids = centroids
        self.radii = radii
        self.tree = cKDTree(centroids)
        self.diag = (
            float(np.linalg.norm(v.max(axis=0) - v.min(axis=0))) if len(v) else 0.0
        )
        median = float(np.median(radii)) if len(radii) else 0.0
        self.r_cut = 1.5 * median
        self.r_max = float(radii.max()) if len(radii) else 0.0
        if self.r_max > self.r_cut:
            self.outlier_ids = np.flatnonzero(radii > self.r_cut)
            self.outlier_tree = cKDTree(centroids[self.outlier_ids])
        else:
            self.outlier_ids = np.zeros(0, dtype=np.int64)
            self.outlier_tree = None


def _surface_index(vertices: object, faces: object) -> _SurfaceIndex | None:
    raw_v = np.asarray(vertices)
    raw_f = np.asarray(faces)
    if len(raw_f) == 0:
        return None
    key = (array_signature(raw_v), array_signature(raw_f))
    hit = _INDEX_CACHE.get(key)
    if hit is not None:
        _INDEX_CACHE.move_to_end(key)
        return hit
    idx = _SurfaceIndex(raw_v, raw_f, key)
    _INDEX_CACHE[key] = idx
    while len(_INDEX_CACHE) > _CACHE_LIMIT:
        _INDEX_CACHE.popitem(last=False)
    return idx


def _refine_points(
    dist: np.ndarray,
    need_ids: np.ndarray,
    pts_need: np.ndarray,
    d_need: np.ndarray,
    index: _SurfaceIndex,
    tree: cKDTree,
    subset: np.ndarray | None,
    r_lim: float,
    cap: int,
) -> None:
    radii = index.radii
    counts = np.asarray(
        tree.query_ball_point(pts_need, d_need + r_lim, return_length=True),
        dtype=np.int64,
    )
    take = np.flatnonzero((counts > 0) & (counts <= _REFINE_CAP))
    if len(take) == 0:
        return
    for start in range(0, len(take), 4096):
        chunk = take[start : start + 4096]
        lists = tree.query_ball_point(pts_need[chunk], d_need[chunk] + r_lim)
        lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
        if not int(lens.sum()):
            continue
        flat = np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])
        if subset is not None:
            flat = subset[flat]
        owner = np.repeat(chunk, lens)
        pdist = np.linalg.norm(index.centroids[flat] - pts_need[owner], axis=1)
        ok = (pdist - radii[flat]) < d_need[owner]
        flat = flat[ok]
        if len(flat) == 0:
            continue
        owner = owner[ok]
        pdist = pdist[ok]
        groups, inverse, surv = np.unique(owner, return_inverse=True, return_counts=True)
        if int(surv.max()) > cap:
            order = np.lexsort((pdist, inverse))
            first = np.r_[0, np.cumsum(surv)[:-1]]
            rank = np.arange(len(order)) - np.repeat(first, surv)
            keep = rank < cap
            order = order[keep]
            flat = flat[order]
            owner = owner[order]
        closest = _triangles.closest_point(index.tri[flat], pts_need[owner])
        refined = np.linalg.norm(closest - pts_need[owner], axis=1)
        np.minimum.at(dist, need_ids[owner], refined)


def point_to_surface(
    points: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    k: int = 8,
    refine: bool = True,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros(0)
    index = _surface_index(vertices, faces)
    if index is None:
        return np.full(len(pts), np.inf)
    n = len(index.tri)
    kk = min(int(k), n)
    kd_dist, ids = index.tree.query(pts, k=kk)
    if kk == 1:
        kd_dist = kd_dist[:, None]
        ids = ids[:, None]
    flat_tri = index.tri[ids.reshape(-1)]
    flat_pts = np.repeat(pts, kk, axis=0)
    closest = _triangles.closest_point(flat_tri, flat_pts)
    dist = np.linalg.norm(closest - flat_pts, axis=1).reshape(len(pts), kk).min(axis=1)
    if not refine or n <= kk:
        return dist
    eps = 1e-11 * max(index.diag, 1.0)
    gap = kd_dist[:, -1] - dist
    need = (gap > eps) & (dist > eps)
    if not need.any():
        return dist
    need_ids = np.flatnonzero(need)
    gap_need = gap[need_ids]
    main_ids = need_ids[gap_need < index.r_cut]
    if len(main_ids):
        _refine_points(
            dist,
            main_ids,
            pts[main_ids],
            dist[main_ids],
            index,
            index.tree,
            None,
            index.r_cut,
            _REFINE_CAP,
        )
    if index.outlier_tree is not None:
        out_ids = need_ids[gap_need < index.r_max]
        if len(out_ids):
            _refine_points(
                dist,
                out_ids,
                pts[out_ids],
                dist[out_ids],
                index,
                index.outlier_tree,
                index.outlier_ids,
                index.r_max,
                _OUTLIER_CAP,
            )
    return dist


def deviation_points(
    vertices: np.ndarray, faces: np.ndarray, max_points: int = 20000, seed: int = 42
) -> np.ndarray:
    raw_v = np.asarray(vertices)
    raw_f = np.asarray(faces)
    key = (
        array_signature(raw_v),
        array_signature(raw_f),
        int(max_points),
        int(seed),
    )
    hit = _POINTS_CACHE.get(key)
    if hit is not None:
        _POINTS_CACHE.move_to_end(key)
        return hit
    pts = _sample_deviation_points(raw_v, raw_f, max_points, seed)
    _POINTS_CACHE[key] = pts
    while len(_POINTS_CACHE) > _CACHE_LIMIT:
        _POINTS_CACHE.popitem(last=False)
    return pts


def _sample_deviation_points(
    vertices: np.ndarray, faces: np.ndarray, max_points: int, seed: int
) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return v.copy()
    tri = v[f]
    centroids = tri.mean(axis=1)
    used = np.unique(f)
    surf_v = v[used] if len(used) else v
    if len(surf_v) + len(f) <= max_points // 2:
        mids = np.vstack(
            [
                (tri[:, 0] + tri[:, 1]) / 2.0,
                (tri[:, 1] + tri[:, 2]) / 2.0,
                (tri[:, 2] + tri[:, 0]) / 2.0,
            ]
        )
        return np.vstack([surf_v, centroids, mids])
    rng = np.random.default_rng(seed)
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    total = float(area.sum())
    count_v = min(len(surf_v), max_points // 2)
    parts = [surf_v[rng.choice(len(surf_v), size=count_v, replace=False)]]
    if total > 0:
        n = max_points - count_v
        idx = rng.choice(len(f), size=n, p=area / total)
        r1 = np.sqrt(rng.random(n))
        r2 = rng.random(n)
        parts.append(
            (1.0 - r1)[:, None] * tri[idx, 0]
            + (r1 * (1.0 - r2))[:, None] * tri[idx, 1]
            + (r1 * r2)[:, None] * tri[idx, 2]
        )
    return np.vstack(parts)


def _in_loops(points: np.ndarray, loops: list[LoopSnapshot]) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    mask = np.zeros(len(pts), dtype=bool)
    for lp in loops:
        poly = None if lp.points is None else np.asarray(lp.points, dtype=np.float64)
        if poly is None or len(poly) < 3:
            rel = pts - lp.center
            axial = rel @ lp.normal
            radial = rel - axial[:, None] * lp.normal[None, :]
            radius = np.linalg.norm(radial, axis=1)
            reach = max(0.6 * lp.diameter, lp.tol)
            mask |= (np.abs(axial) <= reach) & (radius <= reach)
            continue
        n = np.asarray(lp.normal, dtype=np.float64)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        helper = (
            np.array([1.0, 0.0, 0.0])
            if abs(float(n[0])) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        u = np.cross(n, helper)
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        w = np.cross(n, u)
        rel = pts - lp.center
        px = rel @ u
        py = rel @ w
        prel = poly - lp.center
        qx = prel @ u
        qy = prel @ w
        inside = np.zeros(len(pts), dtype=bool)
        j = len(poly) - 1
        for i in range(len(poly)):
            yi, yj = qy[i], qy[j]
            cond = ((yi > py) != (yj > py)) & (
                px < (qx[j] - qx[i]) * (py - yi) / (yj - yi + 1e-300) + qx[i]
            )
            inside ^= cond
            j = i
        seg = np.roll(poly, -1, axis=0) - poly
        seg_len2 = np.sum(seg * seg, axis=1)
        rel_all = pts[:, None, :] - poly[None, :, :]
        t = np.sum(rel_all * seg[None, :, :], axis=2) / np.maximum(
            seg_len2[None, :], 1e-300
        )
        t = np.clip(t, 0.0, 1.0)
        closest = poly[None, :, :] + t[:, :, None] * seg[None, :, :]
        near = (
            np.min(np.linalg.norm(pts[:, None, :] - closest, axis=2), axis=1)
            <= max(lp.tol, 1e-9)
        )
        mask |= inside | near
    return mask


def measure_rebuild_deviation(
    prev: Any,
    cand: Any,
    filled_loops: list[LoopSnapshot] | None = None,
    max_points: int = 20000,
    seed: int = 42,
) -> dict[str, float]:
    pv = np.asarray(prev.vertices)
    pf = np.asarray(prev.faces)
    cv = np.asarray(cand.vertices)
    cf = np.asarray(cand.faces)
    src_pts = deviation_points(pv, pf, max_points, seed)
    cand_pts = deviation_points(cv, cf, max_points, seed)
    if filled_loops:
        keep = ~_in_loops(cand_pts, filled_loops)
        cand_pts = cand_pts[keep]
    d_prev_to_cand = point_to_surface(src_pts, cv, cf)
    d_cand_to_prev = (
        point_to_surface(cand_pts, pv, pf) if len(cand_pts) else np.zeros(0)
    )
    return {
        "source_to_candidate_max": float(d_prev_to_cand.max())
        if len(d_prev_to_cand)
        else 0.0,
        "candidate_to_source_max": float(d_cand_to_prev.max())
        if len(d_cand_to_prev)
        else 0.0,
    }


def section_points(
    vertices: np.ndarray, faces: np.ndarray, normal: object, offset: float
) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n = np.asarray(normal, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm == 0.0:
        raise ValueError("section normal must be non-zero")
    n = n / norm
    if len(f) == 0:
        return np.zeros((0, 3))
    d = v @ n - float(offset)
    scale = max(float(np.abs(v).max()) if len(v) else 1.0, 1.0)
    eps = 1e-12 * scale
    out = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        da = d[f[:, i]]
        db = d[f[:, j]]
        a_on = np.abs(da) <= eps
        b_on = np.abs(db) <= eps
        if a_on.any():
            out.append(v[f[a_on, i]])
        if b_on.any():
            out.append(v[f[b_on, j]])
        cross = ((da > eps) & (db < -eps)) | ((da < -eps) & (db > eps))
        if not cross.any():
            continue
        a = v[f[cross, i]]
        b = v[f[cross, j]]
        t = da[cross] / (da[cross] - db[cross])
        out.append(a + t[:, None] * (b - a))
    if not out:
        return np.zeros((0, 3))
    return np.vstack(out)


def _section_segments(
    vertices: np.ndarray, faces: np.ndarray, normal: object, offset: float
) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n = np.asarray(normal, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm == 0.0:
        raise ValueError("section normal must be non-zero")
    n = n / norm
    if len(f) == 0:
        return np.zeros((0, 2, 3))
    d = v @ n - float(offset)
    scale = max(float(np.abs(v).max()) if len(v) else 1.0, 1.0)
    eps = 1e-12 * scale
    face_ids = []
    points = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        da = d[f[:, i]]
        db = d[f[:, j]]
        a_on = np.abs(da) <= eps
        b_on = np.abs(db) <= eps
        if a_on.any():
            face_ids.append(np.nonzero(a_on)[0])
            points.append(v[f[a_on, i]])
        if b_on.any():
            face_ids.append(np.nonzero(b_on)[0])
            points.append(v[f[b_on, j]])
        cross = ((da > eps) & (db < -eps)) | ((da < -eps) & (db > eps))
        if cross.any():
            a = v[f[cross, i]]
            b = v[f[cross, j]]
            t = da[cross] / (da[cross] - db[cross])
            face_ids.append(np.nonzero(cross)[0])
            points.append(a + t[:, None] * (b - a))
    if not face_ids:
        return np.zeros((0, 2, 3))
    ids = np.concatenate(face_ids)
    pts = np.vstack(points)
    order = np.argsort(ids)
    ids = ids[order]
    pts = pts[order]
    uniq, starts = np.unique(ids, return_index=True)
    bounds = list(starts) + [len(ids)]
    segs = []
    for k in range(len(uniq)):
        group = pts[bounds[k] : bounds[k + 1]]
        unique: list[np.ndarray] = []
        for p in group:
            if not any(np.linalg.norm(p - q) <= eps for q in unique):
                unique.append(p)
        if len(unique) == 2:
            segs.append((unique[0], unique[1]))
        elif len(unique) >= 3:
            for i in range(len(unique)):
                for j in range(i + 1, len(unique)):
                    if np.linalg.norm(unique[i] - unique[j]) > eps:
                        segs.append((unique[i], unique[j]))
    if not segs:
        return np.zeros((0, 2, 3))
    return np.asarray(segs, dtype=np.float64)


def _sample_segments(segments: np.ndarray, samples: int = 5) -> np.ndarray:
    if len(segments) == 0:
        return np.zeros((0, 3))
    t = np.linspace(0.0, 1.0, samples)[None, :, None]
    a = segments[:, 0][:, None, :]
    b = segments[:, 1][:, None, :]
    pts = a + t * (b - a)
    return pts.reshape(-1, 3)


def _point_to_segments(points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    if len(points) == 0 or len(segments) == 0:
        return np.zeros(0)
    a = segments[:, 0]
    b = segments[:, 1]
    ab = b - a
    denom = (ab * ab).sum(axis=1)
    safe = np.where(denom > 0.0, denom, 1.0)
    out = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), 256):
        chunk = points[start : start + 256]
        ap = chunk[:, None, :] - a[None, :, :]
        t = np.clip((ap * ab[None, :, :]).sum(axis=2) / safe[None, :], 0.0, 1.0)
        closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        distances = np.linalg.norm(chunk[:, None, :] - closest, axis=2)
        out[start : start + 256] = distances.min(axis=1)
    return out


def section_distance(
    prev: Any,
    cand: Any,
    sections: list[tuple[np.ndarray, float]],
    *,
    contour: bool = False,
) -> list[dict[str, Any]]:
    pv, pf = _mesh_arrays(prev)
    cv, cf = _mesh_arrays(cand)
    out: list[dict[str, Any]] = []
    for normal, offset in sections:
        n = np.asarray(normal, dtype=np.float64)
        if contour:
            seg_p = _section_segments(pv, pf, n, float(offset))
            seg_c = _section_segments(cv, cf, n, float(offset))
            if len(seg_p) and len(seg_c):
                pts_p = _sample_segments(seg_p)
                pts_c = _sample_segments(seg_c)
                d1 = _point_to_segments(pts_p, seg_c)
                d2 = _point_to_segments(pts_c, seg_p)
                dist = float(max(float(d1.max()), float(d2.max())))
                out.append(
                    {
                        "normal": [float(x) for x in n],
                        "offset": float(offset),
                        "distance": dist,
                    }
                )
                continue
        sp = section_points(pv, pf, n, float(offset))
        sc = section_points(cv, cf, n, float(offset))
        if len(sp) == 0 and len(sc) == 0:
            dist = 0.0
        elif len(sp) == 0 or len(sc) == 0:
            dist = float("inf")
        else:
            d1 = cKDTree(sc).query(sp, k=1)[0]
            d2 = cKDTree(sp).query(sc, k=1)[0]
            dist = float(max(float(d1.max()), float(d2.max())))
        out.append(
            {
                "normal": [float(x) for x in n],
                "offset": float(offset),
                "distance": dist,
            }
        )
    return out


def _expanded_mask(prev: Any, policy: RepairPolicy, eps: float) -> np.ndarray:
    v = np.asarray(prev.vertices, dtype=np.float64)
    mask = validate_mask(policy.allowed_vertex_mask, len(v), "allowed_vertex_mask")
    if mask is None:
        return np.ones(len(v), dtype=bool)
    expanded = mask.copy()
    band = float(policy.transition_band or 0.0)
    if band > 0 and mask.any():
        dist, _ = cKDTree(v[mask]).query(v, k=1)
        expanded |= dist <= band + eps
    return expanded


def check_local_region(
    prev: Any, cand: Any, policy: RepairPolicy, eps: float
) -> str | None:
    if policy.allowed_vertex_mask is None:
        return None
    expanded = _expanded_mask(prev, policy, eps)
    pv, pf = _mesh_arrays(prev)
    cv, cf = _mesh_arrays(cand)
    if same_topology(prev, cand):
        protected = ~expanded
        if protected.any():
            diff = np.abs(cv[protected] - pv[protected])
            if len(diff) and float(diff.max()) > eps:
                return "outside allowed region changed"
        return None
    protected_idx = np.where(~expanded)[0]
    if len(protected_idx):
        dist, _ = cKDTree(cv).query(pv[protected_idx], k=1)
        if float(dist.max()) > eps:
            return "outside allowed region changed"
    band = float(policy.transition_band or 0.0)
    if expanded.any():
        allowed_faces = pf[expanded[pf].any(axis=1)]
        region_pts = pv[np.unique(allowed_faces)] if len(allowed_faces) else pv[expanded]
        lo = region_pts.min(axis=0) - band - eps
        hi = region_pts.max(axis=0) + band + eps
    else:
        lo = pv.min(axis=0) - eps
        hi = pv.min(axis=0) + eps
    src_dist, _ = cKDTree(pv).query(cv, k=1)
    new_pts = cv[src_dist > eps]
    if len(new_pts):
        outside = ((new_pts < lo) | (new_pts > hi)).any(axis=1)
        if outside.any():
            return "geometry added outside allowed region"
    return None


def geometrically_equal(a: Any, b: Any, eps: float | None = None) -> bool:
    av, af = _mesh_arrays(a)
    bv, bf = _mesh_arrays(b)
    if len(av) != len(bv) or len(af) != len(bf):
        return False
    if same_topology(a, b):
        limit = _eps(av) if eps is None else float(eps)
        return float(np.max(np.abs(av - bv))) <= limit if len(av) else True
    limit = _eps(av) if eps is None else float(eps)
    if len(av) == 0:
        return True
    d1, _ = cKDTree(bv).query(av, k=1)
    d2, _ = cKDTree(av).query(bv, k=1)
    return float(max(d1.max(), d2.max())) <= limit


class StepExecutor:
    def __init__(
        self,
        source: Any,
        *,
        policy: RepairPolicy | None = None,
        hooks: dict[str, Callable[[Any], Any]] | None = None,
    ) -> None:
        self.source = source.copy()
        validate_mesh(self.source.vertices, self.source.faces)
        self.current = source.copy()
        self.policy = validate_policy(
            policy or RepairPolicy(), len(self.source.vertices)
        )
        self.tolerance = self.policy.tolerance
        self.hooks = dict(hooks or {})
        self.protected: list[LoopSnapshot] = list(self.policy.protected_loops)
        self.records: list[dict[str, Any]] = []
        self.final_reason = ""
        self.accepted_count = 0

    def set_protected(self, snaps: list[LoopSnapshot]) -> None:
        self.protected = list(snaps)

    def add_protected(self, snaps: list[LoopSnapshot]) -> None:
        for snap in snaps:
            if not any(snap_matches(snap, known) for known in self.protected):
                self.protected.append(snap)

    def skip(self, name: str, reason: str, params: dict[str, Any] | None = None) -> None:
        self.records.append(
            {
                "name": name,
                "params": dict(params or {}),
                "reason": reason,
                "status": "skipped",
                "before": {
                    "faces": len(self.current.faces),
                    "vertices": len(self.current.vertices),
                },
                "after": {},
                "duration_ms": 0.0,
                "affected": [],
            }
        )

    def _boundaries(self, mesh: Any) -> list[tuple[LoopSnapshot, str]] | None:
        fn = self.hooks.get("boundaries")
        if fn is None:
            return None
        return list(fn(mesh))

    def _disappeared(self, prev: Any, cand: Any) -> list[LoopSnapshot]:
        pb = self._boundaries(prev)
        cb = self._boundaries(cand)
        if pb is None or cb is None:
            return []
        prev_geoms = [s for s, _ in pb]
        cand_geoms = [s for s, _ in cb]
        matched = match_snapshots(cand_geoms, prev_geoms)
        return [snap for snap, m in zip(prev_geoms, matched) if m is None]

    def _check_protected(self, cand: Any) -> str | None:
        if not self.protected:
            return None
        bounds = self._boundaries(cand)
        if bounds is None:
            return "mandatory check unavailable: boundaries"
        geoms = [s for s, _ in bounds]
        matched = match_snapshots(geoms, self.protected)
        if any(m is None for m in matched):
            return "protected boundary changed"
        return None

    def _check_boundaries(
        self,
        prev: Any,
        cand: Any,
        allow_closed_loops: bool,
        allow_new_loops: bool,
    ) -> str | None:
        if self.hooks.get("boundaries") is None:
            return None
        prev_bounds = self._boundaries(prev)
        cand_bounds = self._boundaries(cand)
        if prev_bounds is None or cand_bounds is None:
            return "mandatory check unavailable: boundaries"
        prev_geoms = [s for s, _ in prev_bounds]
        cand_geoms = [s for s, _ in cand_bounds]
        closed = match_snapshots(cand_geoms, prev_geoms)
        if not allow_closed_loops and any(m is None for m in closed):
            return "boundary lost"
        opened = match_snapshots(prev_geoms, cand_geoms)
        for (snap, decision), m in zip(cand_bounds, opened):
            if m is not None:
                continue
            if decision == "fill":
                return "new defect"
            if not allow_new_loops:
                return "new boundary"
        return None

    def _check_intersections(
        self, prev: Any, cand: Any
    ) -> tuple[str | None, int | None, int | None]:
        fn = self.hooks.get("intersection_mask")
        if fn is None:
            return None, None, None
        try:
            before = np.asarray(fn(prev), dtype=bool)
            after = np.asarray(fn(cand), dtype=bool)
        except Exception as exc:
            return (
                f"mandatory check unavailable: self_intersections ({type(exc).__name__})",
                None,
                None,
            )
        if len(after) != len(cand.faces):
            return "mandatory check unavailable: self_intersections", None, None
        count_before = int(before.sum())
        count_after = int(after.sum())
        if count_after > count_before:
            return "new self-intersections", count_before, count_after
        if same_topology(prev, cand) and len(before) == len(after):
            if bool((after & ~before).any()):
                return "new self-intersections", count_before, count_after
        return None, count_before, count_after

    def _measure_deviation(
        self, prev: Any, cand: Any, tol: float | None, eps: float
    ) -> tuple[dict[str, Any], float, str | None]:
        same = same_topology(prev, cand)
        dev: dict[str, Any] = {"topology": "same" if same else "rebuilt"}
        worst = 0.0
        if same:
            pv = np.asarray(prev.vertices, dtype=np.float64)
            cv = np.asarray(cand.vertices, dtype=np.float64)
            sv = np.asarray(self.source.vertices, dtype=np.float64)
            max_prev = float(np.max(np.linalg.norm(cv - pv, axis=1))) if len(cv) else 0.0
            max_src = None
            if len(sv) == len(cv):
                max_src = (
                    float(np.max(np.linalg.norm(cv - sv, axis=1))) if len(cv) else 0.0
                )
            dev["max_displacement"] = max_prev
            dev["max_displacement_source"] = max_src
            worst = max_prev if max_src is None else max(max_prev, max_src)
        else:
            filled_prev = self._disappeared(prev, cand)
            d_prev = measure_rebuild_deviation(prev, cand, filled_prev)
            filled_src = self._disappeared(self.source, cand)
            d_src = measure_rebuild_deviation(self.source, cand, filled_src)
            dev["previous"] = d_prev
            dev["source"] = d_src
            worst = max(
                d_prev["source_to_candidate_max"],
                d_prev["candidate_to_source_max"],
                d_src["source_to_candidate_max"],
                d_src["candidate_to_source_max"],
            )
        sections = list(self.policy.sections or [])
        if sections:
            measured = section_distance(prev, cand, sections, contour=True)
            dev["sections"] = measured
            for item in measured:
                if np.isfinite(item["distance"]):
                    worst = max(worst, float(item["distance"]))
                else:
                    worst = float("inf")
        if tol is not None and worst > float(tol) + eps:
            return dev, worst, f"tolerance exceeded: {worst:.6g} > {float(tol):g}"
        return dev, worst, None

    def run(
        self,
        name: str,
        fn: Callable[[Any], Any],
        *,
        params: dict[str, Any] | None = None,
        reason: str = "",
        local: bool = False,
        allow_closed_loops: bool = False,
        allow_component_loss: bool = False,
        allow_new_loops: bool = False,
        check_intersections: bool = True,
        tolerance: float | None = None,
    ) -> bool:
        start = time.perf_counter()
        prev = self.current
        tol = self.tolerance if tolerance is None else tolerance
        record: dict[str, Any] = {
            "name": name,
            "params": dict(params or {}),
            "reason": reason,
            "status": "",
            "before": {
                "faces": len(prev.faces),
                "vertices": len(prev.vertices),
            },
            "after": {},
            "duration_ms": 0.0,
            "affected": [],
        }

        def finish(status: str, why: str, candidate: Any = None) -> bool:
            record["status"] = status
            record["reason"] = why
            if candidate is not None:
                record["after"]["faces"] = len(candidate.faces)
                record["after"]["vertices"] = len(candidate.vertices)
            record["duration_ms"] = round((time.perf_counter() - start) * 1000.0, 3)
            self.records.append(record)
            return status in ("applied", "skipped")

        try:
            candidate = fn(self.current.copy())
        except Exception as exc:
            return finish("failed", f"error: {type(exc).__name__}: {exc}")
        try:
            validate_mesh(candidate.vertices, candidate.faces)
        except ValueError as exc:
            return finish("rolled_back", f"invalid candidate: {exc}")
        if len(candidate.faces) == 0 or len(candidate.vertices) == 0:
            return finish("rolled_back", "empty mesh")
        if (
            np.asarray(prev.vertices).shape == np.asarray(candidate.vertices).shape
            and np.asarray(prev.faces).shape == np.asarray(candidate.faces).shape
            and np.array_equal(prev.vertices, candidate.vertices)
            and np.array_equal(prev.faces, candidate.faces)
        ):
            return finish("skipped", "no change", candidate)

        eps = _eps(np.asarray(self.source.vertices, dtype=np.float64))
        try:
            why = self._check_protected(candidate)
        except Exception as exc:
            why = f"mandatory check unavailable: boundaries ({type(exc).__name__})"
        if why:
            return finish("rolled_back", why, candidate)
        try:
            why = self._check_boundaries(
                prev, candidate, allow_closed_loops, allow_new_loops
            )
        except Exception as exc:
            why = f"mandatory check unavailable: boundaries ({type(exc).__name__})"
        if why:
            return finish("rolled_back", why, candidate)
        comp_fn = self.hooks.get("components")
        if comp_fn is not None:
            try:
                comp_prev = int(comp_fn(prev))
                comp_cand = int(comp_fn(candidate))
            except Exception as exc:
                return finish(
                    "rolled_back",
                    f"mandatory check unavailable: components ({type(exc).__name__})",
                    candidate,
                )
            if not allow_component_loss and comp_cand < comp_prev:
                return finish("rolled_back", "component lost", candidate)
            if self.policy.protected_components and comp_cand < len(
                self.policy.protected_components
            ):
                return finish("rolled_back", "protected component lost", candidate)
        if local:
            try:
                why = check_local_region(prev, candidate, self.policy, eps)
            except Exception as exc:
                why = f"mandatory check unavailable: region ({type(exc).__name__})"
            if why:
                return finish("rolled_back", why, candidate)
        try:
            dev, worst, why = self._measure_deviation(prev, candidate, tol, eps)
            record["after"]["deviation"] = dev
            record["after"]["deviation_max"] = worst
        except Exception as exc:
            return finish(
                "rolled_back",
                f"mandatory check unavailable: deviation ({type(exc).__name__})",
                candidate,
            )
        if why:
            return finish("rolled_back", why, candidate)
        if check_intersections:
            why, before_i, after_i = self._check_intersections(prev, candidate)
            if before_i is not None:
                record["after"]["self_intersections"] = after_i
            if why:
                return finish("rolled_back", why, candidate)
        self.current = candidate
        self.accepted_count += 1
        record["affected"] = ["mesh"]
        return finish("applied", reason or "applied", candidate)

    def finish(self, final_check: Callable[[Any], str | None] | None = None) -> Any:
        self.final_reason = ""
        why: str | None = None
        if final_check is not None:
            try:
                why = final_check(self.current)
            except Exception as exc:
                why = f"final check failed: {type(exc).__name__}: {exc}"
        if why is None:
            try:
                validate_mesh(self.current.vertices, self.current.faces)
            except ValueError as exc:
                why = f"final check failed: {exc}"
        if why is not None:
            self.final_reason = why
            self.records.append(
                {
                    "name": "Final check",
                    "params": {},
                    "reason": why,
                    "status": "rolled_back",
                    "before": {
                        "faces": len(self.current.faces),
                        "vertices": len(self.current.vertices),
                    },
                    "after": {
                        "faces": len(self.source.faces),
                        "vertices": len(self.source.vertices),
                    },
                    "duration_ms": 0.0,
                    "affected": ["all"],
                }
            )
            return self.source.copy()
        return self.current

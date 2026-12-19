from __future__ import annotations

import struct
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymeshlab as ml
import trimesh
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    source: str | None = None

    def copy(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.faces.copy(), self.source)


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

    @property
    def size(self) -> np.ndarray:
        return self.bbox_max - self.bbox_min

    @property
    def print_ready(self) -> bool:
        return self.watertight and self.components >= 1 and self.volume > 0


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


@dataclass
class RepairReport:
    steps: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    before: Diagnostics | None = None
    after: Diagnostics | None = None
    removed_components: int = 0
    large_components: list[int] = field(default_factory=list)
    holes_closed: int = 0
    holes_left: int = 0


def _directed_edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = faces.reshape(-1).astype(np.int64)
    v = np.roll(faces, -1, axis=1).reshape(-1).astype(np.int64)
    return u, v


def _unique_edges(faces: np.ndarray, n_vertices: int):
    u, v = _directed_edges(faces)
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    und = lo * n_vertices + hi
    _, und_inv, und_counts = np.unique(und, return_inverse=True, return_counts=True)
    dir_key = u * n_vertices + v
    _, dir_inv, dir_counts = np.unique(dir_key, return_inverse=True, return_counts=True)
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
    uniq, inverse = np.unique(face_labels, return_inverse=True)
    sizes = np.bincount(inverse)
    order = np.argsort(sizes)[::-1]
    remap = np.empty(len(uniq), dtype=np.int64)
    remap[order] = np.arange(len(uniq))
    return remap[inverse], sizes[order].astype(np.int64)


def diagnose(mesh: Mesh) -> Diagnostics:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    n = len(v)
    if len(f) == 0 or n == 0:
        return Diagnostics(0, 0, 0, 0, 0, False, 0, [], [], 0.0, np.zeros(3), np.zeros(3))
    u, vv, und_inv, und_counts, dir_inv, dir_counts = _unique_edges(f, n)
    boundary_edges = int((und_counts == 1).sum())
    non_manifold_edges = int((und_counts > 2).sum())
    inconsistent_edges = int((dir_counts > 1).sum())
    comp, sizes = components(f, n)
    loops = boundary_loops(f, n)
    diameters = [loop_diameter(v, loop) for loop in loops]
    volume = float(
        np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6.0
    )
    return Diagnostics(
        vertices=n,
        faces=len(f),
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        inconsistent_edges=inconsistent_edges,
        watertight=(boundary_edges == 0 and non_manifold_edges == 0 and inconsistent_edges == 0),
        components=int(len(sizes)),
        component_sizes=[int(s) for s in sizes],
        holes=[len(loop) for loop in loops],
        volume=volume,
        bbox_min=v.min(axis=0),
        bbox_max=v.max(axis=0),
        hole_diameters=diameters,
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
    return np.concatenate(a_parts), np.concatenate(b_parts)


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
    for cid in range(len(sizes)):
        mask = comp == cid
        faces_c = f[mask]
        volume = np.einsum(
            "ij,ij->i",
            v[faces_c[:, 0]],
            np.cross(v[faces_c[:, 1]], v[faces_c[:, 2]]),
        ).sum()
        if volume < 0:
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


def repair(mesh: Mesh, params: RepairParams | None = None) -> tuple[Mesh, RepairReport]:
    params = params or RepairParams()
    report = RepairReport(before=diagnose(mesh))
    steps = report.steps
    skipped = report.skipped

    if params.weld:
        ms = _to_ms(mesh)
        ms.meshing_merge_close_vertices(threshold=ml.PercentageValue(params.weld_percent))
        ms.meshing_remove_duplicate_vertices()
        ms.meshing_remove_null_faces()
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_unreferenced_vertices()
        work = _from_ms(ms, mesh.source)
        if len(work.faces) < len(mesh.faces):
            steps.append(f"Removed extra faces: {len(mesh.faces) - len(work.faces)}")
    else:
        skipped.append("Clean up")
        work = mesh.copy()

    if params.remove_fragments:
        comp, sizes = components(work.faces, len(work.vertices))
        if len(sizes) > 1:
            threshold = max(1, int(sizes[0] * params.min_component_fraction))
            keep = sizes >= threshold
            report.large_components = [int(s) for s in sizes[keep]]
            removed = int((~keep).sum())
            if removed > 0:
                report.removed_components = removed
                mask = keep[comp]
                faces_kept = work.faces[mask]
                v, f = _compact(work.vertices, faces_kept)
                work = Mesh(v, f, mesh.source)
                steps.append(f"Removed small fragments: {removed}")
            if len(report.large_components) > 1:
                steps.append(f"Large shells: {len(report.large_components)}")
    else:
        skipped.append("Remove small fragments")

    if params.repair_non_manifold:
        ms = _to_ms(work)
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        work = _from_ms(ms, mesh.source)
        work = orient_outward(work)
    else:
        skipped.append("Repair topology")

    if params.fill_holes:
        work, closed = fill_holes(work, max_diameter=params.max_hole_diameter)
        loops_after = boundary_loops(work.faces, len(work.vertices))
        if any(
            loop_diameter(work.vertices, lp) <= params.max_hole_diameter
            for lp in loops_after
        ):
            work, extra_closed = fill_holes(work, max_diameter=params.max_hole_diameter)
            closed += extra_closed
            loops_after = boundary_loops(work.faces, len(work.vertices))
        holes_after = loops_after
        report.holes_closed = closed
        report.holes_left = len(holes_after)
        if closed:
            steps.append(
                f"Filled holes: {closed} (up to {params.max_hole_diameter:g} mm)"
            )
        if report.holes_left:
            sizes = sorted(
                (loop_diameter(work.vertices, loop) for loop in holes_after),
                reverse=True,
            )
            shown = ", ".join(f"{s:.1f}" for s in sizes[:5])
            steps.append(
                f"Large holes remaining: {report.holes_left} ({shown} mm) — "
                "select a hole and fill it, or run Reconstruct"
            )
    else:
        skipped.append("Fill holes")
        report.holes_closed = 0
        report.holes_left = len(boundary_loops(work.faces, len(work.vertices)))

    if params.smooth and params.smooth_iterations > 0:
        work = taubin_smooth(work, iterations=int(params.smooth_iterations))
        steps.append(f"Shape-preserving smoothing: {params.smooth_iterations} steps")
    elif not params.smooth:
        skipped.append("Smooth")

    if params.simplify and len(work.faces) > params.decimate_threshold:
        before_faces = len(work.faces)
        work = decimate(work, params.decimate_target)
        steps.append(f"Simplified: {before_faces} → {len(work.faces)} triangles")
    elif not params.simplify:
        skipped.append("Simplify")

    report.after = diagnose(work)
    return work, report


def decimate(mesh: Mesh, target_faces: int) -> Mesh:
    if len(mesh.faces) <= target_faces:
        return mesh.copy()
    ms = _to_ms(mesh)
    ms.set_selection_none()
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target_faces))
    ms.meshing_remove_unreferenced_vertices()
    return _from_ms(ms, mesh.source)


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
    slot = np.arange(len(rows)) - np.repeat(starts, counts)
    table = np.zeros((n_faces, 3), dtype=np.float64)
    valid = np.zeros((n_faces, 3), dtype=bool)
    table[rows, slot] = vals
    valid[rows, slot] = True
    sorted_vals = np.where(valid, table, np.inf)
    sorted_vals.sort(axis=1)
    degree = valid.sum(axis=1)
    lo = np.maximum((degree - 1) // 2, 0)
    hi = np.maximum(degree // 2, 0)
    index = np.arange(n_faces)
    median = 0.5 * (sorted_vals[index, lo] + sorted_vals[index, hi])
    return np.where(degree > 0, median, 0.0)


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


def _boundary_directed_edges(faces: np.ndarray, n_vertices: int) -> set[tuple[int, int]]:
    u, v, und_inv, und_counts, _, _ = _unique_edges(faces, n_vertices)
    boundary_mask = und_counts[und_inv] == 1
    return set(zip(u[boundary_mask].tolist(), v[boundary_mask].tolist()))


def _face_normals(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    unit = np.divide(cross, np.where(length[:, None] > 0, length[:, None], 1.0))
    return unit, 0.5 * length


def _edge_faces(faces: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    e0 = faces[:, [0, 1, 2]].ravel()
    e1 = faces[:, [1, 2, 0]].ravel()
    keys = e0.astype(np.int64) * n_vertices + e1
    order = np.argsort(keys)
    fids = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    return keys[order], fids[order]


def _edge_neighbors(faces: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    e0 = faces[:, [0, 1, 2]].ravel()
    e1 = faces[:, [1, 2, 0]].ravel()
    keys = np.minimum(e0, e1).astype(np.int64) * n_vertices + np.maximum(e0, e1)
    order = np.argsort(keys)
    fids = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
    return keys[order], fids[order]


class _FillIndex:
    """Edge and normal lookups built once and shared across all holes of a pass."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.n_vertices = len(vertices)
        self.unit, self.area = _face_normals(vertices, faces)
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
    keys = np.unique(lo * n + hi)
    return set(keys.tolist())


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
    c, nrm, tol = _loop_plane(pts, vnorm, varea)
    d = (pts - c) @ nrm
    out = np.abs(d) > tol
    if int(out.sum()) == 0 or int((~out).sum()) < 3:
        out[:] = False
    lifted = pts.copy()
    lifted[out] = pts[out] - np.outer(d[out], nrm)
    center = lifted.mean(axis=0)
    _, _, vt = np.linalg.svd(lifted - center, full_matrices=False)
    bu, bv = vt[0], vt[1]
    p2 = np.column_stack([(lifted - center) @ bu, (lifted - center) @ bv])
    if out.any() and _polygon_self_intersects(p2):
        for step in range(1, 201):
            avg = 0.5 * (np.roll(p2, 1, axis=0) + np.roll(p2, -1, axis=0))
            p2[out] = p2[out] + 0.5 * (avg[out] - p2[out])
            if step % 5 == 0 and not _polygon_self_intersects(p2):
                break
        if _polygon_self_intersects(p2):
            return vertices, faces, 0
        lifted[out] = center + np.outer(p2[out, 0], bu) + np.outer(p2[out, 1], bv)
    tris = _ear_clip(
        p2, _forbidden_diagonals(faces, len(vertices), loop_arr, index.keys if index else None)
    )
    if not tris:
        return vertices, faces, 0
    if out.any():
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
        new_faces.append([a, b, c])
    faces_out = np.vstack([faces, np.asarray(new_faces, dtype=np.int64)])
    if index is not None:
        new_unit, new_area = _face_normals(
            vertices, faces_out[len(faces) :]
        )
        index.unit = np.vstack([index.unit, new_unit])
        index.area = np.concatenate([index.area, new_area])
        index.remove_loop_edges(loop)
        if out.any():
            index.unit, index.area = _face_normals(vertices, faces_out)
    return vertices, faces_out, len(new_faces)


def _tunnel_fill(
    vertices: np.ndarray,
    faces: np.ndarray,
    loop: list[int],
    index: _FillIndex | None = None,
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
    loops = boundary_loops(f_keep, len(vertices))
    if not loops:
        return None
    targets = [lp for lp in loops if any(int(x) in wall_vertices for x in lp)]
    if not targets:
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


def _selected_loops(
    faces: np.ndarray,
    n_vertices: int,
    selected_vertices: set[int] | None,
) -> list[list[int]]:
    loops = boundary_loops(faces, n_vertices)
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


def fill_holes(
    mesh: Mesh,
    max_edges: int | None = None,
    face_mask: np.ndarray | None = None,
    max_diameter: float | None = None,
    trim_mm: float = 0.0,
    smooth_edge: bool = False,
) -> tuple[Mesh, int]:
    selected_vertices = None
    if face_mask is not None:
        selected = np.asarray(face_mask, dtype=bool)
        selected_vertices = set(np.unique(mesh.faces[selected]).tolist())
    vertices = mesh.vertices.copy()
    faces = mesh.faces.astype(np.int64).copy()
    loops = _selected_loops(faces, len(vertices), selected_vertices)
    loops = _eligible_loops(vertices, loops, max_edges, max_diameter)
    if trim_mm > 0 and loops:
        vertices, faces, loops = _trim_rim(vertices, faces, loops, trim_mm)
        loops = _eligible_loops(vertices, loops, max_edges, max_diameter)
    if smooth_edge and loops:
        for loop in loops:
            idx = np.asarray(loop, dtype=np.int64)
            vertices[idx] = _smooth_loop_points(vertices[idx], 10)
    if not loops:
        return mesh.copy(), 0
    filled = 0
    index = _FillIndex(vertices, faces)
    remaining = list(loops)
    while remaining:
        loop = remaining.pop(0)
        if len(loop) < 3:
            continue
        if not _loop_still_open(faces, len(vertices), loop, index.directed):
            continue
        tunnel = _tunnel_fill(vertices, faces, loop, index)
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
        vertices, faces, added = _fill_loop(vertices, faces, loop, index.directed, index)
        if added:
            filled += 1
    if filled == 0:
        return mesh.copy(), 0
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
    _, inv, counts = np.unique(und, return_inverse=True, return_counts=True)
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

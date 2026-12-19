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
    max_hole_edges: int = 200
    smooth_iterations: int = 10
    decimate_threshold: int = 300_000
    decimate_target: int = 300_000
    keep_components: str = "all"


@dataclass
class RepairReport:
    steps: list[str] = field(default_factory=list)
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
        raise ValueError("В модели нет треугольников")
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
        raise FileNotFoundError(f"Файл не найден: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Файл пустой: {path.name}")
    try:
        loaded = trimesh.load(str(path), force="mesh", process=False)
    except Exception as exc:
        raise ValueError(f"Не удалось прочитать файл {path.name}: {exc}") from exc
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
    )


def _compact(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used].copy(), remap[faces].astype(np.int32)


def keep_largest_component(mesh: Mesh) -> Mesh:
    comp, sizes = components(mesh.faces, len(mesh.vertices))
    if len(sizes) <= 1:
        return mesh.copy()
    v, f = _compact(mesh.vertices, mesh.faces[comp == 0])
    return Mesh(v, f, mesh.source)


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

    ms = _to_ms(mesh)
    ms.meshing_merge_close_vertices(threshold=ml.PercentageValue(params.weld_percent))
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_null_faces()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_unreferenced_vertices()
    work = _from_ms(ms, mesh.source)
    if len(work.faces) < len(mesh.faces):
        steps.append(f"Удалено лишних граней: {len(mesh.faces) - len(work.faces)}")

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
            steps.append(f"Удалено мелких обломков: {removed}")
        if len(report.large_components) > 1:
            steps.append(f"Крупных оболочек: {len(report.large_components)}")

    ms = _to_ms(work)
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    work = _from_ms(ms, mesh.source)
    work = orient_outward(work)

    holes_before = boundary_loops(work.faces, len(work.vertices))
    ms = _to_ms(work)
    ms.meshing_close_holes(
        maxholesize=int(params.max_hole_edges),
        selected=False,
        newfaceselected=False,
        selfintersection=True,
    )
    ms.set_selection_none()
    work = _from_ms(ms, mesh.source)
    holes_after = boundary_loops(work.faces, len(work.vertices))
    closed_ms = max(0, len(holes_before) - len(holes_after))
    if closed_ms:
        steps.append(f"Зашито дыр: {closed_ms}")
    if any(len(loop) <= params.max_hole_edges for loop in holes_after):
        ms = _to_ms(work)
        ms.meshing_close_holes(
            maxholesize=int(params.max_hole_edges),
            selected=False,
            newfaceselected=False,
            selfintersection=False,
        )
        ms.set_selection_none()
        work = _from_ms(ms, mesh.source)
        holes_now = boundary_loops(work.faces, len(work.vertices))
        own_closed = max(0, len(holes_after) - len(holes_now))
        if own_closed:
            steps.append(f"Зашито мелких дыр дополнительно: {own_closed}")
            holes_after = holes_now
    report.holes_closed = max(0, len(holes_before) - len(holes_after))
    report.holes_left = len(holes_after)
    if report.holes_left:
        sizes = sorted((len(loop) for loop in holes_after), reverse=True)
        shown = ", ".join(str(s) for s in sizes[:5])
        steps.append(
            f"Осталось крупных дыр: {report.holes_left} ({shown} рёбер) — "
            "выделите дыру и зашейте или нажмите «Реконструировать»"
        )

    if params.smooth_iterations > 0:
        ms = _to_ms(work)
        ms.apply_coord_taubin_smoothing(
            lambda_=0.5, mu=-0.53, stepsmoothnum=int(params.smooth_iterations)
        )
        work = _from_ms(ms, mesh.source)
        steps.append(f"Сглаживание Taubin: {params.smooth_iterations} шагов")

    if len(work.faces) > params.decimate_threshold:
        before_faces = len(work.faces)
        work = decimate(work, params.decimate_target)
        steps.append(f"Упрощение: {before_faces} → {len(work.faces)} треугольников")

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


def _laplacian(faces: np.ndarray, n_vertices: int):
    u, v = _directed_edges(faces)
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    adj = coo_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_vertices, n_vertices),
    ).tocsr()
    adj.data[:] = 1.0
    degree = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.where(degree > 0, 1.0 / np.maximum(degree, 1.0), 0.0)
    return diags(inv) @ adj


def taubin_smooth(
    mesh: Mesh,
    iterations: int = 10,
    lamb: float = 0.5,
    mu: float = -0.53,
    vertex_mask: np.ndarray | None = None,
) -> Mesh:
    v = np.array(mesh.vertices, dtype=np.float64, copy=True)
    f = np.asarray(mesh.faces, dtype=np.int64)
    lap = _laplacian(f, len(v))
    idx = np.arange(len(v)) if vertex_mask is None else np.flatnonzero(vertex_mask)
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
        raise ValueError("Нельзя удалить все грани")
    v, f = _compact(mesh.vertices, faces)
    return Mesh(v, f, mesh.source)


def smooth_selected(mesh: Mesh, face_mask: np.ndarray, iterations: int = 10) -> Mesh:
    mask = np.asarray(face_mask, dtype=bool)
    if not mask.any():
        return mesh.copy()
    vertex_mask = np.zeros(len(mesh.vertices), dtype=bool)
    vertex_mask[np.unique(mesh.faces[mask])] = True
    return taubin_smooth(mesh, iterations=iterations, vertex_mask=vertex_mask)


def place_on_bed(mesh: Mesh) -> Mesh:
    v = mesh.vertices.copy()
    v -= v.min(axis=0)
    center = (v.max(axis=0) + v.min(axis=0)) / 2.0
    v[:, 0] -= center[0]
    v[:, 1] -= center[1]
    return Mesh(v, mesh.faces.copy(), mesh.source)


def _ear_clip(points2d: np.ndarray) -> list[tuple[int, int, int]]:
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


def _fill_loop(
    vertices: np.ndarray,
    faces: np.ndarray,
    loop: list[int],
    directed_boundary: set[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    pts = vertices[loop]
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    basis_u, basis_v = vt[0], vt[1]
    p2 = np.column_stack([(pts - center) @ basis_u, (pts - center) @ basis_v])
    tris = _ear_clip(p2)
    if not tris:
        return vertices, faces, 0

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
    return vertices, faces_out, len(new_faces)


def fill_holes(mesh: Mesh, max_edges: int | None = None, face_mask: np.ndarray | None = None) -> tuple[Mesh, int]:
    loops = boundary_loops(mesh.faces, len(mesh.vertices))
    if face_mask is not None:
        selected = np.asarray(face_mask, dtype=bool)
        selected_vertices = set(np.unique(mesh.faces[selected]).tolist())
        loops = [lp for lp in loops if any(v in selected_vertices for v in lp)]
    vertices = mesh.vertices.copy()
    faces = mesh.faces.astype(np.int64).copy()
    directed_boundary = _boundary_directed_edges(faces, len(vertices))
    filled = 0
    for loop in loops:
        if len(loop) < 3:
            continue
        if max_edges is not None and len(loop) > max_edges:
            continue
        vertices, faces, added = _fill_loop(vertices, faces, loop, directed_boundary)
        if added:
            filled += 1
    if filled == 0:
        return mesh.copy(), 0
    v, f = _compact(vertices, faces)
    return Mesh(v, f, mesh.source), filled

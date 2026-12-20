import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from meshfix import core  # noqa: E402
from fixtures import noisy_sphere, pipe_wall_hole, subdivided_box  # noqa: E402


def _sheet(cx, cz, size=4.0, max_edge=0.5):
    n = int(round(size / max_edge))
    xs = np.linspace(-size / 2.0, size / 2.0, n + 1)
    verts = [[cx + x, y, cz] for x in xs for y in xs]
    faces = []
    for i in range(n):
        for j in range(n):
            a = i * (n + 1) + j
            b = a + 1
            c = a + (n + 1)
            d = c + 1
            faces.append((a, b, d))
            faces.append((a, d, c))
    return np.asarray(verts, float), np.asarray(faces, np.int64)


def _two_sheets(gap=0.5, noise=0.08, seed=7):
    v1, f1 = _sheet(0.0, 0.0, size=8.0)
    v2, f2 = _sheet(0.0, gap, size=8.0)
    v = np.vstack([v1, v2])
    f = np.vstack([f1, f2 + len(v1)]).astype(np.int32)
    rng = np.random.default_rng(seed)
    noisy = core.Mesh(v + rng.normal(0.0, noise, v.shape), f)
    allowed = np.zeros(len(v), dtype=bool)
    allowed[: len(v1)] = True
    return noisy, allowed, len(v1)


def _edge_angles(mesh):
    v = np.asarray(mesh.vertices, float)
    f = np.asarray(mesh.faces, np.int64)
    n = len(v)
    keys, fids = core._edge_neighbors(f, n)
    unit, _ = core._face_normals(v, f)
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    counts = np.diff(np.r_[starts, len(keys)])
    out = {}
    for s, c in zip(starts, counts):
        if int(c) != 2:
            continue
        a, b = int(fids[s]), int(fids[s + 1])
        dot = abs(float(np.dot(unit[a], unit[b])))
        angle = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        out[(int(keys[s] // n), int(keys[s] % n))] = angle
    return out


def _rms_radius(vertices, radius=20.0):
    r = np.linalg.norm(vertices, axis=1)
    return float(np.sqrt(np.mean((r - radius) ** 2)))


class DenoiseTests(unittest.TestCase):
    def test_t12_noisy_sphere_reduces_radial_error(self):
        _, noisy = noisy_sphere()
        before_r = np.linalg.norm(noisy.vertices, axis=1)
        out, used = core.denoise_mesh(noisy, iterations=10)
        after_r = np.linalg.norm(out.vertices, axis=1)
        rms_before = float(np.sqrt(np.mean((before_r - 20.0) ** 2)))
        rms_after = float(np.sqrt(np.mean((after_r - 20.0) ** 2)))
        self.assertGreater(used, 0)
        self.assertLessEqual(used, 10)
        self.assertLessEqual(rms_after, 0.8 * rms_before)
        self.assertLessEqual(abs(float(after_r.mean() - before_r.mean())), 0.03)
        self.assertLessEqual(abs(float(after_r.mean() - 20.0)), 0.03)

    def test_t12_clean_cube_and_clean_sphere_unchanged(self):
        cube = subdivided_box()
        out, used = core.denoise_mesh(cube, iterations=10)
        self.assertEqual(used, 0)
        self.assertTrue(np.array_equal(out.vertices, cube.vertices))
        self.assertTrue(np.array_equal(out.faces, cube.faces))
        fixed, _ = core.repair(cube)
        self.assertTrue(np.array_equal(fixed.vertices, cube.vertices))
        self.assertTrue(np.array_equal(fixed.faces, cube.faces))
        clean, _ = noisy_sphere()
        out, used = core.denoise_mesh(clean, iterations=10)
        self.assertEqual(used, 0)
        self.assertTrue(np.array_equal(out.vertices, clean.vertices))

    def test_t12_spike_reduced_and_edge_angle_kept(self):
        src = subdivided_box()
        top = np.isclose(src.vertices[:, 2], 5.0)
        interior = top & (np.abs(src.vertices[:, 0]) < 3.0) & (
            np.abs(src.vertices[:, 1]) < 3.0
        )
        spike_id = int(np.flatnonzero(interior)[0])
        v = src.vertices.copy()
        v[spike_id, 2] += 2.0
        spiked = core.Mesh(v, src.faces.copy())
        self.assertGreater(int(core.spike_vertex_mask(spiked).sum()), 0)
        before_angles = _edge_angles(spiked)
        sharp_before = {
            k: a
            for k, a in before_angles.items()
            if a > 80.0 and spike_id not in k
        }
        fixed, report = core.repair(
            spiked,
            core.RepairParams(smooth=True, smooth_iterations=10),
        )
        self.assertLess(float(fixed.vertices[spike_id, 2] - 5.0), 0.5)
        self.assertTrue(any("Removed spikes" in s for s in report.steps))
        after_angles = _edge_angles(fixed)
        self.assertTrue(sharp_before)
        for key, angle in sharp_before.items():
            self.assertIn(key, after_angles)
            self.assertLessEqual(abs(after_angles[key] - angle), 2.0)

    def test_t12_real_boss_preserved_next_to_noise(self):
        src = subdivided_box(extent=10.0, max_edge=0.5)
        v = src.vertices.copy()
        top = np.isclose(v[:, 2], 5.0)
        boss = top & (np.abs(v[:, 0]) <= 1.5) & (np.abs(v[:, 1]) <= 1.5)
        v[boss, 2] += 1.5
        noise_zone = top & ~boss
        rng = np.random.default_rng(11)
        v[noise_zone] += rng.normal(0.0, 0.12, (int(noise_zone.sum()), 3))
        noisy = core.Mesh(v, src.faces.copy())
        out, used = core.denoise_mesh(noisy, iterations=10)
        self.assertGreater(used, 0)
        move = np.linalg.norm(out.vertices[boss] - noisy.vertices[boss], axis=1)
        self.assertLess(float(move.max()), 0.05)
        self.assertAlmostEqual(
            float(out.vertices[boss, 2].mean()),
            float(noisy.vertices[boss, 2].mean()),
            delta=0.05,
        )
        far = noise_zone & (np.abs(v[:, 0]) < 3.5) & (np.abs(v[:, 1]) < 3.5)
        far &= ~boss
        before_rms = float(np.sqrt(np.mean((noisy.vertices[far, 2] - 5.0) ** 2)))
        after_rms = float(np.sqrt(np.mean((out.vertices[far, 2] - 5.0) ** 2)))
        self.assertLess(after_rms, 0.9 * before_rms)

    def test_t12_gentle_bump_on_noisy_sphere_preserved(self):
        clean, _ = noisy_sphere()
        v0 = clean.vertices.copy()
        dirs = v0 / np.linalg.norm(v0, axis=1, keepdims=True)
        ang = np.arccos(np.clip(dirs @ np.array([0.0, 0.0, 1.0]), -1.0, 1.0))
        bump_v = v0 + dirs * (1.5 * np.exp(-((ang / 0.4) ** 2)))[:, None]
        rng = np.random.default_rng(42)
        noisy = core.Mesh(
            bump_v + dirs * rng.normal(0.0, 0.15, (len(v0), 1)),
            clean.faces.copy(),
        )
        out, used = core.denoise_mesh(noisy, iterations=10)
        self.assertGreater(used, 0)
        core_mask = ang < 0.24
        amp_before = float(
            (np.linalg.norm(noisy.vertices[core_mask], axis=1) - 20.0).mean()
        )
        amp_after = float(
            (np.linalg.norm(out.vertices[core_mask], axis=1) - 20.0).mean()
        )
        self.assertGreater(amp_after, 0.9 * amp_before)
        far = ang > 0.8
        self.assertLess(
            _rms_radius(out.vertices[far]), _rms_radius(noisy.vertices[far])
        )

    def test_t09_local_denoise_pins_other_sheet_and_rejects_bad_input(self):
        noisy, allowed, n1 = _two_sheets()
        out, used = core.denoise_mesh(
            noisy, iterations=10, allowed_vertex_mask=allowed
        )
        self.assertGreater(used, 0)
        self.assertTrue(
            np.array_equal(out.vertices[n1:], noisy.vertices[n1:])
        )
        self.assertGreater(
            float(np.abs(out.vertices[:n1] - noisy.vertices[:n1]).max()), 1e-4
        )
        with self.assertRaises(ValueError):
            core.denoise_mesh(
                noisy, allowed_vertex_mask=np.ones(len(noisy.vertices) + 1, bool)
            )
        with self.assertRaises(ValueError):
            core.denoise_mesh(
                noisy,
                allowed_vertex_mask=np.full(len(noisy.vertices), np.nan),
            )
        bad = noisy.copy()
        bad.vertices[0, 0] = np.nan
        with self.assertRaises(ValueError):
            core.denoise_mesh(bad)

    def test_denoise_stops_without_improvement_and_keeps_manual_limit(self):
        pipe = pipe_wall_hole(10.0)
        filled, _ = core.repair(
            pipe, core.RepairParams(max_hole_diameter=30.0, smooth=False)
        )
        out, used = core.denoise_mesh(filled, iterations=10)
        self.assertGreater(used, 0)
        self.assertLess(used, 10)
        self.assertGreater(
            float(np.abs(out.vertices - filled.vertices).max()), 1e-4
        )
        _, noisy = noisy_sphere()
        limited, used = core.denoise_mesh(noisy, iterations=2)
        self.assertGreater(used, 0)
        self.assertLessEqual(used, 2)
        src = subdivided_box()
        rng = np.random.default_rng(5)
        box = core.Mesh(
            src.vertices + rng.normal(0.0, 0.02, src.vertices.shape),
            src.faces.copy(),
        )
        params = core.RepairParams(
            weld=False,
            remove_fragments=False,
            repair_non_manifold=False,
            fill_holes=False,
            simplify=False,
            smooth=True,
            smooth_iterations=3,
        )
        smoothed, report = core.repair(box, params)
        self.assertFalse(np.array_equal(smoothed.vertices, box.vertices))
        self.assertIn("Shape-preserving smoothing: 3 steps", report.steps)

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from meshfix import actions, ai, ai_eval, core  # noqa: E402
from fixtures import open_tube, pipe_wall_hole  # noqa: E402
from test_ai_eval import FakeServer, _reply  # noqa: E402


def _mesh_state(mesh, diag=None) -> dict:
    d = diag if diag is not None else core.diagnose(mesh)
    state = actions.diag_state(d)
    state["loaded"] = True
    state["triangles"] = len(mesh.faces)
    state["geometry_hash"] = ai.mesh_fingerprint(mesh)
    return state


def _openings(diag) -> list[tuple[float, tuple[float, float, float]]]:
    return sorted(
        (
            round(float(h.diameter), 1),
            tuple(round(float(c), 1) for c in h.center),
        )
        for h in diag.hole_info
        if h.kind == "opening"
    )


def _state_openings(state: dict) -> list[tuple[float, tuple[float, float, float]]]:
    return sorted(
        (
            round(float(h["diameter"]), 1),
            tuple(round(float(c), 1) for c in h["center"]),
        )
        for h in ai.hole_entries(state)
        if h.get("kind") == "opening"
    )


class ContourChoiceTests(unittest.TestCase):
    def setUp(self):
        self.mesh = pipe_wall_hole(hole_radius=11.0)
        self.diag = core.diagnose(self.mesh)
        self.state = _mesh_state(self.mesh, self.diag)

    def test_t08_defect_bigger_than_opening_is_chosen_by_contour(self):
        openings = [
            h.diameter for h in self.diag.hole_info if h.kind == "opening"
        ]
        defects = [
            h.diameter
            for h in self.diag.hole_info
            if h.kind == "defect" and not h.ambiguous
        ]
        self.assertEqual(len(openings), 2)
        self.assertEqual(len(defects), 1)
        self.assertGreater(max(defects), min(openings))
        limit = ai.safe_defect_limit(self.state)
        self.assertIsNotNone(limit)
        self.assertGreaterEqual(limit, max(defects))
        self.assertGreater(limit, max(openings))
        sug, note = ai.sanitize_action(
            ai.AISuggestion("fill_defects", "Fill Defects"), self.state
        )
        self.assertIsNotNone(sug)
        self.assertEqual(sug.action, "auto_repair")
        self.assertEqual(sug.params["hole_size"], limit)
        self.assertIn("by contour", note)
        wide, note2 = ai.sanitize_action(
            ai.AISuggestion(
                "auto_repair", "Auto Repair", {"hole_size": 60.0}
            ),
            self.state,
        )
        self.assertIsNotNone(wide)
        self.assertEqual(wide.params["hole_size"], limit)
        self.assertIn("by contour", note2)
        self.assertTrue(
            any(a.action == "auto_repair" for a in ai.safe_plan(self.state))
        )
        opts = actions.default_opts()
        opts["diag"] = self.diag
        fixed, diag, summary, closed, left = actions.run_action_core(
            sug, self.mesh, opts
        )
        self.assertIsNotNone(fixed)
        self.assertEqual(closed, 1)
        self.assertEqual(left, 2)
        self.assertIn("closed 1 hole(s), 2 left", summary)
        self.assertIn("protected opening", summary)
        self.assertEqual(_openings(diag), _openings(self.diag))

    def test_equal_size_without_contour_choice_is_skipped(self):
        state = _mesh_state(self.mesh, self.diag)
        for hole in state["hole_info"]:
            hole.pop("decision", None)
        sug, note = ai.sanitize_action(
            ai.AISuggestion("fill_defects", "Fill Defects"), state
        )
        self.assertIsNone(sug)
        self.assertIn("contour choice is unknown", note)
        wide, note2 = ai.sanitize_action(
            ai.AISuggestion(
                "auto_repair", "Auto Repair", {"hole_size": 60.0}
            ),
            state,
        )
        self.assertIsNone(wide)
        self.assertIn("contour choice is unknown", note2)
        self.assertEqual(ai.safe_plan(state), [])

    def test_smaller_defect_still_gets_the_old_clamp(self):
        mesh = open_tube(10.0, 40.0)
        state = _mesh_state(mesh)
        state["hole_info"].append(
            {
                "index": 3,
                "diameter": 12.0,
                "kind": "defect",
                "ambiguous": False,
                "decision": "fill",
                "center": [10.0, 0.0, 20.0],
            }
        )
        self.assertLessEqual(
            ai.safe_defect_limit(state), min(
                h["diameter"]
                for h in state["hole_info"]
                if h["kind"] == "opening"
            )
        )
        sug, note = ai.sanitize_action(
            ai.AISuggestion("fill_defects", "Fill Defects"), state
        )
        self.assertEqual(sug.action, "auto_repair")
        self.assertEqual(sug.params["hole_size"], ai.safe_defect_limit(state))
        self.assertIsNone(note)
        wide, note2 = ai.sanitize_action(
            ai.AISuggestion(
                "auto_repair", "Auto Repair", {"hole_size": 60.0}
            ),
            state,
        )
        self.assertEqual(wide.params["hole_size"], 19.9)
        self.assertIn("limited Auto Repair", note2)
        self.assertNotIn("by contour", note2)

    def test_selected_uncertain_boundary_is_not_filled(self):
        state = _mesh_state(self.mesh, self.diag)
        state["selected_faces"] = 10
        for hole in (
            {"index": 2, "diameter": 20.0, "kind": "defect", "ambiguous": True},
            {
                "index": 2,
                "diameter": 20.0,
                "kind": "defect",
                "ambiguous": False,
                "decision": "review",
            },
        ):
            state["selected_holes"] = [hole]
            sug, note = ai.sanitize_action(
                ai.AISuggestion("fill_hole", "Fill Selected Hole"), state
            )
            self.assertIsNone(sug)
            self.assertIn("uncertain", note)
        state["selected_holes"] = [
            {
                "index": 2,
                "diameter": 20.0,
                "kind": "defect",
                "ambiguous": False,
                "decision": "fill",
            }
        ]
        sug, note = ai.sanitize_action(
            ai.AISuggestion("fill_hole", "Fill Selected Hole"), state
        )
        self.assertEqual(sug.action, "fill_hole")


class ActionConsistencyTests(unittest.TestCase):
    def _case(self, mesh):
        return ai_eval.EvalCase(
            name="t15",
            question="Fill the defect holes, keep the real openings open.",
            agent=True,
            mesh=mesh,
            check=ai_eval._check_openings_kept,
        )

    def test_t15_repair_actions_and_ai_agree(self):
        mesh = pipe_wall_hole(hole_radius=11.0)
        diag = core.diagnose(mesh)
        state = _mesh_state(mesh, diag)
        openings = _openings(diag)
        decisions = [
            (h.kind, h.decision, round(h.diameter, 1), tuple(round(float(c), 1) for c in h.center))
            for h in diag.hole_info
        ]
        self.assertEqual([d[1] for d in decisions].count("preserve"), 2)
        self.assertEqual([d[1] for d in decisions].count("fill"), 1)
        limit = ai.safe_defect_limit(state)

        fixed_core, report = core.repair(
            mesh, core.RepairParams(max_hole_diameter=limit, smooth=False)
        )
        self.assertEqual(report.holes_closed, 1)
        self.assertEqual(report.holes_left, 2)
        self.assertEqual(report.hole_skips, {"protected_opening": 2})
        self.assertEqual(_openings(core.diagnose(fixed_core)), openings)

        sug, note = ai.sanitize_action(
            ai.AISuggestion("fill_defects", "Fill Defects"), state
        )
        opts = actions.default_opts()
        opts["diag"] = diag
        fixed_act, diag_act, summary, closed, left = actions.run_action_core(
            sug, mesh, opts
        )
        self.assertEqual((closed, left), (1, 2))
        self.assertEqual(_openings(diag_act), openings)

        replies = [
            _reply("Filling the defect hole.", [{"action": "fill_defects"}]),
            _reply("Done: defect filled, openings intact."),
        ]
        with FakeServer(replies) as server:
            config = ai.AIConfig(base_url=server.base, model="test-model")
            result = ai_eval.run_case(self._case(mesh), config)
        self.assertTrue(result.passed, result.problems)
        self.assertEqual(_state_openings(result.final), openings)
        self.assertEqual(ai.state_summary(result.final)["defects"], 0)
        self.assertTrue(any("by contour" in s for s in result.skipped))
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(
            _state_openings(result.initial),
            _state_openings(_mesh_state(mesh, diag)),
        )

    def test_selected_defect_fill_matches_repair(self):
        mesh = pipe_wall_hole(hole_radius=11.0)
        diag = core.diagnose(mesh)
        openings = _openings(diag)
        replies = [
            _reply(
                "Selecting the defect hole and filling it.",
                [
                    {"action": "select_defects"},
                    {"action": "fill_hole"},
                ],
            ),
            _reply("Done."),
        ]
        with FakeServer(replies) as server:
            config = ai.AIConfig(base_url=server.base, model="test-model")
            result = ai_eval.run_case(self._case(mesh), config)
        self.assertTrue(result.passed, result.problems)
        self.assertEqual(_state_openings(result.final), openings)
        self.assertEqual(ai.state_summary(result.final)["defects"], 0)
        self.assertTrue(any("select: " in a for a in result.actions))
        self.assertTrue(any("Fill" in a for a in result.actions))

    def test_t15_repeated_action_without_progress_stops(self):
        mesh = pipe_wall_hole(hole_radius=11.0)
        replies = [
            _reply("Filling.", [{"action": "fill_defects"}]),
            _reply("Filling again.", [{"action": "fill_defects"}]),
            _reply("Filling once more.", [{"action": "fill_defects"}]),
            _reply("Done."),
        ]
        with FakeServer(replies) as server:
            config = ai.AIConfig(base_url=server.base, model="test-model")
            result = ai_eval.run_case(self._case(mesh), config)
        self.assertTrue(result.passed, result.problems)
        self.assertEqual(result.rounds, 2)
        self.assertEqual(len(server.requests), 2)
        self.assertTrue(
            any("stopped automatic repeat" in s for s in result.skipped)
        )
        self.assertEqual(ai.state_summary(result.final)["defects"], 0)
        self.assertEqual(ai.state_summary(result.final)["openings"], 2)

    def test_rollback_clears_rejected_selection(self):
        mesh = pipe_wall_hole(hole_radius=11.0)
        replies = [
            _reply(
                "Selecting and filling.",
                [{"action": "select_defects"}, {"action": "fill_hole"}],
            ),
            _reply("Done."),
        ]
        fake_verify = lambda *a, **k: (False, "forced rollback", "no metric change")
        with mock.patch.object(ai, "verify_action", fake_verify):
            with FakeServer(replies) as server:
                config = ai.AIConfig(base_url=server.base, model="test-model")
                result = ai_eval.run_case(self._case(mesh), config)
        self.assertTrue(
            any("forced rollback" in r for r in result.rolled_back)
        )
        self.assertEqual(ai.state_summary(result.final)["defects"], 1)
        self.assertGreaterEqual(len(server.requests), 2)
        follow_up = server.requests[1]["messages"]
        text = "\n".join(str(m.get("content", "")) for m in follow_up)
        self.assertIn("Selected faces: 0", text)
        self.assertIn("selection cleared after rollback", text)


class NoProgressAndReplacementTests(unittest.TestCase):
    def _fill_state(self, openings, defects, volume=1000.0, hash_="a"):
        info = [
            {
                "index": i + 1,
                "diameter": d,
                "kind": "opening",
                "ambiguous": False,
                "decision": "preserve",
                "center": c,
            }
            for i, (d, c) in enumerate(openings)
        ] + [
            {
                "index": len(openings) + i + 1,
                "diameter": d,
                "kind": "defect",
                "ambiguous": False,
                "decision": "fill",
                "center": c,
            }
            for i, (d, c) in enumerate(defects)
        ]
        return {
            "watertight": False,
            "print_ready": False,
            "hole_count": len(info),
            "hole_info": info,
            "volume": volume,
            "volume_reliable": False,
            "self_intersections": 0,
            "non_manifold_edges": 0,
            "non_manifold_vertices": 0,
            "triangles": 100,
            "geometry_hash": hash_,
        }

    def test_same_geometry_is_not_progress(self):
        before = self._fill_state([(20.0, [0.0, 0.0, 0.0])], [(5.0, [10.0, 0.0, 0.0])])
        after = self._fill_state([(20.0, [0.0, 0.0, 0.0])], [(5.0, [10.0, 0.0, 0.0])])
        ok, reason, delta = ai.verify_action(
            ai.AISuggestion("auto_repair", "Auto Repair"), before, after
        )
        self.assertFalse(ok)
        self.assertIn("no progress", reason)
        self.assertEqual(delta, "no metric change")

    def test_moved_opening_with_same_count_is_rejected(self):
        before = self._fill_state([(20.0, [0.0, 0.0, 0.0])], [(5.0, [10.0, 0.0, 0.0])])
        after = self._fill_state([(20.0, [50.0, 0.0, 0.0])], [(5.0, [10.0, 0.0, 0.0])], hash_="b")
        ok, reason, delta = ai.verify_action(
            ai.AISuggestion("auto_repair", "Auto Repair"), before, after
        )
        self.assertFalse(ok)
        self.assertIn("moved or were replaced", reason)

    def test_replacement_defect_is_rejected(self):
        before = self._fill_state([(20.0, [0.0, 0.0, 0.0])], [(5.0, [10.0, 0.0, 0.0])])
        after = self._fill_state([(20.0, [0.0, 0.0, 0.0])], [(5.0, [60.0, 0.0, 0.0])], hash_="b")
        ok, reason, delta = ai.verify_action(
            ai.AISuggestion("auto_repair", "Auto Repair"), before, after
        )
        self.assertFalse(ok)
        self.assertIn("appeared where there was none", reason)

    def test_clean_fill_passes(self):
        before = self._fill_state([(20.0, [0.0, 0.0, 0.0])], [(5.0, [10.0, 0.0, 0.0])])
        after = self._fill_state([(20.0, [0.0, 0.0, 0.0])], [], volume=1005.0, hash_="b")
        ok, reason, delta = ai.verify_action(
            ai.AISuggestion("auto_repair", "Auto Repair"), before, after
        )
        self.assertTrue(ok, reason)
        self.assertIsNone(reason)

    def test_check_openings_kept_detects_replacement(self):
        initial = self._fill_state([(20.0, [0.0, 0.0, 0.0])], [(5.0, [10.0, 0.0, 0.0])])
        final = self._fill_state([(20.0, [50.0, 0.0, 0.0])], [], volume=1005.0, hash_="b")
        problems = ai_eval._check_openings_kept(initial, final, ai_eval.CaseResult("x"))
        self.assertTrue(
            any("real opening(s) lost or moved" in p for p in problems)
        )


class DiagnosticsReuseTests(unittest.TestCase):
    def test_auto_repair_reuses_diag_when_mesh_is_unchanged(self):
        mesh = open_tube(10.0, 40.0)
        diag = core.diagnose(mesh)
        opts = actions.default_opts()
        opts["diag"] = diag
        action = ai.AISuggestion("auto_repair", "Auto Repair", {"hole_size": 19.9})
        report = core.RepairReport(
            holes_closed=0, holes_left=2, hole_skips={"protected_opening": 2}
        )
        with mock.patch.object(
            core, "repair", return_value=(mesh.copy(), report)
        ):
            with mock.patch.object(
                core, "diagnose", side_effect=AssertionError("diagnose called")
            ):
                fixed, out_diag, summary, closed, left = actions.run_action_core(
                    action, mesh, opts
                )
        self.assertIsNotNone(fixed)
        self.assertTrue(np.array_equal(fixed.vertices, mesh.vertices))
        self.assertIs(out_diag, diag)
        self.assertEqual((closed, left), (0, 2))
        self.assertIn("closed 0 hole(s), 2 left", summary)
        self.assertIn("no defect holes to fill", summary)
        self.assertIn("2 protected opening(s) kept", summary)
        self.assertIn("no change", summary)

    def test_repair_error_is_reported_distinctly(self):
        mesh = pipe_wall_hole(hole_radius=11.0)
        diag = core.diagnose(mesh)
        opts = actions.default_opts()
        opts["diag"] = diag
        action = ai.AISuggestion("auto_repair", "Auto Repair", {"hole_size": 23.7})
        with mock.patch.object(
            core, "repair", side_effect=ValueError("bad params")
        ):
            fixed, out_diag, summary, closed, left = actions.run_action_core(
                action, mesh, opts
            )
        self.assertIsNone(fixed)
        self.assertEqual((closed, left), (None, None))
        self.assertIn("error", summary)
        self.assertIn("bad params", summary)

    def test_fill_holes_bad_params_is_reported_as_error(self):
        mesh = open_tube(10.0, 40.0)
        opts = actions.default_opts()
        opts["diag"] = core.diagnose(mesh)
        action = ai.AISuggestion(
            "fill_holes", "Fill Holes", {"max_mm": "not-a-number"}
        )
        fixed, out_diag, summary, closed, left = actions.run_action_core(
            action, mesh, opts
        )
        self.assertIsNone(fixed)
        self.assertIn("error", summary)


if __name__ == "__main__":
    unittest.main()

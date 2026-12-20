import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meshfix import actions, ai, ai_eval, core  # noqa: E402


class FakeServer:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length) if length else b""
                owner.requests.append(json.loads(raw_body) if raw_body else None)
                content = owner.replies.pop(0) if owner.replies else "{}"
                payload = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ]
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def _reply(answer, actions=None):
    return json.dumps({"answer": answer, "actions": actions or []})


class EvalHarnessTests(unittest.TestCase):
    def test_case_builders_have_expected_initial_state(self):
        cases = {case.name: case for case in ai_eval.build_cases()}
        pipe = core.diagnose(cases["pipe_defects"].mesh)
        kinds = [h.kind for h in pipe.hole_info]
        self.assertEqual(kinds.count("opening"), 2)
        self.assertEqual(kinds.count("defect"), 1)
        self.assertGreater(core.diagnose(cases["spikes"].mesh).spikes, 0)
        self.assertGreater(
            core.diagnose(cases["selfint"].mesh).self_intersections, 0
        )
        self.assertEqual(core.diagnose(cases["selfint"].mesh).components, 1)
        conflict = core.diagnose(cases["selfint_conflict"].mesh)
        self.assertEqual(conflict.components, 2)
        self.assertGreater(conflict.self_intersections, 0)
        self.assertTrue(core.diagnose(cases["smooth_noisy"].mesh).watertight)
        open_box = core.diagnose(cases["make_wall"].mesh)
        self.assertFalse(open_box.watertight)
        self.assertGreater(open_box.boundary_edges, 0)

    def test_pipe_case_with_structured_reply_keeps_openings(self):
        replies = [
            _reply("Filling the defect holes.", [{"action": "fill_defects"}]),
            _reply("Done: defects are filled, openings are intact."),
        ]
        with FakeServer(replies) as server:
            config = ai.AIConfig(base_url=server.base, model="test-model")
            case = {c.name: c for c in ai_eval.build_cases()}["pipe_defects"]
            result = ai_eval.run_case(case, config)
        self.assertTrue(result.passed, result.problems)
        self.assertEqual(
            ai.state_summary(result.final)["openings"], 2
        )
        self.assertEqual(ai.state_summary(result.final)["defects"], 0)
        self.assertTrue(any("Auto Repair" in a for a in result.actions))
        self.assertEqual(len(server.requests), 2)
        body = server.requests[0]
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertIn("Real openings", body["messages"][0]["content"])
        self.assertIn("Deterministic safe plan", body["messages"][0]["content"])

    def test_unsafe_hole_limit_is_clamped_before_running(self):
        replies = [
            _reply(
                "Fixing everything.",
                [{"action": "auto_repair", "params": {"hole_size": 30}}],
            ),
            _reply("Finished."),
        ]
        with FakeServer(replies) as server:
            config = ai.AIConfig(base_url=server.base, model="test-model")
            case = {c.name: c for c in ai_eval.build_cases()}["pipe_fix"]
            result = ai_eval.run_case(case, config)
        self.assertTrue(result.passed, result.problems)
        self.assertEqual(ai.state_summary(result.final)["openings"], 2)
        self.assertEqual(ai.state_summary(result.final)["defects"], 0)
        self.assertTrue(
            any("limited Auto Repair" in note for note in result.skipped)
        )

    def test_fallback_runs_when_model_proposes_nothing(self):
        replies = [
            _reply("I am not sure what to do."),
            _reply("Done."),
        ]
        with FakeServer(replies) as server:
            config = ai.AIConfig(base_url=server.base, model="test-model")
            case = {c.name: c for c in ai_eval.build_cases()}["remesh"]
            result = ai_eval.run_case(case, config)
        self.assertTrue(result.passed, result.problems)
        self.assertIn("fallback from request", result.actions)
        self.assertGreater(
            ai.state_summary(result.final)["triangles"],
            ai.state_summary(result.initial)["triangles"],
        )

    def test_selfint_case_repairs_local_fold(self):
        replies = [_reply("Repairing self-intersections."), _reply("Done.")]
        with FakeServer(replies) as server:
            config = ai.AIConfig(base_url=server.base, model="test-model")
            case = {c.name: c for c in ai_eval.build_cases()}["selfint"]
            result = ai_eval.run_case(case, config)
        self.assertTrue(result.passed, result.problems)
        self.assertEqual(
            ai.state_summary(result.final)["self_intersections"], 0
        )
        self.assertTrue(any("Auto Repair" in a for a in result.actions))

    def test_selfint_conflict_keeps_separate_bodies(self):
        replies = [
            _reply(
                "Repairing self-intersections.",
                [{"action": "auto_repair"}],
            ),
            _reply("The bodies intersect and stay separate."),
        ]
        with FakeServer(replies) as server:
            config = ai.AIConfig(base_url=server.base, model="test-model")
            case = {
                c.name: c for c in ai_eval.build_cases()
            }["selfint_conflict"]
            result = ai_eval.run_case(case, config)
        self.assertTrue(result.passed, result.problems)
        self.assertEqual(result.final["shells"], 2)
        self.assertEqual(result.final["self_intersections"], 12)

    def test_explain_case_needs_no_actions(self):
        replies = [_reply("There is one defect hole of about 6 mm.")]
        with FakeServer(replies) as server:
            config = ai.AIConfig(base_url=server.base, model="test-model")
            case = {c.name: c for c in ai_eval.build_cases()}["pipe_explain"]
            result = ai_eval.run_case(case, config)
        self.assertTrue(result.passed, result.problems)
        self.assertEqual(result.actions, [])

    def test_explain_case_allows_suggestions(self):
        replies = [
            _reply(
                "There is one defect hole of about 8 mm.",
                [{"action": "fill_defects"}],
            )
        ]
        with FakeServer(replies) as server:
            config = ai.AIConfig(base_url=server.base, model="test-model")
            case = {c.name: c for c in ai_eval.build_cases()}["pipe_explain"]
            result = ai_eval.run_case(case, config)
        self.assertTrue(result.passed, result.problems)
        self.assertTrue(result.actions)
        self.assertTrue(all(a.startswith("suggest:") for a in result.actions))

    def test_diag_state_and_select_action_are_headless(self):
        case = {c.name: c for c in ai_eval.build_cases()}["pipe_defects"]
        diag = core.diagnose(case.mesh)
        state = actions.diag_state(diag)
        self.assertGreater(state["median_edge_mm"], 0.0)
        mask, summary = actions.apply_select_action(
            ai.AISuggestion("select_defects", "Select Defect Holes"),
            case.mesh,
            None,
        )
        self.assertIsNotNone(mask)
        self.assertGreater(int(mask.sum()), 0)
        self.assertIn("selected", summary)


if __name__ == "__main__":
    unittest.main()

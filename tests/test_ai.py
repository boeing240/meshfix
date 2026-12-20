import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meshfix import ai  # noqa: E402


class FakeAIServer:
    def __init__(self):
        self.requests = []
        self.responses = {}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length) if length else b""
                owner.requests.append(
                    {
                        "method": self.command,
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "body": json.loads(raw_body) if raw_body else None,
                    }
                )
                response = owner.responses.get(
                    self.path, (404, {"error": {"message": "not found"}})
                )
                if isinstance(response, list):
                    response = response.pop(0) if len(response) > 1 else response[0]
                code, payload = response
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = _serve
            do_POST = _serve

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


def _chat_reply(content: str) -> dict:
    return {
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ]
    }


class EndpointTests(unittest.TestCase):
    def test_chat_endpoint_variants(self):
        self.assertEqual(
            ai.chat_endpoint("http://localhost:8080/v1"),
            "http://localhost:8080/v1/chat/completions",
        )
        self.assertEqual(
            ai.chat_endpoint("http://localhost:8080/v1/"),
            "http://localhost:8080/v1/chat/completions",
        )
        self.assertEqual(
            ai.chat_endpoint("http://localhost:8080"),
            "http://localhost:8080/v1/chat/completions",
        )
        self.assertEqual(
            ai.chat_endpoint("localhost:8080"),
            "http://localhost:8080/v1/chat/completions",
        )
        self.assertEqual(
            ai.chat_endpoint("https://api.openai.com/v1/chat/completions"),
            "https://api.openai.com/v1/chat/completions",
        )
        self.assertEqual(
            ai.models_endpoint("https://openrouter.ai/api/v1"),
            "https://openrouter.ai/api/v1/models",
        )

    def test_empty_address_is_rejected(self):
        with self.assertRaises(ai.AIError):
            ai.chat_endpoint("   ")


class ClientTests(unittest.TestCase):
    def test_chat_round_trip_with_key_and_model(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = (
                200,
                _chat_reply("Set Fill holes up to 15 mm and run Auto Repair."),
            )
            config = ai.AIConfig(
                base_url=server.base, model="qwen3.5-2b", api_key="secret"
            )
            messages = [{"role": "user", "content": "What next?"}]
            answer = ai.chat(config, messages)
        self.assertEqual(answer, "Set Fill holes up to 15 mm and run Auto Repair.")
        request = server.requests[0]
        self.assertEqual(request["method"], "POST")
        self.assertEqual(request["path"], "/v1/chat/completions")
        self.assertEqual(request["headers"]["authorization"], "Bearer secret")
        self.assertEqual(request["body"]["model"], "qwen3.5-2b")
        self.assertEqual(request["body"]["messages"], messages)
        self.assertEqual(request["body"]["max_tokens"], ai.MAX_TOKENS)
        self.assertEqual(
            request["body"]["chat_template_kwargs"], {"enable_thinking": False}
        )
        self.assertFalse(request["body"]["stream"])

    def test_chat_picks_first_listed_model_when_model_empty(self):
        with FakeAIServer() as server:
            server.responses["/v1/models"] = (
                200,
                {"object": "list", "data": [{"id": "local-2b"}, {"id": "local-4b"}]},
            )
            server.responses["/v1/chat/completions"] = (200, _chat_reply("ok"))
            config = ai.AIConfig(base_url=server.base)
            self.assertEqual(ai.chat(config, [{"role": "user", "content": "hi"}]), "ok")
        self.assertEqual([r["path"] for r in server.requests], ["/v1/models", "/v1/chat/completions"])
        self.assertEqual(server.requests[1]["body"]["model"], "local-2b")
        self.assertNotIn("authorization", server.requests[0]["headers"])

    def test_list_models_handles_models_key(self):
        with FakeAIServer() as server:
            server.responses["/v1/models"] = (
                200,
                {"models": [{"name": "a"}, {"model": "b"}]},
            )
            models = ai.list_models(ai.AIConfig(base_url=server.base))
        self.assertEqual(models, ["a", "b"])

    def test_http_error_carries_server_message(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = (
                401,
                {"error": {"message": "invalid api key"}},
            )
            config = ai.AIConfig(base_url=server.base, model="m", api_key="bad")
            with self.assertRaises(ai.AIError) as ctx:
                ai.chat(config, [{"role": "user", "content": "hi"}])
        self.assertIn("HTTP 401", str(ctx.exception))
        self.assertIn("invalid api key", str(ctx.exception))
        self.assertIn("API key", str(ctx.exception))

    def test_unreachable_server_is_reported(self):
        config = ai.AIConfig(
            base_url="http://127.0.0.1:1/v1", model="m", timeout=3.0
        )
        with self.assertRaises(ai.AIError) as ctx:
            ai.chat(config, [{"role": "user", "content": "hi"}])
        self.assertIn("Cannot reach", str(ctx.exception))

    def test_unexpected_payload_is_reported(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = (200, {"result": "?"})
            config = ai.AIConfig(base_url=server.base, model="m")
            with self.assertRaises(ai.AIError):
                ai.chat(config, [{"role": "user", "content": "hi"}])

    def test_reasoning_only_answer_is_reported_clearly(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "reasoning_content": "thinking for a long time",
                            }
                        }
                    ]
                },
            )
            config = ai.AIConfig(base_url=server.base, model="m")
            with self.assertRaises(ai.AIError) as ctx:
                ai.chat(config, [{"role": "user", "content": "hi"}])
        self.assertIn("reasoning", str(ctx.exception))
        self.assertIn("reasoning effort", str(ctx.exception))

    def test_gpt_oss_uses_its_recommended_sampling(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = (200, _chat_reply("ok"))
            config = ai.AIConfig(
                base_url=server.base, model="gpt-oss-20b-MXFP4.gguf"
            )
            self.assertEqual(ai.chat(config, [{"role": "user", "content": "hi"}]), "ok")
        body = server.requests[0]["body"]
        self.assertEqual(body["temperature"], 1.0)
        self.assertEqual(body["top_p"], 1.0)
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(body["max_tokens"], 1024)
        self.assertNotIn("chat_template_kwargs", body)

    def test_gpt_oss_retries_once_after_reasoning_only_reply(self):
        reasoning_only = {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_content": "thinking for too long",
                    }
                }
            ]
        }
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = [
                (200, reasoning_only),
                (200, _chat_reply("ACTION: fill_holes")),
            ]
            config = ai.AIConfig(base_url=server.base, model="gpt-oss-20b")
            answer = ai.chat(
                config, [{"role": "user", "content": "fix holes"}]
            )
        self.assertEqual(answer, "ACTION: fill_holes")
        self.assertEqual(len(server.requests), 2)
        first = server.requests[0]["body"]["messages"]
        second = server.requests[1]["body"]["messages"]
        self.assertEqual(len(second), len(first) + 1)
        self.assertIn("Do not overthink", second[-1]["content"])

    def test_reasoning_effort_is_dropped_on_400(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = [
                (400, {"error": {"message": "unknown field reasoning_effort"}}),
                (200, _chat_reply("ok")),
            ]
            config = ai.AIConfig(base_url=server.base, model="gpt-oss-20b")
            answer = ai.chat(config, [{"role": "user", "content": "hi"}])
        self.assertEqual(answer, "ok")
        self.assertEqual(len(server.requests), 2)
        self.assertIn("reasoning_effort", server.requests[0]["body"])
        self.assertNotIn("reasoning_effort", server.requests[1]["body"])

    def test_local_server_retries_without_thinking_switch_on_400(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = [
                (400, {"error": {"message": "unknown field chat_template_kwargs"}}),
                (200, _chat_reply("ok")),
            ]
            config = ai.AIConfig(base_url=server.base, model="m")
            answer = ai.chat(config, [{"role": "user", "content": "hi"}])
        self.assertEqual(answer, "ok")
        self.assertEqual(len(server.requests), 2)
        self.assertIn("chat_template_kwargs", server.requests[0]["body"])
        self.assertNotIn("chat_template_kwargs", server.requests[1]["body"])

    def test_glm_uses_its_recommended_sampling(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = (200, _chat_reply("ok"))
            config = ai.AIConfig(
                base_url=server.base, model="GLM-4.7-Flash-UD-Q4_K_XL.gguf"
            )
            self.assertEqual(ai.chat(config, [{"role": "user", "content": "hi"}]), "ok")
        body = server.requests[0]["body"]
        self.assertEqual(body["temperature"], 0.7)
        self.assertEqual(body["top_p"], 1.0)
        self.assertEqual(body["min_p"], 0.01)
        self.assertEqual(body["repeat_penalty"], 1.0)
        self.assertEqual(body["max_tokens"], ai.MAX_TOKENS)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_glm_sampling_fields_are_dropped_on_400(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = [
                (400, {"error": {"message": "unknown field min_p"}}),
                (400, {"error": {"message": "unknown field repeat_penalty"}}),
                (200, _chat_reply("ok")),
            ]
            config = ai.AIConfig(base_url=server.base, model="glm-4.7-flash")
            self.assertEqual(ai.chat(config, [{"role": "user", "content": "hi"}]), "ok")
        self.assertEqual(len(server.requests), 3)
        self.assertIn("min_p", server.requests[0]["body"])
        self.assertNotIn("min_p", server.requests[1]["body"])
        self.assertIn("repeat_penalty", server.requests[1]["body"])
        self.assertNotIn("repeat_penalty", server.requests[2]["body"])
        self.assertEqual(server.requests[2]["body"]["temperature"], 0.7)

    def test_thinking_switch_only_for_local_servers(self):
        self.assertTrue(ai._is_local("http://localhost:8080/v1"))
        self.assertTrue(ai._is_local("http://127.0.0.1:8080/v1"))
        self.assertFalse(ai._is_local("https://api.openai.com/v1"))
        self.assertFalse(ai._is_local("https://openrouter.ai/api/v1"))


class PromptTests(unittest.TestCase):
    def test_state_text_contains_facts(self):
        state = {
            "loaded": True,
            "file": "duct.stl",
            "triangles": 800263,
            "watertight": False,
            "shells": 1,
            "hole_count": 2,
            "hole_diameters": [54.5, 41.3],
            "non_manifold_edges": 0,
            "volume": 1859950.0,
            "size": [169.5, 350.6, 202.9],
            "print_ready": False,
            "settings": {
                "weld": True,
                "fragments": True,
                "fragment_fraction": 1.0,
                "topology": True,
                "fill": True,
                "hole_size": 15.0,
                "smooth": True,
                "smooth_steps": 10,
                "simplify": True,
                "decimate_threshold": 300000,
                "decimate_target": 300000,
            },
            "last_repair": "closed 160 holes, 2 left",
            "selected_faces": 0,
            "log_tail": ["Loaded: duct.stl", "Repairing model…"],
        }
        text = ai.build_state_text(state)
        self.assertIn("duct.stl", text)
        self.assertIn("800263", text)
        self.assertIn("54.5, 41.3", text)
        self.assertIn("fill holes ≤15 mm", text)
        self.assertIn("closed 160 holes, 2 left", text)
        self.assertIn("Repairing model…", text)
        self.assertIn("Valid watertight mesh: no", text)

    def test_state_text_without_model(self):
        text = ai.build_state_text({"loaded": False})
        self.assertIn("none", text)

    def test_messages_keep_last_history_and_question(self):
        history = [
            {"role": "user", "content": f"q{i}"} if i % 2 == 0 else
            {"role": "assistant", "content": f"a{i}"}
            for i in range(12)
        ]
        messages = ai.build_messages("STATE", history, "now?")
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("STATE", messages[0]["content"])
        self.assertEqual(messages[-1], {"role": "user", "content": "now?"})
        self.assertEqual(len(messages), 1 + 8 + 1)
        self.assertEqual(messages[1]["content"], "q4")


class SuggestionTests(unittest.TestCase):
    def test_suggestion_line_is_parsed_and_stripped(self):
        answer, suggestion = ai.split_suggestion(
            "Holes up to 15 mm can be filled.\nSUGGEST: auto_repair hole_size=15"
        )
        self.assertEqual(answer, "Holes up to 15 mm can be filled.")
        self.assertIsNotNone(suggestion)
        self.assertEqual(suggestion.action, "auto_repair")
        self.assertEqual(suggestion.params, {"hole_size": 15.0})
        self.assertEqual(suggestion.label, "Auto Repair (holes ≤ 15 mm)")

    def test_suggestion_aliases_and_formatting(self):
        _, suggestion = ai.split_suggestion("**SUGGEST:** `repair hole_size=12.5`")
        self.assertEqual(suggestion.action, "auto_repair")
        self.assertEqual(suggestion.params["hole_size"], 12.5)
        _, suggestion = ai.split_suggestion("- SUGGEST: reconstruct")
        self.assertEqual(suggestion.action, "poisson")
        self.assertEqual(suggestion.label, "Reconstruct Surface (Poisson)")

    def test_unknown_action_is_ignored_and_line_stripped(self):
        text = "Just try it.\nSUGGEST: delete_everything now=1"
        answer, suggestion = ai.split_suggestion(text)
        self.assertIsNone(suggestion)
        self.assertEqual(answer, "Just try it.")

    def test_out_of_range_hole_size_is_dropped(self):
        _, suggestion = ai.split_suggestion("SUGGEST: auto_repair hole_size=99999")
        self.assertEqual(suggestion.action, "auto_repair")
        self.assertEqual(suggestion.params, {})


class HoleAwarenessTests(unittest.TestCase):
    @staticmethod
    def _state(hole_info, **extra):
        state = {
            "loaded": True,
            "file": "duct.stl",
            "triangles": 800000,
            "watertight": False,
            "shells": 1,
            "hole_count": len(hole_info),
            "hole_diameters": [h["diameter"] for h in hole_info],
            "hole_info": hole_info,
            "non_manifold_edges": 0,
            "volume": 1859950.0,
            "size": [169.5, 350.6, 202.9],
            "print_ready": False,
            "settings": {"hole_size": 3.0},
            "selected_faces": 0,
        }
        state.update(extra)
        return state

    def test_state_text_lists_openings_and_defects(self):
        state = self._state(
            [
                {
                    "diameter": 54.5,
                    "kind": "opening",
                    "circularity": 0.98,
                    "planarity": 0.01,
                    "tube": 0.05,
                },
                {
                    "diameter": 41.3,
                    "kind": "defect",
                    "circularity": 0.42,
                    "planarity": 0.38,
                    "tube": 0.9,
                },
            ]
        )
        text = ai.build_state_text(state)
        self.assertIn("Real openings", text)
        self.assertIn("54.5 mm", text)
        self.assertIn("Defect holes", text)
        self.assertIn("41.3 mm", text)
        self.assertIn("never fill", text)

    def test_state_text_marks_ambiguous_holes(self):
        state = self._state(
            [
                {
                    "diameter": 9.0,
                    "kind": "opening",
                    "circularity": 0.8,
                    "planarity": 0.05,
                    "tube": 0.3,
                    "ambiguous": True,
                }
            ]
        )
        text = ai.build_state_text(state)
        self.assertIn("opening ambiguous", text)
        self.assertIn("Ambiguous holes: ask the user", text)

    def test_poisson_is_rejected_when_real_opening_exists(self):
        state = self._state([{"diameter": 54.5, "kind": "opening"}])
        suggestion, note = ai.sanitize_action(
            ai.AISuggestion("poisson", "Reconstruct Surface (Poisson)"), state
        )
        self.assertIsNone(suggestion)
        self.assertIn("real opening", note)
        self.assertIn("54.5", note)

    def test_poisson_allowed_without_openings(self):
        state = self._state([{"diameter": 41.3, "kind": "defect"}])
        suggestion, note = ai.sanitize_action(
            ai.AISuggestion("poisson", "Reconstruct Surface (Poisson)"), state
        )
        self.assertIsNotNone(suggestion)
        self.assertIsNone(note)

    def test_auto_repair_limit_is_clamped_below_opening(self):
        state = self._state(
            [
                {"diameter": 54.5, "kind": "opening"},
                {"diameter": 12.0, "kind": "defect"},
            ]
        )
        suggestion, note = ai.sanitize_action(
            ai.AISuggestion(
                "auto_repair", "Auto Repair (holes ≤ 60 mm)", {"hole_size": 60.0}
            ),
            state,
        )
        self.assertEqual(suggestion.action, "auto_repair")
        self.assertEqual(suggestion.params["hole_size"], 54.4)
        self.assertIn("54.4", note)

    def test_fill_defects_targets_largest_defect_only(self):
        state = self._state(
            [
                {"diameter": 54.5, "kind": "opening"},
                {"diameter": 12.0, "kind": "defect"},
                {"diameter": 4.0, "kind": "defect"},
            ]
        )
        suggestion, note = ai.sanitize_action(
            ai.AISuggestion("fill_defects", "Fill Defects"), state
        )
        self.assertEqual(suggestion.action, "auto_repair")
        self.assertEqual(suggestion.params["hole_size"], 13.8)
        self.assertIsNone(note)

    def test_fill_defects_skipped_without_defects(self):
        state = self._state([{"diameter": 54.5, "kind": "opening"}])
        suggestion, note = ai.sanitize_action(
            ai.AISuggestion("fill_defects", "Fill Defects"), state
        )
        self.assertIsNone(suggestion)
        self.assertIn("no defect holes", note)

    def test_safe_plan_uses_defect_limit_and_ignores_openings(self):
        state = self._state(
            [
                {"diameter": 54.5, "kind": "opening"},
                {"diameter": 12.0, "kind": "defect"},
            ]
        )
        plan = ai.safe_plan(state)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0].action, "auto_repair")
        self.assertEqual(plan[0].params["hole_size"], 13.8)
        only_open = self._state([{"diameter": 54.5, "kind": "opening"}])
        self.assertEqual(ai.safe_plan(only_open), [])

    def test_parse_actions_multiple_and_aliases(self):
        text = (
            "I will repair the defects first.\n"
            "ACTION: fill_defects\n"
            "ACTION: smooth\n"
            "**ACTION:** place\n"
        )
        answer, actions = ai.parse_actions(text)
        self.assertEqual(answer, "I will repair the defects first.")
        self.assertEqual([a.action for a in actions], ["fill_defects", "smooth", "place"])

    def test_parse_actions_accepts_suggest_and_ignores_unknown(self):
        text = "ok\nACTION: delete_everything\nSUGGEST: auto_repair hole_size=15"
        answer, actions = ai.parse_actions(text)
        self.assertEqual(answer, "ok")
        self.assertEqual([a.action for a in actions], ["auto_repair"])
        self.assertEqual(actions[0].params["hole_size"], 15.0)

    def test_agent_prompt_and_wants_agent(self):
        messages = ai.build_messages("STATE", [], "Fix it", agent=True)
        self.assertIn("Agent mode", messages[0]["content"])
        self.assertIn("ACTION:", messages[0]["content"])
        self.assertIn("Never close real openings", messages[0]["content"])
        plain = ai.build_messages("STATE", [], "What is wrong?", agent=False)
        self.assertNotIn("Agent mode", plain[0]["content"])
        self.assertTrue(ai.wants_agent("почини модель"))
        self.assertTrue(ai.wants_agent("Fix it please"))
        self.assertTrue(ai.wants_agent("поправь выделенное"))
        self.assertTrue(ai.wants_agent("сгладь это"))
        self.assertFalse(ai.wants_agent("What is wrong with this model?"))


class SelectionActionTests(unittest.TestCase):
    @staticmethod
    def _state(hole_info=None, **extra):
        hole_info = hole_info or [
            {"diameter": 20.0, "kind": "opening"},
            {"diameter": 5.8, "kind": "defect"},
        ]
        state = {
            "loaded": True,
            "file": "pipe.stl",
            "triangles": 5000,
            "watertight": False,
            "shells": 1,
            "hole_count": len(hole_info),
            "hole_diameters": [h["diameter"] for h in hole_info],
            "hole_info": hole_info,
            "non_manifold_edges": 0,
            "volume": 1000.0,
            "size": [20.0, 20.0, 40.0],
            "print_ready": False,
            "settings": {"hole_size": 3.0},
            "selected_faces": 0,
            "selected_holes": [],
        }
        state.update(extra)
        return state

    def test_selection_action_params_are_parsed(self):
        _, a = ai.split_suggestion(
            "SUGGEST: fill_hole trim_mm=1.5 smooth_edge=1"
        )
        self.assertEqual(a.action, "fill_hole")
        self.assertEqual(a.params, {"trim_mm": 1.5, "smooth_edge": 1.0})
        _, actions = ai.parse_actions(
            "ACTION: make_wall thickness=2.5 direction=inward"
        )
        a = actions[0]
        self.assertEqual(a.action, "make_wall")
        self.assertEqual(a.params, {"thickness": 2.5, "direction": "inward"})
        self.assertIn("inward", a.label)
        _, actions = ai.parse_actions("ACTION: select_hole index=2")
        a = actions[0]
        self.assertEqual(a.action, "select_hole")
        self.assertEqual(a.params, {"index": 2.0})
        self.assertEqual(a.label, "Select Hole #2")
        _, actions = ai.parse_actions("ACTION: smooth_selected steps=15")
        a = actions[0]
        self.assertEqual(a.action, "smooth_selected")
        self.assertEqual(a.params, {"steps": 15.0})
        _, actions = ai.parse_actions("ACTION: delete_selected")
        self.assertEqual(actions[0].action, "delete_selected")
        _, actions = ai.parse_actions("ACTION: select_defects")
        self.assertEqual(actions[0].action, "select_defects")
        _, actions = ai.parse_actions(
            "ACTION: make_wall thickness=2 direction=sideways"
        )
        self.assertEqual(actions[0].params, {"thickness": 2.0})

    def test_selection_actions_require_selection(self):
        state = self._state(selected_faces=0)
        for action in ("fill_hole", "smooth_selected", "delete_selected"):
            sug, note = ai.sanitize_action(
                ai.AISuggestion(action, ai.ACTIONS[action]), state
            )
            self.assertIsNone(sug)
            self.assertIn("no faces are selected", note)

    def test_fill_hole_without_selection_hints_at_fill_defects(self):
        state = self._state(
            selected_faces=0,
            hole_count=3,
            watertight=False,
            print_ready=False,
            boundary_edges=40,
            hole_diameters=[19.94, 19.94, 7.85],
            hole_info=[
                {"index": 1, "diameter": 19.94, "kind": "opening"},
                {"index": 2, "diameter": 19.94, "kind": "opening"},
                {"index": 3, "diameter": 7.85, "kind": "defect"},
            ],
        )
        sug, note = ai.sanitize_action(
            ai.AISuggestion("fill_hole", ai.ACTIONS["fill_hole"], {}), state
        )
        self.assertIsNone(sug)
        self.assertIn("no faces are selected", note)
        self.assertIn("fill_defects", note)

    def test_fill_hole_allows_selected_defect(self):
        state = self._state(
            selected_faces=62,
            selected_holes=[{"index": 2, "diameter": 5.8, "kind": "defect"}],
        )
        sug, note = ai.sanitize_action(
            ai.AISuggestion("fill_hole", "Fill Selected Hole"), state
        )
        self.assertIsNotNone(sug)
        self.assertIsNone(note)

    def test_fill_hole_rejects_selected_real_opening(self):
        state = self._state(
            selected_faces=62,
            selected_holes=[{"index": 1, "diameter": 20.0, "kind": "opening"}],
        )
        sug, note = ai.sanitize_action(
            ai.AISuggestion("fill_hole", "Fill Selected Hole"), state
        )
        self.assertIsNone(sug)
        self.assertIn("real opening", note)
        self.assertIn("#1", note)

    def test_fill_hole_rejects_selection_without_hole_boundary(self):
        state = self._state(selected_faces=20, selected_holes=[])
        sug, note = ai.sanitize_action(
            ai.AISuggestion("fill_hole", "Fill Selected Hole"), state
        )
        self.assertIsNone(sug)
        self.assertIn("does not touch a hole boundary", note)

    def test_fill_hole_trim_is_clamped_to_small_rim(self):
        state = self._state(
            selected_faces=62,
            selected_holes=[{"index": 2, "diameter": 5.8, "kind": "defect"}],
        )
        sug, note = ai.sanitize_action(
            ai.AISuggestion(
                "fill_hole", "Fill Selected Hole", {"trim_mm": 5.9}
            ),
            state,
        )
        self.assertIsNotNone(sug)
        self.assertEqual(sug.params["trim_mm"], 1.0)
        self.assertIn("limited Fill Selected Hole trim", note)

    def test_select_actions_are_validated(self):
        state = self._state()
        sug, note = ai.sanitize_action(
            ai.AISuggestion("select_defects", "Select Defect Holes"), state
        )
        self.assertIsNotNone(sug)
        self.assertIsNone(note)
        sug, note = ai.sanitize_action(
            ai.AISuggestion("select_hole", "Select Hole #2", {"index": 2.0}),
            state,
        )
        self.assertIsNotNone(sug)
        self.assertIsNone(note)
        sug, note = ai.sanitize_action(
            ai.AISuggestion("select_hole", "Select Hole #9", {"index": 9.0}),
            state,
        )
        self.assertIsNone(sug)
        self.assertIn("no hole #9", note)
        only_opening = self._state([{"diameter": 20.0, "kind": "opening"}])
        sug, note = ai.sanitize_action(
            ai.AISuggestion("select_defects", "Select Defect Holes"),
            only_opening,
        )
        self.assertIsNone(sug)
        self.assertIn("no defect holes", note)

    def test_state_text_reports_selection_and_hole_numbers(self):
        state = self._state(
            selected_faces=62,
            selected_holes=[{"index": 2, "diameter": 5.8, "kind": "defect"}],
        )
        text = ai.build_state_text(state)
        self.assertIn(
            "Selected faces: 62 (touches holes: #2 5.8 mm defect)", text
        )
        self.assertIn("#1 20.0 mm", text)
        self.assertIn("#2 5.8 mm", text)
        surface = self._state(selected_faces=12, selected_holes=[])
        self.assertIn(
            "Selected faces: 12 (surface region, no hole boundary)",
            ai.build_state_text(surface),
        )

    def test_safe_plan_prefers_selected_defect(self):
        state = self._state(
            selected_faces=62,
            selected_holes=[{"index": 2, "diameter": 5.8, "kind": "defect"}],
        )
        plan = ai.safe_plan(state)
        self.assertEqual([a.action for a in plan], ["fill_hole"])
        opening_state = self._state(
            selected_faces=62,
            selected_holes=[{"index": 1, "diameter": 20.0, "kind": "opening"}],
        )
        self.assertEqual(ai.safe_plan(opening_state), [])

    def test_prompts_describe_selection_actions(self):
        plain = ai.build_messages("STATE", [], "What is wrong?")[0]["content"]
        self.assertIn("select_defects", plain)
        self.assertIn("fill_hole", plain)
        self.assertIn("Working on selections", plain)
        agent = ai.build_messages("STATE", [], "Fix it", agent=True)[0][
            "content"
        ]
        self.assertIn("select_hole index=N", agent)
        self.assertIn("selection actions", agent)


class NewToolsAITests(unittest.TestCase):
    @staticmethod
    def _state(hole_info=None, **extra):
        hole_info = hole_info or []
        state = {
            "loaded": True,
            "file": "part.stl",
            "triangles": 5000,
            "watertight": True,
            "shells": 1,
            "hole_count": len(hole_info),
            "hole_diameters": [h["diameter"] for h in hole_info],
            "hole_info": hole_info,
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "non_manifold_vertices": 0,
            "self_intersections": 0,
            "spikes": 0,
            "rough_faces": 0,
            "volume": 1000.0,
            "size": [20.0, 20.0, 40.0],
            "bbox_min": [-10.0, -10.0, -20.0],
            "bbox_max": [10.0, 10.0, 20.0],
            "print_ready": True,
            "settings": {"hole_size": 3.0},
            "selected_faces": 0,
            "selected_holes": [],
        }
        state.update(extra)
        return state

    def test_new_action_params_are_parsed(self):
        _, actions = ai.parse_actions(
            "ACTION: plane_cut axis=z at=5 keep=above\n"
            "ACTION: remesh target_mm=1.5\n"
            "ACTION: select_sharp angle=40\n"
            "ACTION: select_planar largest=1 angle=10\n"
            "ACTION: select_facing direction=top angle=30\n"
            "ACTION: select_outer depth=0.8\n"
            "ACTION: select_inner depth=1.2\n"
            "ACTION: select_rough angle=18\n"
            "ACTION: select_shell which=others\n"
            "ACTION: select_shell index=2\n"
            "ACTION: grow_selection rings=2\n"
            "ACTION: shrink_selection rings=1\n"
            "ACTION: fill_hole fair=1 trim_mm=0.5\n"
            "ACTION: meshfix join=1 drop_small=0\n"
            "ACTION: fix_normals\n"
            "ACTION: remove_spikes\n"
        )
        by_action = {a.action: a for a in actions}
        self.assertEqual(
            by_action["plane_cut"].params,
            {"axis": "z", "at": 5.0, "keep": "above"},
        )
        self.assertIn("z", by_action["plane_cut"].label)
        self.assertEqual(by_action["remesh"].params, {"target_mm": 1.5})
        self.assertEqual(by_action["select_sharp"].params, {"angle": 40.0})
        self.assertEqual(
            by_action["select_planar"].params, {"angle": 10.0, "largest": 1.0}
        )
        self.assertIn("largest", by_action["select_planar"].label)
        self.assertEqual(
            by_action["select_facing"].params,
            {"direction": "top", "angle": 30.0},
        )
        self.assertEqual(by_action["select_outer"].params, {"depth": 0.8})
        self.assertEqual(by_action["select_inner"].params, {"depth": 1.2})
        self.assertEqual(by_action["select_rough"].params, {"angle": 18.0})
        self.assertEqual(
            by_action["fill_hole"].params, {"trim_mm": 0.5, "fair": 1.0}
        )
        self.assertIn("fair", by_action["fill_hole"].label)
        self.assertEqual(
            by_action["meshfix"].params, {"join": 1.0, "drop_small": 0.0}
        )
        self.assertEqual(by_action["fix_normals"].action, "fix_normals")
        self.assertEqual(by_action["remove_spikes"].action, "remove_spikes")
        shell_actions = [a for a in actions if a.action == "select_shell"]
        self.assertEqual(shell_actions[0].params, {"which": "others"})
        self.assertEqual(shell_actions[1].params, {"index": 2.0, "which": "index"})
        self.assertEqual(shell_actions[1].label, "Select Shell #2")
        self.assertEqual(by_action["grow_selection"].params, {"rings": 2.0})
        self.assertEqual(by_action["shrink_selection"].params, {"rings": 1.0})

    def test_new_guards(self):
        pipe = self._state([{"diameter": 20.0, "kind": "opening"}], watertight=False)
        sug, note = ai.sanitize_action(
            ai.AISuggestion("meshfix", ai.ACTIONS["meshfix"]), pipe
        )
        self.assertIsNone(sug)
        self.assertIn("real opening", note)
        broken = self._state(self_intersections=12, watertight=False)
        sug, note = ai.sanitize_action(
            ai.AISuggestion("meshfix", ai.ACTIONS["meshfix"]), broken
        )
        self.assertIsNotNone(sug)
        self.assertIsNone(note)
        shells = self._state(
            self_intersections=12, watertight=False, shells=2
        )
        sug, note = ai.sanitize_action(
            ai.AISuggestion("meshfix", ai.ACTIONS["meshfix"]), shells
        )
        self.assertIsNotNone(sug)
        self.assertIn("merges intersecting shells", note)
        clean = self._state()
        sug, note = ai.sanitize_action(
            ai.AISuggestion("meshfix", ai.ACTIONS["meshfix"]), clean
        )
        self.assertIsNone(sug)
        self.assertIn("no self-intersections", note)
        for action, field in (
            ("remove_spikes", "spikes"),
            ("select_spikes", "spikes"),
            ("select_selfint", "self_intersections"),
            ("select_nonmanifold", "non_manifold_vertices"),
            ("select_rough", "rough_faces"),
        ):
            sug, note = ai.sanitize_action(
                ai.AISuggestion(action, ai.ACTIONS[action]), clean
            )
            self.assertIsNone(sug, action)
            self.assertIn("skipped", note)
        spikes_state = self._state(spikes=3)
        sug, _ = ai.sanitize_action(
            ai.AISuggestion("remove_spikes", ai.ACTIONS["remove_spikes"]),
            spikes_state,
        )
        self.assertIsNotNone(sug)
        sug, _ = ai.sanitize_action(
            ai.AISuggestion("select_spikes", ai.ACTIONS["select_spikes"]),
            spikes_state,
        )
        self.assertIsNotNone(sug)
        sug, note = ai.sanitize_action(
            ai.AISuggestion(
                "plane_cut",
                ai.ACTIONS["plane_cut"],
                {"axis": "z", "at": 50.0, "keep": "below"},
            ),
            clean,
        )
        self.assertIsNone(sug)
        self.assertIn("does not cross", note)
        sug, _ = ai.sanitize_action(
            ai.AISuggestion(
                "plane_cut",
                ai.ACTIONS["plane_cut"],
                {"axis": "z", "at": 5.0, "keep": "below"},
            ),
            clean,
        )
        self.assertIsNotNone(sug)
        sug, note = ai.sanitize_action(
            ai.AISuggestion(
                "select_shell",
                ai.ACTIONS["select_shell"],
                {"which": "others"},
            ),
            clean,
        )
        self.assertIsNone(sug)
        self.assertIn("only one shell", note)
        sug, note = ai.sanitize_action(
            ai.AISuggestion(
                "select_facing",
                ai.ACTIONS["select_facing"],
                {"direction": "sideways"},
            ),
            clean,
        )
        self.assertIsNone(sug)
        self.assertIn("unknown direction", note)
        for action in ("grow_selection", "shrink_selection", "select_clear"):
            sug, note = ai.sanitize_action(
                ai.AISuggestion(action, ai.ACTIONS[action]), clean
            )
            self.assertIsNone(sug)
            self.assertIn("skipped", note)
        selected = self._state(selected_faces=12)
        for action in ("grow_selection", "shrink_selection", "select_clear"):
            sug, _ = ai.sanitize_action(
                ai.AISuggestion(action, ai.ACTIONS[action]), selected
            )
            self.assertIsNotNone(sug)

    def test_state_text_lists_new_metrics_and_bbox(self):
        state = self._state(
            self_intersections=7,
            non_manifold_vertices=2,
            spikes=4,
            rough_faces=55,
            boundary_edges=12,
        )
        text = ai.build_state_text(state)
        self.assertIn("Non-manifold vertices: 2", text)
        self.assertIn("Self-intersections (faces): 7", text)
        self.assertIn("Spikes: 4", text)
        self.assertIn("Rough faces (noise): 55", text)
        self.assertIn("Boundary edges: 12", text)
        self.assertIn(
            "Bounding box mm: min (-10.0, -10.0, -20.0), max (10.0, 10.0, 20.0)",
            text,
        )

    def test_prompts_and_intent_cover_new_tools(self):
        plain = ai.build_messages("STATE", [], "What is wrong?")[0]["content"]
        for needle in (
            "select_sharp",
            "select_planar",
            "select_facing",
            "select_outer",
            "select_inner",
            "select_rough",
            "select_selfint",
            "select_nonmanifold",
            "select_shell",
            "grow_selection",
            "plane_cut",
            "remesh",
            "fix_normals",
            "meshfix",
            "remove_spikes",
            "fair=1",
        ):
            self.assertIn(needle, plain)
        self.assertIn("выдели кромку", plain)
        self.assertIn("лицевую часть", plain)
        for text in (
            "выдели кромку детали",
            "выдели всю лицевую часть",
            "выдели внутренние элементы",
            "выдели наружную поверхность и создай стенку",
            "срежь плоскостью",
            "перестрой сетку",
            "убери шипы",
            "исправь нормали",
        ):
            self.assertTrue(ai.wants_agent(text), text)
        self.assertFalse(ai.wants_agent("что такое кромка?"))

    def test_parse_actions_chained_with_then(self):
        answer, actions = ai.parse_actions(
            "Сначала выделю шипы, потом уберу.\n"
            "SUGGEST: select_spikes then remove_spikes"
        )
        self.assertIn("выделю шипы", answer)
        self.assertEqual(
            [a.action for a in actions], ["select_spikes", "remove_spikes"]
        )
        _, actions = ai.parse_actions(
            "ACTION: select_outer -> make_wall thickness=2 direction=outward"
        )
        self.assertEqual(
            [a.action for a in actions], ["select_outer", "make_wall"]
        )
        self.assertEqual(actions[1].params["thickness"], 2.0)

    def test_region_inference(self):
        cases = {
            "Выдели кромку детали": ("select_sharp", {"angle": 35.0}),
            "Выдели всю лицевую часть": ("select_planar", {"largest": 1.0}),
            "Выдели внутренние плохо отсканированные элементы": (
                "select_inner",
                {},
            ),
            "Выдели наружную поверхность и создай стенку": (
                "select_outer",
                {},
            ),
            "Выдели плохо отсканированные участки": ("select_rough", {}),
            "Выдели шипы": ("select_spikes", {}),
            "Выдели самопересечения": ("select_selfint", {}),
            "Выдели дефектные дыры": ("select_defects", {}),
            "Выдели отверстие #2": ("select_hole", {"index": 2.0}),
            "Выдели все дыры": ("select_holes", {}),
            "Выдели открытый край": ("select_boundary", {}),
            "Выдели front": (
                "select_facing",
                {"direction": "front", "angle": 60.0},
            ),
        }
        for text, (action, params) in cases.items():
            got = ai.infer_region_selects(text)
            self.assertEqual([a.action for a in got], [action], text)
            for key, value in params.items():
                self.assertEqual(got[0].params.get(key), value, (text, key))

    def test_fallback_actions_for_explicit_requests(self):
        state = {"selected_faces": 0, "selected_holes": []}
        cut = ai.fallback_actions(
            "Срежь модель плоскостью по оси Z на 0 мм, оставь нижнюю часть.",
            state,
        )
        self.assertEqual([a.action for a in cut], ["plane_cut"])
        self.assertEqual(
            cut[0].params, {"axis": "z", "at": 0.0, "keep": "below"}
        )
        remesh = ai.fallback_actions(
            "Перестрой сетку модели с размером ребра 3 мм.", state
        )
        self.assertEqual([a.action for a in remesh], ["remesh"])
        self.assertEqual(remesh[0].params, {"target_mm": 3.0})
        self.assertEqual(
            [a.action for a in ai.fallback_actions("Исправь нормали модели", state)],
            ["fix_normals"],
        )
        self.assertEqual(
            [a.action for a in ai.fallback_actions("Убери шипы на модели", state)],
            ["remove_spikes"],
        )
        self.assertEqual(
            [
                a.action
                for a in ai.fallback_actions("Исправь самопересечения", state)
            ],
            ["auto_repair"],
        )
        self.assertEqual(
            [
                a.action
                for a in ai.fallback_actions("Исправь через MeshFix", state)
            ],
            ["meshfix"],
        )
        wall = ai.fallback_actions(
            "Выдели наружную поверхность и создай на ней стенку толщиной 2 мм.",
            state,
        )
        self.assertEqual([a.action for a in wall], ["select_outer", "make_wall"])
        self.assertEqual(
            wall[1].params, {"thickness": 2.0, "direction": "outward"}
        )

    def test_selection_only_intent(self):
        for text in (
            "Выдели кромку детали",
            "Выдели всю лицевую часть",
            "Выдели плохо отсканированные участки",
            "select the rough scan",
            "покажи внутренние элементы",
        ):
            self.assertTrue(ai.selection_only(text), text)
        for text in (
            "Выдели наружную поверхность и создай стенку",
            "Выдели дефектные дыры и зашей их",
            "Выдели кромку и сгладь",
            "fix the model",
            "Исправь самопересечения",
        ):
            self.assertFalse(ai.selection_only(text), text)

    def test_whole_model_actions_parse_and_sanitize(self):
        _, actions = ai.parse_actions(
            "ACTION: fill_holes max_mm=5 trim_mm=0.5 fair=1\n"
            "ACTION: close_ends length=2 smooth_edge=1\n"
            "ACTION: make_wall_all thickness=1.5 direction=inward\n"
        )
        by_action = {a.action: a for a in actions}
        self.assertEqual(
            by_action["fill_holes"].params,
            {"max_mm": 5.0, "trim_mm": 0.5, "fair": 1.0},
        )
        self.assertIn("whole model", by_action["fill_holes"].label)
        self.assertIn("fair", by_action["fill_holes"].label)
        self.assertIn("≤ 5 mm", by_action["fill_holes"].label)
        self.assertEqual(
            by_action["close_ends"].params, {"length": 2.0, "smooth_edge": 1.0}
        )
        self.assertEqual(
            by_action["make_wall_all"].params,
            {"thickness": 1.5, "direction": "inward"},
        )
        self.assertIn("whole model", by_action["make_wall_all"].label)

        open_state = self._state(
            [{"diameter": 5.0, "kind": "defect"}],
            watertight=False,
            boundary_edges=30,
        )
        for action in ("fill_holes", "close_ends", "make_wall_all"):
            sug, note = ai.sanitize_action(
                ai.AISuggestion(action, ai.ACTIONS[action], {}), open_state
            )
            self.assertIsNotNone(sug, action)
            self.assertIsNone(note, action)

        pipe = self._state(
            [
                {"diameter": 20.0, "kind": "opening"},
                {"diameter": 5.0, "kind": "defect"},
            ],
            watertight=False,
            boundary_edges=40,
        )
        sug, note = ai.sanitize_action(
            ai.AISuggestion(
                "fill_holes",
                ai.ACTIONS["fill_holes"],
                {"trim_mm": 5.0},
            ),
            pipe,
        )
        self.assertEqual(sug.params["max_mm"], 19.9)
        self.assertEqual(sug.params["trim_mm"], 1.0)
        self.assertIn("real opening", note)
        self.assertIn("1 mm", note)

        clean = self._state()
        for action in ("fill_holes", "close_ends", "make_wall_all"):
            sug, note = ai.sanitize_action(
                ai.AISuggestion(action, ai.ACTIONS[action], {}), clean
            )
            self.assertIsNone(sug, action)
            self.assertIn("skipped", note, action)

    def test_fallback_whole_model_requests(self):
        state = {"selected_faces": 0, "selected_holes": []}
        fill_all = ai.fallback_actions("Зашей все дыры на модели", state)
        self.assertEqual([a.action for a in fill_all], ["fill_holes"])
        close_all = ai.fallback_actions("Закрой все торцы", state)
        self.assertEqual([a.action for a in close_all], ["close_ends"])
        wall_all = ai.fallback_actions(
            "Сделай стенку по всей модели толщиной 2 мм", state
        )
        self.assertEqual([a.action for a in wall_all], ["make_wall_all"])
        self.assertEqual(
            wall_all[0].params, {"thickness": 2.0, "direction": "outward"}
        )
        selected = {"selected_faces": 12, "selected_holes": []}
        wall_sel = ai.fallback_actions(
            "Сделай стенку толщиной 2 мм", selected
        )
        self.assertEqual([a.action for a in wall_sel], ["make_wall"])

    def test_safe_plan_uses_auto_repair_for_self_intersections(self):
        broken = self._state(self_intersections=12, watertight=False)
        plan = ai.safe_plan(broken)
        self.assertEqual([a.action for a in plan], ["auto_repair"])
        pipe = self._state(
            [{"diameter": 20.0, "kind": "opening"}],
            self_intersections=12,
            watertight=False,
        )
        self.assertNotIn("auto_repair", [a.action for a in ai.safe_plan(pipe)])
        self.assertNotIn("meshfix", [a.action for a in ai.safe_plan(pipe)])


class StructuredReplyTests(unittest.TestCase):
    def test_response_schema_lists_every_action(self):
        schema = ai.response_schema(agent=True)
        enum = schema["properties"]["actions"]["items"]["properties"]["action"][
            "enum"
        ]
        self.assertEqual(set(enum), set(ai.ACTIONS))
        self.assertEqual(schema["properties"]["actions"]["maxItems"], 6)
        self.assertEqual(
            ai.response_schema(agent=False)["properties"]["actions"]["maxItems"],
            1,
        )

    def test_structured_prompt_is_added_only_in_structured_mode(self):
        plain = ai.build_messages("STATE", [], "What is wrong?")[0]["content"]
        structured = ai.build_messages(
            "STATE", [], "What is wrong?", structured=True
        )[0]["content"]
        self.assertNotIn("ONE JSON object", plain)
        self.assertIn("ONE JSON object", structured)

    def test_chat_reply_uses_json_schema_and_parses_actions(self):
        payload = {
            "answer": "I will fill the defect holes.",
            "actions": [
                {"action": "fill_defects", "params": {}},
                {"action": "auto_repair", "params": {"hole_size": 15}},
            ],
        }
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = (
                200,
                _chat_reply(json.dumps(payload)),
            )
            config = ai.AIConfig(base_url=server.base, model="glm-4.7-flash")
            messages = ai.build_messages(
                "STATE", [], "fix it", agent=True, structured=True
            )
            reply = ai.chat_reply(config, messages, agent=True, structured=True)
        self.assertTrue(reply.structured)
        self.assertEqual(reply.answer, "I will fill the defect holes.")
        self.assertEqual(
            [a.action for a in reply.actions], ["fill_defects", "auto_repair"]
        )
        self.assertEqual(reply.actions[1].params, {"hole_size": 15.0})
        body = server.requests[0]["body"]
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertEqual(
            body["response_format"]["json_schema"]["schema"]["properties"][
                "actions"
            ]["items"]["properties"]["action"]["enum"],
            sorted(ai.ACTIONS),
        )

    def test_chat_reply_falls_back_to_text_when_schema_rejected(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = [
                (
                    400,
                    {"error": {"message": "response_format json_schema unsupported"}},
                ),
                (
                    200,
                    _chat_reply(
                        "Filling defects.\nSUGGEST: auto_repair hole_size=12"
                    ),
                ),
            ]
            config = ai.AIConfig(base_url=server.base, model="local")
            reply = ai.chat_reply(
                config, ai.build_messages("STATE", [], "fix"), structured=True
            )
        self.assertFalse(reply.structured)
        self.assertEqual(reply.answer, "Filling defects.")
        self.assertEqual(reply.actions[0].action, "auto_repair")
        self.assertEqual(reply.actions[0].params["hole_size"], 12.0)
        self.assertIn("response_format", server.requests[0]["body"])
        self.assertNotIn("response_format", server.requests[1]["body"])

    def test_chat_reply_falls_back_to_text_actions(self):
        with FakeAIServer() as server:
            server.responses["/v1/chat/completions"] = (
                200,
                _chat_reply("Repairing.\nACTION: fill_holes max_mm=0"),
            )
            config = ai.AIConfig(base_url=server.base, model="local")
            reply = ai.chat_reply(
                config,
                ai.build_messages("STATE", [], "fix", agent=True, structured=True),
                agent=True,
                structured=True,
            )
        self.assertFalse(reply.structured)
        self.assertEqual(reply.answer, "Repairing.")
        self.assertEqual([a.action for a in reply.actions], ["fill_holes"])

    def test_suggestions_from_json_validates_actions_and_params(self):
        data = {
            "answer": "ok",
            "actions": [
                {"action": "delete_everything"},
                {
                    "action": "plane_cut",
                    "params": {"axis": "z", "at": 5, "keep": "below", "x": 1},
                },
                {"action": "smooth"},
            ],
        }
        _, actions = ai.suggestions_from_json(data, agent=True)
        self.assertEqual([a.action for a in actions], ["plane_cut", "smooth"])
        self.assertEqual(
            actions[0].params, {"axis": "z", "at": 5.0, "keep": "below"}
        )
        _, one = ai.suggestions_from_json(data, agent=False)
        self.assertEqual([a.action for a in one], ["plane_cut"])


class VerifierAndAutoParamTests(unittest.TestCase):
    @staticmethod
    def _state(hole_info=None, **extra):
        hole_info = hole_info or []
        state = {
            "loaded": True,
            "triangles": 1000,
            "watertight": True,
            "shells": 1,
            "hole_count": len(hole_info),
            "hole_diameters": [h["diameter"] for h in hole_info],
            "hole_info": hole_info,
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "non_manifold_vertices": 0,
            "self_intersections": 0,
            "spikes": 0,
            "rough_faces": 0,
            "volume": 1000.0,
            "size": [20.0, 20.0, 40.0],
            "bbox_min": [-10.0, -10.0, -20.0],
            "bbox_max": [10.0, 10.0, 20.0],
            "print_ready": True,
            "selected_faces": 0,
            "selected_holes": [],
        }
        state.update(extra)
        return state

    def test_fill_action_that_closes_opening_is_rejected(self):
        before = self._state(
            [
                {"diameter": 20.0, "kind": "opening"},
                {"diameter": 5.0, "kind": "defect"},
            ],
            watertight=False,
            print_ready=False,
            boundary_edges=30,
        )
        after = self._state([], watertight=True, print_ready=True)
        ok, reason, delta = ai.verify_action(
            ai.AISuggestion("auto_repair", "Auto Repair"), before, after
        )
        self.assertFalse(ok)
        self.assertIn("closed 1 real opening", reason)
        self.assertIn("openings 1→0", delta)
        self.assertIn("holes 2→0", delta)

    def test_fill_action_that_removes_defect_passes(self):
        before = self._state(
            [
                {"diameter": 20.0, "kind": "opening"},
                {"diameter": 5.0, "kind": "defect"},
            ],
            watertight=False,
            print_ready=False,
            boundary_edges=30,
        )
        after = self._state(
            [{"diameter": 20.0, "kind": "opening"}],
            watertight=False,
            print_ready=False,
            boundary_edges=20,
            volume=1001.0,
        )
        ok, reason, delta = ai.verify_action(
            ai.AISuggestion("auto_repair", "Auto Repair"), before, after
        )
        self.assertTrue(ok)
        self.assertIsNone(reason)
        self.assertIn("holes 2→1", delta)
        self.assertIn("volume 1000.0→1001.0", delta)

    def test_small_fill_artifacts_are_tolerated(self):
        before = self._state(
            [{"diameter": 5.0, "kind": "defect"}],
            triangles=31000,
            watertight=False,
            print_ready=False,
            boundary_edges=10,
            self_intersections=100,
        )
        after = self._state(
            [],
            triangles=31000,
            watertight=False,
            print_ready=False,
            boundary_edges=0,
            self_intersections=112,
            non_manifold_edges=1,
        )
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("auto_repair", "Auto Repair"), before, after
        )
        self.assertTrue(ok)
        self.assertIsNone(reason)
        worse = self._state(
            [],
            triangles=31000,
            watertight=False,
            print_ready=False,
            self_intersections=900,
        )
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("auto_repair", "Auto Repair"), before, worse
        )
        self.assertFalse(ok)
        self.assertIn("self-intersections increased", reason)

    def test_large_mesh_fill_that_adds_many_self_intersections_is_rejected(
        self,
    ):
        before = self._state(
            [{"diameter": 5.0, "kind": "defect"}],
            triangles=797461,
            watertight=False,
            print_ready=False,
            boundary_edges=10,
            self_intersections=28,
            non_manifold_edges=3,
        )
        after = self._state(
            [],
            triangles=300000,
            watertight=False,
            print_ready=False,
            self_intersections=1400,
            non_manifold_edges=13,
            spikes=42,
        )
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("fill_hole", "Fill Selected Hole"), before, after
        )
        self.assertFalse(ok)
        self.assertIn("self-intersections increased", reason)
        self.assertIn("non-manifold topology increased", reason)

    def test_large_mesh_fill_sliver_artifacts_within_budget_are_tolerated(
        self,
    ):
        before = self._state(
            [
                {"diameter": 0.5, "kind": "defect"},
                {"diameter": 0.8, "kind": "defect"},
            ],
            triangles=797461,
            watertight=False,
            print_ready=False,
            boundary_edges=10,
            self_intersections=28,
            non_manifold_edges=3,
            non_manifold_vertices=32,
            volume=1895090.5,
        )
        after = self._state(
            [],
            triangles=799364,
            watertight=False,
            print_ready=False,
            boundary_edges=2,
            self_intersections=62,
            non_manifold_edges=3,
            non_manifold_vertices=5,
            spikes=9,
            volume=1894535.9,
        )
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("auto_repair", "Auto Repair"), before, after
        )
        self.assertTrue(ok, reason)
        self.assertIsNone(reason)

    def test_smooth_with_big_volume_change_is_rejected(self):
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("smooth", "Smooth Model"),
            self._state(),
            self._state(volume=1100.0),
        )
        self.assertFalse(ok)
        self.assertIn("volume changed by +10.0%", reason)

    def test_smooth_that_increases_roughness_is_rejected(self):
        before = self._state(rough_faces=40)
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("smooth", "Smooth Model"),
            before,
            self._state(rough_faces=60),
        )
        self.assertFalse(ok)
        self.assertIn("roughness increased", reason)
        ok, _, delta = ai.verify_action(
            ai.AISuggestion("smooth", "Smooth Model"),
            before,
            self._state(rough_faces=5),
        )
        self.assertTrue(ok)
        self.assertIn("rough faces 40→5", delta)

    def test_delete_selected_and_place_skip_rollback(self):
        before = self._state()
        after = self._state(watertight=False, print_ready=False, volume=0.0)
        for action in ("delete_selected", "place"):
            ok, _, _ = ai.verify_action(
                ai.AISuggestion(action, ai.ACTIONS[action]), before, after
            )
            self.assertTrue(ok, action)

    def test_remove_spikes_accepts_volume_drop(self):
        before = self._state(spikes=1, volume=21333.0)
        after = self._state(spikes=0, volume=8000.0)
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("remove_spikes", ai.ACTIONS["remove_spikes"]),
            before,
            after,
        )
        self.assertTrue(ok, reason)
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("remove_spikes", ai.ACTIONS["remove_spikes"]),
            before,
            before,
        )
        self.assertFalse(ok)
        self.assertIn("not reduced", reason)

    def test_meshfix_accepts_large_volume_change_when_it_fixes_intersections(self):
        before = self._state(self_intersections=12, watertight=True)
        after = self._state(
            self_intersections=0, watertight=True, volume=6666.7, triangles=10
        )
        ok, reason, delta = ai.verify_action(
            ai.AISuggestion("meshfix", ai.ACTIONS["meshfix"]), before, after
        )
        self.assertTrue(ok, reason)
        self.assertIn("self-intersections 12→0", delta)
        unchanged = self._state(self_intersections=12, watertight=True)
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("meshfix", ai.ACTIONS["meshfix"]), before, unchanged
        )
        self.assertFalse(ok)
        self.assertIn("not reduced", reason)

    def test_fix_normals_allows_sign_flip(self):
        before = self._state(
            volume=-1000.0, print_ready=False, watertight=True
        )
        after = self._state(volume=1000.0, print_ready=True, watertight=True)
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("fix_normals", "Fix Normals"), before, after
        )
        self.assertTrue(ok)
        self.assertIsNone(reason)

    def test_make_wall_from_open_surface_passes(self):
        before = self._state(
            watertight=False,
            print_ready=False,
            boundary_edges=4,
            volume=6666.0,
            triangles=10,
        )
        after = self._state(
            watertight=True,
            print_ready=True,
            boundary_edges=0,
            volume=2931.0,
            triangles=28,
        )
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("make_wall_all", "Make Wall (whole model)"),
            before,
            after,
        )
        self.assertTrue(ok)
        self.assertIsNone(reason)
        still_open = self._state(
            watertight=False, print_ready=False, boundary_edges=4, triangles=10
        )
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("make_wall_all", "Make Wall (whole model)"),
            before,
            still_open,
        )
        self.assertFalse(ok)
        self.assertIn("did not add faces", reason)

    def test_close_ends_closing_real_openings_is_rejected_unless_requested(self):
        before = self._state(
            [
                {"diameter": 19.94, "kind": "opening"},
                {"diameter": 19.94, "kind": "opening"},
                {"diameter": 7.85, "kind": "defect"},
            ],
            watertight=False,
            print_ready=False,
            boundary_edges=40,
            hole_count=3,
        )
        after = self._state(watertight=True, print_ready=True, volume=12496.0)
        action = ai.AISuggestion("close_ends", "Close Ends (whole model)")
        ok, reason, _ = ai.verify_action(action, before, after)
        self.assertFalse(ok)
        self.assertIn("closed 2 real opening(s)", reason)
        ok, reason, _ = ai.verify_action(
            action, before, after, allow_openings=True
        )
        self.assertTrue(ok, reason)

    def test_make_wall_closing_real_openings_is_rejected_unless_requested(self):
        before = self._state(
            [{"diameter": 19.94, "kind": "opening"}],
            watertight=False,
            print_ready=False,
            boundary_edges=32,
            hole_count=1,
            volume=8161.3,
            triangles=502,
        )
        after = self._state(
            watertight=True,
            print_ready=True,
            volume=5385.9,
            triangles=1152,
        )
        action = ai.AISuggestion("make_wall_all", "Make Wall (whole model)")
        ok, reason, _ = ai.verify_action(action, before, after)
        self.assertFalse(ok)
        self.assertIn("closed 1 real opening(s)", reason)
        ok, reason, _ = ai.verify_action(
            action, before, after, allow_openings=True
        )
        self.assertTrue(ok, reason)

    def test_allows_closing_openings_phrases(self):
        self.assertTrue(ai.allows_closing_openings("Закрой все торцы"))
        self.assertTrue(
            ai.allows_closing_openings(
                "Сделай стенку по всей модели толщиной 2 мм"
            )
        )
        self.assertTrue(ai.allows_closing_openings("close the ends"))
        self.assertFalse(
            ai.allows_closing_openings(
                "Зашей дефектные дыры, не закрывая настоящие отверстия."
            )
        )
        self.assertFalse(ai.allows_closing_openings("Почини модель сам."))
        self.assertFalse(
            ai.allows_closing_openings(
                "Close ends but keep the openings open"
            )
        )

    def test_plane_cut_volume_growth_is_rejected(self):
        ok, reason, _ = ai.verify_action(
            ai.AISuggestion("plane_cut", "Cut by Plane + Cap"),
            self._state(),
            self._state(volume=1200.0),
        )
        self.assertFalse(ok)
        self.assertIn("volume grew", reason)

    def test_auto_parameters_come_from_geometry(self):
        state = self._state(median_edge_mm=0.42)
        sug, note = ai.sanitize_action(
            ai.AISuggestion("remesh", "Remesh (isotropic)"), state
        )
        self.assertEqual(sug.params["target_mm"], 0.42)
        self.assertIn("edge 0.42 mm", sug.label)
        self.assertIsNone(note)
        open_state = self._state(
            boundary_edges=12, watertight=False, print_ready=False
        )
        sug, _ = ai.sanitize_action(
            ai.AISuggestion("make_wall_all", ai.ACTIONS["make_wall_all"]),
            open_state,
        )
        self.assertEqual(sug.params["thickness"], 0.8)
        sug, _ = ai.sanitize_action(
            ai.AISuggestion(
                "plane_cut",
                ai.ACTIONS["plane_cut"],
                {"axis": "x", "keep": "below"},
            ),
            state,
        )
        self.assertEqual(sug.params["at"], 0.0)

    def test_trim_cap_follows_median_edge(self):
        state = self._state(
            median_edge_mm=0.3, boundary_edges=12, watertight=False, print_ready=False
        )
        sug, note = ai.sanitize_action(
            ai.AISuggestion(
                "fill_holes", ai.ACTIONS["fill_holes"], {"trim_mm": 5.0}
            ),
            state,
        )
        self.assertEqual(sug.params["trim_mm"], 0.6)
        self.assertIn("0.6 mm", note)

    def test_state_text_includes_median_edge_and_safe_plan(self):
        state = self._state(
            [{"diameter": 5.0, "kind": "defect"}],
            median_edge_mm=0.42,
            watertight=False,
            print_ready=False,
            boundary_edges=10,
        )
        text = ai.build_state_text(state)
        self.assertIn("Median edge: 0.42 mm", text)
        self.assertIn("Deterministic safe plan", text)


if __name__ == "__main__":
    unittest.main()

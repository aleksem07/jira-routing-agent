import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from threading import Event
from unittest.mock import Mock, patch

from .__main__ import main
from .llm import LLMError, SyntheticAssignmentModel
from .local_web import PORT, create_app
from .test_stand import choose_candidate


class LocalWebTests(unittest.TestCase):
    def setUp(self):
        self.ask_model = Mock()
        self.distribution_model = Mock()
        self.app = create_app(self.ask_model, self.distribution_model, PORT)

    def request(self, path, body=b"{}", method="POST", **overrides):
        environ = {
            "REQUEST_METHOD": method,
            "PATH_INFO": path,
            "HTTP_HOST": f"127.0.0.1:{PORT}",
            "CONTENT_TYPE": "application/json",
            "CONTENT_LENGTH": str(len(body)),
            "wsgi.input": io.BytesIO(body),
            **overrides,
        }
        start = Mock()
        payload = b"".join(self.app(environ, start))
        status, headers = start.call_args.args
        self.assertIn(("Cache-Control", "no-store"), headers)
        return int(status[:3]), payload

    def test_only_local_json_posts_can_start_work(self):
        forbidden = [
            self.request("/api/ask", HTTP_HOST="example.test"),
            self.request("/api/distribute", HTTP_ORIGIN="http://example.test"),
            self.request("/api/distribute", CONTENT_TYPE="text/plain"),
            self.request("/api/distribute", method="GET"),
            self.request("/api/ask", b'{"question":" "}'),
        ]
        self.assertEqual([status for status, _ in forbidden], [403, 403, 415, 404, 400])
        self.ask_model.complete.assert_not_called()
        self.distribution_model.assert_not_called()

    def test_page_and_public_operations(self):
        status, page = self.request("/", method="GET")
        self.assertEqual(status, 200)
        self.assertIn(b"/api/ask", page)
        self.assertIn(b"/api/distribute", page)
        self.ask_model.complete.return_value = "OK"
        status, reply = self.request("/api/ask", b'{"question":"Reply OK"}')
        self.assertEqual((status, json.loads(reply)), (200, {"answer": "OK"}))
        self.assertEqual(self.ask_model.complete.call_args.args[0], [{"role": "user", "content": "Reply OK"}])
        with patch("jira_agent.local_web.distribute_synthetic", return_value={"model": "test", "total": 30}) as run:
            status, reply = self.request("/api/distribute")
        self.assertEqual((status, json.loads(reply)), (200, {"total": 30}))
        dataset, model = run.call_args.args
        self.assertEqual(len(dataset["issues"]), 30)
        self.assertIs(model, self.distribution_model.return_value)

    def test_partial_report_matches_cli_and_keeps_reason(self):
        model = Mock(spec=SyntheticAssignmentModel)
        model.model = "fixture"

        def choose(label, candidates, **options):
            choice = choose_candidate(candidates)
            return choice if choice["decision"] == "assign" else None

        def recommend(description, reason):
            if reason == "history_incomplete":
                raise LLMError("llm_invalid_response")
            return "Проверьте исходные данные."

        model.choose.side_effect = choose
        model.recommend_manual_review.side_effect = recommend
        self.distribution_model.return_value = model
        output = io.StringIO()
        with patch.object(SyntheticAssignmentModel, "from_environment", return_value=model), redirect_stdout(output):
            self.assertEqual(main(["--env-file", "synthetic", "--json"]), 1)
        expected = json.loads(output.getvalue())
        expected.pop("model")
        status, reply = self.request("/api/distribute")
        self.assertEqual((status, json.loads(reply)), (200, expected))
        cases = {case["key"]: case for case in expected["cases"]}
        self.assertEqual((expected["total"], expected["errors"]), (30, 1))
        self.assertEqual(cases["DEMO-001"]["assignee"], "anna")
        case = cases["DEMO-002"]
        self.assertEqual((case["reason"], case["review_error"], case["attempts"], case["effects"]),
                         ("history_incomplete", "llm_invalid_response", 0, []))

    def test_busy_slot_released_after_model_error(self):
        entered, release = Event(), Event()

        def fail(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(5))
            raise LLMError("llm_unavailable", 401) from ValueError("synthetic raw provider body")

        self.ask_model.complete.side_effect = fail
        body = b'{"question":"Reply OK"}'
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(self.request, "/api/ask", body)
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(self.request("/api/distribute")[0], 409)
            finally:
                release.set()
            status, response = first.result(timeout=5)
        self.assertEqual((status, json.loads(response)["error"]), (502, "llm_unavailable"))
        self.assertNotIn(b"synthetic raw", response)
        self.ask_model.complete.side_effect = None
        self.ask_model.complete.return_value = "OK"
        self.assertEqual(self.request("/api/ask", body)[0], 200)

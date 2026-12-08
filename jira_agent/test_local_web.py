import hashlib
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from .llm import LLMError
from .local_web import PAGE, PORT, create_app
from .stand_security import Admission, Busy, Credentials
from .test_stand import choose_candidate


def identities():
    names = ("reader", "first", "second")
    return Credentials([dict(subject=name, role="reader" if name == "reader" else "operator",
                             sha256=hashlib.sha256((name * 8).encode()).hexdigest()) for name in names])


class LocalWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ask = Mock()
        self.ask.complete.return_value = "OK"
        self.model = Mock()
        self.model.model = "fixture"
        self.model.choose.side_effect = lambda label, candidates, **opts: choose_candidate(candidates)
        self.model.recommend_manual_review.return_value = "private model text"
        self.factory = Mock(return_value=self.model)
        self.app = create_app(self.ask, self.factory, PORT, identities(), self.temp.name)

    def request(self, lane, name=None, **options):
        body = json.dumps({"question": "test"} if lane == "ask" else {}).encode()
        env = dict(PATH_INFO="/api/" + lane, REQUEST_METHOD="POST", HTTP_HOST=f"127.0.0.1:{PORT}",
                   CONTENT_LENGTH=str(len(body)), CONTENT_TYPE="application/json")
        if name:
            env["HTTP_AUTHORIZATION"] = "Bearer " + name * 8
        start = Mock()
        data = b"".join(self.app({**env, "wsgi.input": io.BytesIO(body), **options}, start))
        status, headers = start.call_args.args
        return int(status[:3]), dict(headers), json.loads(data)

    def test_denials_precede_work(self):
        with patch("jira_agent.local_web.load_data") as load:
            for lane in ("ask", "distribute"):
                for name in (None, "invalid"):
                    code, headers, _ = self.request(lane, name)
                    self.assertEqual((code, headers["WWW-Authenticate"]), (401, "Bearer"))
            self.assertEqual(self.request("distribute", "reader")[0], 403)
            self.assertEqual(self.request("distribute", "first", HTTP_ORIGIN="https://elsewhere.test")[0], 403)
            self.ask.complete.assert_not_called()
            self.factory.assert_not_called()
            load.assert_not_called()
            self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_answer_with_markup_stays_json_and_page_uses_a_text_sink(self):
        self.ask.complete.return_value = "<strong>учебный текст</strong>"
        code, headers, reply = self.request("ask", "reader")
        self.assertEqual((code, reply["answer"]), (200, self.ask.complete.return_value))
        self.assertIn("application/json", headers["Content-Type"])
        self.assertIn(b"result.textContent = response.ok", PAGE)
        self.assertNotIn(b"innerHTML", PAGE)

    def test_private_events_and_public_projection(self):
        for subject in ("first", "second"):
            status, _, reply = self.request("distribute", subject)
            self.assertEqual((status, reply["assigned"], reply["manual"], reply["errors"]), (200, 7, 23, 0))
            self.assertEqual(set(reply), {"run_id", "cases", "total", "mode", "assigned", "manual", "errors"})
            for case in reply["cases"]:
                self.assertEqual(set(case), {"key", "status", "reason", "hint"})
                if case["key"] in ("DEMO-005", "DEMO-029"):
                    self.assertEqual(case["reason"], "tie")
                    self.assertIn("вручную", case["hint"])
            self.assertNotIn("private model text", str(reply))
            events = [json.loads(row) for row in (Path(self.temp.name) / (reply["run_id"] + ".jsonl")).read_text().splitlines()]
            self.assertEqual({row["initiator"] for row in events}, {subject})
            self.assertEqual({row["executor"] for row in events}, {"simulator"})
            decisions = [row for row in events if row["event"] == "decision"]
            self.assertEqual(len({row["decision_id"] for row in decisions}), 30)
            self.assertEqual(sum(row["effects"] for row in decisions), 7)
            self.assertTrue(all(row["operation_id"] for row in decisions if row["effects"]))

    def test_chat_available_during_burst_and_failure(self):
        entered, release = Event(), Event()

        def fail(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(5))
            raise LLMError("llm_unavailable")

        with patch("jira_agent.local_web.distribute_synthetic", side_effect=fail), ThreadPoolExecutor(10) as pool:
            first = pool.submit(self.request, "distribute", "first")
            try:
                self.assertTrue(entered.wait(5))
                others = list(pool.map(lambda _: self.request("distribute", "first"), range(9)))
                self.assertTrue(all(code == 429 and int(headers["Retry-After"]) > 0 for code, headers, _ in others))
                self.assertEqual(self.request("ask", "reader")[0], 200)
            finally:
                release.set()
            self.assertEqual(first.result()[0], 502)
        self.assertEqual(self.request("distribute", "second")[0], 200)

    def test_reserved_budget_window(self):
        now = [0]
        gate = Admission(lambda: now[0])
        for _ in range(16):
            gate.before_send("distribute", 30)
        with self.assertRaises(LLMError):
            gate.before_send("distribute", 30)
        for _ in range(4):
            gate.before_send("ask", 30)
        with self.assertRaises(Busy):
            gate.before_send("ask", 30)
        with gate.enter("distribute", "first"):
            pass
        now[0] = 60
        with gate.enter("distribute", "first"):
            self.assertEqual(gate.before_send("distribute", 90), 30)

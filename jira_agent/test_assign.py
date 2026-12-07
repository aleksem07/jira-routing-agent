"""Assignment integration tests with local Jira reads and simulated MCP writes."""

import argparse
import hashlib
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, contextmanager, redirect_stdout
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from .assign import AssignmentWorker, MAX_PENDING_PER_PASS
from .jira_read import Budget, DeadlineExceeded, JiraReader, timestamp
from .llm import AssignmentModel, LLMError, SyntheticAssignmentModel
from .pilot import Settings, Snapshot, Pilot
from .test_pilot import Wire, snapshot, issue, user, KEY, FIELD, OPERATOR, ORIGIN, READER


DUTY = "test-duty-token"


class AssignmentWire(Wire):
    actor = "operator"
    max_timeout = SyntheticAssignmentModel.max_timeout

    def __init__(self, data):
        super().__init__(data)
        self.actors[DUTY] = user("duty", "operators")
        self.writes = []
        self.assignment_calls = []
        self.assign_allowed = True
        self.visible = True
        self.dispatch_error = None
        self.result_error = None

    def respond(self, method, uri, headers):
        assert method == "GET"
        url = urlsplit(uri)
        if url.path == "/jira/rest/api/2/search":
            token = headers["Authorization"].removeprefix("Bearer ")
            assert token == OPERATOR
            params = parse_qs(url.query)
            self.calls.append((method, url.path, token, params))
            jql = params["jql"][0]
            visible = {key for key in self.issues if (token, "issue/" + key) not in self.denied}
            if " AND key in (" in jql:
                requested = jql.split(" AND key in (")[1].removesuffix(")").split(",")
                return 200, {"issues": [{"key": key} for key in requested if key in visible]}
            after = jql.partition(' AND key > "')[2].partition('"')[0]
            lower = int(after.split("-")[1]) if after else 0
            keys = sorted(visible, key=lambda key: int(key.split("-")[1]))
            rows = [{"key": key} for key in keys if int(key.split("-")[1]) > lower
                    and self.issues[key]["fields"]["status"]["id"] == "1"
                    and self.issues[key]["fields"]["assignee"] is None]
            return 200, {"issues": rows[:int(params["maxResults"][0])]}
        status, payload = super().respond(method, uri, headers)
        if status == 200 and url.path.endswith("/mypermissions") and headers["Authorization"] == "Bearer " + OPERATOR:
            payload["permissions"]["ASSIGN_ISSUES"]["havePermission"] = self.assign_allowed
        return status, payload

    def assign(self, key, login, budget, *, on_dispatch):
        budget.take()
        budget.check()
        if self.dispatch_error is not None:
            raise self.dispatch_error
        on_dispatch()
        self.assignment_calls.append((key, login))
        if self.visible:
            self.issues[key]["fields"]["assignee"] = {"key": self.users[login]["key"]}
            self.writes.append((key, login))
        if self.result_error is not None:
            raise self.result_error


@contextmanager
def scenario(model, *, two_types=False, deadline=10, works_per_candidate=1, completions=None):
    if completions is None:
        completions = [("anna", day) for day in range(2, 2 + works_per_candidate)]
        completions.extend(("ilya", day) for day in range(3, 3 + works_per_candidate))
    data = snapshot(completions)
    data.update(through="2026-12-05T12:15:00Z", published_at="2026-12-05T12:30:00Z")
    if two_types:
        for record in data["records"][works_per_candidate:]:
            record["completion"]["label"] = ["grant", "vpn"]
    wire = AssignmentWire(data)
    if two_types:
        wire.issues["DEMO-2"] = issue("DEMO-2", "2")
        wire.issues["DEMO-2"]["fields"]["description"] = "Предоставить доступ к VPN"
    with tempfile.TemporaryDirectory() as name, closing(sqlite3.connect(":memory:")) as db:
        mode = Path(name) / "mode"
        mode.write_text("auto")
        file = Path(name) / "history"
        raw = json.dumps(data).encode()
        file.write_bytes(raw)
        settings = Settings(ORIGIN, "DEMO", "10002", "1", "6", FIELD, "reader", READER,
                            "engineers", "reviewers", "operators", mode, file, hashlib.sha256(raw).hexdigest(),
                            deadline=deadline)
        reader = JiraReader(ORIGIN, FIELD)
        reader.connection = lambda timeout: wire.connection(reader.host, reader.port, timeout)
        pilot = Pilot(settings, Snapshot.load(settings), reader, clock=lambda: timestamp("2026-12-05T13:00:00Z"))
        yield AssignmentWorker(pilot, model, OPERATOR, db, mcp=wire), wire


def decision(candidate=1):
    return json.dumps({"decision": "assign", "candidate": f"C{candidate}", "sources": [f"S{candidate}"]})


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.model = AssignmentModel("http://127.0.0.1:8000/v1", "test")
        mock = patch.object(self.model, "complete", return_value=decision())
        self.addCleanup(mock.stop)
        self.reply = mock.start()

    def test_pass_and_rolling_model_limit_preserve_cursor_after_restart(self):
        with scenario(self.model) as (worker, wire):
            self.reply.side_effect = [LLMError("llm_unavailable")] + ['{"decision":"manual"}'] * 20
            for number in range(101, 121):
                key = f"DEMO-{number}"
                wire.issues[key] = issue(key, str(number))
            with patch("jira_agent.llm_limit.time", return_value=1000):
                initial = worker.once()
            self.assertEqual(len(initial), 20)
            self.assertEqual(initial[0]["reason"], "llm_unavailable")
            self.assertEqual(initial[-1]["issue"], "DEMO-119")
            self.assertEqual(self.reply.call_count, 20)

            path = worker.settings.mode_file.parent / "operations.sqlite"
            with closing(sqlite3.connect(path)) as stored:
                worker.db.backup(stored)
            with closing(sqlite3.connect(path)) as stored:
                restarted = AssignmentWorker(worker.pilot, self.model, OPERATOR, stored, mcp=wire)
                with patch("jira_agent.llm_limit.time", return_value=1059.5):
                    deferred, = restarted.once()
                self.assertEqual(deferred, {"status": "deferred", "reason": "llm_rate_limit",
                                            "retry_after_seconds": 1, "issue": "DEMO-120"})
                self.assertEqual(self.reply.call_count, 20)
                self.assertEqual(stored.execute("SELECT last_key FROM cursors").fetchone(), ("DEMO-119",))
                self.assertIsNone(stored.execute("SELECT 1 FROM manual_reviews WHERE issue='DEMO-120'").fetchone())
            with closing(sqlite3.connect(path)) as stored:
                restarted = AssignmentWorker(worker.pilot, self.model, OPERATOR, stored, mcp=wire)
                wire.calls.clear()
                with patch("jira_agent.llm_limit.time", return_value=1059.75):
                    self.assertEqual(restarted.once(), [deferred])
                self.assertEqual([(role, path) for _, path, role, _ in wire.calls],
                                 [(OPERATOR, "/jira/rest/api/2/search")])
                self.assertEqual(self.reply.call_count, 20)
                self.assertEqual(stored.execute("SELECT last_key FROM cursors").fetchone(), ("DEMO-119",))
                with patch("jira_agent.llm_limit.time", return_value=1060):
                    resumed, = restarted.once()
                self.assertEqual((resumed["status"], resumed["issue"]), ("manual", "DEMO-120"))
                self.assertEqual(self.reply.call_count, 21)
                self.assertEqual(wire.assignment_calls, [])

    def test_choice_controls_written_assignee(self):
        for number, who in [(1, "anna"), (2, "ilya")]:
            with self.subTest(who=who), scenario(self.model) as (worker, wire):
                self.reply.return_value = decision(number)
                result, = worker.once()
                self.assertEqual((result["status"], wire.writes), ("assigned", [(KEY, who)]))
                self.assertEqual(wire.issues[KEY]["fields"]["assignee"]["key"], who)
                system, request = self.reply.call_args.args[0]
                self.assertEqual((system["role"], request["role"]), ("system", "user"))
                self.assertIn("Все переданные работы уже проверены", system["content"])
                self.assertIn("Одна подтверждённая работа достаточна", system["content"])
                self.assertEqual(self.reply.call_args.kwargs["max_tokens"], 4096)
                payload = json.loads(request["content"])
                self.assertEqual(set(payload), {"label", "candidates"})
                self.assertNotIn(who, json.dumps(payload))
                self.assertEqual(set(payload["candidates"]), {"C1", "C2"})
                self.assertEqual(payload["label"], ["revoke", "vpn"])
                self.assertEqual(set(payload["candidates"]["C1"][0]), {"id", "completed_at"})
                self.assertNotIn("DEMO", json.dumps(payload))

    def test_choice_with_experience_only_in_another_class_does_not_send_assignment(self):
        with scenario(self.model, two_types=True) as (worker, wire):
            del wire.issues["DEMO-2"]
            self.reply.return_value = decision(2)
            result, = worker.once()

            self.assertEqual((result["status"], result.get("reason")), ("manual", "llm_invalid_response"))
            self.reply.assert_called_once()
            payload = json.loads(self.reply.call_args.args[0][1]["content"])
            self.assertEqual(set(payload["candidates"]), {"C1"})
            self.assertEqual(payload["label"], ["revoke", "vpn"])
            self.assertEqual(wire.assignment_calls, [])
            self.assertEqual(wire.writes, [])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])

    def test_no_experience_in_issue_class_skips_model_and_assignment(self):
        with scenario(self.model) as (worker, wire):
            fields = wire.issues[KEY]["fields"]
            fields["description"] = "Предоставить доступ к VPN"
            result, = worker.once()

            self.assertEqual((result["status"], result.get("reason")), ("manual", "no_confirmed_experience"))
            self.reply.assert_not_called()
            self.assertEqual(wire.assignment_calls, [])
            self.assertEqual(wire.writes, [])
            self.assertIsNone(fields["assignee"])

    def test_unavailable_invalid_or_manual_cannot_assign(self):
        for reply in ['{"decision":"manual"}', '{}', decision(9),
                      '{"decision":"assign","candidate":"C1","sources":["S2"]}', None]:
            with self.subTest(reply=reply), scenario(self.model) as (worker, wire):
                self.reply.return_value = reply
                self.reply.side_effect = LLMError("llm_unavailable") if reply is None else None
                result, = worker.once()
                self.assertEqual((result["status"], wire.writes), ("manual", []))
                self.assertEqual(wire.assignment_calls, [])

    def test_unclear_class_skips_model_and_assignment(self):
        with scenario(self.model) as (worker, wire):
            wire.issues[KEY]["fields"]["description"] = "Проверить VPN"
            self.assertEqual(worker.process(KEY), {"status": "manual", "reason": "unclear_request"})
            self.reply.assert_not_called()
            self.assertEqual(wire.assignment_calls, [])

    def test_truncated_hermes_reply_is_journaled_without_an_mcp_call(self):
        model = AssignmentModel("http://127.0.0.1:8000/v1", "fixture")
        with patch.object(model, "connection_type") as transport, scenario(model) as (worker, wire):
            connection = transport.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = json.dumps({
                "choices": [{"finish_reason": "length", "message": {"content": decision()}}],
            }).encode()
            result, = worker.once()
            self.assertEqual((result["status"], result["reason"]), ("manual", "llm_output_truncated"))
            self.assertEqual(worker.db.execute("SELECT issue, reason FROM manual_reviews").fetchall(),
                             [(KEY, "llm_output_truncated")])
            self.assertEqual(wire.assignment_calls, [])
            connection.request.assert_called_once()

    def test_snapshot_coverage_stops_before_model_and_write(self):
        for created in ("2026-12-01T00:00:00Z", "2026-12-05T12:15:01Z"):
            with self.subTest(created=created), scenario(self.model) as (worker, wire):
                wire.issues[KEY]["fields"].update(created=created, updated="2026-12-05T12:16:00Z")
                self.assertEqual(worker.process(KEY), {"status": "manual", "reason": "history_incomplete"})
                self.assertEqual(wire.assignment_calls, [])
        self.reply.assert_not_called()
        with scenario(self.model) as (worker, wire):
            wire.issues[KEY]["fields"].update(created="2026-12-05T12:15:00Z", updated="2026-12-05T12:16:00Z")
            self.assertEqual(worker.process(KEY)["status"], "assigned")
            self.assertEqual(wire.writes, [(KEY, "anna")])

    def test_pagination_passes_manual_cases(self):
        with scenario(self.model) as (worker, wire):
            for number in range(20, 46):
                key = f"DEMO-{number}"
                wire.issues[key] = issue(key, str(number))
            self.reply.return_value = '{"decision":"manual"}'
            with patch("jira_agent.llm_limit.time", return_value=1000):
                first = worker.once()
            with patch("jira_agent.llm_limit.time", return_value=1060):
                second = worker.once()
                self.assertEqual(worker.once(), [])
                self.assertEqual(worker.once()[0]["issue"], KEY)
            self.assertEqual((len(first), len(second)), (20, 7))
            self.assertEqual(second[-1]["issue"], "DEMO-45")
            self.assertEqual(wire.writes, [])

    def test_revocation_during_llm_call_stops_write(self):
        with scenario(self.model) as (worker, wire):
            def revoke(*args, **kwargs):
                wire.denied.add((OPERATOR, "issue/DEMO-11"))
                return decision()
            self.reply.side_effect = revoke
            result, = worker.once()
            self.assertEqual(result["status"], "manual")
            self.assertEqual(wire.assignment_calls, [])
            self.assertEqual(wire.writes, [])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])

    def test_budget_includes_mcp_write_and_readback(self):
        with scenario(self.model) as (worker, wire):
            self.assertEqual(worker.process(KEY)["status"], "assigned")
            reads = len(wire.calls)
            self.assertEqual(wire.assignment_calls, [(KEY, "anna")])
            self.assertEqual(wire.calls[-1][:3], ("GET", "/jira/rest/api/2/issue/" + KEY, OPERATOR))

        for limit in (1, reads):
            with self.subTest(limit=limit), scenario(self.model) as (worker, wire):
                worker.settings = replace(worker.settings, max_requests=limit)
                self.assertEqual(worker.process(KEY), {"status": "manual", "reason": "jira_budget_exhausted"})
                self.assertEqual(wire.assignment_calls, [])
                self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])
                self.assertIsNone(worker.db.execute("SELECT 1 FROM operations").fetchone())

    def test_preflight_leaves_model_quota_for_assignments_that_fit(self):
        completions = [(name, 3) for name in ("anna", "ilya", "vera", "pavel") for _ in range(2)]
        with scenario(self.model, completions=completions) as (worker, wire):
            wire.users.update({name: user(name, "engineers") for name, _ in completions})
            for limit in (64, 74):
                with self.subTest(limit=limit):
                    worker.settings = replace(worker.settings, max_requests=limit)
                    wire.calls.clear()
                    self.assertEqual(worker.process(KEY), {"status": "manual", "reason": "jira_budget_exhausted"})
                    self.assertEqual(len(wire.calls), 34)
                    self.assertEqual(worker.db.execute("SELECT COUNT(*) FROM assignment_model_calls").fetchone(), (0,))
                    self.reply.assert_not_called()
                    self.assertEqual(wire.assignment_calls, [])
            worker.settings = replace(worker.settings, max_requests=75)
            wire.calls.clear()
            self.assertEqual(worker.process(KEY)["status"], "assigned")
            self.reply.assert_called_once()
            self.assertEqual((len(wire.calls), wire.assignment_calls), (74, [(KEY, "anna")]))
            self.assertEqual(wire.calls[-1][3]["fields"], ["assignee"])

    def test_stalled_model_cannot_write_after_the_shared_deadline(self):
        gate = Event()
        with scenario(self.model) as (worker, wire):
            def slow_reply(*args, **kwargs):
                gate.wait(2)
                return decision()
            self.reply.side_effect = slow_reply
            try:
                with patch.object(worker, "budget", side_effect=lambda: Budget(monotonic() + 0.1, 64)):
                    result = worker.process(KEY)
                self.assertEqual(result, {"status": "manual", "reason": "jira_budget_exhausted"})
                self.reply.assert_called_once()
            finally:
                gate.set()
                if worker.selection.runner.thread is not None:
                    worker.selection.runner.thread.join(timeout=2)
            self.assertEqual(wire.assignment_calls, [])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])

    def test_auto_requires_loopback(self):
        with self.assertRaises(ValueError):
            AssignmentModel("https://gateway.example.test/v1", "test")
        for endpoint in ("http://127.0.0.1:8000/v1", "http://[::1]:8000/v1"):
            self.assertIsInstance(AssignmentModel(endpoint, "test"), AssignmentModel)

    def test_synthetic_run_accepts_https_gateway(self):
        with tempfile.TemporaryDirectory() as name:
            settings = Path(name) / "settings"
            settings.write_text("LLM_BASE_URL=https://gateway.example.test/v1\nLLM_MODEL=synthetic-model\n")
            output = io.StringIO()
            with patch.object(SyntheticAssignmentModel, "_complete", return_value=(decision(), None)) as completion, \
                    redirect_stdout(output):
                self.assertEqual(live(settings), 0)
            self.assertEqual(completion.call_count, 2)
            self.assertEqual(json.loads(output.getvalue())["observed"], {KEY: "anna", "DEMO-2": "ilya"})
            for label, call in zip((["revoke", "vpn"], ["grant", "vpn"]), completion.call_args_list):
                messages, = call.args
                payload = json.loads(messages[1]["content"])
                self.assertEqual(payload["label"], label)
                self.assertEqual([len(works) for works in payload["candidates"].values()], [3])
                self.assertEqual(call.kwargs["max_tokens"], SyntheticAssignmentModel.max_answer_tokens)

    def test_deadline_before_dispatch_allows_a_new_evaluation(self):
        with scenario(self.model) as (worker, wire):
            wire.dispatch_error = DeadlineExceeded()
            self.assertEqual(worker.process(KEY), {"status": "manual", "reason": "jira_budget_exhausted"})
            self.assertEqual(worker.db.execute("SELECT COUNT(*) FROM operations").fetchone(), (0,))
            self.assertEqual(wire.assignment_calls, [])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])
            wire.dispatch_error = None
            self.assertEqual(worker.process(KEY)["status"], "assigned")
            self.assertEqual(wire.writes, [(KEY, "anna")])

    def test_deadline_after_dispatch_requires_manual_review(self):
        with scenario(self.model) as (worker, wire):
            wire.result_error = DeadlineExceeded()
            first = worker.process(KEY)
            self.assertEqual((first["status"], first["reason"]), ("unknown", "jira_budget_exhausted"))
            self.assertEqual(worker.process(KEY), {
                "status": "unknown", "operation": first["operation"], "reason": "manual_review_required",
            })
            self.assertEqual(wire.assignment_calls, [(KEY, "anna")])
            self.assertEqual(wire.issues[KEY]["fields"]["assignee"], {"key": "anna"})

    def test_unresolved_older_operations_rotate_and_block_new_assignments(self):
        with scenario(self.model) as (worker, wire):
            # Older workers stored operations without an MCP actor.
            ops = [str(uuid4()) for _ in range(MAX_PENDING_PER_PASS + 1)]
            with worker.db:
                worker.db.executemany("INSERT INTO operations VALUES(?,?,?,?,?,'pending')", (
                    (worker.scope, f"DEMO-{index}", "1", "anna", op)
                    for index, op in enumerate(ops, 1)
                ))
            for index in range(2, len(ops) + 1):
                key = f"DEMO-{index}"
                wire.issues.setdefault(key, issue(key, str(index), status="6"))
            statements = []
            worker.db.set_trace_callback(statements.append)
            first = worker.once()
            worker.db.set_trace_callback(None)
            self.assertEqual(sum("INSERT OR REPLACE INTO receipt_cursors" in sql for sql in statements), 1)
            self.assertEqual(statements.count("COMMIT"), 2)
            self.assertEqual([result["operation"] for result in first], ops[:-1])
            self.assertTrue(all(result["reason"] == "manual_review_required" for result in first))
            restarted = AssignmentWorker(worker.pilot, self.model, OPERATOR, worker.db, mcp=wire)
            self.assertEqual([result["operation"] for result in restarted.once()], ops[-1:])
            self.assertEqual(worker.process(KEY)["operation"], ops[0])
            self.assertEqual(wire.assignment_calls, [])
            self.assertIsNone(worker.db.execute("SELECT 1 FROM mcp_assignments").fetchone())
            self.reply.assert_not_called()

    def test_disabled_or_restricted_sources_skip_model(self):
        with scenario(self.model) as (worker, wire):
            wire.denied.add((OPERATOR, "issue/DEMO-11"))
            result, = worker.once()
            self.assertEqual(result["status"], "manual")
            worker.settings.mode_file.write_text("shadow")
            self.assertEqual(worker.once(), [{"status": "off"}])
            self.assertEqual(wire.writes, [])
            self.reply.assert_not_called()


def live(env_file=None):
    model = SyntheticAssignmentModel.from_environment(env_file)
    with scenario(model, two_types=True, deadline=AssignmentWire.max_timeout, works_per_candidate=3) as (worker, wire):
        results = worker.once()
        expected = [(KEY, "anna"), ("DEMO-2", "ilya")]
        observed = {key: (wire.issues[key]["fields"]["assignee"] or {}).get("key") for key, _ in expected}
        passed = wire.writes == expected and observed == dict(expected) and all(
            row["status"] == "assigned" for row in results)
        print(json.dumps({"model": model.model, "jira": "synthetic", "results": results,
                          "observed": observed, "passed": passed}, ensure_ascii=False))
        return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live model with synthetic Jira")
    parser.add_argument("--env-file")
    args = parser.parse_args()
    try:
        result = live(args.env_file)
    except (OSError, ValueError, LLMError):
        parser.exit(2, "Live model check failed: verify model settings and gateway access\n")
    raise SystemExit(result)

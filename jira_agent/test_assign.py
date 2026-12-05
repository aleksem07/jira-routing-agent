"""Assignment integration tests with a local in-memory Jira REST transport."""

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

from .assign import (
    AssignmentWorker, MAX_RECEIPTS_PER_PASS, ResolutionError, main as assignment_main, resolve_unknown,
)
from .jira_read import Budget, JiraAccessDenied, JiraReader, timestamp
from .journal import issue_version
from .llm import AssignmentModel, LLMError
from .pilot import Settings, Snapshot, Pilot
from .test_pilot import Wire, snapshot, issue, user, KEY, FIELD, OPERATOR, ORIGIN, READER


DUTY = "test-duty-token"


class AssignmentWire(Wire):
    def __init__(self, data):
        super().__init__(data)
        self.receipts = {}
        self.actors[DUTY] = user("duty", "operators")
        self.writes = []
        self.assignment_calls = []
        self.status_calls = []
        self.after_commit_error = False
        self.before_commit_error = False
        self.before_assign = None
        self.before_connect = None
        self.before_reply = None
        self.before_resolve = None
        self.resolution_calls = []
        self.auto_enabled = True

    def connection_for_assignment(self, timeout):
        wire = self

        class Connection:
            def connect(self):
                if wire.before_connect:
                    wire.before_connect()

            def request(self, method, path, headers, body=None):
                if path.startswith("/jira/rest/api/2/search?"):
                    params = parse_qs(urlsplit(path).query)
                    jql = params["jql"][0]
                    after = jql.partition(' AND key > "')[2].partition('"')[0]
                    lower = int(after.split("-")[1]) if after else 0
                    keys = sorted(wire.issues, key=lambda k: int(k.split("-")[1]))
                    rows = [{"key": k} for k in keys if int(k.split("-")[1]) > lower
                            and wire.issues[k]["fields"]["status"]["id"] == "1"
                            and wire.issues[k]["fields"]["assignee"] is None]
                    rows = rows[:int(params["maxResults"][0])]
                    self.status, value = 200, {"issues": rows}
                elif path == "/jira/plugins/servlet/jira-routing/assignment":
                    assert method == "POST"
                    parameters = parse_qs(body)
                    fields = {k: v[0] for k, v in parameters.items()}
                    op = fields["operation"]
                    action = fields["action"]
                    if action == "resolve":
                        if headers["Authorization"] != "Bearer " + DUTY:
                            self.status, self.raw = 403, b"{}"
                            return
                        row = wire.issues[fields["issue"]]["fields"]
                        wire.resolution_calls.append(fields)
                        if wire.before_resolve:
                            wire.before_resolve(row)
                        if (wire.receipts.get(op, "unknown") == "unknown"
                                and fields["observed_version"] == issue_version(timestamp(row["updated"]))):
                            wire.receipts[op] = fields["outcome"]
                            status = fields["outcome"]
                        else:
                            status = "conflict"
                        self.status, self.raw = 200, json.dumps({"status": status}).encode()
                        return
                    assert headers["Authorization"] == "Bearer " + OPERATOR
                    if action == "status":
                        wire.status_calls.append(op)
                    if action == "assign":
                        wire.assignment_calls.append(fields["issue"])
                    if action == "assign" and op not in wire.receipts:
                        if wire.before_commit_error:
                            raise OSError("no receipt")
                        row = wire.issues[fields["issue"]]["fields"]
                        if wire.before_assign:
                            wire.before_assign(row)
                        if row["assignee"] or fields["version"] != str(int(timestamp(row["updated"]).timestamp()*1000)):
                            wire.receipts[op] = "conflict"
                        elif not wire.evidence_matches(parameters.get("evidence", []), fields, row):
                            wire.receipts[op] = "denied"
                        elif not wire.auto_enabled:
                            wire.receipts[op] = "auto_disabled"
                        else:
                            row["assignee"] = {"key": fields["candidate"]}
                            wire.writes.append((fields["issue"], fields["candidate"]))
                            wire.receipts[op] = "assigned"
                            if wire.after_commit_error:
                                raise OSError("reply lost")
                            if wire.before_reply:
                                wire.before_reply()
                    self.status, value = 200, {"status": wire.receipts.get(op, "unknown")}
                else:
                    self.status, value = wire.respond(method, path, headers)
                self.raw = json.dumps(value).encode()

            def getresponse(self):
                return self

            def read(self, size):
                return self.raw[:size]

            def close(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_):
                self.close()
        return Connection()

    def evidence_matches(self, proofs, command, target):
        if not proofs:
            return False
        for proof in proofs:
            key, issue_id, version, digest = proof.split(":")
            source = self.issues[key]
            fields = source["fields"]
            if ((OPERATOR, "issue/" + key) in self.denied or (READER, "issue/" + key) in self.denied
                    or fields["status"]["id"] != "6" or issue_id != source["id"]
                    or version != str(int(timestamp(fields["updated"]).timestamp() * 1000))
                    or not fields[FIELD] or digest != hashlib.sha256(fields[FIELD].encode()).hexdigest()):
                return False
            work = json.loads(fields[FIELD])
            if (work["worker"] != command["candidate"] or "_".join(work["label"]) != command["label"]
                    or not timestamp(work["completed_at"]) <= timestamp(work["confirmed_at"])
                    < timestamp(target["created"])):
                return False
        return True


@contextmanager
def scenario(model, *, two_types=False):
    data = snapshot((("anna", 2), ("ilya", 3)))
    data.update(through="2026-12-05T12:15:00Z", published_at="2026-12-05T12:30:00Z")
    if two_types:
        data["records"][1]["completion"]["label"] = ["grant", "vpn"]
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
                            "engineers", "reviewers", "operators", mode, file, hashlib.sha256(raw).hexdigest())
        reader = JiraReader(ORIGIN, FIELD)
        reader.connection = wire.connection_for_assignment
        pilot = Pilot(settings, Snapshot.load(settings), reader, clock=lambda: timestamp("2026-12-05T13:00:00Z"))
        yield AssignmentWorker(pilot, model, OPERATOR, db), wire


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
            with patch("jira_agent.assign.time", return_value=1000):
                initial = worker.once()
            self.assertEqual(len(initial), 20)
            self.assertEqual(initial[0]["reason"], "llm_unavailable")
            self.assertEqual(initial[-1]["issue"], "DEMO-119")
            self.assertEqual(self.reply.call_count, 20)

            path = worker.settings.mode_file.parent / "operations.sqlite"
            with closing(sqlite3.connect(path)) as stored:
                worker.db.backup(stored)
            with closing(sqlite3.connect(path)) as stored:
                restarted = AssignmentWorker(worker.pilot, self.model, OPERATOR, stored)
                with patch("jira_agent.assign.time", return_value=1059.5):
                    deferred, = restarted.once()
                self.assertEqual(deferred, {"status": "deferred", "reason": "llm_rate_limit",
                                            "retry_after_seconds": 1, "issue": "DEMO-120"})
                self.assertEqual(self.reply.call_count, 20)
                self.assertEqual(stored.execute("SELECT last_key FROM cursors").fetchone(), ("DEMO-119",))
                self.assertIsNone(stored.execute("SELECT 1 FROM manual_reviews WHERE issue='DEMO-120'").fetchone())
                with patch("jira_agent.assign.time", return_value=1060):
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
                payload = json.loads(self.reply.call_args.args[0][1]["content"])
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
            with patch.object(
                worker.reader, "assignment_operation", wraps=worker.reader.assignment_operation,
            ) as post:
                result, = worker.once()

            self.assertEqual((result["status"], result.get("reason")), ("manual", "llm_invalid_response"))
            self.reply.assert_called_once()
            payload = json.loads(self.reply.call_args.args[0][1]["content"])
            self.assertEqual(set(payload["candidates"]), {"C1"})
            self.assertEqual(payload["label"], ["revoke", "vpn"])
            post.assert_not_called()
            self.assertEqual(wire.writes, [])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])

    def test_no_experience_in_issue_class_skips_model_and_assignment(self):
        with scenario(self.model) as (worker, wire):
            fields = wire.issues[KEY]["fields"]
            fields["description"] = "Предоставить доступ к VPN"
            with patch.object(
                worker.reader, "assignment_operation", wraps=worker.reader.assignment_operation,
            ) as post:
                result, = worker.once()

            self.assertEqual((result["status"], result.get("reason")), ("manual", "no_confirmed_experience"))
            self.reply.assert_not_called()
            post.assert_not_called()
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

    def test_executor_declines_when_a_selected_source_changes_before_write(self):
        with scenario(self.model) as (worker, wire):
            source = wire.issues["DEMO-11"]["fields"]
            def change_source(_):
                source[FIELD] = json.dumps({**json.loads(source[FIELD]), "worker": "ilya"})
            wire.before_assign = change_source
            self.assertEqual(worker.process(KEY)["status"], "denied")
            self.assertEqual(wire.assignment_calls, [KEY])
            self.assertEqual(wire.writes, [])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])

    def test_human_wins_race(self):
        with scenario(self.model) as (worker, wire):
            wire.before_assign = lambda fields: fields.update(assignee={"key": "ilya"})
            result, = worker.once()
            self.assertEqual((result["status"], wire.writes), ("conflict", []))
            self.assertEqual(wire.issues[KEY]["fields"]["assignee"]["key"], "ilya")

    def test_pagination_passes_manual_cases(self):
        with scenario(self.model) as (worker, wire):
            for number in range(20, 46):
                key = f"DEMO-{number}"
                wire.issues[key] = issue(key, str(number))
            self.reply.return_value = '{"decision":"manual"}'
            with patch("jira_agent.assign.time", return_value=1000):
                first = worker.once()
            with patch("jira_agent.assign.time", return_value=1060):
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

    def test_revocation_at_executor_stops_write(self):
        with scenario(self.model) as (worker, wire):
            wire.before_assign = lambda _: wire.denied.add((OPERATOR, "issue/DEMO-11"))
            self.assertEqual(worker.process(KEY)["status"], "denied")
            self.assertEqual(wire.assignment_calls, [KEY])
            self.assertEqual(wire.writes, [])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])

    def test_jira_switch_blocks_a_post_with_current_evidence(self):
        with scenario(self.model) as (worker, wire):
            wire.before_assign = lambda _: setattr(wire, "auto_enabled", False)
            self.assertEqual(worker.process(KEY)["status"], "auto_disabled")
            self.assertEqual(wire.assignment_calls, [KEY])
            self.assertEqual(wire.writes, [])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])

    def test_single_request_budget_includes_both_reads_and_write_confirmation(self):
        for limit, status, calls, gets in [(1, "manual", [], 1), (31, "manual", [], 30),
                                            (32, "assigned", [KEY], 31)]:
            with self.subTest(limit=limit), scenario(self.model) as (worker, wire):
                worker.settings = replace(worker.settings, max_requests=limit)
                result = worker.process(KEY)
                self.assertEqual((result["status"], wire.assignment_calls), (status, calls))
                self.assertEqual(len(wire.calls), gets)
                if not calls:
                    self.assertEqual(result["reason"], "jira_budget_exhausted")
                    self.assertEqual(wire.writes, [])
                    self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])
                else:
                    self.assertEqual(wire.writes, [(KEY, "anna")])
                    self.assertEqual(wire.issues[KEY]["fields"]["assignee"], {"key": "anna"})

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

    def test_deadline_before_dispatch_allows_a_new_evaluation(self):
        gate = Event()
        with scenario(self.model) as (worker, wire):
            wire.before_connect = lambda: gate.wait(2)
            try:
                with patch.object(worker, "budget",
                                  side_effect=lambda: Budget(monotonic() + 0.3, 64, worker.jira_calls)):
                    result = worker.process(KEY)
                self.assertEqual(result, {"status": "manual", "reason": "jira_budget_exhausted"})
                self.assertEqual(worker.db.execute("SELECT COUNT(*) FROM operations").fetchone(), (0,))
            finally:
                gate.set()
                if worker.jira_calls.thread is not None:
                    worker.jira_calls.thread.join(timeout=2)
            self.assertEqual(wire.assignment_calls, [])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])
            self.assertEqual(worker.process(KEY)["status"], "assigned")
            self.assertEqual(wire.writes, [(KEY, "anna")])

    def test_deadline_after_dispatch_requires_the_original_receipt(self):
        gate = Event()
        with scenario(self.model) as (worker, wire):
            wire.before_reply = lambda: gate.wait(2)
            try:
                with patch.object(worker, "budget",
                                  side_effect=lambda: Budget(monotonic() + 0.3, 64, worker.jira_calls)):
                    first = worker.process(KEY)
                self.assertEqual((first["status"], first["reason"]), ("unknown", "jira_budget_exhausted"))
            finally:
                gate.set()
                if worker.jira_calls.thread is not None:
                    worker.jira_calls.thread.join(timeout=2)
            self.assertEqual(worker.process(KEY), {
                "status": "assigned", "operation": first["operation"], "candidate": "anna",
            })
            self.assertEqual(wire.status_calls, [first["operation"]])
            self.assertEqual(wire.assignment_calls, [KEY])
            self.assertEqual(wire.issues[KEY]["fields"]["assignee"], {"key": "anna"})

    def test_recover_lost_response(self):
        with scenario(self.model) as (worker, wire):
            wire.after_commit_error = True
            first, = worker.once()
            self.assertEqual(first["status"], "unknown")
            restarted = AssignmentWorker(worker.pilot, self.model, OPERATOR, worker.db)
            second, = restarted.once()
            self.assertEqual((second["status"], first["operation"]), ("assigned", second["operation"]))
            self.assertEqual(wire.writes, [(KEY, "anna")])
            self.assertEqual(wire.assignment_calls, [KEY])
            self.assertEqual(wire.status_calls, [first["operation"]])
            self.assertEqual(wire.issues[KEY]["fields"]["assignee"], {"key": "anna"})
            self.reply.assert_called_once()

    def test_operator_closes_operation_interrupted_before_send_and_prevents_replay(self):
        with scenario(self.model) as (worker, wire):
            op = self.pending(worker, wire)
            worker.settings.mode_file.write_text("off")
            result = resolve_unknown(worker.settings, worker.reader, worker.db, DUTY, op,
                                     "not_applied", "Назначение отсутствует в журнале Jira")

            self.assertEqual(result, {"status": "not_applied", "issue": KEY, "operation": op, "reviewed": True})
            saved = worker.db.execute("SELECT reviewer,outcome,reason,resolved_at FROM manual_resolutions").fetchone()
            self.assertEqual(saved[:3], ("duty", "not_applied", "Назначение отсутствует в журнале Jira"))
            self.assertIsNotNone(timestamp(saved[3]))
            with self.assertRaisesRegex(ResolutionError, "No pending operation"):
                resolve_unknown(worker.settings, worker.reader, worker.db, DUTY, op, "not_applied", "Повтор")
            self.assertEqual(len(wire.resolution_calls), 1)

            worker.settings.mode_file.write_text("auto")
            self.assertEqual(worker.process(KEY)["reason"], "previous_operation_not_applied")
            self.assertEqual(wire.assignment_calls, [])
            self.reply.assert_not_called()

    def test_manual_review_of_assignment_with_unknown_receipt_does_not_send_again(self):
        with scenario(self.model) as (worker, wire):
            wire.after_commit_error = True
            result = worker.process(KEY)
            self.assertEqual(result["status"], "unknown")
            op = result["operation"]
            wire.receipts[op] = "unknown"
            worker.settings.mode_file.write_text("off")
            reviewed = resolve_unknown(worker.settings, worker.reader, worker.db, DUTY, op,
                                       "assigned", "Назначение подтверждено журналом Jira")
            self.assertEqual(reviewed["status"], "assigned")
            self.assertEqual(wire.writes, [(KEY, "anna")])
            self.assertEqual(wire.assignment_calls, [KEY])
            self.reply.assert_called_once()

    def test_issue_changed_during_manual_review_preserves_pending_operation(self):
        with scenario(self.model) as (worker, wire):
            op = self.pending(worker, wire)
            worker.settings.mode_file.write_text("off")
            wire.before_resolve = lambda fields: fields.update(
                assignee={"key": "ilya"}, updated="2026-12-05T12:01:00Z")
            with self.assertRaisesRegex(ResolutionError, "Jira did not confirm"):
                resolve_unknown(worker.settings, worker.reader, worker.db, DUTY, op, "not_applied", "Сверено")

            self.assertEqual(worker.db.execute("SELECT state FROM operations").fetchone(), ("pending",))
            self.assertIsNone(worker.db.execute("SELECT reviewer FROM manual_resolutions").fetchone())
            self.assertEqual(wire.issues[KEY]["fields"]["assignee"]["key"], "ilya")
            self.assertEqual(wire.assignment_calls, [])

    def test_unknown_blocks_new_issue_version_until_the_owner_closes_it(self):
        with scenario(self.model) as (worker, wire):
            wire.before_commit_error = True
            first = worker.process(KEY)
            op = first["operation"]
            self.assertEqual((first["status"], first["reason"]), ("unknown", "receipt_unavailable"))
            wire.issues[KEY]["fields"]["updated"] = "2026-12-05T12:05:00Z"
            restarted = AssignmentWorker(worker.pilot, self.model, OPERATOR, worker.db)
            self.assertEqual(restarted.process(KEY), {"status": "unknown", "operation": op})
            worker.settings.mode_file.write_text("off")
            with self.assertRaises(JiraAccessDenied):
                resolve_unknown(worker.settings, worker.reader, worker.db, OPERATOR, op, "not_applied", "AUDIT-47")
            result = resolve_unknown(worker.settings, worker.reader, worker.db, DUTY, op, "not_applied", "AUDIT-47")
            self.assertEqual(result["status"], "not_applied")
            self.assertEqual(worker.db.execute("SELECT op,issue FROM decision_sources").fetchall(), [(op, "DEMO-11")])
            self.assertEqual(wire.assignment_calls, [KEY])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])

    def test_resolution_requires_paused_queue_and_operator_access(self):
        with scenario(self.model) as (worker, wire):
            op = self.pending(worker, wire)
            with self.assertRaisesRegex(ResolutionError, "Switch the queue to off"):
                resolve_unknown(worker.settings, worker.reader, worker.db, DUTY, op, "not_applied", "Сверено")
            worker.settings.mode_file.write_text("off")
            with self.assertRaises(JiraAccessDenied):
                resolve_unknown(worker.settings, worker.reader, worker.db, READER, op, "not_applied", "Сверено")
            self.assertEqual(wire.resolution_calls, [])
            self.assertEqual(worker.db.execute("SELECT state FROM operations").fetchone(), ("pending",))

    def test_manual_resolution_cli_uses_existing_journal_without_loading_snapshot_or_model(self):
        with scenario(self.model) as (worker, wire):
            op = self.pending(worker, wire)
            worker.settings.mode_file.write_text("off")
            state_path = worker.settings.mode_file.parent / "operations.sqlite"
            with closing(sqlite3.connect(state_path)) as stored:
                worker.db.backup(stored)
            output = io.StringIO()
            with patch.dict("os.environ", {"JIRA_ASSIGN_STATE_DB": str(state_path)}, clear=True), \
                    patch("jira_agent.assign.Settings.from_environment", return_value=worker.settings), \
                    patch("jira_agent.assign.JiraReader", return_value=worker.reader), \
                    patch("jira_agent.assign.sys.stdin.isatty", return_value=True), \
                    patch("jira_agent.assign.getpass", return_value=DUTY), \
                    patch("jira_agent.assign.Snapshot.load", side_effect=AssertionError("Snapshot loaded")), \
                    patch("jira_agent.assign.AssignmentModel.from_environment", side_effect=AssertionError("LLM loaded")), \
                    redirect_stdout(output):
                exit_code = assignment_main(["--resolve-operation", op, "--outcome", "not_applied", "--reason", "Сверено"])
            self.assertEqual(exit_code, 0)
            self.assertEqual(json.loads(output.getvalue())["operation"], op)
            self.assertEqual(wire.assignment_calls, [])
            with closing(sqlite3.connect(state_path)) as stored:
                self.assertEqual(stored.execute("SELECT state FROM operations").fetchone(), ("not_applied",))

    def pending(self, worker, wire):
        op = str(uuid4())
        version = issue_version(timestamp(wire.issues[KEY]["fields"]["updated"]))
        with worker.db:
            worker.db.execute("INSERT INTO operations VALUES(?,?,?,?,?, 'pending')", (worker.scope, KEY, version, "anna", op))
        return op

    def test_receipt_batch_rotates_without_duplicate_status_checks_from_search(self):
        with scenario(self.model) as (worker, wire):
            ops = [str(uuid4()) for _ in range(MAX_RECEIPTS_PER_PASS + 1)]
            for index, op in enumerate(ops, 1):
                with worker.db:
                    worker.db.execute("INSERT INTO operations VALUES(?,?,?,?,?,'pending')",
                                      (worker.scope, f"DEMO-{index}", "1", "anna", op))
            worker.once()
            self.assertEqual(wire.status_calls, ops[:-1])
            worker.once()
            self.assertEqual(wire.status_calls, ops)
            self.assertEqual(wire.assignment_calls, [])
            self.assertIsNone(wire.issues[KEY]["fields"]["assignee"])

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
    model = AssignmentModel.from_environment(env_file)
    with scenario(model, two_types=True) as (worker, wire):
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

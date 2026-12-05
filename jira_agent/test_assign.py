"""Assignment integration tests with a local in-memory Jira REST transport."""

import argparse
import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from .assign import AssignmentWorker
from .jira_read import JiraReader, timestamp
from .llm import AssignmentModel, LLMError
from .pilot import Settings, Snapshot, Pilot
from .test_pilot import Wire, snapshot, issue, KEY, FIELD, OPERATOR, ORIGIN, READER


class AssignmentWire(Wire):
    def __init__(self, data):
        super().__init__(data)
        self.receipts = {}
        self.writes = []
        self.assignment_calls = []
        self.after_commit_error = False
        self.before_assign = None

    def connection_for_assignment(self, timeout):
        wire = self

        class Connection:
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
                    assert method == "POST" and headers["Authorization"] == "Bearer " + OPERATOR
                    parameters = parse_qs(body)
                    fields = {k: v[0] for k, v in parameters.items()}
                    op = fields["operation"]
                    if fields["action"] == "assign" and op not in wire.receipts:
                        wire.assignment_calls.append(fields["issue"])
                        row = wire.issues[fields["issue"]]["fields"]
                        if wire.before_assign:
                            wire.before_assign(row)
                        if row["assignee"] or fields["version"] != str(int(timestamp(row["updated"]).timestamp()*1000)):
                            wire.receipts[op] = "conflict"
                        elif not wire.evidence_matches(parameters.get("evidence", [])):
                            wire.receipts[op] = "denied"
                        else:
                            row["assignee"] = {"key": fields["candidate"]}
                            wire.writes.append((fields["issue"], fields["candidate"]))
                            wire.receipts[op] = "assigned"
                            if wire.after_commit_error:
                                raise OSError("reply lost")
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

    def evidence_matches(self, proofs):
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

    def test_choice_controls_written_assignee(self):
        for number, who in [(1, "anna"), (2, "ilya")]:
            with self.subTest(who=who), scenario(self.model) as (worker, wire):
                self.reply.return_value = decision(number)
                result, = worker.once()
                self.assertEqual((result["status"], wire.writes), ("assigned", [(KEY, who)]))
                self.assertEqual(wire.issues[KEY]["fields"]["assignee"]["key"], who)
                payload = json.loads(self.reply.call_args.args[0][1]["content"])
                self.assertEqual(set(payload), {"description", "candidates"})
                self.assertNotIn(who, json.dumps(payload))
                self.assertEqual(set(payload["candidates"]), {"C1", "C2"})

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
            self.assertEqual([work["label"] for work in payload["candidates"]["C1"]], [["revoke", "vpn"]])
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
            first = worker.once()
            second = worker.once()
            self.assertEqual((len(first), len(second)), (25, 2))
            self.assertEqual(second[-1]["issue"], "DEMO-45")
            self.assertEqual(worker.once(), [])
            self.assertEqual(worker.once()[0]["issue"], KEY)
            self.assertEqual(wire.writes, [])

    def test_revocation_during_llm_call_stops_write(self):
        with scenario(self.model) as (worker, wire):
            def revoke(*args, **kwargs):
                wire.denied.add((OPERATOR, "issue/DEMO-11"))
                return decision()
            self.reply.side_effect = revoke
            result, = worker.once()
            self.assertEqual(result["status"], "manual")
            self.assertEqual(wire.writes, [])

    def test_recover_lost_response(self):
        with scenario(self.model) as (worker, wire):
            wire.after_commit_error = True
            first, = worker.once()
            self.assertEqual(first["status"], "unknown")
            restarted = AssignmentWorker(worker.pilot, self.model, OPERATOR, worker.db)
            second, = restarted.once()
            self.assertEqual((second["status"], first["operation"]), ("assigned", second["operation"]))
            self.assertEqual(wire.writes, [(KEY, "anna")])
            self.reply.assert_called_once()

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

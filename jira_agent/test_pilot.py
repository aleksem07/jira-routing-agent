import hashlib
import io
import json
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from .jira_read import WRITE_PERMISSIONS, timestamp
from .pilot import create_app, main


READER = "test-reader-token"
OPERATOR = "test-operator-token"
REVIEWER = "test-reviewer-token"
KEY = "DEMO-1"
FIELD = "customfield_10030"
ORIGIN = "https://jira.example.test/jira"
DESCRIPTION = "Отозвать VPN"


def completion(worker, day):
    return {"worker": worker, "completed_at": f"2026-12-0{day}T08:00:00Z",
            "confirmed_at": f"2026-12-0{day}T09:00:00Z", "label": ["revoke", "vpn"]}


def snapshot(completions=(("anna", 2), ("anna", 3), ("ilya", 4))):
    rows = [
        {"key": f"DEMO-{index}", "id": str(index), "updated": f"2026-12-0{day}T09:01:00Z",
         "completion": completion(worker, day)}
        for index, (worker, day) in enumerate(completions, 11)
    ]
    return {"schema": 1, "jira": ORIGIN, "project": "DEMO", "issue_type": "10002",
            "completed_status": "6", "completion_field": FIELD, "complete": True,
            "from": "2026-12-01T00:00:00Z", "through": "2026-12-05T12:15:00Z",
            "published_at": "2026-12-05T12:30:00Z", "record_count": len(rows), "records": rows}


def user(key, *groups):
    return {"key": key, "name": key, "active": True,
            "groups": {"size": len(groups), "items": [{"name": group} for group in groups]}}


def issue(key, id, *, status="1", created="2026-12-05T12:00:00.000+0000",
          updated="2026-12-05T12:00:01.000+0000", marker=None):
    return {"key": key, "id": id, "fields": {"project": {"key": "DEMO"}, "issuetype": {"id": "10002"},
            "created": created, "updated": updated, "assignee": None, "status": {"id": status},
            "description": DESCRIPTION, FIELD: json.dumps(marker) if marker else None}}


class Wire:
    max_timeout = 3

    def __init__(self, data):
        self.actors = {READER: user("reader"), OPERATOR: user("operator", "operators"),
                       REVIEWER: user("reviewer", "reviewers")}
        self.issues = {KEY: issue(KEY, "1")}
        for row in data["records"]:
            self.issues[row["key"]] = issue(row["key"], row["id"], status="6", created=data["from"],
                                             updated=row["updated"], marker=row["completion"])
        self.users = {name: user(name, "engineers") for name in ("anna", "ilya")}
        self.denied = set()
        self.calls = []
        self.reads = Counter()
        self.write_permission = False
        self.alter = None

    def respond(self, method, uri, headers):
        url = urlsplit(uri)
        parameters = parse_qs(url.query)
        token = headers["Authorization"].removeprefix("Bearer ")
        self.calls.append((method, url.path, token, parameters))
        route = url.path.removeprefix("/jira/rest/api/2/")
        self.reads[token, route] += 1
        if self.alter is not None:
            self.alter(token, route)
        if token not in self.actors or (token, route) in self.denied:
            return 404, {}
        if route == "myself":
            return 200, self.actors[token]
        if route == "mypermissions":
            # Jira also returns legacy names with a canonical `key` in the entry.
            return 200, {"permissions": {
                name.removesuffix("S") if name == "EDIT_ISSUES" else name:
                    {"key": name, "havePermission": self.write_permission and name == "EDIT_ISSUES"}
                for name in WRITE_PERMISSIONS
            }}
        if route.startswith("issue/"):
            record = deepcopy(self.issues[route.removeprefix("issue/")])
            allowed = set(parameters["fields"][0].split(","))
            record["fields"] = {key: value for key, value in record["fields"].items() if key in allowed}
            return 200, record
        if route == "user":
            return 200, self.users[parameters["key"][0]]
        if route in {"user/assignable/search", "user/viewissue/search"}:
            return 200, [self.users[parameters["username"][0]]]
        raise AssertionError(f"Unexpected Jira route {route}")

    def connection(self, host, port, timeout):
        if (host, port) != ("jira.example.test", None) or not 0 < timeout <= self.max_timeout:
            raise AssertionError("Unexpected TLS destination or timeout")
        connection = self

        class FakeConnection:
            sock = None

            def request(self, method, path, *, headers):
                self.status, payload = connection.respond(method, path, headers)
                self.raw = json.dumps(payload).encode()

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

        return FakeConnection()


class PilotFixture(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.history_file = Path(directory.name) / "history.json"
        self.mode_file = Path(directory.name) / "mode"
        self.mode_file.write_text("operator\n", encoding="utf-8")
        self.env = {"JIRA_PILOT_" + name: value for name, value in {
            "BASE_URL": ORIGIN, "PROJECT": "DEMO", "ISSUE_TYPE": "10002", "OPEN_STATUS": "1",
            "COMPLETED_STATUS": "6", "COMPLETION_FIELD": FIELD, "READER_KEY": "reader",
            "READER_TOKEN": READER, "CANDIDATE_GROUP": "engineers", "REVIEWER_GROUP": "reviewers",
            "OPERATOR_GROUP": "operators", "MODE_FILE": str(self.mode_file),
            "SNAPSHOT_FILE": str(self.history_file),
        }.items()}
        self.data = snapshot()
        self.wire = Wire(self.data)
        connect = patch("jira_agent.jira_read.http.client.HTTPSConnection", side_effect=self.wire.connection)
        self.connect = connect.start()
        self.addCleanup(connect.stop)
        # Jira and LLM share the stdlib module object, so assert the LLM's entry
        # point is unused without replacing the Jira connection mock.
        blocked = patch("jira_agent.llm.LLMClassifier.confirm_measured", side_effect=AssertionError("Unexpected LLM"))
        self.llm = blocked.start()
        self.addCleanup(blocked.stop)
        self.save(self.data)

    def save(self, data):
        raw = json.dumps(data).encode()
        self.history_file.write_bytes(raw)
        self.env["JIRA_PILOT_SNAPSHOT_SHA256"] = hashlib.sha256(raw).hexdigest()

    def app(self):
        application = create_app(self.env)
        application.pilot.clock = lambda: timestamp("2026-12-05T13:00:00Z")
        self.addCleanup(application.close)
        return application

    def request(self, application, *, token=OPERATOR, key=KEY, method="GET", **extra):
        calls = []
        environ = {"REQUEST_METHOD": method, "PATH_INFO": f"/v1/recommendations/{key}",
                   "HTTP_AUTHORIZATION": "Bearer " + token, **extra}
        raw, = application(environ, lambda status, headers: calls.append((status, dict(headers))))
        status, headers = calls[0]
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertTrue(all(call[0] == "GET" for call in self.wire.calls))
        self.llm.assert_not_called()
        return status, json.loads(raw)


class PilotTests(PilotFixture):
    def test_operator_reads_ranked_evidence_and_logs_only_metadata(self):
        with self.assertLogs("jira_agent.pilot.audit", "INFO") as logs:
            status, result = self.request(self.app())
        self.assertEqual((status, result["candidate"], result["counts"]), ("200 OK", "anna", {"anna": 2, "ilya": 1}))
        self.assertEqual(result["candidate_login"], "anna")
        self.assertEqual(result["snapshot_version"], self.env["JIRA_PILOT_SNAPSHOT_SHA256"])
        self.assertEqual(result["links"]["DEMO-13"], ORIGIN + "/browse/DEMO-13")
        self.assertEqual(self.wire.issues[KEY]["fields"]["assignee"], None)
        proofs = [(token, parameters["fields"][0]) for _, route, token, parameters in self.wire.calls
                  if route.endswith("/DEMO-13")]
        self.assertEqual({token for token, _ in proofs}, {READER, OPERATOR})
        self.assertTrue(all("description" not in fields for _, fields in proofs))
        audit = json.loads(logs.records[0].getMessage())
        self.assertEqual(audit["trace_id"], result["trace_id"])
        self.assertEqual(set(audit), {"trace_id", "policy", "model", "snapshot", "mode", "reason", "duration_ms"})

    def test_revoked_losing_source_hides_the_entire_explanation(self):
        self.wire.denied.add((OPERATOR, "issue/DEMO-13"))
        _, result = self.request(self.app())
        self.assertEqual(result["reason"], "evidence_restricted")
        self.assertFalse({"candidate", "candidate_login", "counts", "label", "sources", "links"} & result.keys())

    def test_changed_completion_is_not_an_authoritative_match(self):
        self.wire.issues["DEMO-12"]["fields"][FIELD] = json.dumps(completion("ilya", 3))
        _, result = self.request(self.app())
        self.assertEqual(result["reason"], "evidence_restricted")
        self.assertNotIn("candidate", result)

    def test_changed_issue_is_rejected_even_when_label_would_be_unchanged(self):
        def edit(token, route):
            if token == OPERATOR and route == "issue/" + KEY and self.wire.reads[token, route] == 2:
                self.wire.issues[KEY]["fields"]["updated"] = "2026-12-05T12:30:00Z"

        self.wire.alter = edit
        _, result = self.request(self.app())
        self.assertEqual(result["reason"], "issue_changed")
        self.assertNotIn("candidate", result)

    def test_candidate_removal_during_evaluation_invalidates_the_result(self):
        def leave_group(token, route):
            if route == "user" and self.wire.reads[token, route] == 3:
                self.wire.users["anna"] = user("anna")

        self.wire.alter = leave_group
        _, result = self.request(self.app())
        self.assertEqual(result["reason"], "eligibility_changed")
        self.assertNotIn("candidate", result)
        _, fresh = self.request(self.app())
        self.assertEqual((fresh["candidate"], fresh["counts"]), ("ilya", {"ilya": 1}))

    def test_shadow_only_allows_reviewers_and_rejects_claimed_roles(self):
        self.mode_file.write_text("shadow\n", encoding="utf-8")
        app = self.app()
        status, result = self.request(app, HTTP_X_REMOTE_USER="reviewer")
        self.assertEqual((status, result["reason"]), ("401 Unauthorized", "viewer_unauthorized"))
        status, result = self.request(app, token=REVIEWER)
        self.assertEqual((status, result["mode"], result["candidate"]), ("200 OK", "shadow", "anna"))

    def test_revoked_request_permission_is_indistinguishable_from_missing_key(self):
        self.wire.denied.add((OPERATOR, "issue/" + KEY))
        status, result = self.request(self.app())
        self.assertEqual((status, result["reason"]), ("404 Not Found", "issue_unavailable"))
        self.assertTrue(all(call[2] == OPERATOR for call in self.wire.calls))

    def test_reader_with_write_rights_cannot_recommend(self):
        self.wire.write_permission = True
        _, result = self.request(self.app())
        self.assertEqual(result["reason"], "reader_permissions")
        self.assertFalse(any(FIELD in params.get("fields", [""])[0] for _, _, _, params in self.wire.calls))

    def test_incomplete_duplicate_or_modified_snapshot_fails_startup(self):
        for data in ({**self.data, "complete": False}, {**self.data, "record_count": 4},
                     {**self.data, "records": [self.data["records"][0]] * 3}):
            with self.subTest(data=data):
                self.save(data)
                with self.assertRaises(ValueError):
                    self.app()
        self.save(self.data)
        with self.history_file.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.app()
        self.assertEqual(self.wire.calls, [])

    def test_check_config_cli_uses_only_the_approved_local_snapshot(self):
        output = io.StringIO()
        with patch.dict("os.environ", self.env, clear=True), redirect_stdout(output), \
                patch("jira_agent.pilot.logging.basicConfig"):
            self.assertEqual(main(["--check-config"]), 0)
        self.assertIn(self.env["JIRA_PILOT_SNAPSHOT_SHA256"], output.getvalue())
        self.assertNotIn(READER, output.getvalue())
        self.assertEqual(self.wire.calls, [])

    def test_public_template_lists_only_required_jira_settings(self):
        template = Path(__file__).resolve().parents[1] / "env.example"
        self.assertFalse(template.is_symlink())
        assignments = [line.split("=", 1) for line in template.read_text(encoding="utf-8").splitlines()
                       if line.strip() and not line.lstrip().startswith("#")]
        self.assertCountEqual([name for name, _ in assignments], self.env)
        settings = dict(assignments)
        self.assertEqual(settings["JIRA_PILOT_READER_TOKEN"], "")
        self.assertEqual(settings["JIRA_PILOT_SNAPSHOT_SHA256"], "")

    def test_snapshot_covers_issues_created_before_or_at_through(self):
        app = self.app()
        fields = self.wire.issues[KEY]["fields"]
        fields["updated"] = "2026-12-05T12:16:00Z"
        for created in ("2026-12-05T12:14:59Z", self.data["through"]):
            with self.subTest(created=created):
                fields["created"] = created
                status, result = self.request(app)
                self.assertEqual((status, result["status"], result["candidate"]),
                                 ("200 OK", "recommended", "anna"))
                self.assertEqual(result["counts"], {"anna": 2, "ilya": 1})

    def test_fresh_snapshot_ends_before_issue_creation(self):
        fields = self.wire.issues[KEY]["fields"]
        fields.update(created="2026-12-05T12:15:01Z", updated="2026-12-05T12:16:00Z")
        app = self.app()
        for mode, token in (("operator", OPERATOR), ("shadow", REVIEWER)):
            with self.subTest(mode=mode):
                self.mode_file.write_text(mode + "\n", encoding="utf-8")
                self.wire.calls.clear()
                status, result = self.request(app, token=token)
                self.assertEqual((status, result["status"], result["reason"], result["mode"]),
                                 ("200 OK", "manual", "history_incomplete", mode))
                self.assertEqual(set(result), {"status", "reason", "trace_id", "mode"})
                self.assertEqual([(caller, route.removeprefix("/jira/rest/api/2/"))
                                  for _, route, caller, _ in self.wire.calls],
                                 [(token, "myself"), (token, "issue/" + KEY), (READER, "myself"),
                                  (READER, "mypermissions"), (READER, "issue/" + KEY)])
                self.assertIsNone(fields["assignee"])

    def test_stale_snapshot_and_late_record_do_not_create_a_vote(self):
        app = self.app()
        app.pilot.clock = lambda: timestamp("2026-12-07T13:00:00Z")
        _, result = self.request(app)
        self.assertEqual(result["reason"], "history_incomplete")
        self.data.update(through="2026-12-05T12:30:00Z", published_at="2026-12-05T12:45:00Z")
        row = self.data["records"][2]
        row["completion"]["confirmed_at"] = "2026-12-05T12:10:00Z"
        row["updated"] = "2026-12-05T12:11:00Z"
        self.save(self.data)
        _, result = self.request(self.app())
        self.assertEqual(result["counts"], {"anna": 2})
        self.assertFalse(any(call[1].endswith("/DEMO-13") for call in self.wire.calls))

    def test_off_out_of_scope_and_mutating_methods_make_no_jira_calls(self):
        app = self.app()
        status, _ = self.request(app, key="OTHER-1")
        self.assertEqual(status, "404 Not Found")
        status, _ = self.request(app, method="PUT")
        self.assertEqual(status, "405 Method Not Allowed")
        self.mode_file.unlink()
        status, result = self.request(app)
        self.assertEqual((status, result["reason"]), ("503 Service Unavailable", "pilot_disabled"))
        self.assertEqual(self.wire.calls, [])

    def test_request_budget_stops_additional_reads(self):
        self.env["JIRA_PILOT_MAX_REQUESTS"] = "4"
        status, result = self.request(self.app())
        self.assertEqual((status, result["reason"]), ("503 Service Unavailable", "jira_budget_exhausted"))
        self.assertEqual(len(self.wire.calls), 4)

    def test_default_budget_at_the_boundary_for_six_eligible_candidates(self):
        other_workers = ["ilya", "vera", "pavel", "daria", "roman"]
        for source_count, expected_http, expected_decision in (
            (10, "200 OK", "recommended"),
            (11, "503 Service Unavailable", "manual"),
        ):
            with self.subTest(source_count=source_count):
                workers = ["anna"] * (source_count - len(other_workers)) + other_workers
                data = snapshot([(worker, 3) for worker in workers])
                self.save(data)
                self.wire = Wire(data)
                self.wire.users = {worker: user(worker, "engineers") for worker in set(workers)}
                self.connect.side_effect = self.wire.connection
                self.connect.reset_mock()

                http, result = self.request(self.app())

                self.assertEqual((http, result["status"]), (expected_http, expected_decision))
                self.assertEqual(len(self.wire.calls), 64)
                self.assertEqual(self.connect.call_count, 3)
                self.assertIsNone(self.wire.issues[KEY]["fields"]["assignee"])
                if expected_decision == "recommended":
                    self.assertEqual(result["candidate"], "anna")
                    self.assertEqual(len(result["links"]), source_count)
                else:
                    self.assertEqual(result["reason"], "jira_budget_exhausted")
                    self.assertTrue({"candidate", "counts", "sources", "links"}.isdisjoint(result))

    def test_connections_are_isolated_by_identity_and_closed_by_each_worker(self):
        transports = []

        def connect(host, port, timeout):
            connection = Mock(wraps=self.wire.connection(host, port, timeout))
            connection.sock = Mock()
            transports.append(connection)
            return connection

        self.connect.side_effect = connect
        self.env["JIRA_PILOT_DEADLINE"] = "2"
        app = self.app()
        for expected in ("confirmed_experience", "evidence_restricted"):
            transports.clear()
            _, result = self.request(app)
            self.assertEqual(result["reason"], expected)
            self.assertEqual(len(transports), 3)
            for connection, token in zip(transports, (OPERATOR, OPERATOR, READER)):
                self.assertEqual({call.kwargs["headers"]["Authorization"] for call in connection.request.call_args_list},
                                 {"Bearer " + token})
                connection.close.assert_called_once_with()
                timeouts = [call.args[0] for call in connection.sock.settimeout.call_args_list]
                self.assertEqual(len(timeouts), connection.request.call_count - 1)
                self.assertEqual(timeouts, sorted(timeouts, reverse=True))
                self.assertTrue(all(0 < seconds <= 2 for seconds in timeouts))
            self.wire.denied.add((OPERATOR, "issue/DEMO-13"))

    def test_switch_blocks_output_from_a_request_already_in_progress(self):
        def disable(token, route):
            if token == OPERATOR and route == "issue/" + KEY and self.wire.reads[token, route] == 2:
                self.mode_file.unlink()

        self.wire.alter = disable
        status, result = self.request(self.app())
        self.assertEqual((status, result["reason"]), ("503 Service Unavailable", "pilot_disabled"))
        self.assertNotIn("candidate", result)

    def test_unverified_viewer_does_not_hold_a_recommendation_slot(self):
        self.env.update(JIRA_PILOT_MAX_AUTH_INFLIGHT="2", JIRA_PILOT_MAX_INFLIGHT="1")
        entered, release = Event(), Event()
        unverified = "unknown-test-token"

        def wait_for_jira(token, route):
            if (token, route) == (unverified, "myself"):
                entered.set()
                release.wait(5)

        self.wire.alter = wait_for_jira
        app = self.app()
        with ThreadPoolExecutor(max_workers=1) as clients:
            pending = clients.submit(self.request, app, token=unverified)
            try:
                self.assertTrue(entered.wait(2))
                status, result = self.request(app)
                self.assertEqual((status, result["status"]), ("200 OK", "recommended"))
                self.assertFalse(pending.done())
            finally:
                release.set()
            status, result = pending.result(timeout=2)

        self.assertEqual((status, result["reason"]), ("401 Unauthorized", "viewer_unauthorized"))
        self.assertEqual([path for _, path, token, _ in self.wire.calls if token == unverified],
                         ["/jira/rest/api/2/myself"])

    def test_timeout_keeps_the_authorization_slot_until_the_worker_exits(self):
        self.env.update(JIRA_PILOT_DEADLINE="1", JIRA_PILOT_MAX_AUTH_INFLIGHT="1")
        release = Event()
        self.addCleanup(release.set)
        self.wire.alter = lambda *_: release.wait(5)
        app = self.app()
        status, result = self.request(app)
        self.assertEqual((status, result["reason"]), ("503 Service Unavailable", "jira_budget_exhausted"))
        status, result = self.request(app)
        self.assertEqual((status, result["reason"]), ("503 Service Unavailable", "pilot_auth_busy"))
        self.assertEqual(len(self.wire.calls), 1)
        release.set()

    def test_timeout_keeps_the_recommendation_slot_until_the_worker_exits(self):
        self.env.update(JIRA_PILOT_DEADLINE="1", JIRA_PILOT_MAX_INFLIGHT="1")
        release = Event()
        self.addCleanup(release.set)

        def wait_for_jira(token, route):
            if (token, route) == (OPERATOR, "issue/" + KEY):
                release.wait(5)

        self.wire.alter = wait_for_jira
        app = self.app()
        started = monotonic()
        status, result = self.request(app)
        self.assertLess(monotonic() - started, 3)
        self.assertEqual((status, result["reason"]), ("503 Service Unavailable", "jira_budget_exhausted"))
        status, result = self.request(app)
        self.assertEqual((status, result["reason"]), ("503 Service Unavailable", "pilot_busy"))
        status, result = self.request(app, token=REVIEWER)
        self.assertEqual((status, result["reason"]), ("401 Unauthorized", "viewer_unauthorized"))
        release.set()

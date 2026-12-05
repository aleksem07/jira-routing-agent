"""Hermes routing checks using synthetic Jira accounts and MCP responses."""

import asyncio
import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from .assign import AssignmentWorker, ResolutionError, resolve_unknown
from .atlassian_mcp import AtlassianAssignment
from .hermes import QueueBusy, locked_database, register, review_mcp_operation
from .jira_read import JiraAccessDenied, JiraUnavailable
from .llm import AssignmentModel
from .test_assign import DUTY, decision, scenario
from .test_pilot import KEY, OPERATOR, READER


class HermesAssignmentTests(unittest.TestCase):
    def setUp(self):
        self.model = AssignmentModel("http://127.0.0.1:8000/v1", "test")
        patcher = patch.object(self.model, "complete", return_value=decision())
        self.reply = patcher.start()
        self.addCleanup(patcher.stop)

    def install_mcp(self, base, wire, *, allowed=True, lose_reply=False, visible=True):
        respond = wire.respond

        def permissions(method, uri, headers):
            status, payload = respond(method, uri, headers)
            if "mypermissions" in uri and headers["Authorization"] == "Bearer " + OPERATOR:
                payload["permissions"]["ASSIGN_ISSUES"]["havePermission"] = allowed
            return status, payload

        wire.respond = permissions
        calls = []

        def assign(key, login, budget, *, on_dispatch):
            on_dispatch()
            operations = base.db.execute("SELECT op, state FROM operations WHERE issue=?", (key,)).fetchall()
            self.assertEqual(len(operations), 1)
            operation, state = operations[0]
            self.assertEqual(state, "pending")
            self.assertEqual(base.db.execute("SELECT actor FROM mcp_assignments WHERE op=?", (operation,)).fetchone(),
                             ("operator",))
            self.assertTrue(base.db.execute("SELECT 1 FROM decision_sources WHERE op=?", (operation,)).fetchone())
            calls.append((key, login))
            if visible:
                wire.issues[key]["fields"]["assignee"] = {"key": login}
            if lose_reply:
                raise JiraUnavailable

        mcp = SimpleNamespace(actor="operator", assign=assign)
        return AssignmentWorker(base.pilot, self.model, OPERATOR, base.db, mcp=mcp), calls

    def test_pass_writes_once_with_verified_login_and_reads_back(self):
        with scenario(self.model) as (base, wire):
            worker, calls = self.install_mcp(base, wire)
            result, = worker.once()
            self.assertEqual((result["status"], calls), ("assigned", [(KEY, "anna")]))
            self.assertEqual(wire.assignment_calls, [])
            self.assertEqual(wire.calls[-1][:3], ("GET", "/jira/rest/api/2/issue/" + KEY, OPERATOR))

    def test_off_and_missing_assign_permission_do_not_dispatch(self):
        with scenario(self.model) as (base, wire):
            worker, calls = self.install_mcp(base, wire, allowed=False)
            result, = worker.once()
            self.assertEqual(result["reason"], "assign_permission")
            worker.settings.mode_file.write_text("off")
            self.assertEqual(worker.once(), [{"status": "off"}])
            self.assertEqual((calls, self.reply.call_count), ([], 0))

    def test_changed_evidence_aborts_before_mcp(self):
        with scenario(self.model) as (base, wire):
            worker, calls = self.install_mcp(base, wire)

            def choose(*_args, **_kwargs):
                source = next(record for record in base.pilot.snapshot.records if record.completion.worker == "anna")
                wire.denied.add((OPERATOR, "issue/" + source.key))
                return decision()

            self.reply.side_effect = choose
            self.assertEqual(worker.process(KEY)["status"], "manual")
            self.assertEqual(calls, [])

    def test_final_read_catches_assignment_after_evidence_checks(self):
        with scenario(self.model) as (base, wire):
            worker, calls = self.install_mcp(base, wire)

            def change_target(_token, route):
                if route == "issue/" + KEY and wire.reads[OPERATOR, route] == 3:
                    wire.issues[KEY]["fields"]["assignee"] = {"key": "dispatcher"}

            wire.alter = change_target
            self.assertEqual(worker.process(KEY)["reason"], "issue_changed")
            self.assertEqual(calls, [])
            self.assertFalse(base.db.execute("SELECT 1 FROM operations").fetchone())
            self.assertFalse(base.db.execute("SELECT 1 FROM mcp_assignments").fetchone())

    def test_lost_reply_blocks_both_backends_until_owner_records_review(self):
        with scenario(self.model) as (base, wire):
            worker, calls = self.install_mcp(base, wire, lose_reply=True)
            first = worker.process(KEY)
            self.assertEqual(first["status"], "unknown")
            wire.issues[KEY]["fields"]["updated"] = "2026-12-05T13:03:00Z"
            restart = AssignmentWorker(base.pilot, self.model, OPERATOR, base.db, mcp=worker.mcp)
            result = restart.process(KEY)
            self.assertEqual((result["status"], result["operation"]), ("unknown", first["operation"]))
            self.assertEqual(base.process(KEY)["operation"], first["operation"])
            self.assertEqual((calls, wire.status_calls, wire.assignment_calls), ([(KEY, "anna")], [], []))
            base.settings.mode_file.write_text("off")
            args = (base.settings, base.reader, base.db)
            with self.assertRaises(JiraAccessDenied):
                review_mcp_operation(*args, OPERATOR, "duty", first["operation"], "assigned", "AUDIT-1")
            with self.assertRaises(ResolutionError):
                resolve_unknown(*args, DUTY, first["operation"], "assigned", "AUDIT-1")
            with self.assertRaises(ResolutionError):
                review_mcp_operation(*args, DUTY, "duty", first["operation"], "not_applied", "AUDIT-1")
            reviewed = review_mcp_operation(*args, DUTY, "duty", first["operation"], "assigned", "AUDIT-1")
            self.assertEqual(reviewed["status"], "assigned")
            self.assertEqual(base.db.execute("SELECT reviewer,outcome,reason FROM manual_resolutions").fetchone(),
                             ("duty", "assigned", "AUDIT-1"))
            self.assertEqual(wire.resolution_calls, [])

    def test_success_response_without_observed_candidate_stays_unknown(self):
        with scenario(self.model) as (base, wire):
            worker, calls = self.install_mcp(base, wire, visible=False)
            self.assertEqual(worker.process(KEY)["reason"], "assignee_unconfirmed")
            self.assertEqual(worker.process(KEY)["status"], "unknown")
            self.assertEqual(calls, [(KEY, "anna")])

    @unittest.skipUnless(os.name == "posix", "Hermes journal lock uses POSIX flock")
    def test_parallel_pass_cannot_open_the_same_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "operations.sqlite3"
            with locked_database(path, create=True):
                with self.assertRaises(QueueBusy), locked_database(path, create=True):
                    self.fail("A concurrent command acquired the journal")
            with locked_database(path, create=False):
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_hermes_registers_local_commands_and_redacts_remote_errors(self):
        commands = {}
        context = SimpleNamespace(register_command=lambda name, *, handler, description: commands.update({name: handler}))
        register(context)
        self.assertEqual(set(commands), {"jira-route", "jira-route-resolve"})
        with patch("jira_agent.hermes.route_queue", new_callable=AsyncMock) as route:
            run = commands["jira-route"]
            asyncio.run(run("", platform="telegram"))
            asyncio.run(run("DEMO-1", platform="cli"))
            route.assert_not_called()
            route.side_effect = RuntimeError(READER)
            result = asyncio.run(run("", platform="cli"))
            self.assertIn("jira_assign_issue", result)
            self.assertNotIn(READER, result)


class AtlassianToolTests(unittest.TestCase):
    def test_calls_only_assignment_with_resolved_jira_login(self):
        session = SimpleNamespace(call_tool=AsyncMock(return_value=SimpleNamespace(
            isError=False, content=[SimpleNamespace(type="text", text=json.dumps({"issue": {"key": KEY}}))],
        )))
        adapter = AtlassianAssignment(session, "operator", None, lambda _: nullcontext())
        asyncio.run(adapter._assign(KEY, "anna", 1))
        session.call_tool.assert_awaited_once_with("jira_assign_issue", {
            "issue_key": KEY, "assignee": '{"name": "anna"}',
        })
        session.call_tool.return_value.isError = True
        with self.assertRaises(JiraUnavailable):
            asyncio.run(adapter._assign(KEY, "anna", 1))

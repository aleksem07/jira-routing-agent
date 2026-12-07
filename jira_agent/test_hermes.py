"""Hermes routing checks using synthetic Jira accounts and MCP responses."""

import asyncio
import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from .assign import AssignmentWorker
from .atlassian_mcp import AtlassianAssignment
from .hermes import QueueBusy, ResolutionError, locked_database, register, review_mcp_operation
from .jira_read import JiraAccessDenied, JiraUnavailable
from .chat_data import ChatData
from .llm import AssignmentModel
from .test_assign import DUTY, decision, scenario
from .test_pilot import KEY, OPERATOR, READER


class HermesAssignmentTests(unittest.TestCase):
    def setUp(self):
        self.model = AssignmentModel("http://127.0.0.1:8000/v1", "test")
        patcher = patch.object(self.model, "complete", return_value=decision())
        self.reply = patcher.start()
        self.addCleanup(patcher.stop)

    def test_pass_writes_once_with_verified_login_and_reads_back(self):
        with scenario(self.model) as (worker, wire):
            assign = wire.assign

            def check_journal(key, login, budget, *, on_dispatch):
                operation, state = worker.db.execute("SELECT op, state FROM operations WHERE issue=?", (key,)).fetchone()
                self.assertEqual(state, "pending")
                self.assertEqual(worker.db.execute("SELECT actor FROM mcp_assignments WHERE op=?", (operation,)).fetchone(),
                                 ("operator",))
                self.assertTrue(worker.db.execute("SELECT 1 FROM decision_sources WHERE op=?", (operation,)).fetchone())
                assign(key, login, budget, on_dispatch=on_dispatch)

            wire.users["anna"]["name"] = "anna.login"
            wire.users["anna.login"] = wire.users["anna"]
            with patch.object(wire, "assign", side_effect=check_journal):
                result, = worker.once()
            self.assertEqual((result["status"], wire.assignment_calls), ("assigned", [(KEY, "anna.login")]))
            self.assertTrue(all(call[0] == "GET" for call in wire.calls))
            self.assertEqual(wire.calls[-2][:3], ("GET", "/jira/rest/api/2/issue/" + KEY, OPERATOR))
            self.assertEqual(wire.calls[-2][3]["fields"], ["assignee"])
            self.assertEqual(wire.calls[-1][2], OPERATOR)

    def test_off_and_missing_assign_permission_do_not_dispatch(self):
        with scenario(self.model) as (worker, wire):
            wire.assign_allowed = False
            result, = worker.once()
            self.assertEqual(result["reason"], "assign_permission")
            worker.settings.mode_file.write_text("off")
            self.assertEqual(worker.once(), [{"status": "off"}])
            self.assertEqual((wire.assignment_calls, self.reply.call_count), ([], 0))

    def test_final_read_catches_assignment_after_evidence_checks(self):
        with scenario(self.model) as (worker, wire):
            def change_target(_token, route):
                if route == "issue/" + KEY and wire.reads[OPERATOR, route] == 3:
                    wire.issues[KEY]["fields"]["assignee"] = {"key": "dispatcher"}

            wire.alter = change_target
            self.assertEqual(worker.process(KEY)["reason"], "issue_changed")
            self.assertEqual(wire.assignment_calls, [])
            self.assertFalse(worker.db.execute("SELECT 1 FROM operations").fetchone())
            self.assertFalse(worker.db.execute("SELECT 1 FROM mcp_assignments").fetchone())

    def test_lost_reply_blocks_retry_until_owner_records_review(self):
        with scenario(self.model) as (worker, wire):
            wire.result_error = JiraUnavailable()
            first = worker.process(KEY)
            self.assertEqual(first["status"], "unknown")
            wire.issues[KEY]["fields"]["updated"] = "2026-12-05T13:03:00Z"
            restart = AssignmentWorker(worker.pilot, self.model, OPERATOR, worker.db, mcp=wire)
            result = restart.process(KEY)
            self.assertEqual((result["status"], result["operation"]), ("unknown", first["operation"]))
            self.assertEqual(wire.assignment_calls, [(KEY, "anna")])
            args = (worker.settings, worker.reader, worker.db)
            with self.assertRaises(ResolutionError):
                review_mcp_operation(*args, DUTY, "duty", first["operation"], "assigned", "AUDIT-1")
            worker.settings.mode_file.write_text("off")
            with self.assertRaises(JiraAccessDenied):
                review_mcp_operation(*args, OPERATOR, "duty", first["operation"], "assigned", "AUDIT-1")
            with self.assertRaises(ResolutionError):
                review_mcp_operation(*args, DUTY, "duty", first["operation"], "not_applied", "AUDIT-1")
            reviewed = review_mcp_operation(*args, DUTY, "duty", first["operation"], "assigned", "AUDIT-1")
            self.assertEqual(reviewed["status"], "assigned")
            self.assertEqual(worker.db.execute("SELECT reviewer,outcome,reason FROM manual_resolutions").fetchone(),
                             ("duty", "assigned", "AUDIT-1"))
            self.assertEqual(wire.assignment_calls, [(KEY, "anna")])

    def test_restart_and_review_preserve_legacy_queue_spellings(self):
        with scenario(self.model) as (worker, wire):
            wire.result_error = JiraUnavailable()
            result = worker.process(KEY)
            op = result["operation"]
            original = worker.settings
            legacy = original.base_url.replace("jira.example.test", "JIRA.example.test:443") + "/|DEMO"
            with worker.db:
                for table in ("operations", "decision_sources", "mcp_assignments"):
                    worker.db.execute(f"UPDATE {table} SET scope=?", (legacy,))
                # An unrelated queue in the same journal must keep its own operation.
                worker.db.execute("INSERT INTO operations VALUES(?,?,?,?,?,?)",
                                  (original.base_url + "/other|DEMO", KEY, "1", "anna", "other", "pending"))
            worker.pilot.settings = replace(original, base_url=original.base_url + "/")
            restarted = AssignmentWorker(worker.pilot, self.model, OPERATOR, worker.db, mcp=wire)
            self.assertEqual(restarted.process(KEY)["operation"], op)
            self.assertEqual([row["operation"] for row in restarted.once()], [op])
            chat = ChatData(worker.reader, OPERATOR, "DEMO", "", worker.db)
            groups, _ = chat.waiting([wire.issues[KEY]])
            self.assertEqual([key for key, _ in groups["receipt"]], [KEY])
            original.mode_file.write_text("off")
            reviewed = review_mcp_operation(original, worker.reader, worker.db, DUTY, "duty", op, "assigned", "audit")
            self.assertEqual(reviewed["operation"], op)
            self.assertEqual(worker.db.execute("SELECT scope FROM manual_resolutions").fetchone(), (legacy,))
            self.assertEqual(worker.db.execute("SELECT op FROM operations WHERE state='pending'").fetchall(),
                             [("other",)])
            self.assertEqual(len(wire.assignment_calls), 1)

    def test_pass_only_returns_keys_currently_visible_to_operator(self):
        with scenario(self.model, two_types=True) as (worker, wire):
            wire.result_error = JiraUnavailable()
            op = worker.process(KEY)["operation"]
            wire.denied.add((OPERATOR, "issue/" + KEY))
            # The other issue is visible in the initial personal search, then access changes.
            def revoke_new_issue(token, route):
                if token == OPERATOR and route == "issue/DEMO-2":
                    wire.denied.add((OPERATOR, route))
            wire.alter = revoke_new_issue
            self.assertEqual(worker.once(), [])
            self.assertEqual(worker.db.execute("SELECT op,state FROM operations").fetchall(), [(op, "pending")])
            self.assertEqual(self.reply.call_count, 1)
            self.assertEqual(len(wire.assignment_calls), 1)
            self.assertTrue(all(call[2] == OPERATOR for call in wire.calls if call[1] == "/jira/rest/api/2/search"))
            wire.denied.remove((OPERATOR, "issue/" + KEY))
            self.assertEqual(worker.once()[0]["operation"], op)

    def test_owner_can_close_unapplied_operation_without_resending_it(self):
        with scenario(self.model) as (worker, wire):
            wire.visible = False
            wire.result_error = JiraUnavailable()
            first = worker.process(KEY)
            self.assertEqual(first["status"], "unknown")
            worker.settings.mode_file.write_text("off")
            reviewed = review_mcp_operation(worker.settings, worker.reader, worker.db, DUTY, "duty",
                                            first["operation"], "not_applied", "AUDIT-2")
            self.assertEqual(reviewed["status"], "not_applied")
            worker.settings.mode_file.write_text("auto")
            self.assertEqual(worker.process(KEY)["reason"], "previous_operation_not_applied")
            self.assertEqual(wire.assignment_calls, [(KEY, "anna")])
            self.assertEqual(wire.writes, [])

    def test_success_response_without_observed_candidate_stays_unknown(self):
        with scenario(self.model) as (worker, wire):
            wire.visible = False
            self.assertEqual(worker.process(KEY)["reason"], "assignee_unconfirmed")
            self.assertEqual(worker.process(KEY)["status"], "unknown")
            self.assertEqual(wire.assignment_calls, [(KEY, "anna")])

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

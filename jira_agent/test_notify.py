import io
import json
import sqlite3
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from . import test_pilot as fixture
from .jira_read import timestamp
from .message_gateway import GatewayBusy, MessageGateway
from .notify import Notifications, initialize, main, read_duty, worker_lock


class NotificationTests(fixture.PilotFixture):
    def setUp(self):
        super().setUp()
        self.roster = self.mode_file.with_name("duty.json")
        self.roster.write_text('{"jira_user":"operator","recipient":"dm-1"}')
        self.pilot = self.app().pilot
        self.path = self.mode_file.with_name("notify.sqlite3")
        self.db = self.connect_db()
        self.worker = self.make_worker(self.db)
        self.gateway = Mock()
        self.gateway.request.return_value = "msg-1"
        self.page = [{"key": fixture.KEY, "id": "1", "fields": {"created": "2026-12-05T12:00:00Z"}}]
        original = self.wire.respond

        def respond(method, uri, headers):
            if "/rest/api/2/search?" in uri:
                self.assertEqual(method, "GET")
                self.assertEqual(headers["Authorization"], "Bearer " + fixture.READER)
                return 200, {"issues": self.page}
            return original(method, uri, headers)

        self.wire.respond = respond

    def connect_db(self):
        db = sqlite3.connect(self.path)
        self.addCleanup(db.close)
        initialize(db, fixture.ORIGIN + "|DEMO", timestamp("2026-12-05T11:00:00Z"))
        return db

    def make_worker(self, db):
        return Notifications(self.pilot, db, lambda: read_duty(self.roster), fixture.OPERATOR)

    def test_recommendation_is_private_read_only_and_once_after_restart(self):
        self.assertEqual(self.worker.poll(), 1)
        self.assertEqual(self.worker.poll(), 0)
        preview, = self.worker.deliver()
        self.assertEqual(preview["message"], "DEMO-1 — Рекомендуемый исполнитель: anna\n" + fixture.ORIGIN + "/browse/DEMO-1")
        self.assertEqual(self.worker.deliver(self.gateway), [{"event": preview["event"], "state": "delivered"}])
        self.gateway.request.assert_called_once_with(preview["event"], "dm-1", preview["message"])
        state = self.db.execute("SELECT version,reason,receipt FROM notifications").fetchone()
        self.assertEqual(state, ("2026-12-05T12:00:01+00:00", "confirmed_experience", "msg-1"))
        restarted = self.make_worker(self.connect_db())
        self.assertEqual(restarted.poll(), 0)
        self.assertEqual(restarted.deliver(self.gateway), [])
        self.assertTrue(all(call[0] == "GET" for call in self.wire.calls))
        self.assertIsNone(self.wire.issues[fixture.KEY]["fields"]["assignee"])

    def test_manual_hint_and_changed_issue(self):
        self.worker.poll()
        self.wire.issues[fixture.KEY]["fields"]["description"] = "?"
        preview, = self.worker.deliver()
        self.assertIn("Уточните систему", preview["message"])
        self.wire.issues[fixture.KEY]["fields"]["assignee"] = {"key": "other"}
        self.worker.deliver(self.gateway)
        self.gateway.request.assert_not_called()

    def test_queue_capacity_and_invalid_results_do_not_advance_cursor(self):
        self.page = [{"key": f"DEMO-{n}", "id": str(n), "fields": {"created": "2026-12-05T12:00:00Z"}}
                     for n in range(1, 21)]
        self.assertEqual(self.worker.poll(), 20)
        self.page[-1]["key"] = "OTHER-20"
        with self.assertRaises(ValueError):
            self.worker.poll()
        self.assertEqual(self.db.execute("SELECT cursor FROM notification_queue").fetchone(), ("DEMO-20",))
        with patch("jira_agent.notify.QUEUE_LIMIT", 20):
            self.wire.calls.clear()
            self.assertEqual(self.worker.poll(), 0)
            self.assertFalse(self.wire.calls)

    def test_crash_during_post_recovers_with_receipt_lookup(self):
        self.worker.poll()
        self.gateway.request.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.worker.deliver(self.gateway)
        self.gateway.request.side_effect = None
        self.gateway.request.return_value = None
        self.make_worker(self.connect_db()).deliver(self.gateway)
        self.assertIsNone(self.gateway.request.call_args.args[2])
        self.assertEqual(self.db.execute("SELECT state FROM notifications").fetchone(), ("unknown",))

    def test_cli_profiles_and_read_only_manual_delivery(self):
        self.wire.issues[fixture.KEY]["fields"].update(created="2026-12-06T12:00:00Z", updated="2026-12-06T12:01:00Z")
        env = dict(self.env, JIRA_NOTIFY_STATE_DB=str(self.path), JIRA_NOTIFY_DUTY_FILE=str(self.roster),
                   JIRA_NOTIFY_VIEWER_TOKEN=fixture.OPERATOR)
        with patch.dict("os.environ", env, clear=True), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["poll"]), 0)
            self.assertEqual(main(["preview"]), 0)
            env.update(JIRA_NOTIFY_GATEWAY_URL="https://dm.example.test", JIRA_NOTIFY_GATEWAY_TOKEN="test-token")
            with patch.dict("os.environ", env), patch("jira_agent.notify.MessageGateway", return_value=self.gateway):
                self.assertEqual(main(["deliver"]), 0)
                self.assertEqual(main(["deliver"]), 0)
        self.gateway.request.assert_called_once()
        self.assertEqual(self.gateway.request.call_args.args[2].splitlines()[0],
                         "DEMO-1 — Ручной разбор. Проверьте период и полноту истории работ.")
        self.assertTrue(all(call[0] == "GET" for call in self.wire.calls))

    def test_revocation_missing_evidence_and_duty_change_block_delivery(self):
        for denied in ((fixture.OPERATOR, "issue/DEMO-1"), (fixture.OPERATOR, "issue/DEMO-13")):
            self.worker.poll()
            self.wire.denied.add(denied)
            self.worker.deliver(self.gateway)
            self.wire.denied.clear()
        self.worker.poll()
        self.worker.duty = Mock(side_effect=[("operator", "dm-1"), ("other", "dm-2")])
        self.worker.deliver(self.gateway)
        self.gateway.request.assert_not_called()

    def test_write_privileges_and_mismatched_recipient_identity(self):
        self.worker.poll()
        self.wire.write_permission = True
        self.worker.deliver(self.gateway)
        self.wire.write_permission = False
        self.worker.poll()
        self.roster.write_text('{"jira_user":"other","recipient":"dm-2"}')
        self.worker.deliver(self.gateway)
        self.gateway.request.assert_not_called()

    def test_lost_response_reconciled_without_another_post(self):
        self.worker.poll()
        self.gateway.request.return_value = None
        row, = self.worker.deliver(self.gateway)
        self.assertEqual(row["state"], "unknown")
        restarted = self.make_worker(self.connect_db())
        self.assertEqual(restarted.poll(), 0)
        with self.db:
            self.db.execute("UPDATE notifications SET due=0")
        self.gateway.request.return_value = "verified"
        result, = restarted.deliver(self.gateway)
        self.assertEqual(result["state"], "delivered")
        self.gateway.request.assert_called_with(row["event"], "dm-1", None)
        self.assertEqual(self.gateway.request.call_count, 2)

    def test_rate_limit_survives_restart_and_rechecks_access(self):
        self.worker.poll()
        self.gateway.request.side_effect = GatewayBusy("120")
        self.worker.deliver(self.gateway)
        retry, = self.db.execute("SELECT retry_at FROM notification_queue").fetchone()
        self.assertGreater(retry, time.time() + 118)
        self.assertEqual(self.make_worker(self.connect_db()).deliver(self.gateway), [])
        self.wire.denied.add((fixture.OPERATOR, "issue/DEMO-1"))
        with patch("jira_agent.notify.time.time", return_value=retry + 1):
            self.worker.deliver(self.gateway)
        self.gateway.request.assert_called_once()

    def test_off_old_issues_and_concurrent_passes(self):
        self.page[0]["fields"]["created"] = "2026-12-04T12:00:00Z"
        self.assertEqual(self.worker.poll(), 0)
        self.mode_file.write_text("auto")
        self.wire.calls.clear()
        self.assertEqual(self.worker.poll(), 0)
        self.assertEqual(self.worker.deliver(self.gateway), [])
        self.assertFalse(self.wire.calls)
        with worker_lock(self.path, "delivery"), worker_lock(self.path, "poll"):
            with self.assertRaises(BlockingIOError), worker_lock(self.path, "delivery"):
                self.fail("Only one dispatcher may claim a batch")


class GatewayTests(unittest.TestCase):
    def test_recipient_bound_receipt_and_private_post(self):
        gateway = MessageGateway("https://dm.example.test/api", "test-token")
        with patch("jira_agent.message_gateway.http.client.HTTPSConnection") as connect:
            connection = connect.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 201
            receipt = dict(event_id="event", recipient="dm-1", status="delivered", message_id="msg")
            response.read.return_value = json.dumps(receipt).encode()
            self.assertEqual(gateway.request("event", "dm-1", "hello"), "msg")
            method, path = connection.request.call_args.args
            self.assertEqual((method, path), ("POST", "/api/messages"))
            self.assertEqual(json.loads(connection.request.call_args.kwargs["body"])["recipient"], "dm-1")
            self.assertEqual(connection.request.call_args.kwargs["headers"]["Idempotency-Key"], "event")
            self.assertIsNone(gateway.request("event", "wrong"))
            self.assertEqual(connection.request.call_args.args, ("GET", "/api/receipts/event"))
            response.status = 302
            self.assertIsNone(gateway.request("event", "dm-1"))
            self.assertEqual(connect.call_count, 3)

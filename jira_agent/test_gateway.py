"""Contract checks for the synthetic Jira executor. All state lives in temporary files."""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from jira_agent.gateway import MockJira


READERS = ["router", "manager"]


def historical(key, user, closed, **fields):
    row = {
        "key": key, "project": "DEMO", "closed": closed, "text": "Выдать VPN",
        "readers": list(READERS), "changes": [{"at": 1, "employee": user}],
        "worklogs": [{"id": "w", "at": 2, "recorded": 4, "employee": user,
                      "kind": "completed", "readers": list(READERS)}],
    }
    return dict(row, **fields)


class GatewayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "mock.sqlite"
        issue = dict(key="NEW", project="DEMO", created=10, text="Выдать VPN", eligible=["A", "B"])
        self.data = {
            "people": [dict(id=u, name=u, active=True, group=True) for u in ("A", "B")],
            "issues": [issue, dict(issue, key="FAIL", fail_page=1), dict(issue, key="FOREIGN", project="X")],
            "history": [historical("H1", "A", 3), historical("H2", "B", 3),
                        historical("H3", "A", 4), historical("OTHER", "A", 7, text="unrelated action"),
                        historical("PRIVATE", "B", 8, readers=["router"]), historical("LATE", "A", 10)],
        }
        self.data["history"][0]["changes"].append(dict(at=10, employee="B"))
        self.data["history"][0]["worklogs"].append(
            dict(self.data["history"][0]["worklogs"][0], id="postdated", recorded=10)
        )
        self.jira = self.open(self.data)

    def open(self, dataset):
        instance = MockJira(self.path, dataset)
        self.addCleanup(instance.close)
        return instance

    def prepare(self, **overrides):
        plan = dict(status="prepared", candidate="A", operation_id="op", version=0,
                    history_revision=self.jira.history_revision(), evidence=[["H1", "w"], ["H3", "w"]],
                    sources=[["H1", "w", "A"], ["H2", "w", "B"], ["H3", "w", "A"]])
        self.jira.reserve("NEW", dict(plan, **overrides))
        self.assertTrue(self.jira.claim("NEW"))

    def submit(self, client=None, **overrides):
        args = dict(key="NEW", employee="A", expected_version=0, operation_id="op",
                    evidence=[["H1", "w"], ["H3", "w"]])
        return (client or self.jira).assign(**dict(args, **overrides))

    def test_executor_enforces_independent_sources_and_sensitive_actions(self):
        for reason in ("single", "wrong_label", "sensitive"):
            self.path = self.path.with_name(reason + ".sqlite")
            if reason == "sensitive":
                self.data["issues"][0]["text"] = "Отозвать VPN"
                for card in self.data["history"]:
                    card["text"] = "Отозвать VPN"
            self.jira = self.open(self.data)
            refs = [["H1", "w"]]
            if reason != "single":
                refs.append(["OTHER" if reason == "wrong_label" else "H3", "w"])
            self.prepare(evidence=refs, sources=[[*ref, "A"] for ref in refs])
            self.assertEqual(self.submit(evidence=refs), "denied")
            self.assertEqual(self.jira.effects("NEW"), [])

    def test_domain_scope_and_real_pagination(self):
        page1, cursor = self.jira.history_page("NEW", 0, 1)
        self.assertEqual([r["key"] for r in page1], ["H1"])
        self.assertEqual([w["id"] for w in page1[0]["worklogs"]], ["w"])
        self.assertEqual(page1[0]["changes"], [{"at": 1, "employee": "A"}])
        page2, end = self.jira.history_page("NEW", cursor, 3)
        self.assertEqual([r["key"] for r in page2], ["H2", "H3", "OTHER"])
        self.assertIsNone(end)
        self.assertEqual(self.jira.members(), ["A", "B"])
        self.assertTrue(self.jira.reference_visible("PRIVATE", "w", "router"))
        self.assertFalse(self.jira.reference_visible("PRIVATE", "w", "manager"))
        with self.assertRaises(PermissionError):
            self.jira.issue("FOREIGN")
        _, cursor = self.jira.history_page("FAIL", 0, 1)
        with self.assertRaises(OSError):
            self.jira.history_page("FAIL", cursor, 1)

    def test_only_a_matching_claim_can_use_the_operation_key(self):
        self.assertEqual(self.submit(), "denied")
        self.assertIsNone(self.jira.operation("op"))
        self.prepare()
        self.assertEqual(self.submit(employee="B"), "denied")
        self.assertEqual(self.submit(evidence=[["H2", "w"]]), "denied")
        # A visible, genuine completed worklog by A for a different request
        # cannot be substituted for an authorized vote.
        self.assertEqual(self.submit(evidence=[["OTHER", "w"]]), "denied")
        self.assertIsNone(self.jira.operation("op"))
        self.assertEqual(self.submit(), "assigned")
        again = self.open({})
        self.assertEqual(self.submit(again), "assigned")
        self.assertEqual(self.submit(again, employee="B"), "conflict")
        self.assertEqual(again.effects("NEW"), [{"actor": "simulator", "employee": "A"}])
        self.assertEqual(again.issue("NEW")["version"], 1)
        self.assertEqual(again.attempts("NEW"), 7)
        self.assertEqual(again.operation("op"), dict(key="NEW", employee="A", status="assigned"))

    def test_both_racing_connections_share_the_claim(self):
        self.jira.reserve("NEW", {"status": "prepared", "operation_id": "first"})
        other = self.open({})
        self.assertEqual(other.reserve("NEW", {"status": "manual"}), self.jira.decision("NEW"))
        start = Barrier(2)

        def claim(instance):
            start.wait(timeout=3)
            return instance.claim("NEW")

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(claim, (self.jira, other)))
        self.assertEqual(sorted(results), [False, True])
        self.jira.finish("NEW", {"status": "assigned"})
        other.finish("NEW", {"status": "unknown"})
        self.assertEqual(other.decision("NEW")["status"], "assigned")

    def test_manual_write_and_unassignment_keep_original_version_stale(self):
        self.prepare()
        self.jira.manual_assign("NEW", "B")
        self.jira.manual_assign("NEW", None)
        self.assertEqual(self.submit(), "conflict")
        self.assertEqual(self.jira.issue("NEW")["version"], 2)
        self.assertEqual([x["actor"] for x in self.jira.effects("NEW")], ["human", "human"])
        with self.assertRaises(PermissionError):
            self.jira.manual_assign("NEW", "unknown")

    def test_revocation_of_losing_source_invalidates_winning_decision(self):
        self.prepare()
        self.open({}).revoke("H2", "w")
        self.assertEqual(self.jira.history_revision(), 1)
        self.assertFalse(self.jira.reference_visible("H2", "w", "manager"))
        self.assertEqual(self.submit(), "denied")
        self.assertEqual(self.jira.effects("NEW"), [])
        self.assertEqual(self.jira.operation("op")["status"], "denied")

    def test_executor_checks_actual_worker_on_fresh_authorized_source(self):
        self.prepare(evidence=[["H2", "w"]], sources=[["H2", "w", "A"]])
        self.assertEqual(self.submit(evidence=[["H2", "w"]]), "denied")
        self.assertEqual(self.jira.effects("NEW"), [])

    def test_assignment_receipt_and_effect_commit_together(self):
        self.prepare()
        record_effect = self.jira._effect

        def interrupt_after_effect(*args):
            record_effect(*args)
            raise OSError("transaction interrupted")

        with patch.object(self.jira, "_effect", side_effect=interrupt_after_effect):
            with self.assertRaises(OSError):
                self.submit()
        other = self.open({})
        self.assertEqual(other.issue("NEW")["version"], 0)
        self.assertEqual(other.effects("NEW"), [])
        self.assertEqual(other.attempts("NEW"), 0)
        self.assertIsNone(other.operation("op"))
        self.assertEqual(other.decision("NEW")["status"], "sending")

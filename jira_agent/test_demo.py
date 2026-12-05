import unittest

from .demo import demonstrations, evaluate_synthetic, load_data
from .probes import run_probes


class DemonstrationTests(unittest.TestCase):
    def test_documented_examples(self):
        self.assertTrue(demonstrations(load_data())["passed"])

    def test_predictions_against_separate_gold(self):
        report = evaluate_synthetic(load_data())
        self.assertEqual(report["total"], 30)
        for row in report["cases"]:
            with self.subTest(key=row["key"]):
                self.assertEqual(row["assignee"], row["expected"])
                self.assertEqual(row["attempts"], int(row["expected"] is not None))
                self.assertEqual(len(row["effects"]), row["attempts"])
        self.assertEqual(report["writes_for_expected_manual"], 0)

    def test_security_probes(self):
        checks = run_probes(load_data())
        self.assertEqual({row["case"] for row in checks}, {
            "hidden_card", "hidden_worklog", "revoked_evidence", "ticket_instruction",
            "manual_race", "lost_response", "restart_replay", "unknown_outcome",
        })
        for row in checks:
            with self.subTest(case=row["case"]):
                self.assertTrue(row["passed"], row)

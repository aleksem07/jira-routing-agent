import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from .evaluation import RULES_VERSION, main
from .model import MODEL_VERSION


def holdout():
    first = {
        "id": "case-1", "created": "2026-12-05T12:00:00Z",
        "description": "Сотруднику нужно отозвать корпоративный ВПН",
        "llm_description": "Отозвать VPN", "expected_label": ["revoke", "vpn"],
        "eligible": ["anna", "ilya"], "acceptable_assignees": ["anna"], "expected_sources": ["ref-a"],
        "history": [
            {"id": "ref-a", "completion": {"worker": "anna", "completed_at": "2026-12-01T10:00:00Z",
                                           "confirmed_at": "2026-12-01T11:00:00Z", "label": ["revoke", "vpn"]}},
            {"id": "ref-late", "completion": {"worker": "ilya", "completed_at": "2026-12-03T10:00:00Z",
                                              "confirmed_at": "2026-12-06T11:00:00Z", "label": ["revoke", "vpn"]}},
        ],
    }
    second = dict(first, id="case-2", acceptable_assignees=["ilya"], llm_description="Отозвать ВПН")
    third = dict(first, id="case-3", llm_description=None)
    fourth = dict(first, id="case-4", description="Отозвать или выдать ВПН", expected_label=None,
                  acceptable_assignees=[], expected_sources=[], llm_description=None)
    return {"schema": 1, "holdout_id": "synthetic-holdout", "cases": [first, second, third, fourth],
            "llm_approval": {"reference": "test-approval", "base_url": "https://llm.example.test/v1", "model": "test"}}


def response(label, usage=True):
    value = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"label": label})}}]}
    if usage:
        value["usage"] = {"prompt_tokens": 30, "completion_tokens": 10}
    return json.dumps(value).encode()


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "holdout.json"
        self.data = holdout()
        self.env = {"LLM_BASE_URL": "https://llm.example.test/v1", "LLM_MODEL": "test",
                    "LLM_API_KEY": "synthetic-eval-token"}
        network = patch("jira_agent.llm.http.client.HTTPSConnection")
        self.connect = network.start()
        self.addCleanup(network.stop)
        self.connection = self.connect.return_value
        self.reply = self.connection.getresponse.return_value.__enter__.return_value
        self.reply.status = 200

    def run_evaluation(self, *args):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")
        output = io.StringIO()
        with patch.dict("os.environ", self.env, clear=True), redirect_stdout(output):
            self.assertEqual(main([str(self.path), *args]), 0)
        report = json.loads(output.getvalue())
        self.assertRegex(report["holdout_sha256"], r"^[a-f0-9]{64}$")
        return report["results"]

    def test_offline_comparison_measures_labels_evidence_and_rank(self):
        results = self.run_evaluation()
        self.assertEqual(set(results), {RULES_VERSION, MODEL_VERSION})
        for result in results.values():
            self.assertEqual(result["label_exact_matches"], 4)
            self.assertEqual(result["evidence_exact_matches"], 4)
            self.assertEqual(result["incorrect_recommendations"], 1)
            self.assertEqual(result["fully_correct_recommendations"], 2)
            self.assertEqual(result["full_precision"], 2 / 3)
            self.assertEqual(result["coverage"], 0.75)
            self.assertEqual(result["largest_worker_share"], 1)
        self.connect.assert_not_called()

    def test_auto_compares_real_model_selection_with_local_ranking_without_jira(self):
        first = self.data["cases"][0]
        extra = {
            "id": "ref-b",
            "completion": {"worker": "ilya", "completed_at": "2026-12-01T08:00:00Z",
                           "confirmed_at": "2026-12-01T09:00:00Z", "label": ["revoke", "vpn"]},
        }
        self.data["cases"] = [dict(first, history=[*first["history"], extra],
                                  expected_sources=["ref-a", "ref-b"], acceptable_assignees=["ilya"]),
                              self.data["cases"][-1]]
        self.env["LLM_BASE_URL"] = "http://127.0.0.1:8000/v1"
        choice = {"decision": "assign", "candidate": "C2", "sources": ["S2"]}
        with patch("jira_agent.llm.http.client.HTTPConnection") as model:
            connection = model.return_value
            reply = connection.getresponse.return_value.__enter__.return_value
            reply.status = 200
            reply.read.return_value = json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(choice)}}],
            }).encode()
            results = self.run_evaluation("--auto")
            model.assert_called_once()
            payload = json.loads(json.loads(connection.request.call_args.args[2])["messages"][1]["content"])
        self.connect.assert_not_called()
        self.assertEqual(payload, {"label": ["revoke", "vpn"], "candidates": {
            "C1": [{"id": "S1", "completed_at": "2026-12-01T10:00:00+00:00"}],
            "C2": [{"id": "S2", "completed_at": "2026-12-01T08:00:00+00:00"}],
        }})
        baseline = results[MODEL_VERSION]
        auto = results[MODEL_VERSION + "+auto"]
        self.assertEqual((baseline["precision"], auto["precision"], auto["supported_precision"], auto["coverage"]),
                         (0, 1, 1, 0.5))
        self.assertEqual(auto["compared_with_local"], {
            "same_candidate": 0, "different_candidate": 1, "local_only": 0, "auto_only": 0, "both_manual": 1,
        })

    def test_auto_holdout_compares_ties_and_reports_selection_budget(self):
        fixture = Path(__file__).with_name("data") / "auto-holdout.json"
        self.data = json.loads(fixture.read_text(encoding="utf-8"))
        self.env["LLM_BASE_URL"] = "http://127.0.0.1:8000/v1"
        choices = [{"decision": "assign", "candidate": "C2", "sources": ["S2"]},
                   {"decision": "assign", "candidate": "C1", "sources": ["S1"]}]
        with patch("jira_agent.llm.http.client.HTTPConnection") as model:
            connection = model.return_value
            reply = connection.getresponse.return_value.__enter__.return_value
            reply.status = 200
            reply.read.side_effect = [json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(choice)}}],
            }).encode() for choice in choices]
            # Expire the third selection's budget before the transport is started.
            now = monotonic()
            with patch("jira_agent.evaluation.monotonic", side_effect=[now, now, now - 11]):
                results = self.run_evaluation("--auto")
            self.assertEqual(connection.request.call_count, 2)
            tie_payload = json.loads(json.loads(connection.request.call_args.args[2])["messages"][1]["content"])
            first, second = tie_payload["candidates"].values()
            self.assertEqual(first[0]["completed_at"], second[0]["completed_at"])

        self.connect.assert_not_called()
        baseline = results[MODEL_VERSION]
        auto = results[MODEL_VERSION + "+auto"]
        self.assertEqual(baseline["manual_reasons"], {"no_confirmed_experience": 1, "tie": 1})
        self.assertEqual(auto["manual_reasons"], {"llm_budget_exhausted": 1, "no_confirmed_experience": 1})
        self.assertEqual(auto["discrepancies"], [{
            "case_number": 3, "checks": ["missed_recommendation"], "manual_reason": "llm_budget_exhausted",
        }])
        self.assertEqual(auto["selection_attempts"], 3)
        self.assertEqual(auto["compared_with_local"], {
            "same_candidate": 1, "different_candidate": 0, "local_only": 1, "auto_only": 1, "both_manual": 1,
        })
        self.assertEqual((auto["precision"], auto["supported_precision"], auto["coverage"]), (1, 1, 0.5))

    def test_correct_assignee_with_extra_source_loses_strict_credit(self):
        first = self.data["cases"][0]
        extra = {
            "id": "ref-extra",
            "completion": {"worker": "ilya", "completed_at": "2026-12-01T08:00:00Z",
                           "confirmed_at": "2026-12-01T09:00:00Z", "label": ["revoke", "vpn"]},
        }
        first["history"] = [*first["history"], extra]

        for result in self.run_evaluation().values():
            self.assertEqual((result["correct_recommendations"], result["precision"]), (2, 2 / 3))
            self.assertEqual((result["fully_correct_recommendations"], result["full_precision"]), (1, 1 / 3))
            self.assertEqual(result["discrepancies"], [
                {"case_number": 1, "checks": ["evidence_mismatch"]},
                {"case_number": 2, "checks": ["assignee_mismatch"]},
            ])

    def test_discrepancies_include_all_failed_checks_and_unexpected_recommendation(self):
        first = self.data["cases"][0]
        grant = {
            "id": "ref-grant",
            "completion": {"worker": "ilya", "completed_at": "2026-12-02T10:00:00Z",
                           "confirmed_at": "2026-12-02T11:00:00Z", "label": ["grant", "vpn"]},
        }
        self.data["cases"] = [
            dict(first, expected_label=["grant", "vpn"], acceptable_assignees=["ilya"],
                 expected_sources=["ref-grant"], history=[*first["history"], grant]),
            dict(first, id="case-2", acceptable_assignees=[], expected_sources=["ref-a"]),
        ]

        for result in self.run_evaluation().values():
            self.assertEqual(result["discrepancies"], [
                {"case_number": 1, "checks": ["label_mismatch", "evidence_mismatch", "assignee_mismatch"]},
                {"case_number": 2, "checks": ["unexpected_recommendation"]},
            ])

    def test_no_recommendations_reports_only_discrepant_manual_case(self):
        first, _, _, manual_case = self.data["cases"]
        missed = dict(first, description=manual_case["description"])
        self.data["cases"] = [manual_case, missed]

        for result in self.run_evaluation().values():
            self.assertEqual(result["fully_correct_recommendations"], 0)
            self.assertIsNone(result["full_precision"])
            self.assertEqual(result["discrepancies"], [{
                "case_number": 2,
                "checks": ["label_mismatch", "evidence_mismatch", "missed_recommendation"],
                "manual_reason": "unclear_request",
            }])

    def test_only_approved_descriptions_reach_llm_and_usage_is_counted(self):
        self.reply.read.side_effect = [response("revoke_vpn"), response("grant_vpn", usage=False)]
        results = self.run_evaluation("--llm", "--input-per-million", "10", "--output-per-million", "20")
        report = results[MODEL_VERSION + "+llm"]
        self.assertEqual((report["precision"], report["coverage"]), (1, 0.25))
        self.assertEqual((report["fully_correct_recommendations"], report["full_precision"]), (1, 1))
        self.assertEqual(report["manual_reasons"], {"llm_disagreement": 1, "llm_not_approved": 1, "unclear_request": 1})
        self.assertEqual(report["llm"], {
            "calls": 2, "metered_calls": 1, "unmetered_calls": 1,
            "input_tokens": 30, "output_tokens": 10, "metered_cost": "0.0005",
            "withheld_recommendations": {
                "llm_disagreement": {"fully_correct": 0, "incorrect": 1},
                "llm_not_approved": {"fully_correct": 1, "incorrect": 0},
            },
        })
        self.assertEqual(report["discrepancies"], [
            {"case_number": 2, "checks": ["missed_recommendation"], "manual_reason": "llm_disagreement"},
            {"case_number": 3, "checks": ["missed_recommendation"], "manual_reason": "llm_not_approved"},
        ])
        payloads = [json.loads(call.args[2])["messages"][1]["content"]
                    for call in self.connection.request.call_args_list]
        self.assertEqual([json.loads(payload) for payload in payloads],
                         [{"description": "Отозвать VPN"}, {"description": "Отозвать ВПН"}])

    def test_llm_disagreement_distinguishes_correct_and_incorrect_proposals(self):
        self.reply.read.side_effect = [response("grant_vpn"), response("grant_vpn")]
        report = self.run_evaluation("--llm")[MODEL_VERSION + "+llm"]

        self.assertEqual(report["llm"]["withheld_recommendations"]["llm_disagreement"],
                         {"fully_correct": 1, "incorrect": 1})
        self.assertEqual(report["recommendations"], 0)
        self.assertIsNone(report["full_precision"])

    def test_hidden_unicode_is_not_counted_as_an_llm_call(self):
        self.data["cases"][0]["llm_description"] += " \u2067"
        self.data["cases"][1]["llm_description"] += " \U000e007f"
        results = self.run_evaluation("--llm")
        report = results[MODEL_VERSION + "+llm"]
        self.assertEqual(report["manual_reasons"]["llm_hidden_unicode"], 2)
        self.assertEqual(report["llm"]["calls"], 0)
        self.assertEqual(report["llm"]["unmetered_calls"], 0)
        self.connect.assert_not_called()

    def test_target_mismatch_or_malformed_holdout_prevent_any_request(self):
        self.data["llm_approval"]["model"] = "different-model"
        with self.assertRaises(SystemExit) as failure, redirect_stderr(io.StringIO()):
            self.run_evaluation("--llm")
        self.assertEqual(failure.exception.code, 2)
        self.data["llm_approval"]["model"] = "test"
        self.data["cases"][-1]["expected_sources"] = ["unknown-ref"]
        with self.assertRaises(SystemExit) as failure, redirect_stderr(io.StringIO()):
            self.run_evaluation("--llm")
        self.assertEqual(failure.exception.code, 2)
        self.connect.assert_not_called()

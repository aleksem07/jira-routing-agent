"""Public console and decision provenance with local Jira and model transports."""

import io
import json
import os
import sqlite3
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from .__main__ import main
from .chat_data import ChatData
from .jira_read import JiraAccessDenied, JiraReader
from .journal import prepare_journal
from .task_chat import Clarify, TaskChat
from .test_assign import decision, scenario
from .test_pilot import FIELD, KEY, ORIGIN, REVIEWER, Wire, issue, snapshot


def event(second, person, previous=None, reason=None):
    return {"created": f"2026-12-05T12:01:{second:02d}Z", "author": {"key": "dispatcher"},
            "items": [{"field": "assignee", "from": previous, "to": person}],
            "historyMetadata": {"extraData": {"assignmentReason": reason}}}


class ProjectWire(Wire):
    def __init__(self):
        super().__init__(snapshot())
        self.issues = {f"DEMO-{n}": issue(f"DEMO-{n}", str(n)) for n in range(1, 5)}
        for n, row in enumerate(self.issues.values(), 1):
            row["fields"]["assignee"] = {"key": "anna", "displayName": "Анна"} if n != 3 else None
            row["fields"]["status"] = {"id": "6" if n == 4 else "1", "name": "На согласовании"}
            row["fields"]["issuetype"]["id"] = str(10002 + n)
            row["changelog"] = {"startAt": 0, "total": 1, "histories": [event(1, "anna", reason="Дежурство")]}
        self.searches = []
        self.break_page = False

    def respond(self, method, uri, headers):
        assert method == "GET" and headers["Authorization"] == "Bearer " + REVIEWER
        url = urlsplit(uri)
        if url.path.endswith("/search"):
            params = parse_qs(url.query)
            jql = params["jql"][0]
            assert 'project = "DEMO"' in jql and "issuetype" not in jql
            start = int(params["startAt"][0])
            self.searches.append(start)
            rows = [r for r in self.issues.values() if
                    ("statusCategory" not in jql or r["fields"]["status"]["id"] != "6")]
            if self.break_page and start:
                return 503, {}
            return 200, {"startAt": start, "total": len(rows), "issues": rows[start:start+2]}
        return super().respond(method, uri, headers)


def scripted_model(plans, *, invalid_answer=False):
    model = Mock()
    intents = iter(plans)

    def complete(messages, **options):
        assert [m["role"] for m in messages] == ["system", "user"]
        assert REVIEWER not in json.dumps(messages)
        payload = json.loads(messages[1]["content"])
        if "claims" not in payload:
            view, ref = next(intents)
            return json.dumps({"view": view, "ref": ref})
        answer = "DEMO-999 назначена призраку" if invalid_answer else "По данным Jira: " + payload["claims"][0]
        return json.dumps({"headings": {}, "answer": answer}, ensure_ascii=False)

    model.complete.side_effect = complete
    return model


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.wire = ProjectWire()
        self.reader = JiraReader(ORIGIN, FIELD)
        self.reader.connection = lambda timeout: self.wire.connection(self.reader.host, None, timeout)
        self.data = ChatData(self.reader, REVIEWER, "DEMO", "")

    def test_console_uses_demo_queue_and_configured_llm(self):
        model = scripted_model([("summary", None), ("detail", "DEMO-001"), ("person", None), ("waiting", None)])
        output = io.StringIO()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        settings = Path(directory.name) / "synthetic-settings"
        settings.write_text("LLM_BASE_URL=http://127.0.0.1:8000/v1\nLLM_MODEL=synthetic-model\n")
        with patch.dict(os.environ, {"JIRA_ASSIGN_STATE_DB": "/missing/live.sqlite3"}, clear=True), \
                patch("jira_agent.llm.http.client.HTTPConnection") as gateway, \
                patch("jira_agent.jira_read.JiraReader._request", side_effect=AssertionError("Jira request")), \
                patch("getpass.getpass", side_effect=AssertionError("PAT prompt")), redirect_stdout(output), \
                patch("builtins.input", side_effect=["Кому распределены задачи?", "Почему DEMO-001?",
                                                     "Покажи её задачи", "Что ждёт согласования?", "/exit"]):
            connection = gateway.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200

            def on_request(method, path, body, headers):
                self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
                payload = json.loads(body)
                self.assertEqual(payload["model"], "synthetic-model")
                self.assertNotIn(REVIEWER, str(headers))
                self.assertNotIn("timeout", payload)
                self.assertNotIn("max_reply_bytes", payload)
                # With thinking enabled the observed gateway exhausted even 2048 tokens
                # on reasoning and returned an empty content string for composition.
                complete = payload.get("chat_template_kwargs") == {"enable_thinking": False}
                content = model.complete(payload["messages"]) if complete else ""
                response.read.return_value = json.dumps({
                    "choices": [{"finish_reason": "stop" if complete else "length",
                                 "message": {"content": content, "reasoning_content": "" if complete else "x" * 2048}}],
                    "usage": {"prompt_tokens": 123, "completion_tokens": 75 if complete else payload["max_tokens"]},
                }).encode()

            connection.request.side_effect = on_request
            self.assertEqual(main(["--jira-chat", "--env-file", str(settings)]), 0)
        text = output.getvalue()
        self.assertIn("В выборке незавершённых задач: 30.", text)
        self.assertIn("Анна Смирнова (anna) — 3", text)
        self.assertIn("Без исполнителя — 12", text)
        self.assertIn("Подтверждённая работа DEMO-101", text)
        self.assertIn("DEMO-002 — На согласовании", text)
        self.assertEqual(model.complete.call_count, 8)
        self.assertNotIn(REVIEWER, text)

    def test_report_without_chat_does_not_prompt_or_call_the_llm(self):
        for args in ([], ["--env-file", "missing-settings"]):
            output = io.StringIO()
            with patch.dict(os.environ, {}, clear=True), redirect_stdout(output), \
                    patch("builtins.input", side_effect=AssertionError("Interactive prompt")), \
                    patch("jira_agent.llm.LLMClient.from_environment", side_effect=AssertionError("LLM")):
                self.assertEqual(main(args), 0)
            self.assertIn("Демонстрация прошла.", output.getvalue())

    def test_reader_paging_followups_and_closed_issue(self):
        chat = TaskChat(self.data, scripted_model([("summary", None), ("person", None),
                                                  ("detail", 2), ("detail", "DEMO-4")]))
        self.assertIn("Анна (anna) — 2", chat.reply("Кому распределены задачи?"))
        chat.reply("Покажи её задачи")
        self.assertIn("dispatcher", chat.reply("Почему вторая?"))
        self.assertIn("Дежурство", chat.reply("Почему DEMO-4?"))
        self.assertEqual(self.wire.searches, [0, 2, 0, 2])
        self.assertEqual([path.split("/")[-1] for _, path, _, _ in self.wire.calls], ["DEMO-2", "DEMO-4"])

    def test_partial_summary_and_model_invented_fact(self):
        for partial in (True, False):
            with self.subTest(partial=partial):
                self.wire.break_page = partial
                chat = TaskChat(self.data, scripted_model([("summary", None)], invalid_answer=True))
                reply = chat.reply("Кому распределены задачи?")
                self.assertEqual("Частичная выборка" in reply, partial)
                self.assertNotIn("DEMO-999", reply)

    def test_ambiguous_employee_project_boundary_and_revocation(self):
        self.wire.issues["DEMO-2"]["fields"]["assignee"] = {"key": "another", "displayName": "Анна"}
        chat = TaskChat(self.data, scripted_model([("summary", None), ("person", None), ("person", "Анна"),
                                                   ("detail", "OTHER-1"), ("detail", 1)]))
        chat.reply("Сводка")
        for question in ["Её задачи?", "Задачи Анны?", "Что с OTHER-1?"]:
            with self.assertRaises(Clarify):
                chat.reply(question)
        self.wire.denied.add((REVIEWER, "issue/DEMO-1"))
        with self.assertRaises(JiraAccessDenied):
            chat.reply("Почему первая?")

    def test_waiting_distinguishes_overlaps_receipts_and_stale_reviews(self):
        model = Mock()
        model.choose.return_value = None
        with scenario(model) as (worker, _):
            self.assertEqual(worker.once()[0]["reason"], "llm_manual")
            self.wire.issues[KEY]["fields"]["assignee"] = None
            db = worker.db
            db.execute("INSERT INTO manual_reviews VALUES(?,?,?,?)", (worker.scope, "DEMO-3", "0", "stale"))
            db.execute("INSERT INTO operations VALUES(?,?,?,?,?,?)",
                       (worker.scope, "DEMO-2", "0", "anna", "op", "pending"))
            chat = TaskChat(ChatData(self.reader, REVIEWER, "DEMO", "1", db),
                            scripted_model([("waiting", None), ("waiting", None)]))
            answer = chat.reply("Какие ждут подтверждения?")
            self.assertIn("модель передала выбор дежурному", answer)
            self.assertIn("также на ручном разборе", answer)
            self.assertIn("итог записи пока неизвестен", answer)
            self.assertNotIn("stale", answer)
            chat.data.approvals.clear()
            self.assertIn("не настроены", chat.reply("Повтори"))

    def test_sources_written_by_worker_checked_for_viewer_and_latest_assignment(self):
        model = Mock()
        model.choose.return_value = json.loads(decision(2))
        with scenario(model) as (worker, wire):
            result, = worker.once()
            self.assertEqual(result["status"], "assigned")
            source, = worker.db.execute("SELECT issue FROM decision_sources WHERE op=?", (result["operation"],))
            self.assertEqual(source, ("DEMO-12",))
            facts = ChatData(worker.reader, REVIEWER, "DEMO", "", worker.db)
            histories = [event(1, "ilya")]
            row = wire.issues[KEY]
            row["changelog"] = {"histories": histories, "startAt": 0, "total": 1}
            self.assertIn("DEMO-12", " ".join(facts.detail(KEY)[0]))
            wire.denied.add((REVIEWER, "issue/DEMO-12"))
            self.assertNotIn("DEMO-12", " ".join(facts.detail(KEY)[0]))
            histories.extend([event(2, "anna", "ilya"), event(3, "ilya", "anna", reason="Смена дежурного")])
            row["changelog"]["total"] = 3
            answer = " ".join(facts.detail(KEY)[0])
            self.assertIn("Смена дежурного", answer)
            self.assertNotIn("журналом агента", answer)

    def test_lost_receipt_is_reported_without_reconciling_or_resending(self):
        model = Mock()
        model.choose.return_value = json.loads(decision())
        with scenario(model) as (worker, wire):
            wire.after_commit_error = True
            result, = worker.once()
            self.assertEqual(result["status"], "unknown")
            chat = TaskChat(ChatData(self.reader, REVIEWER, "DEMO", "", worker.db),
                            scripted_model([("waiting", None), ("waiting", None)]))
            self.assertIn("итог записи пока неизвестен", chat.reply("Что ожидает?"))
            self.assertEqual(worker.db.execute("SELECT state FROM operations").fetchone(), ("pending",))
            worker.once()
            self.assertNotIn("итог записи пока неизвестен", chat.reply("А сейчас?"))
            self.assertEqual(wire.writes, [(KEY, "anna")])

    def test_old_journal_read_only_and_additive_upgrade(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "old.sqlite3"
            with closing(sqlite3.connect(file)) as db:
                db.execute("CREATE TABLE operations (scope, issue, version, candidate, op, state)")
                db.execute("INSERT INTO operations VALUES(?,?,?,?,?,?)",
                           (self.data.scope, KEY, "1", "anna", "old", "assigned"))
                db.commit()
            with closing(sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)) as db:
                facts = ChatData(self.reader, REVIEWER, "DEMO", "", db)
                self.assertEqual(facts.tables(), {"operations"})
                self.assertIn("не записаны или недоступны", " ".join(facts.detail(KEY)[0]))
            with closing(sqlite3.connect(file)) as db:
                prepare_journal(db)
                prepare_journal(db)
                self.assertEqual(db.execute("SELECT op FROM operations").fetchall(), [("old",)])

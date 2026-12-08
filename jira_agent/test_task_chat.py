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
from .demo_chat import DemoChatData
from .hermes import review_mcp_operation
from .jira_read import JiraAccessDenied, JiraReader, JiraUnavailable
from .journal import prepare_journal
from .llm import CompletionTruncated, LLMError
from .task_chat import Clarify, TaskChat
from .test_assign import DUTY, decision, scenario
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

    def test_person_reference_must_agree_with_question_and_previous_selection(self):
        model = scripted_model([("person", "ilya"), ("person", "olga"), ("person", None), ("person", "olga")])
        chat = TaskChat(DemoChatData(), model)
        with self.assertRaises(Clarify):
            chat.reply("Какие задачи у Ольги Морозовой?")
        self.assertEqual(model.complete.call_count, 1)
        self.assertIn("Ольга Морозова (olga)", chat.reply("Какие задачи у Ольги Морозовой?"))
        self.assertIn("Ольга Морозова (olga)", chat.reply("Покажи её задачи"))
        with self.assertRaises(Clarify):
            chat.reply("Какие задачи у ilya?")

    def test_console_uses_demo_queue_and_configured_llm(self):
        model = scripted_model([("summary", None), ("detail", "DEMO-006"), ("person", None), ("waiting", None)])
        output = io.StringIO()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        settings = Path(directory.name) / "synthetic-settings"
        settings.write_text("LLM_BASE_URL=http://127.0.0.1:8000/v1\nLLM_MODEL=synthetic-model\n")
        with patch.dict(os.environ, {"JIRA_ASSIGN_STATE_DB": "/missing/live.sqlite3"}, clear=True), \
                patch("jira_agent.llm.http.client.HTTPConnection") as gateway, \
                patch("jira_agent.jira_read.JiraReader._request", side_effect=AssertionError("Jira request")), \
                patch("getpass.getpass", side_effect=AssertionError("PAT prompt")), redirect_stdout(output), \
                patch("builtins.input", side_effect=["Кому распределены задачи?", "Почему DEMO-006?",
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
                composition = "claims" in json.loads(payload["messages"][1]["content"])
                self.assertEqual(payload["max_tokens"], 4096 if composition else 2048)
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
            self.assertEqual([call.args[0] for call in response.read.call_args_list],
                             [64 * 1024 + 1, 256 * 1024 + 1] * 4)
        text = output.getvalue()
        self.assertIn("В выборке незавершённых задач: 30.", text)
        self.assertIn("Ольга Морозова (olga) — 3", text)
        self.assertIn("Без исполнителя — 23", text)
        self.assertIn("Подтверждённая работа DEMO-141", text)
        self.assertIn("DEMO-002 — На согласовании", text)
        self.assertEqual(model.complete.call_count, 8)
        self.assertNotIn(REVIEWER, text)

    def test_console_keeps_numbered_report_after_truncated_composition(self):
        output = io.StringIO()
        settings = {"LLM_BASE_URL": "http://127.0.0.1:8000/v1", "LLM_MODEL": "synthetic-model"}
        truncated = json.dumps({
            "choices": [{"finish_reason": "length", "message": {"content": "неполный ответ"}}],
        }).encode()

        def completion(content):
            return json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
            }).encode()

        with patch.dict(os.environ, settings, clear=True), redirect_stdout(output), \
                patch("jira_agent.llm.http.client.HTTPConnection") as gateway, \
                patch("jira_agent.jira_read.JiraReader._request", side_effect=AssertionError("Jira request")), \
                patch("builtins.input", side_effect=["Почему DEMO-002?", "Кому распределены задачи?",
                                                     "Почему вторая?", "/exit"]):
            connection = gateway.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.side_effect = [
                truncated,
                completion({"view": "summary", "ref": None}), truncated,
                completion({"view": "detail", "ref": 2}), completion({"answer": "", "headings": {}}),
            ]

            self.assertEqual(main(["--jira-chat"]), 0)

        text = output.getvalue()
        self.assertEqual(text.count("Модель исчерпала лимит токенов"), 1)
        self.assertNotIn("[1] DEMO-002", text)
        self.assertNotIn("неполный ответ", text)
        summary, separator, detail = text.partition("Что известно о назначении\n")
        self.assertTrue(separator)
        self.assertIn("Распределение незавершённых задач", summary)
        self.assertIn("[1] DEMO-003, [2] DEMO-015", summary)
        self.assertTrue(detail.startswith("[1] DEMO-015\n"))
        self.assertIn("Подтверждённая работа DEMO-111", detail)
        self.assertEqual(connection.request.call_count, 5)

    def test_console_explains_context_overflow_without_retrying_either_phase(self):
        question = "Почему DEMO-006? " + "я" * 8001
        settings = {"LLM_BASE_URL": "http://127.0.0.1:8000/v1", "LLM_MODEL": "synthetic"}
        for overflow_on in (1, 2):
            with self.subTest(overflow_on=overflow_on), patch.dict(os.environ, settings, clear=True), \
                    patch("jira_agent.llm.http.client.HTTPConnection") as gateway, \
                    patch("builtins.input", side_effect=[question, "/exit"]), redirect_stdout(io.StringIO()) as output:
                connection = gateway.return_value
                response = connection.getresponse.return_value.__enter__.return_value

                def request(method, path, body, headers):
                    payload = json.loads(body)
                    self.assertEqual(json.loads(payload["messages"][1]["content"])["question"], question)
                    self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
                    if connection.request.call_count == overflow_on:
                        response.status = 400
                        response.read.return_value = b'{"error":{"code":"context_length_exceeded"}}'
                    else:
                        response.status = 200
                        response.read.return_value = json.dumps({"choices": [{
                            "finish_reason": "stop",
                            "message": {"content": '{"view":"detail","ref":"DEMO-006"}'},
                        }]}).encode()

                connection.request.side_effect = request
                self.assertEqual(main(["--jira-chat"]), 0)
                self.assertEqual(connection.request.call_count, overflow_on)
                self.assertIn("Превышено окно контекста модели", output.getvalue())
                self.assertEqual("Подтверждённая работа DEMO-141" in output.getvalue(), overflow_on == 2)

    def test_offline_demo_does_not_prompt_or_configure_the_llm(self):
        output = io.StringIO()
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(output), \
                patch("builtins.input", side_effect=AssertionError("Interactive prompt")), \
                patch("jira_agent.llm.LLMClient.from_environment", side_effect=AssertionError("LLM")):
            self.assertEqual(main(["--offline-demo"]), 0)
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

    def test_explicit_issue_key_takes_priority_over_previous_number(self):
        model = scripted_model([("detail", "DEMO-001"), ("detail", 1), ("detail", 1)])
        chat = TaskChat(DemoChatData(), model)
        self.assertIn("[1] DEMO-001", chat.reply("Почему DEMO-001?"))

        reply = chat.reply("Почему demo-002?")
        self.assertIn("[1] DEMO-002", reply)
        self.assertNotIn("DEMO-001", reply)
        self.assertIn("[1] DEMO-002", chat.reply("Почему первая?"))

    def test_ambiguous_or_out_of_scope_keys_do_not_fall_back_to_previous_issue(self):
        model = scripted_model([("detail", "DEMO-1"), ("detail", 1), ("detail", 1)])
        chat = TaskChat(self.data, model)
        chat.reply("Почему DEMO-1?")
        self.wire.calls.clear()

        for question in ("Почему DEMO-2 и DEMO-3?", "Почему OTHER-1?"):
            with self.subTest(question=question), self.assertRaises(Clarify):
                chat.reply(question)
        self.assertEqual(self.wire.calls, [])

    def test_unknown_task_and_write_request_have_distinct_messages(self):
        data = Mock(wraps=DemoChatData())
        model = scripted_model([("detail", 1), ("read_only", None)])
        chat = TaskChat(data, model)
        chat.keys = ["DEMO-001"]

        with self.assertRaisesRegex(Clarify, r"^Задачи DEMO-999 нет в текущей очереди\.$"):
            chat.reply("Кто исполнитель demo-999?")
        self.assertEqual(chat.reply("Можешь назначить DEMO-002 на Анну Смирнову?"),
                         "Чат работает только на чтение. Здесь можно посмотреть исполнителя и основания назначения.")
        data.valid_key.assert_called_once_with("DEMO-999")
        data.detail.assert_not_called()
        data.search.assert_not_called()
        self.assertEqual(chat.keys, ["DEMO-001"])
        self.assertEqual(model.complete.call_count, 2)

    def test_composition_failure_preserves_local_report_and_followup(self):
        data = DemoChatData()
        question = "Почему DEMO-001?"
        plan = '{"view":"detail","ref":"DEMO-001"}'
        baseline = Mock()
        baseline.complete.side_effect = [plan, "{}"]
        expected = TaskChat(data, baseline).reply(question)

        for failure in (CompletionTruncated(), LLMError("llm_unavailable"), "not JSON"):
            with self.subTest(failure=failure):
                model = Mock()
                model.complete.side_effect = [plan, failure, '{"view":"detail","ref":1}', "{}"]
                chat = TaskChat(data, model)
                self.assertEqual(chat.reply(question), expected)
                self.assertEqual(model.complete.call_count, 2)
                self.assertEqual(chat.reply("Почему первая?"), expected)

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

    def test_unknown_assignment_is_reported_until_manual_review(self):
        model = Mock()
        model.choose.return_value = json.loads(decision())
        with scenario(model) as (worker, wire):
            wire.result_error = JiraUnavailable()
            result, = worker.once()
            self.assertEqual(result["status"], "unknown")
            chat = TaskChat(ChatData(self.reader, REVIEWER, "DEMO", "", worker.db),
                            scripted_model([("waiting", None)] * 3))
            self.assertIn("итог записи пока неизвестен", chat.reply("Что ожидает?"))
            self.assertEqual(worker.db.execute("SELECT state FROM operations").fetchone(), ("pending",))
            worker.once()
            self.assertIn("итог записи пока неизвестен", chat.reply("А сейчас?"))
            worker.settings.mode_file.write_text("off")
            review_mcp_operation(worker.settings, worker.reader, worker.db, DUTY, "duty",
                                 result["operation"], "assigned", "AUDIT-1")
            self.assertNotIn("итог записи пока неизвестен", chat.reply("А сейчас?"))
            self.assertEqual(wire.assignment_calls, [(KEY, "anna")])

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

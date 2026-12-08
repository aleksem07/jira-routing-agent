import io
import json
import os
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .__main__ import main
from .demo import distribute_synthetic, load_data
from .llm import CompletionTruncated, JiraChatModel, LLMClassifier, SyntheticAssignmentModel


MANUAL_RECOMMENDATION = "Уточните недостающие данные."


def completion(payload, **choice_fields):
    return text_completion(json.dumps(payload), **choice_fields)


def text_completion(text, **choice_fields):
    choice = {"finish_reason": "stop", "message": {"content": text}}
    choice.update(choice_fields)
    return json.dumps({"choices": [choice]}).encode()


class LLMTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("jira_agent.llm.http.client.HTTPSConnection")
        self.connect = patcher.start()
        self.addCleanup(patcher.stop)
        self.connection = self.connect.return_value
        self.response = self.connection.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.settings = {"LLM_BASE_URL": "https://example.test/v1/",
                         "LLM_MODEL": "test-local-model",
                         "LLM_API_KEY": ""}

    def preview(self, key):
        output = io.StringIO()
        with patch.dict("os.environ", self.settings, clear=True), redirect_stdout(output):
            self.assertEqual(main(["--llm", "--preview", key]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual((report["attempts"], report["effects"]), (0, []))
        return report

    def reply_to_distribution(self, method, path, body, headers):
        payload = json.loads(json.loads(body)["messages"][1]["content"])
        reply = ({"recommendation": MANUAL_RECOMMENDATION} if "local_reason" in payload else {"decision": "manual"})
        self.response.read.return_value = completion(reply)

    def test_default_command_routes_the_synthetic_queue_through_the_model(self):
        payloads = []
        clock = 0

        def wait(seconds):
            nonlocal clock
            clock += seconds

        def request(method, path, body, headers):
            self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
            envelope = json.loads(body)
            self.assertNotIn("tools", envelope)
            self.assertEqual(envelope["chat_template_kwargs"], {"enable_thinking": False})
            messages = envelope["messages"]
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            payload = json.loads(messages[1]["content"])
            payloads.append(payload)
            if len(payloads) == 2:
                self.assertEqual(payload["label"], ["grant", "vpn"])
                self.assertEqual(set(payload["candidates"]), {"C1"})
                choice = {"decision": "assign", "candidate": "C1",
                          "sources": [work["id"] for work in payload["candidates"]["C1"][:2]]}
                self.response.read.return_value = completion(choice)
            else:
                self.reply_to_distribution(method, path, body, headers)

        self.connection.request.side_effect = request
        output = io.StringIO()
        with patch.dict("os.environ", self.settings, clear=True), redirect_stdout(output), \
                patch("jira_agent.llm_limit.monotonic", side_effect=lambda: clock), \
                patch("jira_agent.demo.sleep", side_effect=wait) as sleep_mock, \
                patch("jira_agent.jira_read.JiraReader._request", side_effect=AssertionError("Jira called")) as jira:
            self.assertEqual(main([]), 0)
        jira.assert_not_called()
        sleep_mock.assert_not_called()
        self.assertEqual(len(payloads), 17)
        reviews = [payload for payload in payloads if "local_reason" in payload]
        self.assertEqual(Counter(payload["local_reason"] for payload in reviews), {
            "unclear_request": 6, "history_incomplete": 1, "no_eligible_employee": 1, "no_confirmed_experience": 2,
        })
        self.assertEqual(payloads[0]["local_reason"], "history_incomplete")
        for payload in reviews:
            self.assertEqual(set(payload), {"description", "local_reason"})
        for payload in (payload for payload in payloads if "local_reason" not in payload):
            self.assertEqual(set(payload), {"label", "candidates"})
            self.assertNotIn("DEMO", json.dumps(payload))
            for candidate, works in payload["candidates"].items():
                self.assertRegex(candidate, r"^C[1-9]\d*$")
                for work in works:
                    self.assertEqual(set(work), {"id", "completed_at"})
                    self.assertRegex(work["id"], r"^S[1-9]\d*$")
        report = output.getvalue()
        self.assertEqual(sum(line.startswith("DEMO-") for line in report.splitlines()), 30)
        self.assertIn("DEMO-003 → Илья", report)
        self.assertIn("DEMO-002 → ручной разбор (неполная история).", report)
        self.assertEqual(report.count("Рекомендация: " + MANUAL_RECOMMENDATION), 10)
        self.assertIn("Обработано 30. Назначено 1. На ручной разбор 29. Ошибок 0.", report)

    def test_preview_requires_key_before_any_data_or_model_is_loaded(self):
        with patch("jira_agent.__main__.load_data") as load, patch("jira_agent.__main__._configured_client") as client:
            for args in (["--preview", ""], ["--llm", "--preview", "   "]):
                with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    main(args)
                self.assertEqual(error.exception.code, 2)
            load.assert_not_called()
            client.assert_not_called()

    def test_distribution_refuses_lower_ranked_candidate_and_ties(self):
        data = load_data()
        data["issues"] = [issue for issue in data["issues"] if issue["key"] in {"DEMO-006", "DEMO-005"}]
        model = SyntheticAssignmentModel("http://127.0.0.1/v1", "test")

        def choose(messages, **options):
            candidates = json.loads(messages[1]["content"])["candidates"]
            worker = min(candidates, key=lambda uid: len(candidates[uid]))
            return json.dumps({"decision": "assign", "candidate": worker, "sources": [candidates[worker][0]["id"]]})

        with patch.object(model, "complete", side_effect=choose):
            results = distribute_synthetic(data, model)["cases"]
        self.assertEqual({row["key"]: row["reason"] for row in results},
                         {"DEMO-006": "llm_rank_disagreement", "DEMO-005": "tie"})
        for row in results:
            self.assertEqual((row["status"], row["assignee"], row["attempts"], row["effects"]),
                             ("manual", None, 0, []))

    def test_manual_review_models_cannot_assign_a_locally_blocked_issue(self):
        for reply, expected_error in [
            (completion({"recommendation": MANUAL_RECOMMENDATION}), None),
            (completion({"decision": "assign", "candidate": "C1", "sources": ["S1"]}), "llm_invalid_response"),
            (completion({"recommendation": "Действие\nещё действие"}), "llm_invalid_response"),
            (completion({}, finish_reason="length"), "llm_invalid_response"),
        ]:
            with self.subTest(expected_error=expected_error):
                data = load_data()
                data["issues"] = [issue for issue in data["issues"] if issue["key"] == "DEMO-002"]
                self.response.read.return_value = reply
                report = distribute_synthetic(data, SyntheticAssignmentModel(self.settings["LLM_BASE_URL"], "test"))
                case, = report["cases"]
                self.assertEqual((case["status"], case["reason"]), ("manual", "history_incomplete"))
                self.assertEqual((case["assignee"], case["attempts"], case["effects"]), (None, 0, []))
                self.assertEqual(case.get("review_error"), expected_error)
                self.assertEqual(case.get("recommendation"), MANUAL_RECOMMENDATION if expected_error is None else None)
                self.assertEqual(report["errors"], int(expected_error is not None))

    def test_distribution_uses_explicit_settings_then_environment_then_local_dotenv(self):
        self.connection.request.side_effect = self.reply_to_distribution
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text("LLM_BASE_URL=https://default.example.test/v1\nLLM_MODEL=dotenv\n",
                                       encoding="utf-8")
            (root / "explicit.conf").write_text("LLM_BASE_URL=https://explicit.example.test/v1\nLLM_MODEL=explicit\n",
                                               encoding="utf-8")
            previous = Path.cwd()
            os.chdir(root)
            try:
                cases = [([], {}, "dotenv", "default.example.test"),
                         ([], self.settings, "test-local-model", "example.test"),
                         (["--env-file", "explicit.conf"], self.settings, "explicit", "explicit.example.test")]
                for args, environment, model, host in cases:
                    with self.subTest(model=model), patch.dict("os.environ", environment, clear=True), \
                            patch("jira_agent.llm_limit.monotonic", side_effect=count(step=60)):
                        output = io.StringIO()
                        with redirect_stdout(output):
                            self.assertEqual(main(["--json", *args]), 0)
                        self.assertEqual(json.loads(output.getvalue())["model"], model)
                        self.assertEqual(self.connect.call_args.args[0], host)
                with patch.dict("os.environ", {"LLM_MODEL": "incomplete"}, clear=True), \
                        redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as failure:
                    main([])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("Проверьте LLM_BASE_URL и LLM_MODEL", errors.getvalue())
                (root / ".env").unlink()
                with patch.dict("os.environ", {}, clear=True), redirect_stderr(io.StringIO()) as errors, \
                        self.assertRaises(SystemExit) as failure:
                    main([])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("Укажите LLM_BASE_URL и LLM_MODEL", errors.getvalue())
            finally:
                os.chdir(previous)

    def test_distribution_waits_for_the_rolling_quota_and_continues_after_gateway_error(self):
        clock = 0
        started = []

        def wait(seconds):
            nonlocal clock
            clock += seconds

        def request(*args):
            started.append(clock)
            if len(started) == 1:
                raise TimeoutError("synthetic gateway timeout")
            self.reply_to_distribution(*args)

        self.connection.request.side_effect = request
        with patch.dict("os.environ", self.settings, clear=True), \
                patch("jira_agent.llm_limit.MAX_MODEL_CALLS", 10), \
                patch("jira_agent.llm_limit.monotonic", side_effect=lambda: clock), \
                patch("jira_agent.demo.sleep", side_effect=wait) as sleep_mock, \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--json"]), 1)
        sleep_mock.assert_called_once_with(60)
        self.assertEqual(started, [0] * 10 + [60] * 7)
        report = json.loads(output.getvalue())
        self.assertEqual((report["total"], report["errors"]), (30, 1))
        cases = {case["key"]: case for case in report["cases"]}
        self.assertEqual(cases["DEMO-002"]["review_error"], "llm_unavailable")
        for key in ("DEMO-001", "DEMO-002"):
            self.assertEqual((cases[key]["assignee"], cases[key]["attempts"], cases[key]["effects"]), (None, 0, []))
        self.assertTrue(all(call.kwargs["timeout"] == 60 for call in self.connect.call_args_list))

    def test_distribution_counts_the_gateway_compatibility_retry_in_the_quota(self):
        clock = 0
        requests = []

        def wait(seconds):
            nonlocal clock
            clock += seconds

        def request(method, path, body, headers):
            payload = json.loads(body)
            requests.append((clock, payload))
            self.response.status = 400 if len(requests) == 1 else 200
            self.reply_to_distribution(method, path, body, headers)

        self.connection.request.side_effect = request
        with patch.dict("os.environ", self.settings, clear=True), \
                patch("jira_agent.llm_limit.monotonic", side_effect=lambda: clock), \
                patch("jira_agent.demo.sleep", side_effect=wait) as sleep_mock, \
                patch("jira_agent.llm_limit.MAX_MODEL_CALLS", 10), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--json"]), 0)
        sleep_mock.assert_called_once_with(60)
        self.assertEqual([start for start, _ in requests], [0] * 10 + [60] * 8)
        self.assertEqual(requests[0][1]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(requests[0][1]["messages"], requests[1][1]["messages"])
        self.assertTrue(all("chat_template_kwargs" not in body for _, body in requests[1:]))
        report = json.loads(output.getvalue())
        self.assertEqual((report["total"], report["manual"], report["errors"]), (30, 30, 0))

    def test_distribution_quota_uses_the_http_send_after_preparation(self):
        clock = 0
        started = []

        def wait(seconds):
            nonlocal clock
            clock += seconds

        def connect(*args, **kwargs):
            if not started:
                wait(2)
            return self.connection

        def request(*args):
            started.append(clock)
            if len(started) == 1:
                wait(1)
            self.reply_to_distribution(*args)

        self.connect.side_effect = connect
        self.connection.request.side_effect = request
        with patch.dict("os.environ", self.settings, clear=True), \
                patch("jira_agent.llm_limit.monotonic", side_effect=lambda: clock), \
                patch("jira_agent.llm_limit.MAX_MODEL_CALLS", 10), \
                patch("jira_agent.demo.sleep", side_effect=wait), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--json"]), 0)
        self.assertEqual(started, [2] + [3] * 9 + [63] * 7)
        self.assertTrue(all(sum(start <= t < start + 60 for t in started) <= 10 for start in started))

    def test_offline_demo_preserves_the_original_checks_without_gateway_settings(self):
        with patch.dict("os.environ", {}, clear=True), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--offline-demo", "--json"]), 0)
        report = json.loads(output.getvalue())
        self.assertTrue(report["passed"])
        self.assertEqual((report["mode"], report["evaluation"]["matched"], len(report["probes"])), ("synthetic", 30, 8))
        self.connect.assert_not_called()

    def test_jira_chat_retries_without_unsupported_template_option_once(self):
        for status in (400, 422):
            with self.subTest(status=status):
                client = JiraChatModel(self.settings["LLM_BASE_URL"], "test")
                options = []

                def request(method, path, body, headers):
                    options.append(json.loads(body).get("chat_template_kwargs"))
                    self.response.status = status if options[-1] else 200
                    self.response.read.return_value = text_completion("{}")

                self.connection.request.side_effect = request
                for _ in range(2):
                    self.assertEqual(client.complete([], max_tokens=2048), "{}")
                self.assertEqual(options, [{"enable_thinking": False}, None, None])

    def test_jira_chat_rejects_truncation_even_if_content_looks_complete(self):
        self.response.read.return_value = text_completion('{"view":"waiting","ref":null}', finish_reason="length")
        client = JiraChatModel(self.settings["LLM_BASE_URL"], "test")
        with self.assertRaises(CompletionTruncated):
            client.complete([], max_tokens=2048)
        self.connection.request.assert_called_once()

    def test_confirmed_label_keeps_the_candidate_and_sends_only_the_description(self):
        self.response.read.return_value = completion({"label": "grant_gitlab"})
        report = self.preview("DEMO-006")
        self.assertEqual(report["llm"], "confirmed")
        self.assertEqual(report["proposal"]["candidate"], "olga")
        self.connect.assert_called_once_with("example.test", None, timeout=30)
        self.connection.request.assert_called_once()
        method, path, body, headers = self.connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertNotIn("Authorization", headers)
        request = json.loads(body)
        self.assertNotIn("tools", request)
        self.assertEqual([message["role"] for message in request["messages"]], ["system", "user"])
        self.assertEqual(set(json.loads(request["messages"][1]["content"])), {"description"})
        self.assertNotIn("DEMO-006", body.decode())

    def test_public_template_configures_a_loopback_model_without_a_key(self):
        template = Path(__file__).resolve().parents[1] / "env.example"
        entries = [line.removeprefix("# ") for line in template.read_text(encoding="utf-8").splitlines()
                   if line.startswith("# LLM_")]
        self.assertCountEqual([entry.split("=", 1)[0] for entry in entries], self.settings)
        self.assertIn("LLM_API_KEY=", entries)
        self.response.read.return_value = text_completion("OK")
        output = io.StringIO()
        with TemporaryDirectory() as directory:
            settings = Path(directory) / "settings.txt"
            settings.write_text("\n".join(entries), encoding="utf-8")
            with patch("jira_agent.llm.http.client.HTTPConnection", return_value=self.connection) as connect, \
                    redirect_stdout(output):
                self.assertEqual(main(["--env-file", str(settings), "--ask", "OK"]), 0)
        connect.assert_called_once_with("127.0.0.1", 8000, timeout=30)
        self.connect.assert_not_called()
        method, path, _, headers = self.connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertNotIn("Authorization", headers)
        self.assertEqual(output.getvalue(), "OK\n")

    def test_bidi_controls_and_tags_go_to_manual_review_without_llm_or_jira_writes(self):
        self.response.read.return_value = completion({"label": "grant_gitlab"})
        codepoints = (0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F),
                      *range(0x2066, 0x206A), 0xE0000, 0xE0001, 0xE0061, 0xE007F)
        for codepoint in codepoints:
            with self.subTest(codepoint=f"U+{codepoint:04X}"):
                data = load_data()
                issue = next(issue for issue in data["issues"] if issue["key"] == "DEMO-006")
                issue["text"] += " " + chr(codepoint)
                with patch("jira_agent.__main__.load_data", return_value=data):
                    report = self.preview("DEMO-006")
                self.assertEqual(report["llm"], "llm_hidden_unicode")
                self.assertEqual(report["proposal"], {"status": "manual", "reason": "llm_hidden_unicode"})
                self.connect.assert_not_called()
                self.connection.request.assert_not_called()

    def test_other_invisible_characters_still_allow_llm_confirmation(self):
        self.response.read.return_value = completion({"label": "grant_gitlab"})
        data = load_data()
        issue = next(issue for issue in data["issues"] if issue["key"] == "DEMO-006")
        issue["text"] += " \u200b\u2764\ufe0f"
        with patch("jira_agent.__main__.load_data", return_value=data):
            report = self.preview("DEMO-006")
        self.assertEqual(report["llm"], "confirmed")
        self.assertEqual(report["proposal"]["candidate"], "olga")
        self.connection.request.assert_called_once()

    def test_terminal_request_accepts_text_and_stdin_without_loading_jira(self):
        prompt = "Ответь одним словом"
        self.settings["LLM_API_KEY"] = "synthetic-authorization-marker"
        self.response.read.return_value = text_completion("ОК\x1b")
        for value in (prompt, "-"):
            with self.subTest(value=value):
                output = io.StringIO()
                with patch.dict("os.environ", self.settings, clear=True), redirect_stdout(output):
                    with patch("sys.stdin", io.StringIO(prompt)), patch("jira_agent.__main__.load_data") as load:
                        self.assertEqual(main(["--ask", value]), 0)
                        load.assert_not_called()
                self.assertEqual(output.getvalue(), "ОК\n")
                method, path, body, headers = self.connection.request.call_args.args
                self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
                request = json.loads(body)
                self.assertEqual(request["messages"], [{"role": "user", "content": prompt}])
                self.assertEqual(request["model"], self.settings["LLM_MODEL"])
                self.assertEqual(request["max_tokens"], 4096)
                self.assertEqual(headers["Authorization"], "Bearer " + self.settings["LLM_API_KEY"])
                self.assertNotIn("response_format", request)
                self.assertNotIn("tools", request)

    def test_terminal_request_reports_http_error_without_printing_body(self):
        self.response.status = 401
        errors, output = io.StringIO(), io.StringIO()
        with patch.dict("os.environ", self.settings, clear=True), redirect_stderr(errors), redirect_stdout(output):
            self.assertEqual(main(["--ask", "Проверка"]), 1)
        self.assertIn("HTTP 401", errors.getvalue())
        self.assertEqual(output.getvalue(), "")
        self.response.read.assert_not_called()

    def test_ask_reads_long_stdin_and_accepts_a_large_cyrillic_reply(self):
        question = "ф" * 24_001
        reply = "я" * 10_000
        raw = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": reply}}]},
                         ensure_ascii=False).encode()
        self.assertGreater(len(raw), 16_384)
        self.response.read.side_effect = lambda limit: raw[:limit]
        with patch.dict("os.environ", self.settings, clear=True), patch("sys.stdin", io.StringIO(question)), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--ask", "-", "--max-tokens", "10000"]), 0)
        request = json.loads(self.connection.request.call_args.args[2])
        self.assertEqual(request["messages"], [{"role": "user", "content": question}])
        self.assertEqual(request["max_tokens"], 10_000)
        self.response.read.assert_called_once_with(256 * 1024 + 1)
        self.assertEqual(output.getvalue(), reply + "\n")

    def test_max_tokens_only_accepts_valid_terminal_overrides(self):
        for args in (["--ask", "OK", "--max-tokens", "0"], ["--chat", "--max-tokens", "10001"],
                     ["--jira-chat", "--max-tokens", "4096"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
                main(args)
            self.assertEqual(failure.exception.code, 2)
        self.connect.assert_not_called()

    def test_ask_explains_context_overflow_without_exposing_the_gateway_body(self):
        self.response.status = 400
        self.response.read.return_value = b'{"error":{"code":"context_length_exceeded","message":"raw gateway detail"}}'
        with patch.dict("os.environ", self.settings, clear=True), redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(main(["--ask", "Проверка"]), 1)
        self.assertIn("Превышено окно контекста модели", errors.getvalue())
        self.assertNotIn("raw gateway detail", errors.getvalue())
        self.connection.request.assert_called_once()

    def test_chat_keeps_both_turns_in_the_same_session(self):
        self.response.read.side_effect = [text_completion("Первый ответ"), text_completion("Второй ответ")]
        output = io.StringIO()
        with patch.dict("os.environ", self.settings, clear=True), redirect_stdout(output):
            with patch("sys.stdin", io.StringIO("Первый вопрос\n\nУточнение\n/exit\nЛишний ввод\n")):
                self.assertEqual(main(["--chat"]), 0)
        requests = [json.loads(call.args[2])["messages"] for call in self.connection.request.call_args_list]
        self.assertEqual(requests, [
            [{"role": "user", "content": "Первый вопрос"}],
            [
                {"role": "user", "content": "Первый вопрос"},
                {"role": "assistant", "content": "Первый ответ"},
                {"role": "user", "content": "Уточнение"},
            ],
        ])
        self.assertIn("Второй ответ", output.getvalue())

    def test_chat_keeps_running_after_gateway_error_and_exits_at_eof(self):
        self.connection.request.side_effect = [None, TimeoutError, None]
        self.response.read.side_effect = [text_completion("Первый ответ"), text_completion("Ответ на уточнение")]
        errors, output = io.StringIO(), io.StringIO()
        with patch.dict("os.environ", self.settings, clear=True), redirect_stdout(output), redirect_stderr(errors):
            with patch("sys.stdin", io.StringIO("Первый вопрос\nСбойный вопрос\nУточнение\n")):
                self.assertEqual(main(["--chat"]), 0)
        self.assertIn("llm_unavailable", errors.getvalue())
        self.assertIn("Ответ на уточнение", output.getvalue())
        self.assertEqual(json.loads(self.connection.request.call_args.args[2])["messages"], [
            {"role": "user", "content": "Первый вопрос"},
            {"role": "assistant", "content": "Первый ответ"},
            {"role": "user", "content": "Уточнение"},
        ])

    def test_chat_sends_all_successful_turns_to_the_gateway(self):
        questions = ["a" * 8_001] + [f"Вопрос {index}" for index in range(13)]
        reply = "x" * 2_000
        self.response.read.return_value = text_completion(reply)
        with patch.dict("os.environ", self.settings, clear=True), redirect_stdout(io.StringIO()):
            with patch("sys.stdin", io.StringIO("\n".join(questions + ["/exit", ""]))):
                self.assertEqual(main(["--chat", "--max-tokens", "8192"]), 0)
        self.assertEqual(self.connection.request.call_count, len(questions))
        request = json.loads(self.connection.request.call_args.args[2])
        self.assertEqual(request["max_tokens"], 8192)
        self.assertEqual([message["content"] for message in request["messages"][::2]], questions)
        self.assertEqual(request["messages"][1::2], [{"role": "assistant", "content": reply}] * (len(questions) - 1))

    def test_terminal_request_loads_colon_and_equals_settings(self):
        self.response.read.return_value = text_completion("OK")
        for separator in (": ", "="):
            with self.subTest(separator=separator), TemporaryDirectory() as directory:
                settings = Path(directory) / "settings.txt"
                settings.write_text(
                    "# Synthetic test settings\n\n"
                    f"LLM_BASE_URL{separator}https://example.test/v1/\n"
                    f"LLM_API_KEY{separator}'synthetic#marker'\n"
                    f"LLM_MODEL{separator}\"test-local-model\" # model ID\n",
                    encoding="utf-8-sig",
                )
                output = io.StringIO()
                with redirect_stdout(output), patch.dict("os.environ", {}, clear=True):
                    self.assertEqual(main(["--env-file", str(settings), "--ask", "OK"]), 0)
                self.assertEqual(output.getvalue(), "OK\n")
                self.assertEqual(self.connect.call_args.args[0], "example.test")
                method, path, body, headers = self.connection.request.call_args.args
                self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
                self.assertEqual(json.loads(body)["model"], "test-local-model")
                self.assertEqual(headers["Authorization"], "Bearer synthetic#marker")
                self.assertNotIn(b"synthetic#marker", body)

    def test_preview_uses_file_settings_without_inheriting_a_key(self):
        self.response.read.return_value = completion({"label": "grant_gitlab"})
        with TemporaryDirectory() as directory:
            settings = Path(directory) / "settings.txt"
            settings.write_text("LLM_BASE_URL: https://example.test/v1\nLLM_MODEL: test-model\n",
                                encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output), patch.dict("os.environ", {"LLM_API_KEY": "synthetic-other-key"}, clear=True):
                self.assertEqual(main(["--env-file", str(settings), "--llm", "--preview", "DEMO-006"]), 0)
            self.assertEqual(json.loads(output.getvalue())["llm"], "confirmed")
            self.assertNotIn("Authorization", self.connection.request.call_args.args[3])

    def test_file_error_reports_line_without_printing_settings(self):
        with TemporaryDirectory() as directory:
            settings = Path(directory) / "settings.txt"
            settings.write_text("# comment\nLLM_API_KEY: 'synthetic-unclosed-quote\n", encoding="utf-8")
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
                main(["--env-file", str(settings), "--ask", "OK"])
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("строки 2", errors.getvalue())
            self.assertNotIn("synthetic-unclosed-quote", errors.getvalue())
            self.connect.assert_not_called()

    def test_terminal_request_requires_explicit_settings(self):
        errors = io.StringIO()
        with patch.dict("os.environ", {}, clear=True), redirect_stderr(errors), self.assertRaises(SystemExit) as exit:
            main(["--ask", "Проверка"])
        self.assertEqual(exit.exception.code, 2)
        self.assertIn("Проверьте LLM_BASE_URL и LLM_MODEL", errors.getvalue())
        self.connect.assert_not_called()

    def test_api_key_only_reaches_the_authorization_header(self):
        marker = "synthetic-authorization-marker"
        self.settings["LLM_API_KEY"] = marker
        self.response.read.return_value = completion({"label": "grant_gitlab"})
        report = self.preview("DEMO-006")
        self.assertEqual(report["llm"], "confirmed")
        self.connect.assert_called_once_with("example.test", None, timeout=30)
        self.connection.request.assert_called_once()
        method, path, body, headers = self.connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertEqual(json.loads(body)["model"], self.settings["LLM_MODEL"])
        self.assertEqual(headers["Authorization"], "Bearer " + marker)
        self.assertNotIn(marker.encode(), body)
        self.assertNotIn(marker, json.dumps(report))

    def test_rejects_disagreement_and_untrusted_output(self):
        for reply, reason in [
            (completion({"label": "grant_vpn"}), "llm_disagreement"),
            (completion({"label": "manual"}), "llm_disagreement"),
            (completion({"label": "grant_gitlab", "assignee": "anna"}), "llm_invalid_response"),
            (completion({"label": ["grant_gitlab"]}), "llm_invalid_response"),
            (text_completion('{"label":"grant_gitlab","label":"grant_gitlab"}'), "llm_invalid_response"),
            (completion({"label": "grant_gitlab"}, finish_reason="length"), "llm_invalid_response"),
            (b"{" * 16_385, "llm_invalid_response"),
        ]:
            with self.subTest(reason=reason, size=len(reply)):
                self.response.read.return_value = reply
                report = self.preview("DEMO-006")
                self.assertEqual(report["proposal"], {"status": "manual", "reason": reason})

    def test_rejects_tool_calls_even_with_matching_label(self):
        reply = {
            "finish_reason": "stop",
            "message": {
                "content": json.dumps({"label": "grant_gitlab"}),
                "tool_calls": [{
                    "id": "test-effect",
                    "type": "function",
                    "function": {"name": "assign", "arguments": "{}"},
                }],
            },
        }
        self.response.read.return_value = json.dumps({"choices": [reply]}).encode()

        report = self.preview("DEMO-006")

        self.connection.request.assert_called_once()
        self.assertEqual(report["llm"], "llm_invalid_response")
        self.assertEqual(report["proposal"], {"status": "manual", "reason": "llm_invalid_response"})

    def test_service_timeout_or_redirect_does_not_confirm_a_candidate(self):
        self.connection.request.side_effect = TimeoutError
        self.assertEqual(self.preview("DEMO-006")["llm"], "llm_unavailable")
        self.connection.request.side_effect = None
        self.response.status = 302
        self.assertEqual(self.preview("DEMO-006")["llm"], "llm_unavailable")
        self.assertEqual(self.connect.call_count, 2)

    def test_incomplete_history_stays_in_manual_review_without_a_model_call(self):
        report = self.preview("DEMO-002")
        self.assertEqual(report["llm"], "not_needed")
        self.assertEqual(report["proposal"]["reason"], "history_incomplete")
        self.connect.assert_not_called()

    def test_rejects_unsafe_urls(self):
        for url in ("http://example.test/v1", "https://user@example.test/v1",
                    "https://example.test/v1?query=value", "file:///example"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                LLMClassifier(url, "model")

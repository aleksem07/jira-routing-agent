import io
import json
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .__main__ import main
from .llm import LLMClassifier, _read_env_file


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

    def test_confirmed_label_keeps_the_candidate_and_sends_only_the_description(self):
        self.response.read.return_value = completion({"label": "revoke_vpn"})
        report = self.preview("EDU-001")
        self.assertEqual(report["llm"], "confirmed")
        self.assertEqual(report["proposal"]["candidate"], "anna")
        self.connect.assert_called_once_with("example.test", None, timeout=30)
        self.connection.request.assert_called_once()
        method, path, body, headers = self.connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertNotIn("Authorization", headers)
        request = json.loads(body)
        self.assertNotIn("tools", request)
        self.assertEqual(set(json.loads(request["messages"][1]["content"])), {"description"})
        self.assertNotIn("EDU-001", body.decode())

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

    def test_chat_drops_old_complete_turns_when_context_grows(self):
        questions = ["a" * 7_000, "b" * 7_000, "c" * 7_000]
        reply = "x" * 6_000
        self.response.read.return_value = text_completion(reply)
        with patch.dict("os.environ", self.settings, clear=True), redirect_stdout(io.StringIO()):
            with patch("sys.stdin", io.StringIO("\n".join(questions + ["/exit", ""]))):
                self.assertEqual(main(["--chat"]), 0)
        self.assertEqual(json.loads(self.connection.request.call_args.args[2])["messages"], [
            {"role": "user", "content": questions[1]},
            {"role": "assistant", "content": reply},
            {"role": "user", "content": questions[2]},
        ])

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
        self.response.read.return_value = completion({"label": "revoke_vpn"})
        with TemporaryDirectory() as directory:
            settings = Path(directory) / "settings.txt"
            settings.write_text("LLM_BASE_URL: https://example.test/v1\nLLM_MODEL: test-model\n",
                                encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output), patch.dict("os.environ", {"LLM_API_KEY": "synthetic-other-key"}, clear=True):
                self.assertEqual(main(["--env-file", str(settings), "--llm", "--preview", "EDU-001"]), 0)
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
        self.response.read.return_value = completion({"label": "revoke_vpn"})
        report = self.preview("EDU-001")
        self.assertEqual(report["llm"], "confirmed")
        self.connect.assert_called_once_with("example.test", None, timeout=30)
        self.connection.request.assert_called_once()
        method, path, body, headers = self.connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertEqual(json.loads(body)["model"], self.settings["LLM_MODEL"])
        self.assertEqual(headers["Authorization"], "Bearer " + marker)
        self.assertNotIn(marker.encode(), body)
        self.assertNotIn(marker, json.dumps(report))

    def test_public_template_has_example_settings_without_a_key(self):
        template = Path(__file__).resolve().parents[1] / "env.example"
        self.assertFalse(template.is_symlink())
        lines = template.read_text(encoding="utf-8-sig").splitlines()
        assignments = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
        self.assertEqual(len(assignments), len(self.settings))
        settings = _read_env_file(template)
        self.assertEqual(settings.keys(), self.settings.keys())
        key = settings["LLM_API_KEY"]
        self.assertTrue(not key or re.fullmatch(r"<[A-Za-z][A-Za-z _-]*>", key) is not None,
                        "env.example must leave the API key empty or use a placeholder in angle brackets")
        if settings["LLM_BASE_URL"] or settings["LLM_MODEL"]:
            try:
                LLMClassifier(settings["LLM_BASE_URL"], settings["LLM_MODEL"])
            except ValueError:
                self.fail("env.example must provide a valid example endpoint and model together")

    def test_rejects_disagreement_and_untrusted_output(self):
        for reply, reason in [
            (completion({"label": "grant_vpn"}), "llm_disagreement"),
            (completion({"label": "manual"}), "llm_disagreement"),
            (completion({"label": "revoke_vpn", "assignee": "anna"}), "llm_invalid_response"),
            (completion({"label": ["revoke_vpn"]}), "llm_invalid_response"),
            (completion({"label": "revoke_vpn"}, finish_reason="length"), "llm_invalid_response"),
            (b"{" * 16_385, "llm_invalid_response"),
        ]:
            with self.subTest(reason=reason, size=len(reply)):
                self.response.read.return_value = reply
                report = self.preview("EDU-001")
                self.assertEqual(report["proposal"], {"status": "manual", "reason": reason})

    def test_service_timeout_or_redirect_does_not_confirm_a_candidate(self):
        self.connection.request.side_effect = TimeoutError
        self.assertEqual(self.preview("EDU-001")["llm"], "llm_unavailable")
        self.connection.request.side_effect = None
        self.response.status = 302
        self.assertEqual(self.preview("EDU-001")["llm"], "llm_unavailable")
        self.assertEqual(self.connect.call_count, 2)

    def test_incomplete_history_stays_in_manual_review_without_a_model_call(self):
        report = self.preview("EDU-002")
        self.assertEqual(report["llm"], "not_needed")
        self.assertEqual(report["proposal"]["reason"], "history_incomplete")
        self.connect.assert_not_called()

    def test_rejects_unsafe_urls(self):
        for url in ("http://example.test/v1", "https://user@example.test/v1",
                    "https://example.test/v1?query=value", "file:///example"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                LLMClassifier(url, "model")

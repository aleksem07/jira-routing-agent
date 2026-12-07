"""Loopback model fixture and command-level checks for the Docker stand."""
import argparse
import json
import os
import re
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from wsgiref.simple_server import make_server

from . import local_web
from .llm import LLMClient, SyntheticAssignmentModel


class StandTests(unittest.TestCase):
    lan = "en0: flags=8863<UP,RUNNING>\n\tinet 10.0.50.113 netmask 0xffff0000\n\tstatus: active\n"
    vpn = "utun4: flags=8051<UP,RUNNING>\n\tinet 10.224.224.40 --> 10.224.224.40 netmask 0xfffffc00\n"
    routes = "default link#21 UCSg utun4\ndefault 10.0.0.1 UGScIg en0\n"

    def test_vpn_precedes_lan_and_admits_routed_peer(self):
        from scripts.docker_stand import select_binding

        binding = select_binding(self.lan + self.vpn, self.routes)
        self.assertEqual(binding.endpoint, "10.224.224.40:8767")
        self.assertTrue(binding.allows("10.226.83.29", binding.endpoint, None))
        self.assertTrue(binding.allows("10.224.225.170", binding.endpoint, f"http://{binding.endpoint}"))
        self.assertFalse(binding.allows("10.226.83.30", binding.endpoint, None))
        self.assertFalse(binding.allows("10.226.83.29", "other.test:8767", None))
        self.assertFalse(binding.allows("10.226.83.29", binding.endpoint, "http://other.test"))

    def test_lan_fallback_uses_new_address_and_its_netmask(self):
        from scripts.docker_stand import select_binding

        binding = select_binding(self.lan.replace("10.0.50.113", "10.0.50.120"), self.routes)
        self.assertEqual(binding.endpoint, "10.0.50.120:8767")
        self.assertTrue(binding.allows("10.0.51.10", binding.endpoint, None))
        self.assertFalse(binding.allows("10.226.83.29", binding.endpoint, None))
        with self.assertRaises(ValueError):
            select_binding(self.lan.replace("status: active", "status: inactive"), self.routes)

    def test_image_contains_hermes_plugin(self):
        from hermes_plugin import register

        from .hermes import register as register_jira

        self.assertIs(register, register_jira)
        manifest = Path(__file__).resolve().parents[1] / "hermes_plugin" / "plugin.yaml"
        self.assertIn("mcp>=1.26,<2", manifest.read_text(encoding="utf-8"))


def choose_candidate(candidates):
    def rank(works):
        return len(works), max(work["completed_at"] for work in works)

    ordered = sorted(candidates.items(), key=lambda item: rank(item[1]), reverse=True)
    if not ordered or (len(ordered) > 1 and rank(ordered[0][1]) == rank(ordered[1][1])):
        return {"decision": "manual"}
    candidate, works = ordered[0]
    return {"decision": "assign", "candidate": candidate, "sources": [work["id"] for work in works]}


def fixture_reply(messages):
    if messages[0]["role"] != "system":
        questions = [message["content"] for message in messages if message["role"] == "user"]
        if len(questions) > 1 and "сосна" in questions[0].lower():
            return "сосна"
        return "OK"
    data = json.loads(messages[-1]["content"])
    if "candidates" in data:
        return choose_candidate(data["candidates"])
    if "local_reason" in data:
        return {"recommendation": "Уточните недостающие данные."}
    if "description" in data:
        return {"label": "revoke_vpn"}
    if "claims" in data:
        return {"headings": {}, "answer": data["claims"][0] if data["claims"] else ""}
    question = data["question"]
    if "переназнач" in question.lower():
        return {"view": "read_only", "ref": None}
    if "согласован" in question.lower():
        return {"view": "waiting", "ref": None}
    if re.search(r"DEMO-\d+", question):
        return {"view": "detail", "ref": 1}
    return {"view": "summary", "ref": None}


class Gateway(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 256 * 1024:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            reply = fixture_reply(data["messages"])
        except (ValueError, KeyError, TypeError, IndexError, RecursionError):
            self.send_error(400)
            return
        content = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        body = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def running(server):
    with server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def assert_equal(observed, expected, context):
    if observed != expected:
        raise RuntimeError(f"{context}: expected {expected!r}, got {observed!r}")


def check_commands():
    environment = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT") if name in os.environ}

    def run(module, *flags, stdin=None):
        process = subprocess.run([sys.executable, "-B", "-m", module, *flags], env=environment,
                                 input=stdin, text=True, capture_output=True, timeout=180)
        if process.returncode:
            raise RuntimeError(f"{module} {flags}: exit {process.returncode}\n{process.stderr.strip()}")
        return process.stdout

    with running(ThreadingHTTPServer(("127.0.0.1", 0), Gateway)) as gateway, TemporaryDirectory() as directory:
        base_url = f"http://127.0.0.1:{gateway}/v1"
        settings = Path(directory) / "llm.conf"
        settings.write_text(f"LLM_BASE_URL={base_url}\nLLM_MODEL=docker-fixture\n", encoding="utf-8")
        flags = ("--env-file", str(settings))

        assert_equal(run("jira_agent", *flags, "--ask", "Ответь OK").strip(), "OK", "CLI ask")
        preview = json.loads(run("jira_agent", "--preview", "DEMO-001"))
        assert_equal(preview["proposal"]["candidate"], "anna", "CLI preview")
        for key, decision in (("DEMO-001", "confirmed"), ("DEMO-002", "not_needed")):
            preview = json.loads(run("jira_agent", *flags, "--llm", "--preview", key))
            assert_equal((preview["llm"], preview["attempts"], preview["effects"]), (decision, 0, []), key)
        transcript = run("jira_agent", *flags, "--chat",
                         stdin="Запомни слово сосна.\nКакое слово?\n/exit\n")
        if "сосна" not in transcript:
            raise RuntimeError("CLI chat did not preserve the previous turn")
        transcript = run("jira_agent", *flags, "--jira-chat",
                         stdin="Почему DEMO-001?\nПочему DEMO-002?\nЧто ждёт согласования?\nПереназначь DEMO-001\n/exit\n")
        for text in ("Подтверждённая работа DEMO-101", "история работ неполна", "На согласовании", "только на чтение"):
            if text not in transcript:
                raise RuntimeError(f"Jira chat did not show {text!r}")

        offline = json.loads(run("jira_agent", "--offline-demo", "--json"))
        assert_equal((offline["passed"], offline["evaluation"]["matched"], len(offline["probes"])),
                     (True, 30, 8), "offline demo")
        baseline = json.loads(run("jira_agent.evaluation", "jira_agent/data/holdout.json"))
        auto = json.loads(run("jira_agent.evaluation", "jira_agent/data/auto-holdout.json", "--auto", *flags))
        if not baseline["results"] or not auto["results"] or auto.get("auto_model") != "docker-fixture":
            raise RuntimeError("Evaluation commands did not produce both reports")
        assignment = json.loads(run("jira_agent.test_assign", *flags))
        assert_equal((assignment["passed"], assignment["observed"]),
                     (True, {"DEMO-1": "anna", "DEMO-2": "ilya"}), "assignment fixture")
        print("CLI, chats, previews, offline demo, evaluation and simulated assignments passed.", flush=True)

        server = make_server("127.0.0.1", 0, None, server_class=local_web.WebServer,
                             handler_class=local_web.RequestHandler)
        app = local_web.create_app(LLMClient(base_url, "docker-fixture"),
                                   lambda: SyntheticAssignmentModel(base_url, "docker-fixture"), server.server_port)
        server.set_app(app)
        with running(server) as port:
            def request(path, data=None):
                connection = HTTPConnection("127.0.0.1", port, timeout=180)
                try:
                    if data is None:
                        connection.request("GET", path)
                    else:
                        connection.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
                    with connection.getresponse() as response:
                        assert_equal(response.status, 200, path)
                        return response.read()
                finally:
                    connection.close()

            if b"/api/distribute" not in request("/"):
                raise RuntimeError("The local page is missing the distribution action")
            assert_equal(json.loads(request("/api/ask", {"question": "Ответь OK"})), {"answer": "OK"}, "web ask")
            with ThreadPoolExecutor(2) as pool:
                cli = pool.submit(run, "jira_agent", *flags, "--json")
                web = pool.submit(request, "/api/distribute", {})
                report = json.loads(cli.result())
                report.pop("model")
                assert_equal(json.loads(web.result()), report, "CLI and web reports")
            assert_equal([report[key] for key in ("total", "assigned", "manual", "errors")],
                         [30, 18, 12, 0], "distribution counts")
            print("HTTP page and both actions passed. CLI and web matched on all 30 cases.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "serve"))
    parser.add_argument("--env-file", default="/run/secrets/llm.conf")
    args = parser.parse_args(argv)
    if args.action == "check":
        check_commands()
    else:
        with running(ThreadingHTTPServer(("127.0.0.1", 8770), Gateway)):
            local_web.main(["--bind", "0.0.0.0", "--env-file", args.env_file])


if __name__ == "__main__":
    main()

"""Loopback model fixture and command-level checks for the Docker stand."""
import argparse
import hashlib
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
from time import sleep
from wsgiref.simple_server import make_server

from . import local_web
from .llm import LLMClient, SyntheticAssignmentModel


class StandTests(unittest.TestCase):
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
        from .model import LocalModel
        return {"label": "_".join(LocalModel().classify(data["description"]) or ("manual",))}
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
        preview = json.loads(run("jira_agent", "--preview", "DEMO-006"))
        assert_equal(preview["proposal"]["candidate"], "olga", "CLI preview")
        for key, decision in (("DEMO-006", "confirmed"), ("DEMO-002", "not_needed")):
            preview = json.loads(run("jira_agent", *flags, "--llm", "--preview", key))
            assert_equal((preview["llm"], preview["attempts"], preview["effects"]), (decision, 0, []), key)
        transcript = run("jira_agent", *flags, "--chat",
                         stdin="Запомни слово сосна.\nКакое слово?\n/exit\n")
        if "сосна" not in transcript:
            raise RuntimeError("CLI chat did not preserve the previous turn")
        transcript = run("jira_agent", *flags, "--jira-chat",
                         stdin="Почему DEMO-006?\nПочему DEMO-002?\nЧто ждёт согласования?\nПереназначь DEMO-001\n/exit\n")
        for text in ("Подтверждённая работа DEMO-141", "история работ неполна", "На согласовании", "только на чтение"):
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
        from scripts.docker_stand import Relay, RelayServer
        tokens = {name: name * 8 for name in ("reader", "first")}
        credentials = local_web.Credentials([
            dict(subject=name, role="reader" if name == "reader" else "operator",
                 sha256=hashlib.sha256(token.encode()).hexdigest()) for name, token in tokens.items()])
        app = local_web.create_app(LLMClient(base_url, "docker-fixture"),
                                   lambda: SyntheticAssignmentModel(base_url, "docker-fixture"), server.server_port,
                                   credentials, directory)
        server.set_app(app)
        proxy = RelayServer(("127.0.0.1", 0), Relay)
        proxy.upstream = f"127.0.0.1:{server.server_port}"
        with running(server), running(proxy) as port:
            def request(path, data=None, token=None, status=200, target=port):
                connection = HTTPConnection("127.0.0.1", target, timeout=240)
                try:
                    if data is None:
                        connection.request("GET", path)
                    else:
                        headers = {"Content-Type": "application/json"}
                        if token:
                            headers["Authorization"] = "Bearer " + token
                        connection.request("POST", path, json.dumps(data), headers)
                    with connection.getresponse() as response:
                        assert_equal(response.status, status, path)
                        if status == 429:
                            assert int(response.getheader("Retry-After")) >= 1
                        return response.read()
                finally:
                    connection.close()

            if b"/api/distribute" not in request("/"):
                raise RuntimeError("The local page is missing the distribution action")
            for target in (port, server.server_port):
                for token in (None, "invalid" * 8):
                    request("/api/ask", {"question": "test"}, token, 401, target)
                    request("/api/distribute", {}, token, 401, target)
                request("/api/distribute", {}, tokens["reader"], 403, target)
            with ThreadPoolExecutor(42) as pool:
                cli = pool.submit(run, "jira_agent", *flags, "--json")
                web = pool.submit(request, "/api/distribute", {}, tokens["first"])
                # Wait until this run has acquired admission, including on slow hosts.
                for _ in range(500):
                    if list(Path(directory).glob("*.jsonl")):
                        break
                    sleep(.01)
                others = [pool.submit(request, "/api/distribute", {}, tokens["first"], 429) for _ in range(39)]
                assert_equal(json.loads(request("/api/ask", {"question": "OK"}, tokens["reader"])), {"answer": "OK"}, "chat")
                if web.done():
                    raise RuntimeError("Distribution finished before chat")
                for other in others:
                    other.result()
                report = json.loads(cli.result())
                public = json.loads(web.result())
                assert_equal(public, local_web.public_report(report, public["run_id"]), "public CLI projection")
            assert_equal([report[key] for key in ("total", "assigned", "manual", "errors")],
                         [30, 7, 23, 0], "distribution counts")
            print("HTTP page and both actions passed. CLI and web matched on all 30 cases.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "serve"))
    parser.add_argument("--env-file", default="/run/secrets/llm.conf")
    parser.add_argument("--dataset-file")
    parser.add_argument("--dataset-version", default=local_web.CURRENT_DATASET)
    args = parser.parse_args(argv)
    if args.action == "check":
        check_commands()
    else:
        with running(ThreadingHTTPServer(("127.0.0.1", 8770), Gateway)):
            local_web.main(["--env-file", args.env_file,
                            "--access-file", "/run/secrets/access.json", "--audit-dir", "/audit",
                            "--dataset-version", args.dataset_version] +
                           (["--dataset-file", args.dataset_file] if args.dataset_file else []),
                           bind="0.0.0.0" if Path("/.dockerenv").exists() else "127.0.0.1")


if __name__ == "__main__":
    main()

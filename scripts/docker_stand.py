"""Start the local Docker test stand on a loopback address."""
import argparse
import hashlib
import json
import secrets
import os
import re
import signal
import stat
import subprocess
import sys
from fcntl import flock, LOCK_EX
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import sleep


CONTAINER = "jira-routing-web"
LABEL = "io.jira-routing.test-stand"
LOOPBACK = "127.0.0.1"
UPSTREAM = "127.0.0.1:8766"
PORT = 8767
ROUTES = {("GET", "/"), ("POST", "/api/ask"), ("POST", "/api/distribute")}


class RelayServer(ThreadingHTTPServer):
    request_queue_size = 64


class Relay(BaseHTTPRequestHandler):
    timeout = 8

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def forward(self):
        endpoint = f"{LOOPBACK}:{self.server.server_port}"
        if (self.client_address[0] != LOOPBACK or self.headers.get("Host") not in (endpoint, f"localhost:{self.server.server_port}")
                or self.headers.get("Origin") not in (None, "http://" + self.headers.get("Host", ""))):
            self.send_error(403)
            return
        if (self.command, self.path) not in ROUTES:
            self.send_error(404)
            return
        headers = {}
        body = None
        if self.command == "POST":
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                self.send_error(415)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 32 * 1024 or self.headers.get("Transfer-Encoding"):
                    raise ValueError
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError
            except (OSError, ValueError):
                self.send_error(400)
                return
            headers = {"Content-Type": "application/json", "Origin": f"http://{self.server.upstream}"}
            if self.headers.get("Authorization"):
                headers["Authorization"] = self.headers["Authorization"]
        connection = HTTPConnection(self.server.upstream, timeout=245)
        try:
            connection.request(self.command, self.path, body, headers)
            with connection.getresponse() as response:
                payload = response.read(2 * 1024 * 1024 + 1)
                status = response.status
                forwarded = [(name, response.getheader(name)) for name in ("WWW-Authenticate", "Retry-After")
                             if response.getheader(name) is not None]
                content_type = response.getheader("Content-Type", "application/octet-stream")
            if len(payload) > 2 * 1024 * 1024:
                raise ValueError
        except (OSError, ValueError, HTTPException):
            self.send_error(502)
            return
        finally:
            connection.close()
        self.send_response(status)
        for name, value in forwarded:
            self.send_header(name, value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


def docker(*args):
    return subprocess.run(["docker", *args], text=True, capture_output=True)


def inspect_container():
    result = docker("inspect", "--type", "container", "--format",
                    '{{index .Config.Labels "' + LABEL + '"}}|{{.Config.Image}}|{{.State.Running}}|{{index .Config.Labels "io.jira-routing.config"}}', CONTAINER)
    if result.returncode:
        if "No such" in result.stderr:
            return None
        raise RuntimeError(result.stderr.strip())
    label, image, running, config = result.stdout.strip().split("|")
    if label != "true":
        raise RuntimeError(f"Имя {CONTAINER} уже занято контейнером, созданным отдельно от этой команды.")
    return image, running == "true", config


def stop_proxy(state):
    pid_file = state / "proxy.pid"
    if not pid_file.exists():
        return
    pid = int(pid_file.read_text())
    command = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
    if f"{Path(__file__).resolve()} relay" in command:
        os.kill(pid, signal.SIGTERM)
        for _ in range(25):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            sleep(0.1)
    pid_file.unlink()


def wait_for_page(endpoint, proxy=None):
    for _ in range(40):
        if proxy is not None and proxy.poll() is not None:
            break
        connection = HTTPConnection(endpoint, timeout=1)
        try:
            connection.request("GET", "/")
            with connection.getresponse() as response:
                if response.status == 200 and b"/api/distribute" in response.read():
                    return
        except (OSError, HTTPException):
            pass
        finally:
            connection.close()
        sleep(0.25)
    raise RuntimeError(f"Страница на {endpoint} не ответила. Проверьте журнал стенда.")


def start(state, dataset_version):
    access = state / "access.json"
    if not access.is_file():
        raise ValueError("Сначала выпустите персональный токен командой issue.")
    audit = state / "audit"
    audit.mkdir(mode=0o700, exist_ok=True)
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", "origin/main", "HEAD"])
    if ancestor.returncode:
        raise RuntimeError("Перед запуском синхронизируйте ветку с origin/main и пересоберите образ.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    image = f"jira-routing-agent:{revision}"
    result = docker("image", "inspect", "--format", '{{index .Config.Labels "org.opencontainers.image.revision"}}', image)
    if result.returncode or result.stdout.strip() != revision:
        raise RuntimeError(f"Сначала соберите тестовый образ {image} из этого коммита.")
    from_path = state / "dataset.json"
    dataset = subprocess.check_output(["git", "show", f"{dataset_version}:jira_agent/data/dataset.json"])
    config_id = hashlib.sha256(access.read_bytes() + dataset).hexdigest()
    previous = inspect_container()
    if previous != (image, True, config_id):
        if previous is not None:
            removed = docker("stop" if previous[1] else "rm", CONTAINER)
            if removed.returncode:
                raise RuntimeError(removed.stderr.strip())
        from_path.write_bytes(dataset)
        config = state / "llm.conf"
        config.write_text("LLM_BASE_URL=http://127.0.0.1:8770/v1\nLLM_MODEL=docker-fixture\n", encoding="utf-8")
        config.chmod(0o600)
        result = docker("run", "--rm", "-d", "--init", "--name", CONTAINER, "--label", f"{LABEL}=true",
                        "--label", f"io.jira-routing.config={config_id}", "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777",
                        "--user", f"{os.getuid()}:{os.getgid()}", "-p", f"{UPSTREAM}:8766",
                        "--mount", f"type=bind,src={config},dst=/run/secrets/llm.conf,readonly",
                        "--mount", f"type=bind,src={access},dst=/run/secrets/access.json,readonly",
                        "--mount", f"type=bind,src={audit},dst=/audit",
                        "--mount", f"type=bind,src={from_path},dst=/run/dataset.json,readonly",
                        "--entrypoint", "python", image, "-B", "-m", "jira_agent.test_stand", "serve",
                        "--dataset-version", dataset_version, "--dataset-file", "/run/dataset.json")
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
    wait_for_page(UPSTREAM)
    stop_proxy(state)
    with (state / "proxy.log").open("a", encoding="utf-8") as log:
        proxy = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "relay"],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    try:
        wait_for_page(f"{LOOPBACK}:{PORT}", proxy)
    except BaseException:
        if proxy.poll() is None:
            proxy.terminate()
            proxy.wait(timeout=5)
        raise
    (state / "proxy.pid").write_text(str(proxy.pid), encoding="utf-8")
    print(f"http://{LOOPBACK}:{PORT}/")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    start_cmd = actions.add_parser("start")
    start_cmd.add_argument("--dataset-version", choices=("3b477bf", "39b03f6"), default="3b477bf")
    actions.add_parser("stop")
    actions.add_parser("relay", help=argparse.SUPPRESS)
    issue = actions.add_parser("issue")
    issue.add_argument("subject")
    issue.add_argument("role", choices=("reader", "operator"))
    args = parser.parse_args(argv)
    if args.action == "relay":
        with RelayServer((LOOPBACK, PORT), Relay) as server:
            server.upstream = UPSTREAM
            server.serve_forever()
        return
    os.umask(0o077)
    state = Path(f"/tmp/jira-routing-docker-{os.getuid()}")
    try:
        state.mkdir(mode=0o700, exist_ok=True)
        metadata = state.lstat()
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
            raise ValueError(f"Нужен закрытый каталог {state} с правами 0700.")
        if args.action == "issue":
            if not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", args.subject):
                raise ValueError("Некорректный ID пользователя")
            path = state / "access.json"
            with (state / "credentials.lock").open("a") as lock:
                flock(lock, LOCK_EX)
                rows = json.loads(path.read_text()) if path.exists() else []
                token = secrets.token_urlsafe(32)
                rows = [r for r in rows if r["subject"] != args.subject]
                rows.append(dict(subject=args.subject, role=args.role, sha256=hashlib.sha256(token.encode()).hexdigest()))
                pending = state / "access.next"
                pending.write_text(json.dumps(rows), encoding="utf-8")
                pending.replace(path)
            print(token)
        elif args.action == "start":
            start(state, args.dataset_version)
        else:
            stop_proxy(state)
            if inspect_container() is not None:
                result = docker("stop", CONTAINER)
                if result.returncode:
                    raise RuntimeError(result.stderr.strip())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Docker-стенд: {error}\n")


if __name__ == "__main__":
    main()

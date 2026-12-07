"""Start the local Docker test stand on one macOS VPN or LAN address."""
import argparse
import ipaddress
import os
import re
import signal
import stat
import subprocess
import sys
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import sleep


CONTAINER = "jira-routing-web"
LABEL = "io.jira-routing.test-stand"
VPN = ipaddress.IPv4Network("10.224.224.0/22")
VPN_PEER = ipaddress.IPv4Network("10.226.83.29/32")
UPSTREAM = "127.0.0.1:8766"
PORT = 8767
ROUTES = {("GET", "/"), ("POST", "/api/ask"), ("POST", "/api/distribute")}


@dataclass(frozen=True)
class Binding:
    address: str
    networks: tuple

    @property
    def endpoint(self):
        return f"{self.address}:{PORT}"

    def allows(self, peer, host, origin):
        return (any(ipaddress.IPv4Address(peer) in network for network in self.networks)
                and host == self.endpoint and origin in (None, f"http://{self.endpoint}"))


def select_binding(ifconfig, routes):
    interfaces = {}
    for block in re.split(r"(?=^\w+: flags=)", ifconfig, flags=re.MULTILINE):
        device = re.match(r"(\w+): flags=", block)
        address = re.search(r"^\s*inet (\S+)(?: --> \S+)? netmask (0x[0-9a-f]+)", block, re.MULTILINE)
        if not device or not address or "status: inactive" in block:
            continue
        ip, mask = address.groups()
        interfaces[device[1]] = ipaddress.IPv4Interface(f"{ip}/{ipaddress.IPv4Address(int(mask, 16))}")
    for name, interface in interfaces.items():
        if name.startswith("utun") and interface.ip in VPN:
            return Binding(str(interface.ip), (VPN, VPN_PEER))
    for line in routes.splitlines():
        columns = line.split()
        if len(columns) < 4 or columns[0] != "default" or not columns[3].startswith("en"):
            continue
        interface = interfaces.get(columns[3])
        if interface and interface.ip.is_private and not interface.ip.is_link_local:
            return Binding(str(interface.ip), (interface.network,))
    raise ValueError("Нет IPv4 корпоративного VPN или активного Ethernet/Wi-Fi с локальным маршрутом.")


class Relay(BaseHTTPRequestHandler):
    timeout = 8

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def forward(self):
        if not self.server.binding.allows(self.client_address[0], self.headers.get("Host"), self.headers.get("Origin")):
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
            headers = {"Content-Type": "application/json", "Origin": f"http://{UPSTREAM}"}
        connection = HTTPConnection(UPSTREAM, timeout=2100)
        try:
            connection.request(self.command, self.path, body, headers)
            with connection.getresponse() as response:
                payload = response.read(2 * 1024 * 1024 + 1)
                status = response.status
                content_type = response.getheader("Content-Type", "application/octet-stream")
            if len(payload) > 2 * 1024 * 1024:
                raise ValueError
        except (OSError, ValueError, HTTPException):
            self.send_error(502)
            return
        finally:
            connection.close()
        self.send_response(status)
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
                    '{{index .Config.Labels "' + LABEL + '"}}|{{.Config.Image}}|{{.State.Running}}', CONTAINER)
    if result.returncode:
        if "No such" in result.stderr:
            return None
        raise RuntimeError(result.stderr.strip())
    label, image, running = result.stdout.strip().split("|")
    if label != "true":
        raise RuntimeError(f"Имя {CONTAINER} уже занято контейнером, созданным отдельно от этой команды.")
    return image, running == "true"


def stop_proxy(state):
    pid_file = state / "proxy.pid"
    if not pid_file.exists():
        return
    pid = int(pid_file.read_text())
    command = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
    if f"{Path(__file__).resolve()} relay " in command:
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


def start(state):
    binding = select_binding(subprocess.check_output(["/sbin/ifconfig"], text=True),
                             subprocess.check_output(["netstat", "-rn", "-f", "inet"], text=True))
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", "origin/main", "HEAD"])
    if ancestor.returncode:
        raise RuntimeError("Перед запуском синхронизируйте ветку с origin/main и пересоберите образ.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    image = f"jira-routing-agent:{revision}"
    result = docker("image", "inspect", "--format", '{{index .Config.Labels "org.opencontainers.image.revision"}}', image)
    if result.returncode or result.stdout.strip() != revision:
        raise RuntimeError(f"Сначала соберите тестовый образ {image} из этого коммита.")
    previous = inspect_container()
    if previous != (image, True):
        if previous is not None:
            removed = docker("stop" if previous[1] else "rm", CONTAINER)
            if removed.returncode:
                raise RuntimeError(removed.stderr.strip())
        config = state / "llm.conf"
        config.write_text("LLM_BASE_URL=http://127.0.0.1:8770/v1\nLLM_MODEL=docker-fixture\n", encoding="utf-8")
        config.chmod(0o600)
        result = docker("run", "--rm", "-d", "--init", "--name", CONTAINER, "--label", f"{LABEL}=true",
                        "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777",
                        "--user", f"{os.getuid()}:{os.getgid()}", "-p", f"{UPSTREAM}:8766",
                        "--mount", f"type=bind,src={config},dst=/run/secrets/llm.conf,readonly",
                        "--entrypoint", "python", image, "-B", "-m", "jira_agent.test_stand", "serve")
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
    wait_for_page(UPSTREAM)
    stop_proxy(state)
    with (state / "proxy.log").open("a", encoding="utf-8") as log:
        proxy = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "relay", binding.address,
                                  *(str(network) for network in binding.networks)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    try:
        wait_for_page(binding.endpoint, proxy)
    except BaseException:
        if proxy.poll() is None:
            proxy.terminate()
            proxy.wait(timeout=5)
        raise
    (state / "proxy.pid").write_text(str(proxy.pid), encoding="utf-8")
    print(f"http://{binding.endpoint}/")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("start")
    actions.add_parser("stop")
    relay = actions.add_parser("relay", help=argparse.SUPPRESS)
    relay.add_argument("address", type=ipaddress.IPv4Address)
    relay.add_argument("networks", type=ipaddress.IPv4Network, nargs="+")
    args = parser.parse_args(argv)
    if args.action == "relay":
        binding = Binding(str(args.address), args.networks)
        with ThreadingHTTPServer((binding.address, PORT), Relay) as server:
            server.binding = binding
            server.serve_forever()
        return
    os.umask(0o077)
    state = Path(f"/tmp/jira-routing-docker-{os.getuid()}")
    try:
        state.mkdir(mode=0o700, exist_ok=True)
        metadata = state.lstat()
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
            raise ValueError(f"Нужен закрытый каталог {state} с правами 0700.")
        if args.action == "start":
            start(state)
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

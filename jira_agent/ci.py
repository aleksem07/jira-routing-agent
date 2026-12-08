"""Offline checks for the Jira routing pilot. Run from the repository root."""

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "jira_agent"
CONTRACT_TEST = "jira_agent.test_router.RouterTests.test_partial_history_zero_writes"
CONTRACT_MESSAGE = "EARS-INCOMPLETE-ZERO-WRITES"
CONTRACT_FILES = ("__init__.py", "gateway.py", "model.py", "router.py", "test_router.py")
CHILD_ENV = {"PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL"}

# Review new runtime network access explicitly. Existing network imports are
# limited to the adapters and the HTTP entry points.
NETWORK_OR_PROCESS_MODULES = {
    "aiohttp", "ctypes", "ftplib", "grpc", "http.client", "http.server", "httpx",
    "multiprocessing", "requests", "smtplib", "socket", "ssl", "subprocess",
    "urllib.request", "urllib3", "websocket", "websockets", "wsgiref.simple_server", "xmlrpc.client",
}
NETWORK_EXCEPTIONS = {
    "atlassian_mcp.py": {"httpx.AsyncClient", "httpx.Timeout", "ssl"},
    "llm.py": {"http.client"},
    "jira_read.py": {"http.client"},
    "message_gateway.py": {"http.client"},
    "local_web.py": {"wsgiref.simple_server.WSGIRequestHandler", "wsgiref.simple_server.WSGIServer",
                     "wsgiref.simple_server.make_server"},
    "pilot.py": {"wsgiref.simple_server.WSGIRequestHandler", "wsgiref.simple_server.make_server"},
}
UNSAFE_CALLS = {
    "asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell",
    "asyncio.open_connection", "asyncio.start_server", "builtins.eval", "builtins.exec",
    "os.popen", "os.posix_spawn", "os.posix_spawnp", "os.system", "pickle.load",
    "pickle.loads", "shelve.open",
}


def _blocked_module(name):
    return any(name == prefix or name.startswith(prefix + ".")
               for prefix in NETWORK_OR_PROCESS_MODULES)


def _call_name(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, "builtins." + node.id)
    if isinstance(node, ast.Attribute):
        return _call_name(node.value, aliases) + "." + node.attr
    return ""


def check_runtime_sources():
    findings = []
    checked = 0
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name.startswith("test_") or path == PACKAGE / "ci.py":
            continue
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        aliases = {}
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for entry in node.names:
                if isinstance(node, ast.Import):
                    name = entry.name
                    aliases[entry.asname or name.split(".")[0]] = (
                        name if entry.asname else name.split(".")[0]
                    )
                elif not node.level:
                    name = node.module + "." + entry.name
                    aliases[entry.asname or entry.name] = name
                else:
                    continue
                allowed = NETWORK_EXCEPTIONS.get(path.relative_to(PACKAGE).as_posix(), ())
                if _blocked_module(name) and name not in allowed:
                    findings.append((path, node.lineno, name))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = _call_name(node.func, aliases)
                if name in UNSAFE_CALLS or name.startswith(("os.exec", "os.spawn")):
                    findings.append((path, node.lineno, name))
    if findings:
        details = "\n".join(f"{p.relative_to(ROOT)}:{line}: {name}" for p, line, name in findings)
        raise RuntimeError("Disallowed runtime capabilities:\n" + details)
    print(f"Runtime capability scan: {checked} modules passed.", flush=True)


def _python(args, cwd, required=True):
    env = {name: os.environ[name] for name in os.environ if name.upper() in CHILD_ENV}
    env["PYTHONNOUSERSITE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-B", *args], cwd=cwd, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
    )
    if required:
        print(completed.stdout, end="", flush=True)
        if completed.returncode:
            raise RuntimeError(f"Check failed in {cwd.name}: {' '.join(args)}")
    return completed


def check_mutation():
    args = ["-m", "unittest", "-v", CONTRACT_TEST]
    original = _python(args, ROOT)
    if "Ran 1 test" not in original.stdout:
        raise RuntimeError("The original incomplete-history contract did not run")
    guard = re.compile(
        r'(?m)^([ \t]*)except HistoryIncomplete:\n([ \t]+)return manual\("history_incomplete"\)$'
    )
    with tempfile.TemporaryDirectory(prefix="jira-ci-mutation-") as directory:
        checkout = Path(directory)
        package = checkout / PACKAGE.name
        package.mkdir()
        for name in CONTRACT_FILES:
            shutil.copyfile(PACKAGE / name, package / name)
        router = package / "router.py"
        source = router.read_text(encoding="utf-8")
        mutated, count = guard.subn(r"\1except HistoryIncomplete:\n\2pass  # controlled mutation", source)
        if count != 1:
            raise RuntimeError(f"Expected exactly one incomplete-history guard, found {count}")
        router.write_text(mutated, encoding="utf-8")
        changed = _python(args, checkout, required=False)
    expected_assert = rf"^AssertionError: [1-9][0-9]* != 0 : {CONTRACT_MESSAGE}$"
    observation = re.search(expected_assert, changed.stdout, re.MULTILINE)
    if (changed.returncode != 1 or "Ran 1 test" not in changed.stdout
            or "FAILED (failures=1)" not in changed.stdout
            or observation is None):
        raise RuntimeError("Controlled mutation did not fail the zero-write assertion:\n" + changed.stdout)
    print(f"Mutation caught by {CONTRACT_TEST}: {observation.group()}", flush=True)


def main():
    try:
        check_runtime_sources()
        _python(["-m", "unittest", "discover", "-s", "jira_agent", "-t", ".", "-v"], ROOT)
        check_mutation()
    except (OSError, RuntimeError, subprocess.SubprocessError, SyntaxError) as error:
        print(f"CI failed: {error}", file=sys.stderr)
        return 1
    print("All local checks passed.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

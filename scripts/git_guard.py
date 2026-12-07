"""Verify Git's staged or outgoing objects without scanning the worktree."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PUBLIC_FILES = {
    b".gitignore", b"AGENTS.md", b"README.md", b"INTEGRATION.md", b"env.example",
    b".dockerignore", b"Dockerfile", b"scripts/docker_stand.py",
    b".agents/skills/LICENSE",
    b".agents/skills/jira-performance-review/SKILL.md",
    b".agents/skills/jira-prompts-review/SKILL.md",
    b".agents/skills/jira-security-review/SKILL.md",
    b".agents/skills/jira-spec-check/SKILL.md",
    b".claude/commands/jira-performance-review.md",
    b".claude/commands/jira-prompts-review.md",
    b".claude/commands/jira-security-review.md",
    b".claude/commands/jira-spec-check.md",
    b".githooks/pre-commit", b".githooks/pre-push", b".github/workflows/version.yml",
    b"hermes_plugin/__init__.py", b"hermes_plugin/plugin.yaml",
    b"scripts/git_guard.py", b"scripts/version.py",
    b"jira_agent/data/dataset.json", b"jira_agent/data/expected.json", b"jira_agent/data/holdout.json",
    b"jira_agent/data/auto-holdout.json",
}
# Outgoing checks also verify files tracked by earlier releases.
HISTORICAL_FILES = {
    b"EVIDENCE.md",
    b"jira-extension/src/main/java/routing/AssignmentGate.java",
    b"jira-extension/src/main/java/routing/AssignmentServlet.java",
    b"jira-extension/src/main/resources/atlassian-plugin.xml",
    b"jira-extension/src/test/java/routing/AssignmentGateTest.java",
    b"jira-extension/pom.xml",
}
SOURCE_PATH = re.compile(rb"jira_agent/[A-Za-z0-9_]+\.py")
OBJECT_ID = re.compile(rb"(?:[a-f0-9]{40}|[a-f0-9]{64})")


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)


def verify_tree(entries, verified_blobs, public_files=PUBLIC_FILES):
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, path = entry.split(b"\t", 1)
        mode, *fields = metadata.split()
        if mode not in {b"100644", b"100755"}:
            raise RuntimeError("The Git tree contains a symlink, submodule or unsupported file mode.")
        if path not in public_files and not SOURCE_PATH.fullmatch(path):
            raise RuntimeError("The Git tree contains a path outside the publication allowlist.")
        blob = next(field for field in fields if OBJECT_ID.fullmatch(field))
        if blob in verified_blobs:
            continue
        contents = git("cat-file", "blob", blob.decode("ascii"))
        try:
            contents.decode("utf-8")
        except UnicodeDecodeError:
            raise RuntimeError("Only UTF-8 text files may be published.") from None
        if b"\0" in contents:
            raise RuntimeError("Only UTF-8 text files may be published.")
        verified_blobs.add(blob)


def scan(*args, data=None):
    git_dir = Path(os.fsdecode(git("rev-parse", "--git-common-dir").strip()))
    local_scanner = (git_dir / "gitleaks").resolve()
    scanner = shutil.which("gitleaks") or local_scanner
    if not os.access(scanner, os.X_OK):
        raise RuntimeError("Install Gitleaks 8.24+ to run the Git publication checks.")
    env = os.environ.copy()
    env.pop("GITLEAKS_CONFIG", None)
    env["GITLEAKS_CONFIG_TOML"] = "[extend]\nuseDefault = true\n"
    result = subprocess.run(
        [scanner, *args, "--redact=100", "--exit-code=42", "--no-banner", "--ignore-gitleaks-allow",
         f"--gitleaks-ignore-path={os.devnull}"],
        input=data, stdin=None if data is not None else subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    )
    if result.returncode == 42:
        raise RuntimeError("Gitleaks detected a potential secret in the Git data.")
    if result.returncode:
        raise RuntimeError("Gitleaks failed to complete the scan.")


def verify_outgoing():
    objects = set()
    for line in sys.stdin.buffer:
        _, local_id, _, _ = line.split()
        if not OBJECT_ID.fullmatch(local_id):
            raise RuntimeError("Invalid outgoing Git object.")
        if local_id.strip(b"0"):
            objects.add(local_id.decode("ascii"))
    if not objects:
        return

    commits = {git("rev-parse", "--verify", oid + "^{commit}").strip().decode("ascii")
               for oid in objects}
    verified_blobs = set()
    history_files = PUBLIC_FILES | HISTORICAL_FILES
    for commit in git("rev-list", *sorted(commits)).decode("ascii").splitlines():
        verify_tree(git("ls-tree", "-r", "-z", commit), verified_blobs, history_files)

    # Scan complete reachable history, including changes introduced by a merge.
    revisions = sorted(commits)
    scan("git", "--log-opts=--root -m --full-history " + " ".join(revisions), ".")
    metadata = git("log", "--format=%an %ae%n%cn %ce%n%B", *revisions)
    for tag in sorted(objects - commits):
        metadata += git("cat-file", "tag", tag)
    scan("stdin", data=metadata)


def main():
    try:
        if sys.argv[1:] == ["staged"]:
            verify_tree(git("ls-files", "--stage", "-z"), set())
            scan("git", "--pre-commit", "--staged", ".")
        elif sys.argv[1:] == ["outgoing"]:
            verify_outgoing()
        else:
            raise RuntimeError("Expected 'staged' or 'outgoing'.")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"Git publication check failed: {error}", file=sys.stderr)
        return 1
    print("Git publication check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

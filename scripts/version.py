"""Number every commit introduced to main after the GitHub bootstrap commit."""

import argparse
import re
import subprocess
import sys

BOOTSTRAP_COMMIT = "9837da34dccd139ccd77bcd8c609987f133032c1"
VERSION_TAG = re.compile(r"refs/tags/v0\.0\.[1-9][0-9]*")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).splitlines()


def versions(tip, base):
    first_parent = git("rev-list", "--first-parent", "--reverse", tip)
    if base not in first_parent:
        raise ValueError("The initial GitHub commit is missing from this branch history.")
    commits = []
    previous = base
    for commit in first_parent[first_parent.index(base) + 1:]:
        parents = git("rev-list", "--parents", "-n", "1", commit)[0].split()
        if len(parents) > 2:
            commits.extend(git("rev-list", "--topo-order", "--reverse", commit, "^" + previous))
        else:
            commits.append(commit)
        previous = commit
    return {f"refs/tags/v0.0.{number}": commit for number, commit in enumerate(commits, 1)}


def publish(tags, remote):
    for attempt in range(2):
        output = git("ls-remote", "--refs", "--tags", remote, "refs/tags/v0.0.*")
        existing = {tag: commit for commit, tag in (line.split() for line in output)
                    if VERSION_TAG.fullmatch(tag)}
        for tag in tags.keys() & existing.keys():
            if tags[tag] != existing[tag]:
                raise ValueError(f"{tag} already points to a different commit on {remote}.")
        pending = [f"{commit}:{tag}" for tag, commit in tags.items() if tag not in existing]
        if not pending:
            return
        # Another workflow may publish an overlapping batch after ls-remote.
        result = subprocess.run(["git", "push", "--atomic", remote, *pending], check=bool(attempt))
        if result.returncode == 0:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tip", default="HEAD")
    parser.add_argument("--base", default=BOOTSTRAP_COMMIT)
    parser.add_argument("--publish-to", metavar="REMOTE")
    args = parser.parse_args()
    try:
        tip = git("rev-parse", "--verify", "--end-of-options", args.tip + "^{commit}")[0]
        base = git("rev-parse", "--verify", "--end-of-options", args.base + "^{commit}")[0]
        tags = versions(tip, base)
        if args.publish_to:
            publish(tags, args.publish_to)
        for tag, commit in tags.items():
            print(f"{tag.removeprefix('refs/tags/')} {commit}")
    except (ValueError, subprocess.SubprocessError) as error:
        print(f"Versioning failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

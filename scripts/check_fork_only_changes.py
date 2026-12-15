#!/usr/bin/env python3
"""Check that a change touches, in files older than the fork, only lines the fork added.

Every line the diff from ``--base`` to ``--head`` removes or rewrites in a file that exists at ``--fork-base`` is
blamed at ``--base``: it must come from a commit after the fork base, never from upstream.
"""

import re
import sys
import argparse
import subprocess


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")


def git(*args: str) -> str:
    """Run git and return its output."""
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def exists_at(revision: str, path: str) -> bool:
    """Whether ``path`` exists at ``revision``."""
    return subprocess.run(["git", "cat-file", "-e", f"{revision}:{path}"], capture_output=True).returncode == 0


def old_ranges(base: str, head: str, path: str) -> list[tuple[int, int]]:
    """Return the (start, count) ranges of ``path`` at ``base`` that the diff removes or rewrites."""
    ranges = []
    for line in git("diff", "-U0", "--no-renames", base, head, "--", path).splitlines():
        match = _HUNK.match(line)
        if match is not None:
            count = 1 if match.group(2) is None else int(match.group(2))
            if count:
                ranges.append((int(match.group(1)), count))
    return ranges


def blame(base: str, path: str, start: int, count: int) -> list[tuple[str, int, str]]:
    """Return (commit, line number, text) for each line of the range at ``base``."""
    lines = []
    commit, number = "", 0
    for line in git("blame", "--porcelain", "-L", f"{start},+{count}", base, "--", path).splitlines():
        header = re.match(r"^([0-9a-f]{40}) \d+ (\d+)", line)
        if header is not None:
            commit, number = header.group(1), int(header.group(2))
        elif line.startswith("\t"):
            lines.append((commit, number, line[1:]))
    return lines


def main() -> None:
    """Blame the changed lines of pre-existing files and report those that come from upstream."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fork-base", default="6a40990", help="last upstream commit the fork started from")
    parser.add_argument("--base", default="origin/talker-reasoner", help="revision the change starts from")
    parser.add_argument("--head", default="HEAD", help="revision the change ends at")
    args = parser.parse_args()

    upstream: dict[str, bool] = {}
    changed = git("diff", "--name-only", "--no-renames", args.base, args.head).splitlines()
    violations = 0
    for path in sorted(changed):
        if not exists_at(args.fork_base, path):
            continue
        checked = found = 0
        for start, count in old_ranges(args.base, args.head, path):
            for commit, number, text in blame(args.base, path, start, count):
                if commit not in upstream:
                    ancestor = ["git", "merge-base", "--is-ancestor", commit, args.fork_base]
                    upstream[commit] = subprocess.run(ancestor).returncode == 0
                checked += 1
                if upstream[commit]:
                    found += 1
                    print(f"  {path}:{number} from upstream {commit[:7]}: {text.strip()}")
        print(f"{'FAIL' if found else 'ok'}  {path}: {checked} changed line(s) checked")
        violations += found
    if violations:
        sys.exit(f"{violations} upstream line(s) changed")
    print("All changed lines in pre-existing files come from fork commits.")


if __name__ == "__main__":
    main()

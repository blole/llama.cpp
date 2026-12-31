#!/usr/bin/env python3

# Merges upstream's master into this fork's (blole/thicket#706), run every day
# by .github/workflows/upstream.yml. Ours is upstream's plus what FORK.md
# lists, and is never rewritten.
#
# When upstream's changes conflict with ours, master stays as it was and this
# fails. To solve it, on a branch from master:
#
#   .github/upstream/upstream.py --solve    # merges, and lists the conflicts
#   (solve them, git add)
#   .github/upstream/upstream.py --solved   # commits
#
# and open a pull request. That commit is an ordinary one, with upstream's
# commit in the file `solved`, because a merge doesn't survive GitHub's squash
# or rebase: once it's on master, this script records there that upstream's
# commit is merged, or git would bring up the same conflicts every day.
#
# The token that Actions gives this can't push a branch whose workflow files
# changed, which upstream's do every other day, so they stay as they are on
# master, disabled but for KEPT: they'd run on every pull request, some of them
# on machines we don't have.

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

FORK = "blole/llama.cpp"
UPSTREAM = "https://github.com/ggml-org/llama.cpp.git"
SOLVED = ".github/upstream/solved"
# these stay as they are on master, whatever upstream has there
OURS = [
    ".github/build",
    ".github/inbox",
    ".github/upstream",
    ".github/workflows",
]
# the workflows that run here; add one of upstream's to have it too
KEPT = [
    ".github/workflows/cuda.yml",
    ".github/workflows/inbox.yml",
    ".github/workflows/upstream.yml",
]


def git(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args], check=False, stdout=subprocess.PIPE, text=True
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])}: exit {result.returncode}")
    return result.stdout.strip()


def is_ancestor(commit: str, of: str) -> bool:
    args = ["git", "merge-base", "--is-ancestor", commit, of]
    return subprocess.run(args, check=False).returncode == 0


def github(path: str, method: str = "GET") -> Any:
    request = urllib.request.Request(
        f"https://api.github.com/repos/{FORK}{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
        },
        method=method,
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read() or b"null")


def disable_workflows() -> None:
    """Every one but KEPT, also those that came with a sync since"""
    page = 1
    while found := github(f"/actions/workflows?per_page=100&page={page}")["workflows"]:
        for workflow in found:
            path = workflow["path"]
            # not GitHub's own, whose paths start with dynamic/
            if not path.startswith(".github/workflows/"):
                continue
            action = "enable" if path in KEPT else "disable"
            if (workflow["state"] == "active") != (action == "enable"):
                github(f"/actions/workflows/{workflow['id']}/{action}", method="PUT")
                print(f"{action}d {path}")
        page += 1


def fetch_upstream() -> str:
    # the filter only for a clone that goes away: git keeps it in the config
    lean = ["--filter=blob:none"] if "GITHUB_ACTIONS" in os.environ else []
    git("fetch", "--quiet", *lean, UPSTREAM, "master")
    return git("rev-parse", "FETCH_HEAD")


def merge(upstream: str) -> list[str]:
    """Merge it into what's checked out, without committing, and return the
    files that conflict"""
    ours = git("rev-parse", "HEAD")
    subprocess.run(
        ["git", "merge", "--quiet", "--no-ff", "--no-commit", upstream],
        check=False,
        stdout=subprocess.DEVNULL,
    )
    git("rm", "-r", "-f", "--quiet", "--ignore-unmatch", "--", *OURS)
    git("checkout", ours, "--", *OURS)
    return git("diff", "--name-only", "--diff-filter=U").splitlines()


def record_solved() -> None:
    """Make the upstream commit that a pull request merged by hand a parent of
    master, whose files are already right"""
    solved = Path(SOLVED).read_text().strip() if Path(SOLVED).exists() else ""
    if not solved or is_ancestor(solved, "HEAD"):
        return
    if not is_ancestor(solved, "FETCH_HEAD"):
        raise RuntimeError(f"{SOLVED} names {solved}, which isn't upstream's")
    message = f"upstream : merged up to {solved[:9]}, conflicts solved before"
    commit = git(
        *("commit-tree", "HEAD^{tree}", "-p", "HEAD", "-p", solved, "-m", message)
    )
    git("reset", "--quiet", "--hard", commit)
    print(message)


def daily(push: bool) -> int:
    for role in ("AUTHOR", "COMMITTER"):
        os.environ[f"GIT_{role}_NAME"] = "github-actions[bot]"
        os.environ[f"GIT_{role}_EMAIL"] = (
            "41898282+github-actions[bot]@users.noreply.github.com"
        )
    if push:
        disable_workflows()
    old = git("rev-parse", "HEAD")
    upstream = fetch_upstream()
    record_solved()
    conflicts: list[str] = []
    if is_ancestor(upstream, "HEAD"):
        print(f"upstream's {upstream[:9]} is merged already")
    elif conflicts := merge(upstream):
        git("merge", "--abort")
        print(
            f"::error::upstream's {upstream[:9]} conflicts with ours in "
            f"{', '.join(conflicts)}: solve it as .github/upstream/upstream.py says"
        )
    else:
        git("commit", "--quiet", "-m", f"upstream : merge {upstream[:9]}")
        print(f"merged upstream's {upstream[:9]}")
    if push and git("rev-parse", "HEAD") != old:
        # refused if somebody else's push came first: tomorrow, then
        git("push", "--quiet", "origin", "HEAD:refs/heads/master")
    return 1 if conflicts else 0


def solve() -> int:
    upstream = fetch_upstream()
    conflicts = merge(upstream)
    Path(SOLVED).write_text(f"{upstream}\n")
    git("add", SOLVED)
    print(f"upstream's {upstream[:9]}; solve, git add, then --solved:")
    print("\n".join(conflicts) or "nothing conflicts")
    return 0


def solved() -> int:
    upstream = Path(SOLVED).read_text().strip()
    tree = git("write-tree")
    message = f"upstream : merge {upstream[:9]}, with its conflicts solved"
    commit = git("commit-tree", tree, "-p", "HEAD", "-m", message)
    # not a merge any more, see the top
    git("merge", "--quit")
    git("reset", "--quiet", "--soft", commit)
    print(f"{commit[:9]} {message}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge upstream's master into ours")
    parser.add_argument("--dry-run", action="store_true", help="push nothing")
    parser.add_argument("--solve", action="store_true", help="start on its conflicts")
    parser.add_argument("--solved", action="store_true", help="commit the solution")
    args = parser.parse_args()
    if args.solve:
        return solve()
    if args.solved:
        return solved()
    return daily(push=not args.dry_run)


if __name__ == "__main__":
    sys.exit(main())

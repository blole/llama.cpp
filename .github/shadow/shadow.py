#!/usr/bin/env python3

# Keeps two branches of this fork of llama.cpp (blole/thicket#547), run by
# .github/workflows/shadow.yml:
#
# - shadow is upstream's master plus every open pull request here that comes
#   from a branch of this repository, merged in the order of their numbers.
#   There is no other list: opening a pull request puts it on shadow, closing
#   it takes it off, and an upstream one we want gets a branch and a pull
#   request here, at the commit we looked at. Not those of strangers' forks,
#   which anyone can open: what's on shadow runs on our machines.
# - master is upstream's master plus this script and its workflow, so that pull
#   requests here compare with a recent one.
#
# The token that Actions gives this can't push a branch whose workflow files
# changed, which upstream's do every other day. So shadow has none, and
# master's stay as they are until someone syncs the fork by hand; then this
# needs no other key.
#
# Upstream's workflows would run here on every pull request, some of them on
# machines we don't have, so all but KEPT are disabled, as with the Disable
# workflow button on the Actions page.
#
# Upstream is only followed when shadow's copy is UPSTREAM_AGE old, so that a
# pull request's change comes without a day's worth of upstream's.
#
# A pull request that doesn't merge leaves shadow as it was: it gets a comment,
# and this fails. If it's only upstream's newer commits it doesn't merge with,
# shadow is still made from the older ones.
#
# `python3 .github/shadow/shadow.py --dry-run` in a throwaway clone shows what
# it would do, and pushes nothing.

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORK = "blole/llama.cpp"
UPSTREAM = "https://github.com/ggml-org/llama.cpp.git"
# others for a test
SHADOW = os.environ.get("SHADOW_BRANCH", "shadow")
MASTER = os.environ.get("MASTER_BRANCH", "master")

# what shadow was made from, in it, for the next run and for whoever reads it
CONTENTS = "shadow/contents.txt"
# these stay as they are on master, whatever upstream has there
OURS = [
    ".github/build",
    ".github/shadow",
    ".github/workflows",
]
# the workflows that run here; add one of upstream's to have it too
KEPT = [
    ".github/workflows/cuda.yml",
    ".github/workflows/shadow.yml",
]
# a little under a day, so that the daily run always finds it old enough
UPSTREAM_AGE = 20 * 3600
# finds this script's own comment on a pull request again
MARKER = "<!-- shadow-conflict -->"

README = """\
# shadow

This branch is upstream's `master` plus every open pull request of this repository that comes from one of its own branches, merged in the order of their numbers, and without upstream's workflows.
[contents.txt](contents.txt) says which, and at what commits.
It is made anew by [.github/shadow/shadow.py](https://github.com/blole/llama.cpp/blob/master/.github/shadow/shadow.py) whenever a pull request changes, and once a day for upstream's commits, so never commit to it.

- To put a change on it, open a pull request (a draft will do) with base `master`.
- To take one off, close its pull request.
- For an upstream pull request, push its commit to a branch here and open a pull request for that.
- One that builds on another contains it, and has to be made again when that one is rewritten.

A pull request that no longer merges leaves this branch as it was, and gets a comment that says so.
Each new version also gets a tag, `shadow-<date>-<time>` (UTC), so that a commit something was built from stays.
"""


def log(message: str) -> None:
    print(message, flush=True)


def git(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args], check=False, stdout=subprocess.PIPE, text=True
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])}: exit {result.returncode}")
    return result.stdout.strip()


def github(path: str, method: str = "GET", body: Any = None) -> Any:
    headers = {
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
    }
    # reading works without one, for a dry run
    if token := os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        f"https://api.github.com/repos/{FORK}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers=headers,
        method=method,
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read() or b"null")


@dataclass(frozen=True)
class Pull:
    number: int
    commit: str
    branch: str
    title: str

    def __str__(self) -> str:
        return f"#{self.number} {self.commit} {self.branch} {self.title}"


@dataclass(frozen=True)
class Contents:
    """What a shadow is made of: CONTENTS, read and written"""

    upstream: str
    # when upstream's master was last taken, in seconds since 1970
    taken: int
    pulls: tuple[Pull, ...]

    def __str__(self) -> str:
        lines = [f"upstream {self.upstream} {self.taken}", *map(str, self.pulls)]
        return "\n".join(lines) + "\n"

    def recipe(self) -> tuple[str, list[tuple[int, str]]]:
        """What decides the result: not a title, nor when upstream was taken"""
        return self.upstream, [(pull.number, pull.commit) for pull in self.pulls]

    @staticmethod
    def parse(text: str) -> "Contents | None":
        first, *rest = text.splitlines() or [""]
        if not first.startswith("upstream "):
            return None
        _, upstream, taken = first.split()
        pulls = []
        for line in rest:
            number, commit, branch, title = line.split(" ", 3)
            pulls.append(Pull(int(number[1:]), commit, branch, title))
        return Contents(upstream, int(taken), tuple(pulls))


class Conflict(Exception):
    def __init__(self, pull: Pull, files: list[str], wanted: Contents) -> None:
        super().__init__(f"#{pull.number} doesn't merge: {', '.join(files)}")
        self.pull = pull
        self.files = files
        self.wanted = wanted


def open_pulls() -> tuple[Pull, ...]:
    pulls = []
    page = 1
    while found := github(f"/pulls?state=open&base=master&per_page=100&page={page}"):
        for pull in found:
            head = pull["head"]
            # null once a stranger deleted their fork
            if (head["repo"] or {}).get("full_name") != FORK:
                log(f"#{pull['number']} is from another repository: left out")
                continue
            title = " ".join(pull["title"].split())
            pulls.append(Pull(pull["number"], head["sha"], head["ref"], title))
        page += 1
    return tuple(sorted(pulls, key=lambda pull: pull.number))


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
                log(f"{action}d {path}")
        page += 1


def is_ancestor(commit: str, of: str) -> bool:
    args = ["git", "merge-base", "--is-ancestor", commit, of]
    return subprocess.run(args, check=False).returncode == 0


def make_shadow(wanted: Contents) -> str:
    """Make a shadow of these contents, and return its commit"""
    git("checkout", "--quiet", "--force", "--detach", wanted.upstream)
    for pull in wanted.pulls:
        if is_ancestor(pull.commit, "HEAD"):
            log(f"#{pull.number} {pull.title}: part of what's there already")
            continue
        before = git("rev-parse", "HEAD^{tree}")
        message = f"shadow : merge #{pull.number} {pull.title}"
        merged = subprocess.run(
            ["git", "merge", "--quiet", "--no-ff", "-m", message, pull.commit],
            check=False,
        )
        if merged.returncode != 0:
            files = git("diff", "--name-only", "--diff-filter=U")
            git("merge", "--abort", check=False)
            if not files:
                raise RuntimeError(f"merging #{pull.number} failed without a conflict")
            raise Conflict(pull, files.splitlines(), wanted)
        same = git("rev-parse", "HEAD^{tree}") == before
        log(
            f"#{pull.number} {pull.title}: "
            + ("changes nothing any more, so it can be closed" if same else "merged")
        )
    # only at the end, or a pull request that has upstream's changes to one
    # would conflict
    git("rm", "-r", "--quiet", "--ignore-unmatch", ".github/workflows")
    Path("shadow").mkdir(exist_ok=True)
    Path("shadow/README.md").write_text(README)
    Path(CONTENTS).write_text(str(wanted))
    git("add", "--force", "shadow")
    git("commit", "--quiet", "-m", "shadow : what it is made of")
    return git("rev-parse", "HEAD")


def make_master(upstream: str) -> str:
    """Master brought up to this commit of upstream's, with OURS as they were"""
    old = git("rev-parse", f"origin/{MASTER}")
    if is_ancestor(upstream, old):
        return old
    git("checkout", "--quiet", "--force", "--detach", upstream)
    git("rm", "-r", "--quiet", "--ignore-unmatch", *OURS)
    git("checkout", old, "--", *OURS)
    tree = git("write-tree")
    message = "master : follow upstream"
    return git("commit-tree", "-p", old, "-p", upstream, "-m", message, tree)


def tell_conflicts(conflicts: list[Conflict], pulls: tuple[Pull, ...]) -> None:
    """Comment on the pull request that doesn't merge, and take the comment off
    one that does again"""
    by_number = {c.pull.number: c for c in conflicts}
    for pull in pulls:
        comments = github(f"/issues/{pull.number}/comments?per_page=100")
        comment = next((c for c in comments if MARKER in c["body"]), None)
        conflict = by_number.get(pull.number)
        if conflict is None:
            if comment:
                github(f"/issues/comments/{comment['id']}", method="DELETE")
            continue
        before = [f"#{p.number}" for p in conflict.wanted.pulls]
        before = before[: before.index(f"#{pull.number}")]
        body = "\n".join(
            [
                MARKER,
                f"This doesn't merge into `shadow`: {pull.commit[:10]} on top of "
                f"upstream's {conflict.wanted.upstream[:10]}"
                + (f" and {', '.join(before)}" if before else "")
                + ". Conflicts in:",
                "",
                *(f"- `{file}`" for file in conflict.files),
                "",
                (
                    "Push a version that merges, or close this to take it off "
                    "`shadow`: until then `shadow` can't be made with it. This "
                    "comment goes away once it merges."
                ),
            ]
        )
        if comment is None:
            path = f"/issues/{pull.number}/comments"
            github(path, method="POST", body={"body": body})
        elif comment["body"] != body:
            path = f"/issues/comments/{comment['id']}"
            github(path, method="PATCH", body={"body": body})


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild shadow from the open pull requests"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="push and comment nothing"
    )
    dry_run = parser.parse_args().dry_run
    for role in ("AUTHOR", "COMMITTER"):
        os.environ[f"GIT_{role}_NAME"] = "github-actions[bot]"
        os.environ[f"GIT_{role}_EMAIL"] = (
            "41898282+github-actions[bot]@users.noreply.github.com"
        )

    old = git("rev-parse", "--verify", "--quiet", f"origin/{SHADOW}", check=False)
    current = (
        Contents.parse(git("show", f"{old}:{CONTENTS}", check=False)) if old else None
    )
    pulls = open_pulls()
    if not dry_run:
        disable_workflows()

    bases = []
    if current is None or time.time() - current.taken > UPSTREAM_AGE:
        git("fetch", "--quiet", "--filter=blob:none", UPSTREAM, "master")
        bases.append((git("rev-parse", "FETCH_HEAD"), int(time.time())))
    if current is not None:
        bases.append((current.upstream, current.taken))

    conflicts: list[Conflict] = []
    for upstream, taken in bases:
        wanted = Contents(upstream, taken, pulls)
        if current and current.recipe() == wanted.recipe():
            log(f"{SHADOW} is up to date at {old[:10]}")
            break
        try:
            new = make_shadow(wanted)
        except Conflict as conflict:
            log(f"::error::on upstream's {upstream[:10]}: {conflict}")
            conflicts.append(conflict)
            continue
        tag = f"{SHADOW}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
        log(f"{SHADOW}: {old[:10]} -> {new[:10]} ({tag})")
        refs = [
            f"{new}:refs/heads/{SHADOW}",
            f"{new}:refs/tags/{tag}",
            f"{make_master(upstream)}:refs/heads/{MASTER}",
        ]
        if not dry_run:
            # all or none, and only if nobody moved shadow meanwhile
            lease = f"--force-with-lease=refs/heads/{SHADOW}:{old}"
            git("push", "--quiet", "--atomic", lease, "origin", *refs)
        break
    if not dry_run:
        tell_conflicts(conflicts, pulls)
    return 1 if conflicts else 0


if __name__ == "__main__":
    sys.exit(main())

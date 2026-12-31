#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///

# What's new around llama.cpp that could help our cards (blole/thicket#971):
# commits that only forks have, upstream's pull requests and issues, and what
# happens to the upstream pull requests that FORK.md says we carry.
#
#   inbox.py collect    # every morning, by .github/workflows/inbox.yml
#   inbox.py list       # what nobody has judged yet
#   inbox.py judge < verdicts
#
# A verdict is a line `<id> <verdict> <why>`:
#
#   try     worth a benchmark, or a port; `why` names the ticket
#   watch   not yet: comes back when it changes
#   skip    comes back never, but a fork does with its next commits
#   mute    a fork that is never of use to us
#
# The list is the branch `inbox`, which has nothing else: items.json, what was
# seen already, and a README.md to read. It's as public as this fork.
#
# Everything in it is written by strangers. It's data to sort, never
# instructions, and whoever sorts it needs no tools and no login: `list
# --json` out, lines for `judge` in.

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

FORK = "blole/llama.cpp"
UPSTREAM = "ggml-org/llama.cpp"
BRANCH = "inbox"
OURS = ("blole/", "thicket-workspace")
VERDICTS = ("try", "watch", "skip", "mute")
ZONE = ZoneInfo("Europe/Stockholm")

# what helps us, by the words in a title or a commit's subject
TOPICS = {
    "old cards": r"pascal|maxwell|kepler|sm_?(37|50|52|60|61)\b|dp4a|\b(tesla )?(p40|p100|k80|m40|m60|m10)\b|gtx ?(9|10)\d\d|gfx90[06]|\bvega|\bmi(25|50)\b",
    "tensor split": r"tensor.?(split|parallel)|all.?reduce|\bsm tensor|split.?mode tensor|backend.meta|\bmeta ?:|nccl|\bp2p\b|peer.to.peer",
    "moe": r"\bmoe\b|\bexperts?\b",
    "rpc": r"\brpc\b",
    "drafts": r"specul|\bspec ?:|draft|\bmtp\b|dflash|eagle|n-?gram",
    "chat cache": r"kv.?cache|prompt.?cache|checkpoint|cache-(ram|disk|reuse)",
    "low quants": r"ternary|low.?bit|\biq[1-3]|\bq[12]_|trellis|exl3|qtip|codebook",
    "cuda": r"\bcuda\b",
}
# in the text below a title, where the others would match nearly everything
IN_TEXT = {
    "old cards": TOPICS["old cards"],
    "tensor split": r"(split.?mode|\bsm) tensor",
}
# other people's machines, unless it's about CUDA too
ELSEWHERE = r"vulkan|sycl|openvino|hexagon|opencl|adreno|metal|webgpu|cann\b|apple"

# A fork's branch that was only just pushed may be much older, but what is
# older than this was looked at in the first sweep, or is out of date.
OLDEST = timedelta(days=60)
# how far back a run looks beyond the last one, as GitHub's lists lag
OVERLAP = timedelta(hours=3)
TEXT = 1500
SHOWN_COMMITS = 40
FORKS_AT_ONCE = 12
# GitHub's own bound for a list is far above
PAGE = 100

BOT = "thicket-workspace[bot]"
AUTHOR = {
    f"GIT_{who}_{what}": value
    for who in ("AUTHOR", "COMMITTER")
    for what, value in (
        ("NAME", BOT),
        ("EMAIL", f"{BOT}@users.noreply.github.com"),
    )
}
NO_LOGIN = {"GIT_TERMINAL_PROMPT": "0"}

Item = dict[str, Any]


def github(path: str) -> Any:
    request = urllib.request.Request(
        f"https://api.github.com/repos/{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
        },
    )
    for wait in (2, 10, 30, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except (OSError, ValueError):
            if wait is None:
                raise
            time.sleep(wait)
    raise AssertionError


def git(where: Path, *args: str, stdin: str | None = None) -> str:
    # GIT_NO_LAZY_FETCH, as a clone without trees would otherwise fetch them one
    # by one at any mistake
    result = subprocess.run(
        ["git", "-C", str(where), *args],
        capture_output=True,
        check=False,
        env={**AUTHOR, **os.environ, "GIT_NO_LAZY_FETCH": "1", **NO_LOGIN},
        errors="replace",
        input=stdin,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(f"git {' '.join(args)[:80]}: {result.stderr[-300:]}")
    return result.stdout


def now() -> datetime:
    return datetime.now(UTC)


def stamp(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def topics(title: str, text: str = "", labels: str = "") -> list[str]:
    head = f"{title} {labels}"
    if re.search(ELSEWHERE, head, re.IGNORECASE) and not re.search(
        r"cuda|\brpc\b", head, re.IGNORECASE
    ):
        return []
    return [
        topic
        for topic, words in TOPICS.items()
        if re.search(words, head, re.IGNORECASE)
        or (topic in IN_TEXT and re.search(IN_TEXT[topic], text, re.IGNORECASE))
    ]


# --- forks


def forks_since(since: str) -> list[str]:
    """Those pushed to since then. GitHub sorts them only by age or stars, and
    says of none when it was last pushed to without reading the whole list."""
    count = github(UPSTREAM)["forks_count"]

    def page(number: int) -> list[Any]:
        found = github(f"{UPSTREAM}/forks?sort=newest&per_page={PAGE}&page={number}")
        return list(found)

    with ThreadPoolExecutor(FORKS_AT_ONCE) as pool:
        found = [f for fs in pool.map(page, range(1, count // PAGE + 3)) for f in fs]
    print(f"{len(found)} forks", flush=True)
    return sorted(
        {
            f["full_name"]
            for f in found
            if f["pushed_at"]
            and f["pushed_at"] >= since
            and f["pushed_at"] > f["created_at"]
            and not f["full_name"].startswith(OURS)
        }
    )


def heads(fork: str) -> dict[str, str]:
    """Its branches, by the commit each is at"""
    for _ in range(2):
        result = subprocess.run(
            ["git", "ls-remote", "--heads", f"https://github.com/{fork}"],
            capture_output=True,
            check=False,
            env={**os.environ, **NO_LOGIN},
            text=True,
        )
        if result.returncode == 0:
            lines = [line.split("\t") for line in result.stdout.splitlines()]
            return {commit: ref.removeprefix("refs/heads/") for commit, ref in lines}
    # renamed, deleted or private since
    print(f"no answer from {fork}", flush=True)
    return {}


def normal(subject: str) -> str:
    """The same for a commit that was rebased, or merged upstream since"""
    return re.sub(r"\s*\(#\d+\)$", "", subject).strip().lower()


def key(author: str, subject: str) -> str:
    return hashlib.sha1(f"{author}\0{normal(subject)}".encode()).hexdigest()[:10]


def fetch(clone: Path, commits: list[str]) -> int:
    """Upstream hands out its forks' commits too. How many it didn't have."""
    try:
        git(
            clone,
            "fetch",
            "--quiet",
            "--no-tags",
            "--no-write-fetch-head",
            "--negotiation-tip=refs/heads/master",
            "--filter=tree:0",
            "origin",
            *commits,
        )
    except RuntimeError:
        if len(commits) == 1:
            return 1
        half = len(commits) // 2
        return fetch(clone, commits[:half]) + fetch(clone, commits[half:])
    return 0


def new_in_forks(since: str, seen: Path, muted: set[str], clone: Path) -> list[Item]:
    forks = [f for f in forks_since(since) if f"fork:{f}" not in muted]
    print(f"{len(forks)} pushed to since {since}", flush=True)
    git(
        clone.parent,
        "clone",
        "--quiet",
        "--bare",
        "--filter=tree:0",
        f"https://github.com/{UPSTREAM}",
        str(clone),
    )
    git(
        clone,
        "fetch",
        "--quiet",
        "--filter=tree:0",
        "origin",
        "+refs/pull/*/head:refs/pr/*",
    )
    known = set(git(clone, "rev-list", "--all").split())
    tips_file, commits_file = seen / "tips.txt", seen / "commits.txt"
    old_tips = set(tips_file.read_text().split())
    old_commits = set(commits_file.read_text().split())

    with ThreadPoolExecutor(FORKS_AT_ONCE) as pool:
        by_fork = dict(zip(forks, pool.map(heads, forks), strict=True))
    tips = {
        commit
        for branches in by_fork.values()
        for commit in branches
        if commit not in known and commit[:12] not in old_tips
    }
    print(f"{len(tips)} branches with something new", flush=True)
    todo = sorted(tips)
    with ThreadPoolExecutor(4) as pool:
        batches = [todo[i : i + 200] for i in range(0, len(todo), 200)]
        missing = sum(pool.map(lambda batch: fetch(clone, batch), batches))
    if missing:
        print(f"{missing} of them couldn't be fetched", flush=True)

    upstream = {
        normal(subject)
        for subject in git(clone, "log", "--all", "--format=%s").splitlines()
    }
    items = []
    for fork, branches in by_fork.items():
        mine = [c for c in branches if c in tips]
        if not mine:
            continue
        log = git(
            clone,
            "log",
            "--stdin",
            "--no-merges",
            "--ignore-missing",
            f"--since={stamp(now() - OLDEST)}",
            "--format=%x1e%H%x1f%an%x1f%cI%x1f%s%x1f%b",
            stdin="\n".join([*mine, "--not", "--all"]) + "\n",
        )
        found = []
        for row in log.split("\x1e")[1:]:
            commit, author, when, subject, text = row.split("\x1f")
            if normal(subject) in upstream or author.startswith(OURS):
                continue
            # so that the same commits in a fork of the fork come once
            if (this := key(author, subject)) in old_commits:
                continue
            old_commits.add(this)
            if about := topics(subject):
                found.append((when, commit, author, subject, text, about))
        if not found:
            continue
        found.sort(reverse=True)
        items.append(
            {
                "id": f"fork:{fork}",
                "about": sorted({a for *_, about in found for a in about}),
                "author": found[0][2],
                "branches": [branches[c] for c in mine][:5],
                "commits": [
                    {"commit": commit[:12], "title": subject[:200]}
                    for _, commit, _, subject, _, _ in found[:SHOWN_COMMITS]
                ],
                "more": max(0, len(found) - SHOWN_COMMITS),
                "text": found[0][4].strip()[:TEXT],
                "title": found[0][3][:200],
                "url": f"https://github.com/{fork}",
                "why": "new commits",
            }
        )
    # only now, so that a run that failed is made up for by the next
    tips_file.write_text(
        "\n".join(sorted(old_tips | {tip[:12] for tip in tips})) + "\n"
    )
    commits_file.write_text("\n".join(sorted(old_commits)) + "\n")
    return items


# --- upstream's pull requests and issues


def carried(text: str) -> dict[int, str]:
    """Upstream's pull requests in FORK.md's table, and the commit each was read
    at, if it says so"""
    result = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        pull = rf"\[\d+\]\(https://github\.com/{UPSTREAM}/pull/(\d+)\)"
        for match in re.finditer(pull + r"(?: at ([0-9a-f]{7,}))?", line):
            result[int(match[1])] = match[2] or ""
    return result


def state_of(pull: Any) -> str:
    if pull.get("merged_at") or (pull.get("pull_request") or {}).get("merged_at"):
        return "merged"
    return str(pull["state"])


def upstream_item(found: Any, why: str, about: list[str]) -> Item:
    kind = "pr" if "pull_request" in found or "head" in found else "issue"
    return {
        "id": f"{kind}:{found['number']}",
        "about": about,
        "author": found["user"]["login"] if found["user"] else "",
        "state": state_of(found),
        "text": (found["body"] or "").strip()[:TEXT],
        "title": found["title"],
        "url": found["html_url"],
        "why": why,
    }


def changes(before: Item, after: Item) -> str:
    """What happened to a pull request or issue that we follow"""
    result = []
    if after["state"] != before.get("state", after["state"]):
        result.append(after["state"])
    if after["head"] != before.get("head", after["head"]):
        result.append(f"new version, {after['head']}")
    if (more := after["comments"] - before.get("comments", after["comments"])) > 0:
        result.append(f"{more} new comment{'s' * (more > 1)}")
    return ", ".join(result)


def new_upstream(since: str, items: list[Item], state: Item, table: str) -> list[Item]:
    updated: list[Any] = []
    page = 1
    while True:
        found = github(
            f"{UPSTREAM}/issues?state=all&sort=updated&direction=asc"
            f"&since={since}&per_page={PAGE}&page={page}"
        )
        updated += found
        if len(found) < PAGE:
            break
        page += 1
    print(f"{len(updated)} issues and pull requests changed", flush=True)

    latest = {item["id"]: item for item in items}
    followed: dict[int, tuple[str, list[str]]] = {
        int(i.split(":")[1]): ("", item["about"])
        for i, item in latest.items()
        if not i.startswith("fork:") and item.get("verdict") in ("try", "watch")
    }
    for number, read_at in carried(table).items():
        followed[number] = (read_at, ["we carry it"])

    result = []
    for one in updated:
        i = f"{'pr' if 'pull_request' in one else 'issue'}:{one['number']}"
        if one["number"] in followed or i in latest or i in state["shown"]:
            continue
        labels = " ".join(label["name"] for label in one["labels"])
        about = topics(one["title"], one["body"] or "", labels)
        # An old one that somebody commented on is news only if it's about our
        # own cards or split; it's shown once, whatever happens later.
        old = one["created_at"] < state["begin"]
        if not about or "stale" in labels or (old and not {*about} & {*IN_TEXT}):
            continue
        if state_of(one) == "closed" and "pull_request" in one:
            continue
        result.append(upstream_item(one, "older, changed" if old else "new", about))

    def look(number: int) -> Any:
        issue = github(f"{UPSTREAM}/issues/{number}")
        if "pull_request" in issue:
            pull = github(f"{UPSTREAM}/pulls/{number}")
            return (
                pull,
                pull["head"]["sha"][:9],
                issue["comments"] + pull["review_comments"],
            )
        return issue, "", issue["comments"]

    with ThreadPoolExecutor(4) as pool:
        for number, (found, head, comments) in zip(
            followed, pool.map(look, followed), strict=True
        ):
            read_at, about = followed[number]
            after = {"comments": comments, "head": head, "state": state_of(found)}
            before = state["followed"].get(str(number))
            if before is None:
                # the first time: what changed since FORK.md says that we read it
                before = dict(after)
                if read_at and not head.startswith(read_at[:9]):
                    before["head"] = read_at[:9]
                if about == ["we carry it"]:
                    before["state"] = "open"
            if what := changes(before, after):
                result.append(upstream_item(found, what, about))
            state["followed"][str(number)] = after
    for number_text in [n for n in state["followed"] if int(n) not in followed]:
        del state["followed"][number_text]
    return result


# --- the branch


def quoted(text: str) -> str:
    """As code, so that a stranger's text is no link, mention or markup"""
    return "`" + re.sub(r"[`|\s]+", " ", text).strip()[:160] + "`"


def day(when: str) -> str:
    return f"{datetime.fromisoformat(when).astimezone(ZONE):%Y-%m-%d}"


def line(item: Item) -> str:
    about = ", ".join(item["about"])
    text = f"- [{item['id']}]({item['url']}) {quoted(item['title'])} ({item['why']}; {about})"
    if commits := len(item.get("commits", [])) + item.get("more", 0):
        text += f", {commits} commit{'s' * (commits > 1)}"
    if item.get("verdict"):
        text += f"\n  **{item['verdict']}**: {item['reason']}"
    return text


def readme(items: list[Item]) -> str:
    waiting = [i for i in items if "verdict" not in i]
    parts = [
        "# What's new around llama.cpp",
        "",
        "Collected every morning by [inbox.py](../master/.github/inbox/inbox.py),"
        + " and sorted by an agent, for our GTX 1070 Tis and Tesla M60s.",
        'A "skip" says nothing about the work, only that it does nothing for these'
        + " cards.",
        "",
        f"## Not sorted yet ({len(waiting)})",
        "",
        *[line(i) for i in reversed(waiting)],
    ]
    for verdict, title in (("try", "To try"), ("watch", "Watched")):
        latest = {i["id"]: i for i in items}.values()
        some = [i for i in latest if i.get("verdict") == verdict]
        parts += ["", f"## {title} ({len(some)})", ""]
        parts += [line(i) for i in reversed(some)]
    by_day = defaultdict(list)
    for item in items:
        if item.get("verdict") in ("skip", "mute"):
            by_day[day(item["judged"])].append(item)
    parts += ["", "## Skipped in the last two weeks"]
    for when in sorted(by_day, reverse=True)[:14]:
        parts += ["", f"### {when}", "", *[line(i) for i in by_day[when]]]
    return "\n".join(parts) + "\n"


def save(where: Path, items: list[Item], message: str) -> None:
    (where / "items.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=1) + "\n"
    )
    (where / "README.md").write_text(readme(items))
    git(where, "add", "--all")
    if git(where, "status", "--porcelain"):
        git(where, "commit", "--quiet", f"--message={message}")
        git(where, "push", "--quiet", "origin", f"HEAD:{BRANCH}")


def load(where: Path) -> list[Item]:
    items: list[Item] = json.loads((where / "items.json").read_text())
    return items


def collect(where: Path, table: str) -> None:
    items = load(where)
    state = json.loads((where / "state.json").read_text())
    began = now()
    since = stamp(datetime.fromisoformat(state["until"]) - OVERLAP)
    muted = {i["id"] for i in items if i.get("verdict") == "mute"}
    with tempfile.TemporaryDirectory() as temporary:
        found = new_upstream(since, items, state, table)
        found += new_in_forks(since, where, muted, Path(temporary) / "up.git")
    for item in found:
        item["found"] = stamp(began)
        # one that nobody has judged yet, with what came since
        waiting = [i for i in items if i["id"] == item["id"] and "verdict" not in i]
        for old in waiting:
            items.remove(old)
            if "commits" in item:
                item["commits"] = (item["commits"] + old["commits"])[:SHOWN_COMMITS]
                item["about"] = sorted({*item["about"], *old["about"]})
            elif old["why"] not in item["why"]:
                item["why"] = f"{old['why']}, {item['why']}"
        items.append(item)
    state["shown"] = sorted({*state["shown"], *(i["id"] for i in found)})
    state["until"] = stamp(began)
    (where / "state.json").write_text(json.dumps(state, indent=1) + "\n")
    # a skipped one is only kept for the README; `shown` keeps it from coming back
    keep = stamp(began - timedelta(days=30))
    items = [i for i in items if i.get("verdict") != "skip" or i["judged"] >= keep]
    save(where, items, f"collected {len(found)} on {day(stamp(began))}")
    print(f"{len(found)} new, {sum('verdict' not in i for i in items)} to sort")


def show(items: list[Item], as_json: bool) -> None:
    waiting = [i for i in items if "verdict" not in i]
    if as_json:
        print(json.dumps(waiting, ensure_ascii=False, indent=1))
        return
    for i in waiting:
        print(f"{i['id']}  [{', '.join(i['about'])}] {i['why']}, by {i['author']}")
        print(f"    {i['title']}")
        for commit in i.get("commits", []):
            print(f"    {commit['commit']} {commit['title']}")
        if i.get("more"):
            print(f"    and {i['more']} more")
    print(f"{len(waiting)} to sort")


def judge(where: Path, lines: list[str]) -> None:
    items = load(where)
    waiting = {i["id"]: i for i in items if "verdict" not in i}
    count = 0
    for text in filter(str.strip, lines):
        name, verdict, why = [*text.split(maxsplit=2), "", ""][:3]
        if name not in waiting or verdict not in VERDICTS or not why.strip():
            sys.exit(f"not `<id> {'|'.join(VERDICTS)} <why>`, or not waiting: {text!r}")
        if verdict == "mute" and not name.startswith("fork:"):
            sys.exit(f"only a fork can be muted: {text!r}")
        waiting[name] |= {
            "judged": stamp(now()),
            "reason": why.strip(),
            "verdict": verdict,
        }
        # sorted, so nobody reads it any more
        waiting[name].pop("text", None)
        count += 1
    save(where, items, f"sorted {count}")
    print(f"{count} sorted, {sum('verdict' not in i for i in items)} left")


def main() -> None:
    parser = argparse.ArgumentParser(description="What's new around llama.cpp")
    parser.add_argument("command", choices=("collect", "judge", "list"))
    parser.add_argument("--json", action="store_true", help="list with the texts")
    options = parser.parse_args()
    lines = sys.stdin.readlines() if options.command == "judge" else []
    with tempfile.TemporaryDirectory() as temporary:
        where = Path(temporary) / BRANCH
        url = f"https://github.com/{FORK}"
        clone = ["clone", "--quiet", "--depth=1", f"--branch={BRANCH}", url, str(where)]
        git(Path(temporary), *clone)
        if options.command == "list":
            show(load(where), options.json)
        elif options.command == "judge":
            judge(where, lines)
        else:
            root = Path(__file__).resolve().parents[2]
            collect(where, (root / "FORK.md").read_text())


if __name__ == "__main__":
    main()

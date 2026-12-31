#!/usr/bin/env python3

# What the builds compiled, for the next ones (#66): CACHE_DIR as segments, tar
# files in a release of this repository.
#
# Not in GitHub's own cache: that takes only whole copies, drops the oldest over
# 10 GB, and a pull request's copy is for that pull request alone. So a few builds
# of one pull request pushed out master's copies, and everything was compiled
# again. Here each job adds only what it made, and every job reads it all.
#
#   cache.py restore         # all segments, at the start
#   cache.py wait <name>...  # and these, when other jobs have made them
#   cache.py save <name>     # what is new since, as a segment
#   cache.py pack <name>     # many segments into one, without the longest unused

import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

CACHE = Path(os.environ["CACHE_DIR"])
REPOSITORY = os.environ["GITHUB_REPOSITORY"]
RELEASE = os.environ["CACHE_RELEASE"]
FILES = f"https://github.com/{REPOSITORY}/releases/download/{RELEASE}"
# what was restored: the segments, and each file's inode, which stays the same
# when a file is only used and changes when it's written
STATE = CACHE.with_name(f"{CACHE.name}.json")
# names of the files that a job used, in its segment
USED = "used"
# everything for our two cards is about 330 MB
PACK_OVER = 1_500_000_000
PACK_TO = 900_000_000
PACK_SEGMENTS = 100
# for the jobs waited for, which mostly take 3 minutes; what they haven't made by
# then is compiled here
PATIENCE = 600


def gh(*args: str, check: bool = True) -> str:
    return subprocess.run(
        ["gh", *args, "--repo", REPOSITORY],
        stdout=subprocess.PIPE,
        text=True,
        check=check,
    ).stdout


def segments() -> dict[str, int]:
    """Their sizes, oldest first"""
    listed = gh("release", "view", RELEASE, "--json", "assets", check=False)
    assets = json.loads(listed)["assets"] if listed else []
    # not one that is still being uploaded
    assets = [asset for asset in assets if asset["state"] == "uploaded"]
    assets.sort(key=lambda asset: (asset["createdAt"], asset["name"]))
    return {asset["name"]: asset["size"] for asset in assets}


def download(name: str) -> Path | None:
    """None if it isn't there"""
    path = CACHE.with_name(f"{CACHE.name}-{name}")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{FILES}/{name}", timeout=30) as got:
                with path.open("wb") as file:
                    while data := got.read(1 << 20):
                        file.write(data)
            return path
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            problem: Exception = error
        except OSError as error:
            problem = error
        print(f"{name}: {problem}, trying again", flush=True)
        time.sleep(2**attempt)
    return None


class State(TypedDict):
    segments: list[str]
    inodes: dict[str, int]
    time: float


def unpack(path: Path, state: State) -> None:
    with tarfile.open(path) as tar:
        tar.extractall(CACHE, filter="data")
        for name in tar.getnames():
            state["inodes"][name] = (CACHE / name).stat().st_ino
    path.unlink()


def files() -> dict[str, os.stat_result]:
    found = {}
    for path in CACHE.rglob("*"):
        # ccache's counters and locks aren't worth keeping
        if path.is_file() and path.name != "stats" and path.suffix != ".lock":
            found[str(path.relative_to(CACHE))] = path.stat()
    return found


def restore() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    state: State = {"segments": [], "inodes": {}, "time": 0}
    # again if another build packed them meanwhile
    for _ in range(3):
        sizes = segments()
        new = [name for name in sizes if name not in state["segments"]]
        with ThreadPoolExecutor(8) as pool:
            got = dict(zip(new, pool.map(download, new)))
        for name, path in got.items():
            if path is not None:
                unpack(path, state)
                state["segments"].append(name)
        if all(got.values()):
            break
    # what is used from now on is newer than this
    time.sleep(0.01)
    state["time"] = time.time()
    STATE.write_text(json.dumps(state))
    print(f"{len(state['segments'])} segments, {sum(sizes.values()) / 1e6:.0f} MB")


def wait(names: list[str]) -> None:
    state: State = json.loads(STATE.read_text())
    end = time.monotonic() + PATIENCE
    missing = list(names)
    while missing and time.monotonic() < end:
        # by the list, as GitHub goes on saying for a minute that a file isn't there
        # to whoever asked for it too early
        there = segments()
        ready = [name for name in missing if name in there]
        with ThreadPoolExecutor(8) as pool:
            for name, path in zip(ready, list(pool.map(download, ready))):
                if path is not None:
                    unpack(path, state)
                    state["segments"].append(name)
                    missing.remove(name)
                    seconds = time.time() - state["time"]
                    print(f"{name} after {seconds:.0f} s", flush=True)
        if missing:
            time.sleep(4)
    if missing:
        print(f"::warning::gave up waiting for {' '.join(missing)}")
    STATE.write_text(json.dumps(state))


def upload(name: str, paths: list[str]) -> None:
    segment = CACHE.with_name(name)
    with tarfile.open(segment, "w") as tar:
        for path in paths:
            tar.add(CACHE / path, path)
    if not gh("release", "view", RELEASE, "--json", "id", check=False):
        gh(
            *("release", "create", RELEASE, "--prerelease", "--latest=false"),
            *("--target", "master", "--title", "What the builds compiled"),
            *("--notes", "For the next builds: .github/build/cache.py"),
            check=False,  # another job may have been first
        )
    # again, as a build that is run anew has the same names
    gh("release", "upload", RELEASE, str(segment), "--clobber")
    print(f"{name}: {len(paths)} files, {segment.stat().st_size / 1e6:.0f} MB")
    segment.unlink()


def save(name: str) -> None:
    state: State = json.loads(STATE.read_text())
    new, used = [], []
    for path, stat in files().items():
        if state["inodes"].get(path) != stat.st_ino:
            new.append(path)
        elif stat.st_mtime > state["time"]:
            used.append(path)
    (CACHE / USED).mkdir(exist_ok=True)
    (CACHE / USED / name).write_text("\n".join(used))
    upload(name, [*new, f"{USED}/{name}"])
    state["segments"].append(name)
    STATE.write_text(json.dumps(state))


def pack(name: str) -> None:
    state: State = json.loads(STATE.read_text())
    sizes = {n: size for n, size in segments().items() if n in state["segments"]}
    if sum(sizes.values()) < PACK_OVER and len(sizes) < PACK_SEGMENTS:
        return
    for listed in (CACHE / USED).glob("*"):
        when = listed.stat().st_mtime
        for line in listed.read_text().splitlines():
            path = CACHE / line
            if path.exists() and path.stat().st_mtime < when:
                os.utime(path, (when, when))
        listed.unlink()
    left, kept = PACK_TO, list[str]()
    for file, stat in sorted(files().items(), key=lambda item: -item[1].st_mtime):
        left -= stat.st_size
        if left < 0:
            break
        kept.append(file)
    upload(name, kept)
    for old in sizes:
        gh("release", "delete-asset", RELEASE, old, "--yes", check=False)


def main() -> None:
    command, *names = sys.argv[1:]
    if command == "restore":
        restore()
    elif command == "wait":
        wait(names)
    elif command == "save":
        save(names[0])
    elif command == "pack":
        pack(names[0])
    else:
        sys.exit(f"no such command: {command}")


if __name__ == "__main__":
    main()
